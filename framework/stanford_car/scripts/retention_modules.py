#!/usr/bin/env python3
"""Prompt-preserving residual extensions for the THU-MIG YOLOE detector.

The original YOLOE network and its BatchNorm statistics remain frozen.  Only
additive visual/text residuals are trainable, so the same tensors can later be
aggregated directly in federated learning without LoRA factor ambiguity.

Two central-training methods are implemented:

* ``gated``: a learned text-embedding router.  Stanford Cars Model-189 prompt
  anchors teach the positive route while COCO/miniLVIS prompt anchors teach
  the frozen-base route.  Mixed vocabularies are supported by decoding both
  paths and masking classes independently.
* ``zira_kd``: dual high/low-learning-rate residual branches, zero-
  interference regularisation, and response distillation from the frozen base
  path on public COCO train images.

The custom modules live in this stable importable file so saved checkpoints
can be reloaded by the ordinary YOLOE evaluator.  The YOLOEDetect object itself
is deliberately not replaced or subclassed; existing promptability guards
therefore continue to enforce the original unfused text-prompt head.
"""

from __future__ import annotations

import csv
import math
import os
import random
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


_RUNTIME: dict[str, Any] = {}


def configure_retention_runtime(**values: Any) -> None:
    """Set process-local construction/training inputs before YOLOE.train()."""

    _RUNTIME.clear()
    _RUNTIME.update(values)


def _canonical_prompt(value: str) -> str:
    return " ".join(str(value).strip().lower().split())


def _first_conv_in_channels(module: nn.Module) -> int:
    for child in module.modules():
        if isinstance(child, nn.Conv2d):
            return int(child.in_channels)
    raise TypeError(f"No Conv2d found below {type(module).__name__}")


def _zero_conv(channels: int) -> nn.Conv2d:
    layer = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def _zero_linear(width: int) -> nn.Linear:
    layer = nn.Linear(width, width, bias=True)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class RetentionYOLOEModelMixin:
    """Mixin methods injected through ``RetentionYOLOEModel`` below."""

    retention_method: str

    def _install_retention_modules(
        self,
        *,
        method: str,
        car_names: Sequence[str],
        low_lr_ratio: float,
        lambda_zil: float,
        lambda_kd: float,
        lambda_gate: float,
        kd_temperature: float,
        kd_topk: int,
        gate_threshold: float,
    ) -> None:
        from ultralytics.nn.modules.head import YOLOEDetect

        if method not in {"gated", "zira_kd"}:
            raise ValueError(f"Unknown retention method: {method}")
        if int(kd_topk) < 1:
            raise ValueError("kd_topk must be positive")
        head = self.model[-1]
        if type(head) is not YOLOEDetect or head.is_fused or hasattr(head, "lrpc"):
            raise TypeError("Retention methods require the exact unfused YOLOEDetect head")
        channels = [_first_conv_in_channels(branch) for branch in head.cv2]
        if len(channels) != 3:
            raise ValueError(f"Expected P3/P4/P5 head inputs, got {channels}")

        self.retention_method = method
        self.retention_car_names = tuple(str(name) for name in car_names)
        self.retention_car_keys = frozenset(_canonical_prompt(name) for name in car_names)
        self.retention_low_lr_ratio = float(low_lr_ratio)
        self.retention_lambda_zil = float(lambda_zil)
        self.retention_lambda_kd = float(lambda_kd)
        self.retention_lambda_gate = float(lambda_gate)
        self.retention_kd_temperature = float(kd_temperature)
        self.retention_kd_topk = int(kd_topk)
        self.retention_gate_threshold = float(gate_threshold)
        self.retention_visual_high = nn.ModuleList(_zero_conv(c) for c in channels)
        self.retention_text_high = _zero_linear(int(head.embed))
        if method == "zira_kd":
            self.retention_visual_low = nn.ModuleList(_zero_conv(c) for c in channels)
            self.retention_text_low = _zero_linear(int(head.embed))
            # ZiRa's HLRB is multiplied by a learnable scale initialized to
            # 0.1; each vision RDB and the language RDB owns its own scale.
            self.retention_visual_scale = nn.ParameterList(
                nn.Parameter(torch.tensor(0.1)) for _ in channels
            )
            self.retention_text_scale = nn.Parameter(torch.tensor(0.1))
        else:
            self.retention_visual_low = nn.ModuleList()
            self.retention_text_low = nn.Identity()
            self.retention_visual_scale = nn.ParameterList()
            self.register_parameter("retention_text_scale", None)
        if method == "gated":
            self.retention_prompt_gate = nn.Sequential(
                nn.Linear(int(head.embed), 128),
                nn.GELU(),
                nn.Linear(128, 1),
            )
            nn.init.zeros_(self.retention_prompt_gate[-1].weight)
            nn.init.constant_(self.retention_prompt_gate[-1].bias, -2.0)
        else:
            self.retention_prompt_gate = nn.Identity()
        self.retention_prompt_names: tuple[str, ...] = ()
        self.retention_last_aux: dict[str, float] = {}
        self._retention_cache: dict[str, Any] | None = None
        self.freeze_pretrained_parameters()

    def retention_parameter_names(self) -> set[str]:
        prefixes = (
            "retention_visual_high.",
            "retention_visual_low.",
            "retention_text_high.",
            "retention_text_low.",
            "retention_visual_scale.",
            "retention_text_scale",
            "retention_prompt_gate.",
        )
        return {name for name, _ in self.named_parameters() if name.startswith(prefixes)}

    def freeze_pretrained_parameters(self) -> None:
        trainable = self.retention_parameter_names()
        if not trainable:
            raise RuntimeError("No retention adapter parameters were installed")
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name in trainable)

    def train(self, mode: bool = True):  # type: ignore[override]
        result = super().train(mode)
        if mode:
            # requires_grad=False does not freeze BatchNorm running buffers.
            # The entire pretrained path must remain numerically immutable.
            for name, module in self.named_modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        return result

    def set_classes(self, names: Sequence[str], embeddings: torch.Tensor) -> None:
        # Keep ordinary Python state: changing vocabulary must not change the
        # state_dict digest used by promptability tests.
        self.retention_prompt_names = tuple(str(name) for name in names)
        super().set_classes(names, embeddings)

    def _text_paths(self, base_text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        high = self.retention_text_high(base_text)
        if self.retention_method == "zira_kd":
            high = high * self.retention_text_scale
            low = self.retention_text_low(base_text)
            combined = high + low
            # Official ZiRa code uses SmoothL1 for L_hlrb + L_rdb.
            penalty = F.smooth_l1_loss(high, torch.zeros_like(high)) + F.smooth_l1_loss(
                combined, torch.zeros_like(combined)
            )
        else:
            low = torch.zeros_like(high)
            combined = high
            penalty = combined.abs().mean()
        adapted = F.normalize(base_text + combined, dim=-1, p=2)
        return base_text, adapted, penalty

    def _visual_paths(
        self, base_features: Sequence[torch.Tensor]
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        adapted: list[torch.Tensor] = []
        penalties: list[torch.Tensor] = []
        for index, feature in enumerate(base_features):
            high = self.retention_visual_high[index](feature)
            if self.retention_method == "zira_kd":
                high = high * self.retention_visual_scale[index]
                low = self.retention_visual_low[index](feature)
                combined = high + low
                penalties.extend(
                    (
                        F.smooth_l1_loss(high, torch.zeros_like(high)),
                        F.smooth_l1_loss(combined, torch.zeros_like(combined)),
                    )
                )
            else:
                low = torch.zeros_like(high)
                combined = high
                penalties.append(combined.abs().mean())
            adapted.append(feature + combined)
        # ZiRa accumulates interference penalties from every inserted branch;
        # summing preserves that interpretation for our three P3/P4/P5 sites.
        return adapted, torch.stack(penalties).sum()

    @staticmethod
    def _head_raw(head: nn.Module, features: Sequence[torch.Tensor], text: torch.Tensor) -> list[torch.Tensor]:
        # YOLOEDetect.forward mutates its input list.
        output = head(list(features), text)
        if not isinstance(output, list):
            raise TypeError("Training-mode YOLOEDetect must return raw multi-scale tensors")
        return output

    @staticmethod
    def _unpack_prediction(value: Any) -> tuple[torch.Tensor, Any]:
        if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], torch.Tensor):
            return value[0], value[1]
        if isinstance(value, torch.Tensor):
            return value, None
        raise TypeError(f"Unexpected YOLOEDetect inference output: {type(value).__name__}")

    def _prompt_gate(self, text: torch.Tensor) -> torch.Tensor:
        count = int(text.shape[1])
        if self.retention_method != "gated":
            return torch.ones(text.shape[0], count, 1, device=text.device, dtype=text.dtype)
        probability = torch.sigmoid(self.retention_prompt_gate(text))
        return (probability >= self.retention_gate_threshold).to(text.dtype)

    @torch.inference_mode()
    def prompt_gate_probabilities(self) -> torch.Tensor:
        """Return learned routing probabilities for the active vocabulary."""

        if self.retention_method != "gated":
            count = len(getattr(self, "names", {}))
            return torch.ones(count)
        text = getattr(self, "pe", None)
        if not isinstance(text, torch.Tensor) or text.ndim != 3:
            raise RuntimeError("set_classes() must be called before reading prompt gates")
        device = next(self.retention_prompt_gate.parameters()).device
        dtype = next(self.retention_prompt_gate.parameters()).dtype
        value = text.to(device=device, dtype=dtype)
        return torch.sigmoid(self.retention_prompt_gate(value)).reshape(-1).cpu()

    def _merge_mixed_predictions(
        self, base_value: Any, adapted_value: Any, gate: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        base, base_raw = self._unpack_prediction(base_value)
        adapted, adapted_raw = self._unpack_prediction(adapted_value)
        count = gate.shape[1]
        if base.shape[1] != 4 + count or adapted.shape[1] != 4 + count:
            raise ValueError("Decoded prediction width does not match prompt gate")
        base_kept = torch.cat((base[:, :4], base[:, 4:] * (1.0 - gate)), dim=1)
        adapted_kept = torch.cat((adapted[:, :4], adapted[:, 4:] * gate), dim=1)
        merged = torch.cat((base_kept, adapted_kept), dim=2)
        return merged, {"base": base_raw, "adapted": adapted_raw}

    def predict(  # type: ignore[override]
        self,
        x: torch.Tensor,
        profile: bool = False,
        visualize: bool = False,
        tpe: torch.Tensor | None = None,
        augment: bool = False,
        embed: Any = None,
        vpe: torch.Tensor | None = None,
        return_vpe: bool = False,
    ) -> Any:
        """YOLOE forward with frozen-base and additive residual paths."""

        # DetectionModel.__init__ performs a dummy forward to infer strides
        # before this subclass has installed its residual modules.  Delegate
        # that one construction-time call to the untouched YOLOE path.
        if not hasattr(self, "retention_method"):
            return super().predict(
                x,
                profile=profile,
                visualize=visualize,
                tpe=tpe,
                augment=augment,
                embed=embed,
                vpe=vpe,
                return_vpe=return_vpe,
            )

        from ultralytics.nn.modules import C2fAttn, YOLOEDetect
        from ultralytics.utils.plotting import feature_visualization

        if augment:
            raise NotImplementedError("Retention models deliberately disable augmented inference")
        y: list[Any] = []
        dt: list[Any] = []
        embeddings: list[torch.Tensor] = []
        batch_size = x.shape[0]
        supplied_text = tpe is not None
        prompt_guide = tpe if supplied_text else getattr(self, "pe", None)
        if prompt_guide is None:
            prompt_guide = torch.zeros(1, 80, 512, device=x.device, dtype=x.dtype)
        if prompt_guide.ndim != 3:
            raise ValueError(f"Text prompt tensor must be [B,N,512], got {tuple(prompt_guide.shape)}")
        if prompt_guide.shape[0] == 1 and batch_size != 1:
            prompt_guide = prompt_guide.expand(batch_size, -1, -1)
        elif prompt_guide.shape[0] != batch_size:
            raise ValueError(
                f"Text prompt batch {prompt_guide.shape[0]} does not match image batch {batch_size}"
            )
        for module in self.model:
            if module.f != -1:
                x = y[module.f] if isinstance(module.f, int) else [
                    x if index == -1 else y[index] for index in module.f
                ]
            if profile:
                self._profile_one_layer(module, x, dt)
            if isinstance(module, C2fAttn):
                x = module(x, prompt_guide.to(device=x.device, dtype=x.dtype))
            elif isinstance(module, YOLOEDetect):
                if vpe is not None:
                    raise NotImplementedError("These experiments are text-prompt only")
                if return_vpe:
                    raise NotImplementedError("Visual prompting is outside this protocol")
                # Dataset batches contain raw MobileCLIP embeddings and still
                # need RepRTA; set_classes() caches already-transformed text PE.
                base_text = module.get_tpe(prompt_guide) if supplied_text else prompt_guide
                base_text = base_text.to(device=x[0].device, dtype=x[0].dtype)
                base_text, adapted_text, text_penalty = self._text_paths(base_text)
                adapted_text = adapted_text.to(device=x[0].device, dtype=x[0].dtype)
                if len(base_text) != batch_size:
                    base_text = base_text.repeat(batch_size, 1, 1)
                    adapted_text = adapted_text.repeat(batch_size, 1, 1)
                base_features = list(x)
                adapted_features, visual_penalty = self._visual_paths(base_features)
                zil = text_penalty + visual_penalty

                if self.training:
                    # Cars detection is always learned through the adapted path.
                    # zira_kd also retains the frozen path as its in-model teacher.
                    adapted_raw = self._head_raw(module, adapted_features, adapted_text)
                    base_raw = None
                    if self.retention_method == "zira_kd":
                        base_raw = self._head_raw(module, base_features, base_text)
                    self._retention_cache = {
                        "base_raw": base_raw,
                        "adapted_raw": adapted_raw,
                        "zil": zil,
                    }
                    x = adapted_raw
                else:
                    gate = self._prompt_gate(base_text)
                    if bool(torch.all(gate == 0)):
                        x = module(list(base_features), base_text)
                    elif bool(torch.all(gate == 1)):
                        x = module(list(adapted_features), adapted_text)
                    else:
                        base_value = module(list(base_features), base_text)
                        adapted_value = module(list(adapted_features), adapted_text)
                        x = self._merge_mixed_predictions(base_value, adapted_value, gate)
            else:
                x = module(x)

            y.append(x if module.i in self.save else None)
            if visualize:
                feature_visualization(x, module.type, module.i, save_dir=visualize)
            if embed and module.i in embed:
                embeddings.append(F.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1))
                if module.i == max(embed):
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        return x

    def _response_distillation(
        self, student: Sequence[torch.Tensor], teacher: Sequence[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(student) != len(teacher):
            raise ValueError("Student/teacher pyramid lengths differ")
        temperature = self.retention_kd_temperature
        cls_losses: list[torch.Tensor] = []
        box_losses: list[torch.Tensor] = []
        for student_level, teacher_level in zip(student, teacher):
            box_width = 4 * int(self.model[-1].reg_max)
            student_box, student_cls = student_level.split((box_width, student_level.shape[1] - box_width), 1)
            teacher_box, teacher_cls = teacher_level.detach().split(
                (box_width, teacher_level.shape[1] - box_width), 1
            )
            if student_cls.shape != teacher_cls.shape:
                raise ValueError("Student/teacher class response shapes differ")
            confidence = teacher_cls.sigmoid().amax(dim=1).flatten(1)
            flat_student_cls = student_cls.flatten(2).transpose(1, 2)
            flat_teacher_cls = teacher_cls.flatten(2).transpose(1, 2)
            flat_student = student_box.flatten(2).transpose(1, 2)
            flat_teacher = teacher_box.flatten(2).transpose(1, 2)
            k = min(self.retention_kd_topk, confidence.shape[1])
            indices = confidence.topk(k=k, dim=1, largest=True, sorted=False).indices
            cls_gather = indices.unsqueeze(-1).expand(-1, -1, flat_student_cls.shape[-1])
            target_probability = (
                flat_teacher_cls.gather(1, cls_gather) / temperature
            ).sigmoid()
            cls_losses.append(
                F.binary_cross_entropy_with_logits(
                    flat_student_cls.gather(1, cls_gather) / temperature,
                    target_probability,
                    reduction="mean",
                )
                * (temperature**2)
            )
            gather = indices.unsqueeze(-1).expand(-1, -1, flat_student.shape[-1])
            box_losses.append(
                F.smooth_l1_loss(
                    flat_student.gather(1, gather), flat_teacher.gather(1, gather), reduction="mean"
                )
            )
        cls_loss = torch.stack(cls_losses).mean()
        dfl_response_loss = torch.stack(box_losses).mean()
        return cls_loss + 0.25 * dfl_response_loss, cls_loss, dfl_response_loss

    def loss(self, batch: Mapping[str, Any], preds: Any = None):  # type: ignore[override]
        # During validation a mixed prompt gate returns decoded predictions plus
        # both raw branches.  Ultralytics' detection criterion expects the
        # second tuple item to be one raw feature-pyramid list, not our branch
        # dictionary.  Cars validation loss is therefore computed from the
        # adapted (Cars) branch while the validator still uses the decoded,
        # prompt-routed predictions for AP/AR.
        loss_preds = preds
        if (
            isinstance(preds, tuple)
            and len(preds) == 2
            and isinstance(preds[1], Mapping)
        ):
            adapted_raw = preds[1].get("adapted")
            if not isinstance(adapted_raw, list):
                raise TypeError("Mixed gated predictions are missing the adapted raw pyramid")
            loss_preds = (preds[0], adapted_raw)

        base_loss, loss_items = super().loss(batch, loss_preds)

        # The auxiliary cache exists only on training-mode forwards.  Native
        # YOLOE validation deliberately runs the EMA model in eval mode, where
        # only the ordinary detection loss is reported.
        if not self.training:
            self._retention_cache = None
            return base_loss, loss_items

        detection_loss = base_loss
        target_cache = self._retention_cache
        if target_cache is None:
            raise RuntimeError("Retention forward did not produce an auxiliary cache")
        target_batch = int(batch["img"].shape[0])
        zil = target_cache["zil"]
        kd_total = base_loss.new_zeros(())
        kd_cls = base_loss.new_zeros(())
        kd_dfl = base_loss.new_zeros(())
        gate_loss = base_loss.new_zeros(())

        if self.retention_method == "zira_kd":
            source_image = batch.get("retention_source_img")
            source_text = batch.get("retention_source_tpe")
            if source_image is None or source_text is None:
                raise KeyError("zira_kd requires public source images and text embeddings")
            self._retention_cache = None
            _ = self.predict(source_image, tpe=source_text)
            source_cache = self._retention_cache
            if source_cache is None or source_cache["base_raw"] is None:
                raise RuntimeError("Source forward did not produce frozen/adapted responses")
            kd_total, kd_cls, kd_dfl = self._response_distillation(
                source_cache["adapted_raw"], source_cache["base_raw"]
            )
            auxiliary = self.retention_lambda_zil * zil + self.retention_lambda_kd * kd_total
            base_loss = base_loss + target_batch * auxiliary
        elif self.retention_method == "gated":
            car_text = batch.get("retention_gate_car_tpe")
            general_text = batch.get("retention_gate_general_tpe")
            if car_text is None or general_text is None:
                raise KeyError("gated method requires positive and general prompt anchors")
            head = self.model[-1]
            car_pe = head.get_tpe(car_text)
            general_pe = head.get_tpe(general_text)
            car_logits = self.retention_prompt_gate(car_pe).reshape(-1)
            general_logits = self.retention_prompt_gate(general_pe).reshape(-1)
            gate_loss = 0.5 * (
                F.binary_cross_entropy_with_logits(car_logits, torch.ones_like(car_logits))
                + F.binary_cross_entropy_with_logits(
                    general_logits, torch.zeros_like(general_logits)
                )
            )
            base_loss = base_loss + target_batch * self.retention_lambda_gate * gate_loss

        aux_names = (
            "zil",
            "kd_total",
            "kd_cls",
            "kd_dfl_response",
            "weighted_zil",
            "weighted_kd",
            "detection_loss",
            "combined_loss",
            "gate_loss",
            "weighted_gate",
        )
        aux_tensors = (
            zil,
            kd_total,
            kd_cls,
            kd_dfl,
            self.retention_lambda_zil * zil,
            self.retention_lambda_kd * kd_total,
            detection_loss,
            base_loss,
            gate_loss,
            self.retention_lambda_gate * gate_loss,
        )
        # One device synchronization instead of ten per training batch.
        aux_values = torch.stack([value.detach().float() for value in aux_tensors]).cpu().tolist()
        self.retention_last_aux = dict(zip(aux_names, map(float, aux_values)))
        self._retention_cache = None
        return base_loss, loss_items


def _make_model_class():
    from ultralytics.nn.tasks import YOLOEModel

    class RetentionYOLOEModel(RetentionYOLOEModelMixin, YOLOEModel):
        """Concrete class created after the requested YOLOE checkout is imported."""

        def __init__(self, cfg="yoloe-v8s.yaml", ch=3, nc=None, verbose=True):
            super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
            config = _RUNTIME
            self._install_retention_modules(
                method=str(config["method"]),
                car_names=config["car_names"],
                low_lr_ratio=float(config.get("low_lr_ratio", 0.2)),
                lambda_zil=float(config.get("lambda_zil", 0.05)),
                lambda_kd=float(config.get("lambda_kd", 1.0)),
                lambda_gate=float(config.get("lambda_gate", 0.25)),
                kd_temperature=float(config.get("kd_temperature", 2.0)),
                kd_topk=int(config.get("kd_topk", 128)),
                gate_threshold=float(config.get("gate_threshold", 0.5)),
            )

    RetentionYOLOEModel.__name__ = "RetentionYOLOEModel"
    RetentionYOLOEModel.__qualname__ = "RetentionYOLOEModel"
    RetentionYOLOEModel.__module__ = __name__
    return RetentionYOLOEModel


# Publish the concrete class at import time whenever the YOLOE checkout is
# already importable.  torch.load() resolves a pickled class by importing this
# module and looking up ``RetentionYOLOEModel``; leaving that attribute as None
# would make a perfectly valid checkpoint impossible to reload in a fresh
# evaluator process.
try:
    RetentionYOLOEModel = _make_model_class()
except ImportError:
    # The command-line entry points call bootstrap_repo() before importing this
    # module, so this is only a convenience fallback for tooling that imports
    # every script before configuring PYTHONPATH.
    RetentionYOLOEModel = None


def get_retention_model_class():
    global RetentionYOLOEModel
    if RetentionYOLOEModel is None:
        RetentionYOLOEModel = _make_model_class()
        globals()["RetentionYOLOEModel"] = RetentionYOLOEModel
    return RetentionYOLOEModel


class PublicImageStream:
    """Deterministic, storage-free stream over public COCO train images."""

    def __init__(self, root: str | os.PathLike[str], imgsz: int, seed: int = 3407):
        directory = Path(root).expanduser().resolve()
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        self.paths = sorted(directory.glob("*.jpg"))
        if not self.paths:
            raise FileNotFoundError(f"No JPG images below {directory}")
        random.Random(seed).shuffle(self.paths)
        self.imgsz = int(imgsz)
        self.index = 0

    def _read(self, path: Path) -> torch.Tensor:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        height, width = image.shape[:2]
        scale = min(self.imgsz / height, self.imgsz / width)
        resized_width = max(1, int(round(width * scale)))
        resized_height = max(1, int(round(height * scale)))
        image = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        left = (self.imgsz - resized_width) // 2
        top = (self.imgsz - resized_height) // 2
        canvas[top : top + resized_height, left : left + resized_width] = image
        # OpenCV is BGR; the ordinary Ultralytics tensor path is RGB CHW.
        rgb = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1))
        return torch.from_numpy(rgb)

    def next(self, count: int) -> torch.Tensor:
        selected: list[torch.Tensor] = []
        for _ in range(count):
            path = self.paths[self.index]
            self.index = (self.index + 1) % len(self.paths)
            selected.append(self._read(path))
        return torch.stack(selected, dim=0)


def get_retention_trainer_class():
    """Build the custom trainer after bootstrapping the chosen YOLOE repo."""

    from ultralytics.models.yolo.yoloe.train import YOLOETrainer
    from ultralytics.utils import RANK
    from ultralytics.utils.torch_utils import de_parallel

    model_class = get_retention_model_class()

    class RetentionYOLOETrainer(YOLOETrainer):
        def __init__(self, *args: Any, **kwargs: Any):
            super().__init__(*args, **kwargs)
            self._aux_sums: dict[str, float] = {}
            self._aux_count = 0
            self._source_step = 0
            self.add_callback("on_train_epoch_start", self._reset_aux)
            self.add_callback("on_train_batch_end", self._collect_aux)
            self.add_callback("on_train_epoch_end", self._write_aux)

        def get_model(self, cfg=None, weights=None, verbose=True):
            model = model_class(
                cfg["yaml_file"] if isinstance(cfg, dict) else cfg,
                ch=3,
                nc=min(self.data["nc"], 80),
                verbose=verbose and RANK == -1,
            )
            if weights:
                model.load(weights)
            model.freeze_pretrained_parameters()
            return model

        def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
            del name, iterations
            network = de_parallel(model)
            network.freeze_pretrained_parameters()
            high_decay: list[nn.Parameter] = []
            high_no_decay: list[nn.Parameter] = []
            low_decay: list[nn.Parameter] = []
            low_no_decay: list[nn.Parameter] = []
            for parameter_name, parameter in network.named_parameters():
                if not parameter.requires_grad:
                    continue
                is_low = (
                    "retention_visual_low." in parameter_name
                    or "retention_text_low." in parameter_name
                )
                no_decay = parameter.ndim <= 1 or parameter_name.endswith(".bias")
                if is_low and no_decay:
                    low_no_decay.append(parameter)
                elif is_low:
                    low_decay.append(parameter)
                elif no_decay:
                    high_no_decay.append(parameter)
                else:
                    high_decay.append(parameter)
            if not high_decay and not high_no_decay:
                raise RuntimeError("Optimizer found no high-rate retention parameters")
            low_lr = lr * float(network.retention_low_lr_ratio)
            groups: list[dict[str, Any]] = []
            for parameters, group_lr, group_decay in (
                (high_decay, lr, decay),
                (high_no_decay, lr, 0.0),
                (low_decay, low_lr, decay),
                (low_no_decay, low_lr, 0.0),
            ):
                if parameters:
                    groups.append(
                        {
                            "params": parameters,
                            "lr": group_lr,
                            "initial_lr": group_lr,
                            "weight_decay": group_decay,
                        }
                    )
            optimizer = torch.optim.AdamW(groups, lr=lr, betas=(momentum, 0.999))
            return optimizer

        def _setup_train(self, world_size):
            super()._setup_train(world_size)
            network = de_parallel(self.model)
            network.freeze_pretrained_parameters()
            if network.retention_method == "zira_kd":
                self._source_stream = PublicImageStream(
                    _RUNTIME["source_images"], imgsz=int(self.args.imgsz), seed=int(self.args.seed) + 3407
                )
                bank = _RUNTIME["general_embeddings"]
                if not isinstance(bank, torch.Tensor) or bank.ndim != 2 or bank.shape[1] != 512:
                    raise ValueError("general_embeddings must be [N,512]")
                self._source_bank = bank.contiguous()
            elif network.retention_method == "gated":
                car_bank = _RUNTIME["car_embeddings"]
                general_bank = _RUNTIME["general_embeddings"]
                for label, bank in (("car", car_bank), ("general", general_bank)):
                    if not isinstance(bank, torch.Tensor) or bank.ndim != 2 or bank.shape[1] != 512:
                        raise ValueError(f"{label}_embeddings must be [N,512]")
                self._car_bank = car_bank.contiguous()
                self._general_bank = general_bank.contiguous()
            trainable = sum(parameter.numel() for parameter in network.parameters() if parameter.requires_grad)
            frozen = sum(parameter.numel() for parameter in network.parameters() if not parameter.requires_grad)
            print(f"RETENTION_PARAMETERS trainable={trainable} frozen={frozen}", flush=True)

        def _model_train(self):
            super()._model_train()
            de_parallel(self.model).freeze_pretrained_parameters()
            for module in self.model.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()

        def preprocess_batch(self, batch):
            batch = super().preprocess_batch(batch)
            network = de_parallel(self.model)
            if network.retention_method == "gated":
                count = int(_RUNTIME.get("gate_vocab_size", 64))
                car_total = int(self._car_bank.shape[0])
                general_total = int(self._general_bank.shape[0])
                car_start = (self._source_step * count) % car_total
                general_start = (self._source_step * count) % general_total
                car_indices = [(car_start + offset) % car_total for offset in range(count)]
                general_indices = [
                    (general_start + offset) % general_total for offset in range(count)
                ]
                batch["retention_gate_car_tpe"] = (
                    self._car_bank[car_indices].unsqueeze(0).to(self.device, non_blocking=True)
                )
                batch["retention_gate_general_tpe"] = (
                    self._general_bank[general_indices]
                    .unsqueeze(0)
                    .to(self.device, non_blocking=True)
                )
                self._source_step += 1
                return batch
            if network.retention_method != "zira_kd":
                return batch
            count = int(_RUNTIME.get("source_batch", 2))
            images = self._source_stream.next(count).to(self.device, non_blocking=True).float().div_(255.0)
            vocab_size = int(_RUNTIME.get("source_vocab_size", 80))
            total = int(self._source_bank.shape[0])
            start = (self._source_step * vocab_size) % total
            indices = [(start + offset) % total for offset in range(vocab_size)]
            text = self._source_bank[indices].unsqueeze(0).to(self.device, non_blocking=True)
            self._source_step += 1
            batch["retention_source_img"] = images
            batch["retention_source_tpe"] = text
            return batch

        def _reset_aux(self, trainer):
            del trainer
            self._aux_sums = {
                "zil": 0.0,
                "kd_total": 0.0,
                "kd_cls": 0.0,
                "kd_dfl_response": 0.0,
                "weighted_zil": 0.0,
                "weighted_kd": 0.0,
                "detection_loss": 0.0,
                "combined_loss": 0.0,
                "gate_loss": 0.0,
                "weighted_gate": 0.0,
            }
            self._aux_count = 0

        def _collect_aux(self, trainer):
            del trainer
            network = de_parallel(self.model)
            values = getattr(network, "retention_last_aux", {})
            if not values:
                return
            for key in self._aux_sums:
                self._aux_sums[key] += float(values.get(key, 0.0))
            self._aux_count += 1

        def _write_aux(self, trainer):
            del trainer
            if self._aux_count < 1 or RANK not in {-1, 0}:
                return
            path = Path(self.save_dir) / "retention_aux.csv"
            exists = path.is_file()
            with path.open("a", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["epoch", *self._aux_sums])
                if not exists:
                    writer.writeheader()
                writer.writerow(
                    {
                        "epoch": int(self.epoch) + 1,
                        **{key: value / self._aux_count for key, value in self._aux_sums.items()},
                    }
                )

    RetentionYOLOETrainer.__name__ = "RetentionYOLOETrainer"
    RetentionYOLOETrainer.__qualname__ = "RetentionYOLOETrainer"
    RetentionYOLOETrainer.__module__ = __name__
    globals()["RetentionYOLOETrainer"] = RetentionYOLOETrainer
    return RetentionYOLOETrainer
