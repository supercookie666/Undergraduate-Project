#!/usr/bin/env python3
"""Training-only Federated Orthogonal Semantic Preservation for YOLOE.

Fed-OSP defines the 189 Stanford Cars text embeddings as the task subspace in
YOLOE's 512-dimensional semantic space.  On client-local Cars images, the
student is free to change semantic features inside that subspace while their
orthogonal components are distilled from the original frozen YOLOE.  COCO,
LVIS, old labels, and generic vocabularies are never used by this module.

The custom model class exists only so Ultralytics can attach an auxiliary loss
during local training.  The frozen teacher and text basis are process globals,
not registered modules.  The FL aggregator writes averaged tensors into the
ordinary previous-global YOLOE class, leaving one standard checkpoint.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn


_RUNTIME: dict[str, Any] = {}
_TEACHER: nn.Module | None = None
_CAR_BASIS: torch.Tensor | None = None


def configure_fed_osp_runtime(**values: Any) -> None:
    global _TEACHER, _CAR_BASIS
    _TEACHER = None
    _CAR_BASIS = None
    _RUNTIME.clear()
    _RUNTIME.update(values)


def _semantic_forward(
    network: nn.Module,
    images: torch.Tensor,
    raw_text: torch.Tensor,
) -> list[torch.Tensor]:
    """Return the three 512-D visual-semantic maps before text similarity."""

    from ultralytics.nn.modules import C2fAttn, YOLOEDetect

    x: Any = images
    saved: list[Any] = []
    prompt = raw_text
    batch_size = int(images.shape[0])
    if prompt.ndim != 3 or prompt.shape[-1] != 512:
        raise ValueError(f"Cars text must be [B,N,512], got {tuple(prompt.shape)}")
    if prompt.shape[0] == 1 and batch_size != 1:
        prompt = prompt.expand(batch_size, -1, -1)
    elif prompt.shape[0] != batch_size:
        raise ValueError("Cars text and semantic image batch sizes differ")

    for module in network.model:
        if module.f != -1:
            x = (
                saved[module.f]
                if isinstance(module.f, int)
                else [x if index == -1 else saved[index] for index in module.f]
            )
        if isinstance(module, C2fAttn):
            x = module(x, prompt.to(device=x.device, dtype=x.dtype))
        elif isinstance(module, YOLOEDetect):
            features = list(x)
            if len(features) != 3:
                raise ValueError(f"Fed-OSP expects P3/P4/P5, got {len(features)} levels")
            semantic = [module.cv3[index](feature) for index, feature in enumerate(features)]
            if any(value.ndim != 4 or value.shape[1] != 512 for value in semantic):
                raise ValueError(
                    f"Expected three BCHW semantic maps with C=512, got "
                    f"{[tuple(value.shape) for value in semantic]}"
                )
            return semantic
        else:
            x = module(x)
        saved.append(x if module.i in network.save else None)
    raise RuntimeError("YOLOEDetect head was not reached")


def _sample_rows(value: torch.Tensor, maximum: int) -> torch.Tensor:
    """Deterministically cover a semantic feature map without RNG state."""

    rows = value.permute(0, 2, 3, 1).reshape(-1, value.shape[1])
    if rows.shape[0] <= maximum:
        return rows
    step = max(rows.shape[0] // maximum, 1)
    return rows[::step][:maximum]


def orthogonal_semantic_loss(
    student: Sequence[torch.Tensor],
    teacher: Sequence[torch.Tensor],
    basis: torch.Tensor,
    max_points_per_level: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Preserve only changes perpendicular to the Cars text subspace."""

    if len(student) != 3 or len(teacher) != 3:
        raise ValueError("Fed-OSP requires exactly three semantic pyramid levels")
    perpendicular_losses: list[torch.Tensor] = []
    total_drifts: list[torch.Tensor] = []
    task_drifts: list[torch.Tensor] = []
    q = basis.float()
    for student_level, teacher_level in zip(student, teacher):
        if student_level.shape != teacher_level.shape:
            raise ValueError("Student/teacher semantic feature shapes differ")
        student_rows = _sample_rows(
            F.normalize(student_level.float(), p=2, dim=1), max_points_per_level
        )
        teacher_rows = _sample_rows(
            F.normalize(teacher_level.detach().float(), p=2, dim=1), max_points_per_level
        )
        difference = student_rows - teacher_rows
        task_component = (difference @ q) @ q.T
        perpendicular = difference - task_component
        # SmoothL1 is less sensitive to sparse, high-amplitude activations than
        # MSE and matches the zero-interference objective used by ZiRa.
        perpendicular_losses.append(
            F.smooth_l1_loss(perpendicular, torch.zeros_like(perpendicular), reduction="mean")
        )
        total_drifts.append(difference.square().mean().sqrt())
        task_drifts.append(task_component.square().mean().sqrt())
    return (
        torch.stack(perpendicular_losses).mean(),
        torch.stack(total_drifts).mean(),
        torch.stack(task_drifts).mean(),
    )


def _make_model_class():
    from ultralytics.nn.tasks import YOLOEModel

    class FedOSPYOLOEModel(YOLOEModel):
        """Ordinary YOLOE weights plus a local-training-only OSP loss."""

        def __init__(self, cfg="yoloe-v8s.yaml", ch=3, nc=None, verbose=True):
            super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
            self.osp_balance_ratio = float(_RUNTIME.get("balance_ratio", 0.5))
            self.osp_lambda_min = float(_RUNTIME.get("lambda_min", 0.01))
            self.osp_lambda_max = float(_RUNTIME.get("lambda_max", 100.0))
            # ``legacy_capped`` reproduces every completed Fed-OSP run.  The
            # central-only V2 protocol explicitly selects ``ema_ratio`` so a
            # tiny normalized semantic loss is not silently neutralized by a
            # raw lambda ceiling that is in the wrong numerical scale.
            self.osp_balance_mode = str(_RUNTIME.get("balance_mode", "legacy_capped"))
            self.osp_balance_ema = float(_RUNTIME.get("balance_ema", 0.95))
            self.osp_ratio_ceiling = float(_RUNTIME.get("ratio_ceiling", 1.0))
            # Plain tensor attributes (not buffers) deliberately stay out of
            # state_dict, preserving the ordinary YOLOE checkpoint signature.
            self._osp_ema_detection: torch.Tensor | None = None
            self._osp_ema_preservation: torch.Tensor | None = None
            self.osp_max_points = int(_RUNTIME.get("max_points_per_level", 1024))
            self.osp_last_aux: dict[str, float] = {}

        def freeze_protected_parameters(self) -> dict[str, int]:
            """Protect prompt mapping/calibration; keep the visual path adaptable."""

            head = self.model[-1]
            protected_modules = (head.reprta, head.cv2, head.cv4, head.dfl)
            protected_ids = {
                id(parameter)
                for module in protected_modules
                for parameter in module.parameters()
            }
            trainable = frozen = 0
            for parameter in self.parameters():
                is_protected = id(parameter) in protected_ids
                parameter.requires_grad_(not is_protected)
                if is_protected:
                    frozen += parameter.numel()
                else:
                    trainable += parameter.numel()
            return {"trainable": trainable, "frozen": frozen}

        def loss(self, batch: Mapping[str, Any], preds: Any = None):  # type: ignore[override]
            detection_loss, loss_items = super().loss(batch, preds)
            if not self.training:
                return detection_loss, loss_items
            if _TEACHER is None or _CAR_BASIS is None:
                raise RuntimeError("Fed-OSP teacher/text basis is not initialized")
            raw_text = batch.get("osp_car_tpe")
            if raw_text is None:
                raise KeyError("Fed-OSP Cars text embeddings are missing from the batch")
            semantic_count = min(
                int(_RUNTIME.get("semantic_batch", 2)), int(batch["img"].shape[0])
            )
            semantic_images = batch["img"][:semantic_count]
            student_semantic = _semantic_forward(self, semantic_images, raw_text)
            with torch.no_grad():
                teacher_semantic = _semantic_forward(_TEACHER, semantic_images, raw_text)
            orthogonal_loss, total_drift, cars_drift = orthogonal_semantic_loss(
                student_semantic,
                teacher_semantic,
                _CAR_BASIS,
                self.osp_max_points,
            )
            batch_size = int(batch["img"].shape[0])
            detection_per_image = detection_loss.detach().float() / max(batch_size, 1)
            preservation_value = orthogonal_loss.detach().float()
            if self.osp_balance_mode == "ema_ratio":
                decay = self.osp_balance_ema
                if self._osp_ema_detection is None:
                    self._osp_ema_detection = detection_per_image.clone()
                    self._osp_ema_preservation = preservation_value.clone()
                else:
                    self._osp_ema_detection.mul_(decay).add_(detection_per_image, alpha=1.0 - decay)
                    assert self._osp_ema_preservation is not None
                    self._osp_ema_preservation.mul_(decay).add_(preservation_value, alpha=1.0 - decay)
                requested_lambda = self.osp_balance_ratio * self._osp_ema_detection / (
                    self._osp_ema_preservation + 1e-8
                )
            elif self.osp_balance_mode == "legacy_capped":
                requested_lambda = self.osp_balance_ratio * detection_per_image / (
                    preservation_value + 1e-8
                )
            else:
                raise ValueError(f"Unknown OSP balance mode: {self.osp_balance_mode!r}")
            saturated_high = (requested_lambda > self.osp_lambda_max).float()
            auto_lambda = requested_lambda.clamp(self.osp_lambda_min, self.osp_lambda_max)
            weighted_preservation = auto_lambda * orthogonal_loss
            effective_ratio = weighted_preservation.detach().float() / (detection_per_image + 1e-8)
            # The EMA removes batch noise, while this detached safety scale
            # prevents an abrupt batch from making preservation dominate the
            # Cars objective.  It never increases the requested contribution.
            safety_scale = (
                (self.osp_ratio_ceiling / (effective_ratio + 1e-8)).clamp(max=1.0)
                if self.osp_balance_mode == "ema_ratio"
                else torch.ones_like(effective_ratio)
            )
            auto_lambda = auto_lambda * safety_scale
            weighted_preservation = auto_lambda * orthogonal_loss
            effective_ratio = weighted_preservation.detach().float() / (detection_per_image + 1e-8)
            combined_loss = detection_loss + batch_size * weighted_preservation
            values = torch.stack(
                (
                    detection_loss.detach().float(),
                    orthogonal_loss.detach().float(),
                    weighted_preservation.detach().float(),
                    auto_lambda.detach().float(),
                    requested_lambda.detach().float(),
                    effective_ratio.detach().float(),
                    saturated_high.detach().float(),
                    total_drift.detach().float(),
                    cars_drift.detach().float(),
                    combined_loss.detach().float(),
                )
            ).cpu().tolist()
            self.osp_last_aux = dict(
                zip(
                    (
                        "detection_loss",
                        "orthogonal_semantic_loss",
                        "weighted_preservation_loss",
                        "auto_lambda",
                        "requested_lambda",
                        "effective_preservation_ratio",
                        "lambda_saturated_high",
                        "total_semantic_drift",
                        "cars_subspace_drift",
                        "combined_loss",
                    ),
                    map(float, values),
                )
            )
            return combined_loss, loss_items

    FedOSPYOLOEModel.__name__ = "FedOSPYOLOEModel"
    FedOSPYOLOEModel.__qualname__ = "FedOSPYOLOEModel"
    FedOSPYOLOEModel.__module__ = __name__
    return FedOSPYOLOEModel


try:
    FedOSPYOLOEModel = _make_model_class()
except ImportError:
    FedOSPYOLOEModel = None


def get_fed_osp_model_class():
    global FedOSPYOLOEModel
    if FedOSPYOLOEModel is None:
        FedOSPYOLOEModel = _make_model_class()
    return FedOSPYOLOEModel


def _freeze_teacher(teacher: nn.Module) -> None:
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)


def get_fed_osp_trainer_class():
    from ultralytics.models.yolo.yoloe.train import YOLOETrainer
    from ultralytics.utils import RANK
    from ultralytics.utils.torch_utils import de_parallel

    model_class = get_fed_osp_model_class()

    class FedOSPTrainer(YOLOETrainer):
        def __init__(self, *args: Any, **kwargs: Any):
            super().__init__(*args, **kwargs)
            self._aux_sums: dict[str, float] = {}
            self._aux_count = 0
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
            return model

        def _setup_train(self, world_size):
            super()._setup_train(world_size)
            global _TEACHER, _CAR_BASIS
            from ultralytics import YOLOE

            wrapper = YOLOE(str(_RUNTIME["teacher_checkpoint"]), task="detect")
            teacher = wrapper.model.to(self.device)
            _freeze_teacher(teacher)
            raw_bank = _RUNTIME["target_embeddings"]
            if not isinstance(raw_bank, torch.Tensor) or raw_bank.ndim != 2 or raw_bank.shape[1] != 512:
                raise ValueError("target_embeddings must be [189,512]")
            raw_bank = raw_bank.to(self.device, non_blocking=True).float()
            if raw_bank.shape[0] != 189:
                raise ValueError(f"Expected 189 Cars embeddings, got {raw_bank.shape[0]}")
            with torch.no_grad():
                transformed = teacher.model[-1].get_tpe(raw_bank.unsqueeze(0)).squeeze(0).float()
                transformed = F.normalize(transformed, p=2, dim=-1)
                # Keep the numerical span only: near-duplicate prompts must not
                # accidentally unprotect arbitrary directions through QR noise.
                _u, singular_values, vh = torch.linalg.svd(transformed, full_matrices=False)
                tolerance = singular_values.max() * max(transformed.shape) * torch.finfo(
                    singular_values.dtype
                ).eps
                rank = int((singular_values > tolerance).sum().item())
                if rank < 1:
                    raise RuntimeError("Stanford Cars text basis has numerical rank zero")
                basis = vh[:rank].T
            _TEACHER = teacher
            _CAR_BASIS = basis.contiguous()
            self._teacher_wrapper = wrapper
            self._raw_car_bank = raw_bank.contiguous()
            network = de_parallel(self.model)
            counts = network.freeze_protected_parameters()
            head = network.model[-1]
            for module in (head.reprta, head.cv2, head.cv4, head.dfl):
                module.eval()
            print(
                f"FED_OSP_PARAMETERS trainable={counts['trainable']} frozen={counts['frozen']} "
                f"teacher={sum(p.numel() for p in teacher.parameters())} "
                f"cars_basis_rank={basis.shape[1]} protected_rank={512-basis.shape[1]}",
                flush=True,
            )

        def _model_train(self):
            super()._model_train()
            if _TEACHER is not None:
                _freeze_teacher(_TEACHER)
            # requires_grad=False alone does not freeze BatchNorm running
            # statistics. Keep protected calibration/localization modules in
            # eval mode after every model.train() call.
            network = de_parallel(self.model)
            head = network.model[-1]
            for module in (head.reprta, head.cv2, head.cv4, head.dfl):
                module.eval()

        def preprocess_batch(self, batch):
            batch = super().preprocess_batch(batch)
            batch["osp_car_tpe"] = self._raw_car_bank.unsqueeze(0)
            return batch

        def _reset_aux(self, trainer):
            del trainer
            self._aux_sums = {
                "detection_loss": 0.0,
                "orthogonal_semantic_loss": 0.0,
                "weighted_preservation_loss": 0.0,
                "auto_lambda": 0.0,
                "requested_lambda": 0.0,
                "effective_preservation_ratio": 0.0,
                "lambda_saturated_high": 0.0,
                "total_semantic_drift": 0.0,
                "cars_subspace_drift": 0.0,
                "combined_loss": 0.0,
            }
            self._aux_count = 0

        def _collect_aux(self, trainer):
            del trainer
            values = getattr(de_parallel(self.model), "osp_last_aux", {})
            if not values:
                return
            for key in self._aux_sums:
                self._aux_sums[key] += float(values.get(key, 0.0))
            self._aux_count += 1

        def _write_aux(self, trainer):
            del trainer
            if self._aux_count < 1 or RANK not in {-1, 0}:
                return
            path = Path(self.save_dir) / "osp_aux.csv"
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

    FedOSPTrainer.__name__ = "FedOSPTrainer"
    FedOSPTrainer.__qualname__ = "FedOSPTrainer"
    FedOSPTrainer.__module__ = __name__
    globals()["FedOSPTrainer"] = FedOSPTrainer
    return FedOSPTrainer
