#!/usr/bin/env python3
"""Full-FT YOLOE with a frozen-source retention objective for federated clients.

The student keeps the ordinary, unfused YOLOE text-prompt architecture and all
student parameters remain trainable.  During local training only, a separate
frozen copy of the original pretrained YOLOE supplies P3/P4/P5 feature targets
and top-K detection-response targets on public COCO images.  The teacher is a
process-global runtime object, not a registered submodule, so it is never saved
or aggregated with the client checkpoint.
"""

from __future__ import annotations

import csv
import os
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


_RUNTIME: dict[str, Any] = {}
_TEACHER: nn.Module | None = None


def configure_fed_zeroguard_runtime(**values: Any) -> None:
    """Set process-local inputs before ``YOLOE.train()`` constructs a model."""

    global _TEACHER
    _TEACHER = None
    _RUNTIME.clear()
    _RUNTIME.update(values)


class PublicImageStream:
    """Deterministic, storage-free stream over public JPEG images."""

    def __init__(self, root: str | os.PathLike[str], imgsz: int, seed: int):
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
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        left = (self.imgsz - new_w) // 2
        top = (self.imgsz - new_h) // 2
        canvas[top : top + new_h, left : left + new_w] = image
        rgb = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1))
        return torch.from_numpy(rgb)

    def next(self, count: int) -> torch.Tensor:
        images: list[torch.Tensor] = []
        for _ in range(count):
            images.append(self._read(self.paths[self.index]))
            self.index = (self.index + 1) % len(self.paths)
        return torch.stack(images, dim=0)


def _raw_source_forward(
    network: nn.Module, images: torch.Tensor, raw_text: torch.Tensor
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Return head-input features and raw YOLOE responses for one vocabulary."""

    from ultralytics.nn.modules import C2fAttn, YOLOEDetect

    x: Any = images
    saved: list[Any] = []
    batch_size = int(images.shape[0])
    prompt = raw_text
    if prompt.ndim != 3 or prompt.shape[-1] != 512:
        raise ValueError(f"Source text must be [B,N,512], got {tuple(prompt.shape)}")
    if prompt.shape[0] == 1 and batch_size != 1:
        prompt = prompt.expand(batch_size, -1, -1)
    elif prompt.shape[0] != batch_size:
        raise ValueError("Source text and image batch sizes differ")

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
            text = module.get_tpe(prompt)
            text = text.to(device=features[0].device, dtype=features[0].dtype)
            if text.shape[0] == 1 and batch_size != 1:
                text = text.expand(batch_size, -1, -1)
            raw = module(list(features), text)
            if not isinstance(raw, list):
                raise TypeError("Training-mode YOLOEDetect must return a raw pyramid list")
            return features, raw
        else:
            x = module(x)
        saved.append(x if module.i in network.save else None)
    raise RuntimeError("YOLOEDetect head was not reached")


def _feature_distillation(
    student: Sequence[torch.Tensor], teacher: Sequence[torch.Tensor]
) -> torch.Tensor:
    if len(student) != 3 or len(teacher) != 3:
        raise ValueError("Fed-ZeroGuard requires exactly P3/P4/P5 feature maps")
    losses: list[torch.Tensor] = []
    for student_level, teacher_level in zip(student, teacher):
        if student_level.shape != teacher_level.shape:
            raise ValueError("Student/teacher feature shapes differ")
        student_norm = F.normalize(student_level.float(), p=2, dim=1)
        teacher_norm = F.normalize(teacher_level.detach().float(), p=2, dim=1)
        losses.append((1.0 - (student_norm * teacher_norm).sum(dim=1)).mean())
    return torch.stack(losses).mean()


def _response_distillation(
    *,
    student: Sequence[torch.Tensor],
    teacher: Sequence[torch.Tensor],
    reg_max: int,
    temperature: float,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if len(student) != len(teacher):
        raise ValueError("Student/teacher response pyramid lengths differ")
    cls_losses: list[torch.Tensor] = []
    dfl_losses: list[torch.Tensor] = []
    box_width = 4 * int(reg_max)
    for student_level, teacher_level in zip(student, teacher):
        student_box, student_cls = student_level.split(
            (box_width, student_level.shape[1] - box_width), dim=1
        )
        teacher_box, teacher_cls = teacher_level.detach().split(
            (box_width, teacher_level.shape[1] - box_width), dim=1
        )
        if student_cls.shape != teacher_cls.shape:
            raise ValueError("Student/teacher class response shapes differ")
        confidence = teacher_cls.sigmoid().amax(dim=1).flatten(1)
        indices = confidence.topk(
            k=min(int(topk), confidence.shape[1]), dim=1, largest=True, sorted=False
        ).indices
        student_cls_flat = student_cls.flatten(2).transpose(1, 2)
        teacher_cls_flat = teacher_cls.flatten(2).transpose(1, 2)
        cls_index = indices.unsqueeze(-1).expand(-1, -1, student_cls_flat.shape[-1])
        teacher_probability = (
            teacher_cls_flat.gather(1, cls_index) / temperature
        ).sigmoid()
        cls_losses.append(
            F.binary_cross_entropy_with_logits(
                student_cls_flat.gather(1, cls_index) / temperature,
                teacher_probability,
                reduction="mean",
            )
            * (temperature**2)
        )
        student_box_flat = student_box.flatten(2).transpose(1, 2)
        teacher_box_flat = teacher_box.flatten(2).transpose(1, 2)
        box_index = indices.unsqueeze(-1).expand(-1, -1, student_box_flat.shape[-1])
        dfl_losses.append(
            F.smooth_l1_loss(
                student_box_flat.gather(1, box_index),
                teacher_box_flat.gather(1, box_index),
                reduction="mean",
            )
        )
    cls_loss = torch.stack(cls_losses).mean()
    dfl_loss = torch.stack(dfl_losses).mean()
    return cls_loss + 0.25 * dfl_loss, cls_loss, dfl_loss


def _make_model_class():
    from ultralytics.nn.tasks import YOLOEModel

    class FedZeroGuardYOLOEModel(YOLOEModel):
        """Ordinary full-FT YOLOE student with a training-only retention loss."""

        def __init__(self, cfg="yoloe-v8s.yaml", ch=3, nc=None, verbose=True):
            super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
            self.zeroguard_lambda_feature = float(_RUNTIME.get("lambda_feature", 1.0))
            self.zeroguard_lambda_response = float(_RUNTIME.get("lambda_response", 1.0))
            self.zeroguard_temperature = float(_RUNTIME.get("temperature", 2.0))
            self.zeroguard_topk = int(_RUNTIME.get("topk", 128))
            self.zeroguard_last_aux: dict[str, float] = {}

        def loss(self, batch: Mapping[str, Any], preds: Any = None):  # type: ignore[override]
            detection_loss, loss_items = super().loss(batch, preds)
            if not self.training:
                return detection_loss, loss_items
            source_images = batch.get("zeroguard_source_img")
            source_text = batch.get("zeroguard_source_tpe")
            if source_images is None or source_text is None:
                raise KeyError("Fed-ZeroGuard source images/text are missing")
            if _TEACHER is None:
                raise RuntimeError("Fed-ZeroGuard frozen teacher is not initialized")

            student_features, student_raw = _raw_source_forward(
                self, source_images, source_text
            )
            with torch.no_grad():
                teacher_features, teacher_raw = _raw_source_forward(
                    _TEACHER, source_images, source_text
                )
            feature_loss = _feature_distillation(student_features, teacher_features)
            response_loss, cls_kd, dfl_kd = _response_distillation(
                student=student_raw,
                teacher=teacher_raw,
                reg_max=int(self.model[-1].reg_max),
                temperature=self.zeroguard_temperature,
                topk=self.zeroguard_topk,
            )
            auxiliary = (
                self.zeroguard_lambda_feature * feature_loss
                + self.zeroguard_lambda_response * response_loss
            )
            combined_loss = detection_loss + int(batch["img"].shape[0]) * auxiliary
            values = torch.stack(
                [
                    detection_loss.detach().float(),
                    feature_loss.detach().float(),
                    response_loss.detach().float(),
                    cls_kd.detach().float(),
                    dfl_kd.detach().float(),
                    auxiliary.detach().float(),
                    combined_loss.detach().float(),
                ]
            ).cpu().tolist()
            self.zeroguard_last_aux = dict(
                zip(
                    (
                        "detection_loss",
                        "feature_loss",
                        "response_loss",
                        "class_response_kd",
                        "dfl_response_kd",
                        "weighted_retention_loss",
                        "combined_loss",
                    ),
                    map(float, values),
                )
            )
            return combined_loss, loss_items

    FedZeroGuardYOLOEModel.__name__ = "FedZeroGuardYOLOEModel"
    FedZeroGuardYOLOEModel.__qualname__ = "FedZeroGuardYOLOEModel"
    FedZeroGuardYOLOEModel.__module__ = __name__
    return FedZeroGuardYOLOEModel


try:
    FedZeroGuardYOLOEModel = _make_model_class()
except ImportError:
    FedZeroGuardYOLOEModel = None


def get_fed_zeroguard_model_class():
    global FedZeroGuardYOLOEModel
    if FedZeroGuardYOLOEModel is None:
        FedZeroGuardYOLOEModel = _make_model_class()
    return FedZeroGuardYOLOEModel


def _teacher_training_mode(teacher: nn.Module) -> None:
    teacher.train()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    for module in teacher.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def get_fed_zeroguard_trainer_class():
    from ultralytics.models.yolo.yoloe.train import YOLOETrainer
    from ultralytics.utils import RANK
    from ultralytics.utils.torch_utils import de_parallel

    model_class = get_fed_zeroguard_model_class()

    class FedZeroGuardTrainer(YOLOETrainer):
        def __init__(self, *args: Any, **kwargs: Any):
            super().__init__(*args, **kwargs)
            self._source_step = 0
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
            global _TEACHER
            from ultralytics import YOLOE

            wrapper = YOLOE(str(_RUNTIME["teacher_checkpoint"]), task="detect")
            teacher = wrapper.model.to(self.device)
            _teacher_training_mode(teacher)
            _TEACHER = teacher
            self._teacher_wrapper = wrapper
            self._source_stream = PublicImageStream(
                _RUNTIME["source_images"],
                imgsz=int(self.args.imgsz),
                seed=int(self.args.seed) + 3407,
            )
            bank = _RUNTIME["source_embeddings"]
            if not isinstance(bank, torch.Tensor) or bank.ndim != 2 or bank.shape[1] != 512:
                raise ValueError("source_embeddings must be [N,512]")
            self._source_bank = bank.contiguous()
            network = de_parallel(self.model)
            trainable = sum(p.numel() for p in network.parameters() if p.requires_grad)
            frozen = sum(p.numel() for p in network.parameters() if not p.requires_grad)
            print(
                f"FED_ZEROGUARD_PARAMETERS trainable={trainable} frozen={frozen} "
                f"teacher={sum(p.numel() for p in teacher.parameters())}",
                flush=True,
            )

        def _model_train(self):
            super()._model_train()
            if _TEACHER is not None:
                _teacher_training_mode(_TEACHER)

        def preprocess_batch(self, batch):
            batch = super().preprocess_batch(batch)
            count = int(_RUNTIME.get("source_batch", 2))
            images = self._source_stream.next(count)
            images = images.to(self.device, non_blocking=True).float().div_(255.0)
            vocab_size = min(int(_RUNTIME.get("source_vocab_size", 80)), self._source_bank.shape[0])
            start = (self._source_step * vocab_size) % int(self._source_bank.shape[0])
            indices = [
                (start + offset) % int(self._source_bank.shape[0])
                for offset in range(vocab_size)
            ]
            text = self._source_bank[indices].unsqueeze(0).to(self.device, non_blocking=True)
            self._source_step += 1
            batch["zeroguard_source_img"] = images
            batch["zeroguard_source_tpe"] = text
            return batch

        def _reset_aux(self, trainer):
            del trainer
            self._aux_sums = {
                "detection_loss": 0.0,
                "feature_loss": 0.0,
                "response_loss": 0.0,
                "class_response_kd": 0.0,
                "dfl_response_kd": 0.0,
                "weighted_retention_loss": 0.0,
                "combined_loss": 0.0,
            }
            self._aux_count = 0

        def _collect_aux(self, trainer):
            del trainer
            values = getattr(de_parallel(self.model), "zeroguard_last_aux", {})
            if not values:
                return
            for key in self._aux_sums:
                self._aux_sums[key] += float(values.get(key, 0.0))
            self._aux_count += 1

        def _write_aux(self, trainer):
            del trainer
            if self._aux_count < 1 or RANK not in {-1, 0}:
                return
            path = Path(self.save_dir) / "zeroguard_aux.csv"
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

    FedZeroGuardTrainer.__name__ = "FedZeroGuardTrainer"
    FedZeroGuardTrainer.__qualname__ = "FedZeroGuardTrainer"
    FedZeroGuardTrainer.__module__ = __name__
    globals()["FedZeroGuardTrainer"] = FedZeroGuardTrainer
    return FedZeroGuardTrainer
