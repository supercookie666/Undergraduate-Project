#!/usr/bin/env python3
"""Stable local optimizer and calibration components for Fed-RTEP v2.

Unlike Fed-RTEP v1, this implementation never edits parameters after AdamW.
It projects only the conflicting part of the task gradient before the optimizer
step and bounds that correction relative to the Cars gradient.  At the end of
local training it measures safe convex interpolation coefficients; it does not
save a second inference path or use COCO/LVIS data, labels, or class names.
"""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from fed_rtep_modules import dense_random_text_energy_guard, _parameter_block


_RUNTIME: dict[str, Any] = {}


def configure_fed_rtep_v2_runtime(**values: Any) -> None:
    _RUNTIME.clear()
    _RUNTIME.update(values)


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def get_fed_rtep_v2_trainer_class():
    from ultralytics.models.yolo.yoloe.train import YOLOETrainer
    from ultralytics.utils import RANK
    from ultralytics.utils.torch_utils import de_parallel

    class FedRTEPV2Trainer(YOLOETrainer):
        """Conflict-aware random-text guard with no post-step parameter edits."""

        def __init__(self, *args: Any, **kwargs: Any):
            super().__init__(*args, **kwargs)
            self.rtep_budget_rms = float(_RUNTIME.get("budget_rms", 0.20))
            self.rtep_trigger_ratio = float(_RUNTIME.get("trigger_ratio", 0.8))
            self.rtep_gradient_cap_ratio = float(_RUNTIME.get("gradient_cap_ratio", 0.25))
            self.rtep_adaptive_pullback = bool(_RUNTIME.get("adaptive_pullback", False))
            self.rtep_pullback_cap_ratio = float(_RUNTIME.get("pullback_cap_ratio", 1.0))
            self.rtep_proximal_cap_ratio = float(_RUNTIME.get("proximal_cap_ratio", 0.10))
            self.rtep_orthogonal_guard = bool(_RUNTIME.get("orthogonal_guard", False))
            self.rtep_orthogonal_cap_ratio = float(_RUNTIME.get("orthogonal_cap_ratio", 0.50))
            self.rtep_semantic_batch = int(_RUNTIME.get("semantic_batch", 2))
            self.rtep_max_points = int(_RUNTIME.get("max_points_per_region", 512))
            self.rtep_background_weight = float(_RUNTIME.get("background_weight", 1.0))
            self.rtep_foreground_weight = float(_RUNTIME.get("foreground_weight", 0.25))
            self.rtep_branch_protected = bool(_RUNTIME.get("branch_protected", False))
            self._rtep_context: dict[str, torch.Tensor] = {}
            self._rtep_latest_metrics: dict[str, float] = {}
            self._rtep_epoch_sums: dict[str, float] = {}
            self._rtep_epoch_steps = 0
            self.add_callback("on_train_epoch_start", self._rtep_reset_epoch)
            self.add_callback("on_train_epoch_end", self._rtep_write_epoch)

        def _setup_train(self, world_size):
            super()._setup_train(world_size)
            from ultralytics import YOLOE
            import strict_fedavg as aggregation_core

            teacher_wrapper = YOLOE(str(_RUNTIME["teacher_checkpoint"]), task="detect")
            self._rtep_teacher = teacher_wrapper.model.to(self.device)
            self._rtep_teacher.eval()
            for parameter in self._rtep_teacher.parameters():
                parameter.requires_grad_(False)
            self._rtep_teacher_wrapper = teacher_wrapper

            probe_payload = torch.load(str(_RUNTIME["probe_bank"]), map_location="cpu", weights_only=False)
            probes = probe_payload.get("embeddings") if isinstance(probe_payload, dict) else None
            if not isinstance(probes, torch.Tensor) or probes.ndim != 2 or probes.shape[1] != 512:
                raise ValueError("Fed-RTEP v2 probe bank must contain embeddings [M,512]")
            self._rtep_probes = F.normalize(probes.float(), p=2, dim=-1).to(self.device)

            anchor_path = Path(str(_RUNTIME["anchor_checkpoint"])).expanduser().resolve()
            checkpoint = aggregation_core.torch_load(anchor_path)
            anchor, _ = aggregation_core.active_model_from_checkpoint(checkpoint, anchor_path)
            self._rtep_anchor_state = {
                name: value.detach().cpu().clone() for name, value in anchor.state_dict().items()
            }
            network = de_parallel(self.model)
            if list(network.state_dict()) != list(self._rtep_anchor_state):
                raise RuntimeError("Fed-RTEP v2 anchor and client model state keys differ")
            self._rtep_protected_modules = ()
            if self.rtep_branch_protected:
                head = network.model[-1]
                protected = [head.reprta, head.cv2, head.cv4, head.dfl]
                if hasattr(head, "savpe"):
                    protected.append(head.savpe)
                self._rtep_protected_modules = tuple(protected)
                protected_ids = {
                    id(parameter)
                    for module in self._rtep_protected_modules
                    for parameter in module.parameters()
                }
                for parameter in network.parameters():
                    if id(parameter) in protected_ids:
                        parameter.requires_grad_(False)
                for module in self._rtep_protected_modules:
                    module.eval()
            trainable = sum(parameter.numel() for parameter in network.parameters() if parameter.requires_grad)
            frozen = sum(parameter.numel() for parameter in network.parameters() if not parameter.requires_grad)
            print(
                "FED_RTEP_V2_SETUP "
                f"trainable={trainable} frozen={frozen} probes={self._rtep_probes.shape[0]} "
                f"budget_rms={self.rtep_budget_rms} gradient_cap_ratio={self.rtep_gradient_cap_ratio} "
                f"branch_protected={self.rtep_branch_protected} "
                f"adaptive_pullback={self.rtep_adaptive_pullback} "
                f"pullback_cap_ratio={self.rtep_pullback_cap_ratio} "
                f"proximal_cap_ratio={self.rtep_proximal_cap_ratio} "
                f"orthogonal_guard={self.rtep_orthogonal_guard} "
                f"orthogonal_cap_ratio={self.rtep_orthogonal_cap_ratio} "
                "post_step_parameter_edit=False old_dataset_or_class_names_used=False",
                flush=True,
            )

        def _model_train(self):
            super()._model_train()
            self._rtep_teacher.eval()
            for module in getattr(self, "_rtep_protected_modules", ()):
                module.eval()

        def preprocess_batch(self, batch):
            batch = super().preprocess_batch(batch)
            count = min(self.rtep_semantic_batch, int(batch["img"].shape[0]))
            indices = batch["batch_idx"].view(-1)
            keep = indices < count
            self._rtep_context = {
                "images": batch["img"][:count].detach(),
                "batch_indices": indices[keep].detach().to(self.device, dtype=torch.long),
                "boxes_xywh": batch["bboxes"][keep].detach().to(self.device, dtype=torch.float32),
            }
            return batch

        def _guard(self):
            return dense_random_text_energy_guard(
                student=de_parallel(self.model),
                teacher=self._rtep_teacher,
                images=self._rtep_context["images"],
                raw_text=self._rtep_probes,
                batch_indices=self._rtep_context["batch_indices"],
                boxes_xywh=self._rtep_context["boxes_xywh"],
                max_points_per_region=self.rtep_max_points,
                background_weight=self.rtep_background_weight,
                foreground_weight=self.rtep_foreground_weight,
            )

        def optimizer_step(self):
            # Ultralytics has already back-propagated a scaled Cars loss.
            self.scaler.unscale_(self.optimizer)
            network = de_parallel(self.model)
            named_parameters = {
                name: parameter
                for name, parameter in network.named_parameters()
                if parameter.requires_grad and parameter.grad is not None
            }
            task_gradients = {
                name: parameter.grad.detach().clone() for name, parameter in named_parameters.items()
            }

            was_training = network.training
            network.eval()
            with torch.enable_grad():
                guard_loss, guard_metrics = self._guard()
                guard_values = torch.autograd.grad(
                    guard_loss,
                    list(named_parameters.values()),
                    allow_unused=True,
                    retain_graph=False,
                )
            if was_training:
                network.train()
            self._rtep_teacher.eval()
            guard_gradients = {
                name: gradient.detach()
                for (name, _), gradient in zip(named_parameters.items(), guard_values)
                if gradient is not None and bool(torch.isfinite(gradient).all())
            }

            active = float(guard_metrics["guard_rms"]) >= self.rtep_trigger_ratio * self.rtep_budget_rms
            task_sq = 0.0
            conflict_blocks = 0
            pullback_blocks = 0
            proximal_blocks = 0
            orthogonal_guard_blocks = 0
            guard_ratio = float(guard_metrics["guard_rms"]) / max(self.rtep_budget_rms, 1e-20)
            block_names = sorted({_parameter_block(name) for name in named_parameters})
            for block in block_names:
                names = [
                    name for name in named_parameters
                    if _parameter_block(name) == block and name in guard_gradients
                ]
                block_task_sq = sum(float(task_gradients[name].float().square().sum()) for name in names)
                task_sq += block_task_sq
                if not names or block_task_sq <= 1e-20:
                    continue
                dot = sum(
                    float((task_gradients[name].float() * guard_gradients[name].float()).sum())
                    for name in names
                )
                guard_sq = sum(float(guard_gradients[name].float().square().sum()) for name in names)
                if active and guard_sq > 1e-20:
                    # PCGrad component: remove a Cars direction that directly
                    # increases the random-text teacher discrepancy.
                    conflict_coefficient = max(0.0, -dot / (guard_sq + 1e-20))
                    conflict_limit = self.rtep_gradient_cap_ratio * math.sqrt(block_task_sq)
                    conflict_coefficient = min(
                        conflict_coefficient,
                        conflict_limit / max(math.sqrt(guard_sq), 1e-20),
                    )
                    if conflict_coefficient > 0.0:
                        conflict_blocks += 1

                    if self.rtep_orthogonal_guard:
                        # First apply only the minimum conflict cancellation.
                        if conflict_coefficient > 0.0:
                            for name in names:
                                named_parameters[name].grad.add_(
                                    guard_gradients[name].to(named_parameters[name].grad.dtype),
                                    alpha=conflict_coefficient,
                                )

                        # V4: remove the Cars-parallel component from the guard
                        # gradient.  The remaining direction has zero summed
                        # first-order inner product with the Cars gradient in
                        # this block, so preservation need not cancel useful
                        # adaptation as the V3 full-vector pullback did.
                        projection = dot / (block_task_sq + 1e-20)
                        perpendicular_sq = 0.0
                        for name in names:
                            perpendicular = (
                                guard_gradients[name].float()
                                - task_gradients[name].float().mul(projection)
                            )
                            perpendicular_sq += float(perpendicular.square().sum())
                        violation = max(0.0, guard_ratio - self.rtep_trigger_ratio)
                        orthogonal_ratio = min(
                            self.rtep_orthogonal_cap_ratio,
                            0.20 * violation,
                        )
                        if perpendicular_sq > 1e-20 and orthogonal_ratio > 0.0:
                            coefficient = (
                                orthogonal_ratio * math.sqrt(block_task_sq)
                                / math.sqrt(perpendicular_sq)
                            )
                            for name in names:
                                perpendicular = (
                                    guard_gradients[name].float()
                                    - task_gradients[name].float().mul(projection)
                                )
                                named_parameters[name].grad.add_(
                                    perpendicular.to(named_parameters[name].grad.dtype),
                                    alpha=coefficient,
                                )
                            orthogonal_guard_blocks += 1
                    else:
                        # V3 full-vector pullback retained for reproducibility.
                        pullback_coefficient = 0.0
                        if self.rtep_adaptive_pullback:
                            violation = max(0.0, guard_ratio - self.rtep_trigger_ratio)
                            pullback_ratio = min(
                                self.rtep_pullback_cap_ratio,
                                0.20 * violation,
                            )
                            pullback_coefficient = (
                                pullback_ratio * math.sqrt(block_task_sq)
                                / max(math.sqrt(guard_sq), 1e-20)
                            )
                            if pullback_coefficient > 0.0:
                                pullback_blocks += 1
                        coefficient = max(conflict_coefficient, pullback_coefficient)
                        if coefficient > 0.0:
                            for name in names:
                                named_parameters[name].grad.add_(
                                    guard_gradients[name].to(named_parameters[name].grad.dtype),
                                    alpha=coefficient,
                                )

                # Normalized round-anchor proximal force.  This controls local
                # client drift without depending on gradient units or
                # on any old dataset.  It is active only in the V3 protocol.
                if self.rtep_adaptive_pullback and self.rtep_proximal_cap_ratio > 0.0:
                    drift_sq = 0.0
                    for name in names:
                        anchor = self._rtep_anchor_state[name].to(
                            device=named_parameters[name].device, dtype=torch.float32
                        )
                        drift_sq += float(
                            (named_parameters[name].detach().float() - anchor).square().sum()
                        )
                    if drift_sq > 1e-20:
                        proximal_coefficient = (
                            self.rtep_proximal_cap_ratio * math.sqrt(block_task_sq)
                            / math.sqrt(drift_sq)
                        )
                        for name in names:
                            anchor = self._rtep_anchor_state[name].to(
                                device=named_parameters[name].device, dtype=torch.float32
                            )
                            drift = named_parameters[name].detach().float() - anchor
                            named_parameters[name].grad.add_(
                                drift.to(named_parameters[name].grad.dtype),
                                alpha=proximal_coefficient,
                            )
                        proximal_blocks += 1

            correction_sq = 0.0
            for name, parameter in named_parameters.items():
                correction = parameter.grad.detach().float() - task_gradients[name].float()
                correction_sq += float(correction.square().sum())

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
            if self.ema:
                self.ema.update(self.model)

            metrics = {
                **{key: float(value) for key, value in guard_metrics.items()},
                "budget_rms": self.rtep_budget_rms,
                "guard_to_budget": float(guard_metrics["guard_rms"]) / self.rtep_budget_rms,
                "gradient_projection_active": float(active),
                "conflict_blocks": float(conflict_blocks),
                "adaptive_pullback_blocks": float(pullback_blocks),
                "proximal_blocks": float(proximal_blocks),
                "orthogonal_guard_blocks": float(orthogonal_guard_blocks),
                "task_gradient_norm": math.sqrt(task_sq),
                "correction_gradient_norm": math.sqrt(correction_sq),
                "correction_to_task_ratio": math.sqrt(correction_sq) / max(math.sqrt(task_sq), 1e-20),
                "post_step_parameter_edit": 0.0,
            }
            self._rtep_latest_metrics = metrics
            for key, value in metrics.items():
                self._rtep_epoch_sums[key] = self._rtep_epoch_sums.get(key, 0.0) + value
            self._rtep_epoch_steps += 1

        def _rtep_reset_epoch(self, trainer):
            del trainer
            self._rtep_epoch_sums = {}
            self._rtep_epoch_steps = 0

        def _rtep_write_epoch(self, trainer):
            del trainer
            if self._rtep_epoch_steps < 1 or RANK not in {-1, 0}:
                return
            path = Path(self.save_dir) / "rtep_v2_aux.csv"
            averages = {
                key: value / self._rtep_epoch_steps for key, value in self._rtep_epoch_sums.items()
            }
            fields = ["epoch", *averages]
            exists = path.is_file()
            with path.open("a", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                if not exists:
                    writer.writeheader()
                writer.writerow({"epoch": int(self.epoch) + 1, **averages})

        def export_safe_alpha(self, path: Path, candidate_checkpoint: Path) -> dict[str, Any]:
            """Calibrate a no-extrapolation server step using private Cars data."""

            import strict_fedavg as aggregation_core

            network = de_parallel(self.model)
            was_training = network.training
            network.eval()
            candidate_path = Path(candidate_checkpoint).expanduser().resolve()
            candidate_payload = aggregation_core.torch_load(candidate_path)
            candidate_model, candidate_key = aggregation_core.active_model_from_checkpoint(
                candidate_payload, candidate_path
            )
            trained_state = {
                name: value.detach().cpu().clone() for name, value in candidate_model.state_dict().items()
            }
            if list(network.state_dict()) != list(trained_state):
                raise RuntimeError("Fed-RTEP v2 candidate and live model state keys differ")

            def assign(alpha: float) -> None:
                with torch.no_grad():
                    for name, destination in network.state_dict().items():
                        trained = trained_state[name]
                        anchor = self._rtep_anchor_state[name]
                        if destination.is_floating_point() or destination.is_complex():
                            value = anchor.to(torch.float32).lerp(trained.to(torch.float32), alpha)
                            destination.copy_(value.to(device=destination.device, dtype=destination.dtype))
                        else:
                            destination.copy_(trained.to(device=destination.device, dtype=destination.dtype))

            grid = [1.0, 0.75, 0.5, 0.25, 0.125, 0.0625, 0.0]
            measurements: list[dict[str, float]] = []
            with torch.no_grad():
                for alpha in grid:
                    assign(alpha)
                    _, metrics = self._guard()
                    measurements.append(
                        {
                            "alpha": alpha,
                            "guard_rms": float(metrics["guard_rms"]),
                            "absolute_dense_rms": float(metrics["absolute_dense_rms"]),
                        }
                    )
            anchor_rms = measurements[-1]["guard_rms"]
            effective_limit = max(self.rtep_budget_rms, anchor_rms * 1.05 + 1e-6)
            selected = next(
                (item for item in measurements if item["guard_rms"] <= effective_limit),
                measurements[-1],
            )
            assign(1.0)
            if was_training:
                network.train()
            self._rtep_teacher.eval()
            report = {
                "schema_version": 1,
                "method": "Fed-RTEP-v2 client convex calibration",
                "selected_alpha": float(selected["alpha"]),
                "budget_rms": self.rtep_budget_rms,
                "anchor_guard_rms": anchor_rms,
                "effective_limit_rms": effective_limit,
                "candidate_guard_rms": measurements[0]["guard_rms"],
                "candidate_checkpoint": str(candidate_path),
                "candidate_active_key": candidate_key,
                "grid": measurements,
                "uses_private_cars_images": True,
                "uses_coco_or_lvis": False,
                "uses_old_class_names": False,
                "extrapolation_allowed": False,
                "post_step_parameter_edit": False,
            }
            _atomic_json(path, report)
            return report

    FedRTEPV2Trainer.__name__ = "FedRTEPV2Trainer"
    FedRTEPV2Trainer.__qualname__ = "FedRTEPV2Trainer"
    FedRTEPV2Trainer.__module__ = __name__
    globals()["FedRTEPV2Trainer"] = FedRTEPV2Trainer
    return FedRTEPV2Trainer
