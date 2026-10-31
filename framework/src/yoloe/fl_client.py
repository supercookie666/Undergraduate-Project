from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from types import MethodType

import torch
from torch import nn
from ultralytics.utils import LOGGER, yaml_load


FL_CLIENT_META_FILENAME = "fl_client_meta.pt"
SCAFFOLD_DELTA_FILENAME = "scaffold_client_control_delta.pt"
FEDBN_STATE_FILENAME = "fedbn_state.pt"


@dataclass
class FLClientConfig:
    server_alg: str = "fedavg"
    client_id: int = 0
    round_num: int = 0
    data_yaml: str = ""
    checkpoint_policy: str = "last"
    fedprox_mu: float = 0.0
    scaffold_server_control: str = ""
    scaffold_client_control: str = ""
    scaffold_lr: float = 0.0
    fedbn_local_state: str = ""


class FLClientContext:
    def __init__(self, config: FLClientConfig):
        self.config = config
        self.algorithm = config.server_alg.lower()
        self.initial_state: dict[str, torch.Tensor] = {}
        self.server_control: dict[str, torch.Tensor] = {}
        self.client_control: dict[str, torch.Tensor] = {}
        self.optimizer_steps = 0
        self.lr_sum = 0.0
        self._attached = False

    def enabled(self):
        return self.algorithm in {"fedprox", "scaffold"}

    def attach(self, model: nn.Module):
        if self._attached or not self.enabled():
            return
        self._attached = True
        self.initial_state = floating_parameter_state(model)

        if self.algorithm == "scaffold":
            self.server_control = load_control_state(self.config.scaffold_server_control)
            self.client_control = load_control_state(self.config.scaffold_client_control)

        original_forward = model.forward
        context = self

        def forward_with_fl_loss(self_model, *args, **kwargs):
            output = original_forward(*args, **kwargs)
            if not isinstance(output, tuple) or not output or not torch.is_tensor(output[0]):
                return output

            loss = output[0]
            correction = context.loss_correction(self_model, loss)
            if correction is None:
                return output

            output = list(output)
            output[0] = loss + correction
            return tuple(output)

        model.forward = MethodType(forward_with_fl_loss, model)

    def loss_correction(self, model: nn.Module, reference_loss: torch.Tensor):
        if self.algorithm == "fedprox":
            if self.config.fedprox_mu <= 0:
                return None
            prox = reference_loss.new_zeros(())
            for name, param in model.named_parameters():
                if not param.requires_grad or name not in self.initial_state or not param.is_floating_point():
                    continue
                initial = self.initial_state[name].to(device=param.device, dtype=param.dtype)
                prox = prox + torch.sum((param - initial) ** 2)
            return 0.5 * float(self.config.fedprox_mu) * prox

        if self.algorithm == "scaffold":
            linear = reference_loss.new_zeros(())
            for name, param in model.named_parameters():
                if not param.requires_grad or not param.is_floating_point():
                    continue
                server_value = self.server_control.get(name)
                client_value = self.client_control.get(name)
                if server_value is None and client_value is None:
                    continue
                if server_value is None:
                    server_value = torch.zeros_like(param, device="cpu")
                if client_value is None:
                    client_value = torch.zeros_like(param, device="cpu")
                control_delta = (server_value - client_value).to(device=param.device, dtype=param.dtype)
                linear = linear + torch.sum(param * control_delta)
            return linear

        return None

    def record_optimizer_step(self, trainer):
        if self.algorithm not in {"scaffold", "fednova"}:
            return
        self.optimizer_steps += 1
        lrs = [float(group.get("lr", 0.0)) for group in trainer.optimizer.param_groups]
        if lrs:
            self.lr_sum += max(lrs)


def wrap_trainer(base_trainer_cls, context: FLClientContext):
    if not context.enabled() and context.algorithm not in {"fednova"}:
        return base_trainer_cls

    class FLTrainer(base_trainer_cls):
        def _setup_train(self, world_size=1):
            super()._setup_train(world_size)
            context.attach(self.model)

        def optimizer_step(self):
            super().optimizer_step()
            context.record_optimizer_step(self)

    FLTrainer.__name__ = f"FL{base_trainer_cls.__name__}"
    return FLTrainer


def floating_parameter_state(model: nn.Module):
    return {
        name: param.detach().cpu().float().clone()
        for name, param in model.named_parameters()
        if param.is_floating_point()
    }


def floating_state_dict(state: dict):
    return {
        key: value.detach().cpu().float().clone()
        for key, value in state.items()
        if torch.is_tensor(value) and value.is_floating_point()
    }


def load_control_state(path: str | os.PathLike | None):
    if not path:
        return {}
    path = Path(path)
    if not path.exists():
        return {}
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "state_dict" in payload:
        payload = payload["state_dict"]
    if not isinstance(payload, dict):
        raise TypeError(f"Control variate file is not a state dict: {path}")
    return floating_state_dict(payload)


def torch_load(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False)


def extract_checkpoint_state(checkpoint):
    if isinstance(checkpoint, dict):
        if "ema" in checkpoint and hasattr(checkpoint["ema"], "state_dict"):
            return floating_state_dict(checkpoint["ema"].float().state_dict())
        if "model" in checkpoint and hasattr(checkpoint["model"], "state_dict"):
            return floating_state_dict(checkpoint["model"].float().state_dict())
        if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            return floating_state_dict(checkpoint["state_dict"])
        if checkpoint and all(torch.is_tensor(v) for v in checkpoint.values()):
            return floating_state_dict(checkpoint)
    if hasattr(checkpoint, "state_dict"):
        return floating_state_dict(checkpoint.float().state_dict())
    raise TypeError("Unsupported checkpoint format for FL client artifact extraction")


def resolve_run_dir(project_dir: str | Path, run_name: str):
    project_dir = Path(project_dir)
    run_dir = project_dir / run_name
    if run_dir.exists():
        return run_dir
    candidates = sorted(
        [path for path in project_dir.glob(f"{run_name}*") if path.is_dir()],
        key=lambda path: path.stat().st_mtime,
    )
    if candidates:
        return candidates[-1]
    return run_dir


def select_client_checkpoint(run_dir: Path, policy: str):
    weights_dir = run_dir / "weights"
    last = weights_dir / "last.pt"
    best = weights_dir / "best.pt"
    policy = (policy or "last").lower()
    if policy == "last":
        if last.exists():
            return last
        if best.exists():
            return best
    elif policy == "best":
        if best.exists():
            return best
        if last.exists():
            return last
    else:
        raise ValueError(f"Unknown CLIENT_CHECKPOINT_POLICY: {policy}")
    raise FileNotFoundError(f"No client checkpoint found under {weights_dir}")


def count_training_examples(data_yaml: str):
    try:
        data = yaml_load(data_yaml)
        base = Path(data.get("path", Path(data_yaml).parent))
        train = data.get("train")
        if train is None:
            return 0
        paths = train if isinstance(train, list) else [train]
        total = 0
        for item in paths:
            path = Path(item)
            if not path.is_absolute():
                path = base / path
            if path.is_file() and path.suffix.lower() == ".txt":
                with path.open("r", encoding="utf-8") as handle:
                    total += sum(1 for line in handle if line.strip())
            elif path.is_dir():
                total += sum(
                    1
                    for child in path.rglob("*")
                    if child.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
                )
            elif path.is_file():
                total += 1
        return int(total)
    except Exception as exc:
        print(f"[WARN] Failed to count training examples from {data_yaml}: {exc}")
        return 0


def is_batchnorm_key(key: str):
    lowered = key.lower()
    parts = lowered.split(".")
    has_bn_module = any(part == "bn" or (part.startswith("bn") and part[2:].isdigit()) or "batchnorm" in part for part in parts)
    return (
        has_bn_module
        or
        ".bn." in lowered
        or ".batchnorm" in lowered
        or lowered.endswith(".running_mean")
        or lowered.endswith(".running_var")
        or lowered.endswith(".num_batches_tracked")
    )


def extract_batchnorm_state(state: dict):
    return {key: value.detach().cpu().clone() for key, value in state.items() if is_batchnorm_key(key)}


def restore_fedbn_state(model: nn.Module, path: str | os.PathLike | None):
    if not path:
        return 0
    path = Path(path)
    if not path.exists():
        return 0
    payload = torch_load(path)
    state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    if not isinstance(state, dict):
        raise TypeError(f"FedBN state is not a state dict: {path}")
    current = model.state_dict()
    filtered = {}
    for key, value in state.items():
        if key in current and tuple(current[key].shape) == tuple(value.shape):
            filtered[key] = value.to(dtype=current[key].dtype)
    model.load_state_dict(filtered, strict=False)
    LOGGER.info("Restored FedBN local BN tensors from %s: %s", path, len(filtered))
    return len(filtered)


def save_fl_client_artifacts(
    model: nn.Module,
    context: FLClientContext,
    project_dir: str | Path,
    run_name: str,
    extra_meta: dict | None = None,
):
    run_dir = resolve_run_dir(project_dir, run_name)
    weights_dir = run_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    selected_checkpoint = select_client_checkpoint(run_dir, context.config.checkpoint_policy)
    final_state = extract_checkpoint_state(torch_load(selected_checkpoint))
    sample_count = count_training_examples(context.config.data_yaml)
    local_steps = int(context.optimizer_steps)
    if local_steps <= 0:
        # Ultralytics may skip optimizer_step for very tiny smoke tests due to accumulation.
        local_steps = max(1, math.ceil(sample_count / max(1, int(os.environ.get("BATCH_SIZE", "1")))))

    lora_adapter = weights_dir / "lora_adapter.pt"
    upload_artifact = lora_adapter if lora_adapter.exists() else selected_checkpoint
    selected_checkpoint_bytes = selected_checkpoint.stat().st_size if selected_checkpoint.exists() else 0
    upload_artifact_bytes = upload_artifact.stat().st_size if upload_artifact.exists() else 0

    meta = {
        "client_id": context.config.client_id,
        "round": context.config.round_num,
        "server_alg": context.algorithm,
        "sample_count": sample_count,
        "local_steps": local_steps,
        "tau_eff": float(local_steps),
        "lr_sum": float(context.lr_sum or context.config.scaffold_lr * local_steps),
        "selected_checkpoint": str(selected_checkpoint),
        "selected_checkpoint_bytes": int(selected_checkpoint_bytes),
        "upload_artifact": str(upload_artifact),
        "upload_artifact_bytes": int(upload_artifact_bytes),
        "upload_artifact_mb": float(upload_artifact_bytes) / (1024.0 * 1024.0),
        "checkpoint_policy": context.config.checkpoint_policy,
    }
    if extra_meta:
        meta.update(extra_meta)

    torch.save(meta, weights_dir / FL_CLIENT_META_FILENAME)

    if context.algorithm == "scaffold":
        if not context.initial_state:
            raise RuntimeError("SCAFFOLD initial state was not captured")
        lr_sum = float(meta["lr_sum"])
        if lr_sum <= 0:
            raise RuntimeError("SCAFFOLD requires a positive accumulated local learning rate")
        next_control = {}
        delta_control = {}
        for key, initial_value in context.initial_state.items():
            if key not in final_state:
                continue
            server_value = context.server_control.get(key, torch.zeros_like(initial_value))
            client_value = context.client_control.get(key, torch.zeros_like(initial_value))
            next_value = client_value - server_value + (initial_value - final_state[key]) / lr_sum
            next_control[key] = next_value.detach().cpu()
            delta_control[key] = (next_value - client_value).detach().cpu()
        torch.save({"state_dict": delta_control, "client_id": context.config.client_id}, weights_dir / SCAFFOLD_DELTA_FILENAME)
        torch.save({"state_dict": next_control, "client_id": context.config.client_id}, weights_dir / "scaffold_client_control_next.pt")
        meta["scaffold_tensors"] = len(delta_control)

    if context.algorithm == "fedbn":
        bn_state = extract_batchnorm_state(final_state)
        torch.save({"state_dict": bn_state, "client_id": context.config.client_id}, weights_dir / FEDBN_STATE_FILENAME)
        meta["fedbn_tensors"] = len(bn_state)

    torch.save(meta, weights_dir / FL_CLIENT_META_FILENAME)
    LOGGER.info("Saved FL client metadata: %s", weights_dir / FL_CLIENT_META_FILENAME)
    return meta
