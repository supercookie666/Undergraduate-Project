from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Iterable

import torch
from torch import nn
from torch.nn import functional as F


LORA_ADAPTER_FILENAME = "lora_adapter.pt"
LORA_FORMAT_VERSION = 1


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")

        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.lora_down = nn.Linear(base.in_features, self.rank, bias=False)
        self.lora_up = nn.Linear(self.rank, base.out_features, bias=False)
        self.reset_lora_parameters()
        self.freeze_base()

    def reset_lora_parameters(self):
        nn.init.kaiming_uniform_(self.lora_down.weight, a=5**0.5)
        nn.init.zeros_(self.lora_up.weight)

    def freeze_base(self):
        for param in self.base.parameters():
            param.requires_grad = False

    @property
    def in_channels(self):
        return self.base.in_channels

    @property
    def out_channels(self):
        return self.base.out_channels

    @property
    def kernel_size(self):
        return self.base.kernel_size

    @property
    def stride(self):
        return self.base.stride

    @property
    def padding(self):
        return self.base.padding

    @property
    def dilation(self):
        return self.base.dilation

    @property
    def groups(self):
        return self.base.groups

    @property
    def bias(self):
        return self.base.bias

    @property
    def weight(self):
        delta = self.merge_delta().to(device=self.base.weight.device, dtype=self.base.weight.dtype)
        return self.base.weight + delta

    def forward(self, x):
        return self.base(x) + self.lora_up(self.lora_down(self.dropout(x))) * self.scaling

    def merge_delta(self):
        return (self.lora_up.weight @ self.lora_down.weight).view_as(self.base.weight) * self.scaling

    def merged_base(self):
        self.base.weight.data.add_(self.merge_delta().to(self.base.weight.device, dtype=self.base.weight.dtype))
        return self.base


class LoRAConv2d(nn.Module):
    def __init__(self, base: nn.Conv2d, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        if base.groups != 1:
            raise ValueError("LoRAConv2d currently supports groups=1 only")

        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        self.lora_down = nn.Conv2d(
            base.in_channels,
            self.rank,
            kernel_size=base.kernel_size,
            stride=base.stride,
            padding=base.padding,
            dilation=base.dilation,
            groups=1,
            bias=False,
            padding_mode=base.padding_mode,
        )
        self.lora_up = nn.Conv2d(self.rank, base.out_channels, kernel_size=1, bias=False)
        self.reset_lora_parameters()
        self.freeze_base()

    def reset_lora_parameters(self):
        nn.init.kaiming_uniform_(self.lora_down.weight, a=5**0.5)
        nn.init.zeros_(self.lora_up.weight)

    def freeze_base(self):
        for param in self.base.parameters():
            param.requires_grad = False

    @property
    def in_channels(self):
        return self.base.in_channels

    @property
    def out_channels(self):
        return self.base.out_channels

    @property
    def kernel_size(self):
        return self.base.kernel_size

    @property
    def stride(self):
        return self.base.stride

    @property
    def padding(self):
        return self.base.padding

    @property
    def dilation(self):
        return self.base.dilation

    @property
    def groups(self):
        return self.base.groups

    @property
    def bias(self):
        return self.base.bias

    @property
    def weight(self):
        delta = self.merge_delta().to(device=self.base.weight.device, dtype=self.base.weight.dtype)
        return self.base.weight + delta

    def forward(self, x):
        return self.base(x) + self.lora_up(self.lora_down(self.dropout(x))) * self.scaling

    def merge_delta(self):
        down = self.lora_down.weight.view(self.rank, -1)
        up = self.lora_up.weight.view(self.base.out_channels, self.rank)
        return (up @ down).view_as(self.base.weight) * self.scaling

    def merged_base(self):
        self.base.weight.data.add_(self.merge_delta().to(self.base.weight.device, dtype=self.base.weight.dtype))
        return self.base


def _normalize_patterns(patterns: str | Iterable[str] | None) -> list[str]:
    if patterns is None:
        return []
    if isinstance(patterns, str):
        return [part.strip() for part in patterns.split(",") if part.strip()]
    return [str(part).strip() for part in patterns if str(part).strip()]


def _matches_any(name: str, patterns: list[str]) -> bool:
    if not patterns:
        return True
    lowered = name.lower()
    return any(pattern.lower() in lowered for pattern in patterns)


def _candidate_lora_module_names(module: nn.Module, *, include_linear: bool, include_conv2d: bool, limit: int = 40) -> list[str]:
    candidates = []
    for name, child in module.named_modules():
        if include_linear and isinstance(child, nn.Linear):
            candidates.append(f"{name} [Linear]")
        elif include_conv2d and isinstance(child, nn.Conv2d) and child.groups == 1:
            candidates.append(f"{name} [Conv2d]")
        if len(candidates) >= limit:
            break
    return candidates


def _iter_lora_modules(module: nn.Module):
    for name, child in module.named_modules():
        if isinstance(child, (LoRAConv2d, LoRALinear)):
            yield name, child


def apply_lora(
    module: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    target_modules: str | Iterable[str] | None = None,
    target_names: Iterable[str] | None = None,
    seed: int | None = 0,
    include_linear: bool = True,
    include_conv2d: bool = True,
) -> list[str]:
    patterns = _normalize_patterns(target_modules)
    exact_names = set(target_names or [])
    adapted: list[str] = []

    def visit(parent: nn.Module, prefix: str = ""):
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            should_consider = full_name in exact_names or (not exact_names and _matches_any(full_name, patterns))

            if should_consider and include_linear and isinstance(child, nn.Linear):
                setattr(parent, child_name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
                adapted.append(full_name)
                continue

            if should_consider and include_conv2d and isinstance(child, nn.Conv2d) and child.groups == 1:
                setattr(parent, child_name, LoRAConv2d(child, rank=rank, alpha=alpha, dropout=dropout))
                adapted.append(full_name)
                continue

            visit(child, full_name)

    if seed is None:
        visit(module)
    else:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            visit(module)
    mark_only_lora_trainable(module)
    return adapted


def wrap_lora_trainer(
    base_trainer_cls,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    target_modules: str = "",
    seed: int = 0,
    module_types: str = "all",
):
    module_type_set = {part.strip().lower() for part in module_types.split(",") if part.strip()}
    if not module_type_set or "all" in module_type_set:
        include_linear = True
        include_conv2d = True
    else:
        include_linear = "linear" in module_type_set
        include_conv2d = "conv2d" in module_type_set or "conv" in module_type_set
    if not include_linear and not include_conv2d:
        raise ValueError(f"Unsupported LoRA module_types={module_types!r}; use all, linear, conv2d, or comma-separated values.")

    class LoRATrainer(base_trainer_cls):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            adapted = apply_lora(
                model,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
                target_modules=target_modules,
                seed=seed,
                include_linear=include_linear,
                include_conv2d=include_conv2d,
            )
            if not adapted:
                candidates = _candidate_lora_module_names(
                    model,
                    include_linear=include_linear,
                    include_conv2d=include_conv2d,
                )
                hint = "\n  ".join(candidates) if candidates else "no eligible candidates found"
                raise RuntimeError(
                    "UPDATE_MODE=lora did not adapt any module. Check --lora-target-modules "
                    f"and --lora-module-types. First eligible candidates:\n  {hint}"
                )
            self.lora_adapted_names = adapted
            self.args.freeze = lora_base_freeze_layers(adapted)
            print(
                f"LoRA enabled: rank={rank} alpha={alpha} modules={len(adapted)} "
                f"types={module_types} seed={seed}"
            )
            return model

    LoRATrainer.__name__ = f"LoRA{base_trainer_cls.__name__}"
    return LoRATrainer


def lora_base_freeze_layers(adapted_names: Iterable[str]) -> list[str]:
    freeze = []
    for name in adapted_names:
        # Ultralytics prepends "model." to every freeze entry internally.
        trainer_name = name.removeprefix("model.")
        freeze.append(f"{trainer_name}.base")
    return freeze


def mark_only_lora_trainable(module: nn.Module):
    for param in module.parameters():
        param.requires_grad = False
    for _name, lora_module in _iter_lora_modules(module):
        for param in lora_module.lora_down.parameters():
            param.requires_grad = True
        for param in lora_module.lora_up.parameters():
            param.requires_grad = True


def lora_state_dict(module: nn.Module) -> OrderedDict:
    state = OrderedDict()
    for name, lora_module in _iter_lora_modules(module):
        state[f"{name}.lora_down.weight"] = lora_module.lora_down.weight.detach().cpu()
        state[f"{name}.lora_up.weight"] = lora_module.lora_up.weight.detach().cpu()
    return state


def lora_metadata(module: nn.Module, rank: int, alpha: float, dropout: float, target_modules: str = "") -> dict:
    modules = []
    for name, lora_module in _iter_lora_modules(module):
        base = lora_module.base
        if isinstance(lora_module, LoRAConv2d):
            kind = "conv2d"
            shape = tuple(base.weight.shape)
        else:
            kind = "linear"
            shape = tuple(base.weight.shape)
        modules.append(
            {
                "name": name,
                "kind": kind,
                "weight_shape": shape,
                "rank": lora_module.rank,
                "alpha": lora_module.alpha,
                "scaling": lora_module.scaling,
            }
        )
    return {
        "format": "yoloe_lora_adapter",
        "format_version": LORA_FORMAT_VERSION,
        "rank": int(rank),
        "alpha": float(alpha),
        "dropout": float(dropout),
        "target_modules": target_modules,
        "modules": modules,
    }


def save_lora_adapter(
    module: nn.Module,
    output_path: str | Path,
    *,
    rank: int,
    alpha: float,
    dropout: float,
    target_modules: str = "",
    base_checkpoint: str = "",
):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    state = lora_state_dict(module)
    if not state:
        raise RuntimeError("No LoRA tensors found while saving adapter")
    payload = lora_metadata(module, rank, alpha, dropout, target_modules)
    payload["base_checkpoint"] = base_checkpoint
    payload["state_dict"] = state
    payload["num_tensors"] = len(state)
    payload["num_parameters"] = sum(value.numel() for value in state.values())
    torch.save(payload, output_path)
    return payload


def load_lora_state_dict(module: nn.Module, state_dict: dict):
    own_state = dict(module.named_parameters())
    missing = []
    loaded = 0
    for key, value in state_dict.items():
        if key not in own_state:
            missing.append(key)
            continue
        param = own_state[key]
        if tuple(param.shape) != tuple(value.shape):
            raise ValueError(f"LoRA tensor shape mismatch for {key}: {tuple(value.shape)} != {tuple(param.shape)}")
        param.data.copy_(value.to(device=param.device, dtype=param.dtype))
        loaded += 1
    if missing:
        print(f"[WARN] Skipped {len(missing)} missing LoRA keys; first missing key: {missing[0]}")
    return loaded


def merge_lora(module: nn.Module) -> list[str]:
    merged: list[str] = []

    def visit(parent: nn.Module, prefix: str = ""):
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, (LoRAConv2d, LoRALinear)):
                setattr(parent, child_name, child.merged_base())
                merged.append(full_name)
                continue
            visit(child, full_name)

    visit(module)
    return merged


def adapter_path_for_run(project: str | Path, name: str) -> Path:
    project = Path(project)
    run_dir = project / name
    if not run_dir.exists():
        candidates = sorted(
            [path for path in project.glob(f"{name}*") if path.is_dir()],
            key=lambda path: path.stat().st_mtime,
        )
        if candidates:
            run_dir = candidates[-1]
    return run_dir / "weights" / LORA_ADAPTER_FILENAME
