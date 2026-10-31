#!/usr/bin/env python3
"""Strict, sample-size-weighted FedAvg for unfused YOLOE checkpoints.

This module deliberately has no model-construction, fuse, export, or head-resize
path.  The active module is ``ema`` when present and ``model`` otherwise, which
matches current Ultralytics checkpoints (their saved ``model`` is commonly
``None``).  Every client and the previous-global template must expose an
identical active-module state signature (ordered keys, shapes, dtypes, and
layouts), and every checkpoint must retain an unfused YOLOE head.

The input manifest format is::

    {
      "round": 1,
      "clients": [
        {"client_id": 1, "checkpoint": "/.../last.pt", "sample_count": 1234},
        ...
      ]
    }

Non-floating tensors cannot be averaged safely.  By default they must have
identical values on all clients.  This is intentionally fail-closed.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import math
import os
import platform
import sys
import tempfile
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import nn


class AggregationError(RuntimeError):
    """A hard protocol violation that must prevent checkpoint promotion."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def atomic_torch_save(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temporary_path = Path(temporary)
    try:
        torch.save(payload, temporary_path)
        with temporary_path.open("rb+") as handle:
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def torch_load(path: Path) -> Any:
    kwargs: dict[str, Any] = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = False
    return torch.load(path, **kwargs)


def active_model_from_checkpoint(checkpoint: Any, path: Path) -> tuple[nn.Module, str]:
    if not isinstance(checkpoint, dict):
        raise AggregationError(f"{path}: checkpoint must be a dict, got {type(checkpoint).__name__}")
    for key in ("ema", "model"):
        model = checkpoint.get(key)
        if isinstance(model, nn.Module):
            return model, key
    raise AggregationError(f"{path}: neither checkpoint['ema'] nor checkpoint['model'] is a torch.nn.Module")


def final_head(model: nn.Module, path: Path) -> nn.Module:
    layers = getattr(model, "model", None)
    if layers is None:
        raise AggregationError(f"{path}: model has no .model layer container")
    try:
        head = layers[-1]
    except Exception as exc:  # pragma: no cover - defensive for vendor variants
        raise AggregationError(f"{path}: cannot resolve final YOLOE head: {exc}") from exc
    if not isinstance(head, nn.Module):
        raise AggregationError(f"{path}: final model layer is not a torch module")
    return head


def promptable_head_signature(model: nn.Module, path: Path) -> dict[str, Any]:
    """Fail if the checkpoint is fused/prompt-free/closed-set shaped."""

    head = final_head(model, path)
    class_name = f"{head.__class__.__module__}.{head.__class__.__qualname__}"
    if "yoloe" not in class_name.lower():
        raise AggregationError(f"{path}: final head is not YOLOE ({class_name})")
    if bool(getattr(head, "is_fused", False)):
        raise AggregationError(f"{path}: YOLOE head is fused and cannot satisfy H0 promptability")
    if hasattr(head, "lrpc"):
        raise AggregationError(f"{path}: YOLOE head has prompt-free LRPC modules")
    for required in ("cv3", "cv4", "reprta"):
        if not hasattr(head, required):
            raise AggregationError(f"{path}: unfused text-prompt head is missing {required!r}")
    if isinstance(getattr(head, "reprta"), nn.Identity):
        raise AggregationError(f"{path}: reprta is Identity, which indicates a fused text head")

    embed = int(getattr(head, "embed", 0) or 0)
    if embed <= 0:
        raise AggregationError(f"{path}: YOLOE head has no valid embedding width")
    cv3 = getattr(head, "cv3")
    try:
        branches = list(cv3)
    except TypeError as exc:
        raise AggregationError(f"{path}: head.cv3 is not iterable") from exc
    if not branches:
        raise AggregationError(f"{path}: head.cv3 has no branches")
    cv3_out_channels: list[int] = []
    for index, branch in enumerate(branches):
        convolutions = [module for module in branch.modules() if isinstance(module, nn.Conv2d)]
        if not convolutions:
            raise AggregationError(f"{path}: head.cv3[{index}] has no Conv2d")
        out_channels = int(convolutions[-1].out_channels)
        if out_channels != embed:
            raise AggregationError(
                f"{path}: head.cv3[{index}] final Conv2d out_channels={out_channels}, "
                f"expected text embedding width={embed}; this resembles a fixed closed-set head"
            )
        cv3_out_channels.append(out_channels)

    return {
        "model_class": f"{model.__class__.__module__}.{model.__class__.__qualname__}",
        "head_class": class_name,
        "is_fused": False,
        "has_lrpc": False,
        "has_cv3": True,
        "has_cv4": True,
        "reprta_class": f"{head.reprta.__class__.__module__}.{head.reprta.__class__.__qualname__}",
        "has_savpe": hasattr(head, "savpe"),
        "embed": embed,
        "cv3_final_out_channels": cv3_out_channels,
    }


def state_spec(state: dict[str, torch.Tensor]) -> OrderedDict[str, dict[str, Any]]:
    result: OrderedDict[str, dict[str, Any]] = OrderedDict()
    for key, value in state.items():
        if not torch.is_tensor(value):
            raise AggregationError(f"state_dict[{key!r}] is not a tensor")
        result[key] = {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "layout": str(value.layout),
        }
    return result


def state_signature_hash(spec: OrderedDict[str, dict[str, Any]]) -> str:
    encoded = json.dumps(spec, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compare_specs(
    reference: OrderedDict[str, dict[str, Any]],
    candidate: OrderedDict[str, dict[str, Any]],
    label: str,
) -> None:
    reference_keys = list(reference)
    candidate_keys = list(candidate)
    if candidate_keys != reference_keys:
        missing = [key for key in reference_keys if key not in candidate]
        extra = [key for key in candidate_keys if key not in reference]
        first_order_difference = next(
            (
                index
                for index, pair in enumerate(zip(reference_keys, candidate_keys))
                if pair[0] != pair[1]
            ),
            None,
        )
        raise AggregationError(
            f"{label}: state keys/order differ; missing={missing[:8]}, extra={extra[:8]}, "
            f"first_order_difference={first_order_difference}"
        )
    mismatches = [
        (key, reference[key], candidate[key])
        for key in reference_keys
        if candidate[key] != reference[key]
    ]
    if mismatches:
        details = "; ".join(f"{key}: expected={expected}, got={actual}" for key, expected, actual in mismatches[:8])
        raise AggregationError(f"{label}: state shape/dtype/layout mismatch: {details}")


def ensure_finite(state: dict[str, torch.Tensor], label: str) -> None:
    for key, value in state.items():
        if value.is_floating_point() or value.is_complex():
            if not bool(torch.isfinite(value).all()):
                raise AggregationError(f"{label}: non-finite value in tensor {key!r}")


def tensor_accumulation_dtype(value: torch.Tensor) -> torch.dtype:
    if value.is_complex():
        return torch.complex128 if value.dtype == torch.complex128 else torch.complex64
    return torch.float64 if value.dtype == torch.float64 else torch.float32


def tensor_l2_sq(value: torch.Tensor) -> float:
    if not (value.is_floating_point() or value.is_complex()):
        return 0.0
    work = value.detach().to(device="cpu", dtype=tensor_accumulation_dtype(value))
    if work.is_complex():
        return float((work.real.square() + work.imag.square()).sum().item())
    return float(work.square().sum().item())


def parse_client_manifest(path: Path, expected_clients: int) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    clients = raw.get("clients") if isinstance(raw, dict) else None
    if isinstance(clients, dict):
        normalized = []
        for key, value in clients.items():
            if not isinstance(value, dict):
                raise AggregationError(f"{path}: clients[{key!r}] must be an object")
            item = dict(value)
            item.setdefault("client_id", str(key).removeprefix("client_").removeprefix("c"))
            normalized.append(item)
        clients = normalized
    if not isinstance(clients, list):
        raise AggregationError(f"{path}: expected a clients list or object")

    result: list[dict[str, Any]] = []
    for item in clients:
        if not isinstance(item, dict):
            raise AggregationError(f"{path}: every client entry must be an object")
        try:
            client_id = int(item["client_id"])
            sample_count = int(item["sample_count"])
            checkpoint = Path(item["checkpoint"]).expanduser()
        except (KeyError, TypeError, ValueError) as exc:
            raise AggregationError(f"{path}: invalid client record {item!r}: {exc}") from exc
        if not checkpoint.is_absolute():
            checkpoint = (path.parent / checkpoint).resolve()
        else:
            checkpoint = checkpoint.resolve()
        if sample_count <= 0:
            raise AggregationError(f"client {client_id}: sample_count must be positive")
        if not checkpoint.is_file():
            raise AggregationError(f"client {client_id}: checkpoint not found: {checkpoint}")
        result.append(
            {
                **item,
                "client_id": client_id,
                "sample_count": sample_count,
                "checkpoint": checkpoint,
            }
        )

    result.sort(key=lambda record: record["client_id"])
    expected_ids = list(range(1, expected_clients + 1))
    actual_ids = [record["client_id"] for record in result]
    if actual_ids != expected_ids:
        raise AggregationError(f"100% participation requires client IDs {expected_ids}, got {actual_ids}")
    return result


def aggregate_client_states(
    template_state: dict[str, torch.Tensor],
    template_spec: OrderedDict[str, dict[str, Any]],
    template_head_signature: dict[str, Any],
    clients: list[dict[str, Any]],
    non_floating_policy: str,
) -> tuple[OrderedDict[str, torch.Tensor], list[dict[str, Any]]]:
    total_samples = sum(record["sample_count"] for record in clients)
    if total_samples <= 0:
        raise AggregationError("total sample count must be positive")

    accumulators: OrderedDict[str, torch.Tensor] = OrderedDict()
    non_floating: OrderedDict[str, torch.Tensor] = OrderedDict()
    client_metrics: list[dict[str, Any]] = []
    for record in clients:
        checkpoint_path: Path = record["checkpoint"]
        actual_checkpoint_sha = sha256_file(checkpoint_path)
        declared_checkpoint_sha = record.get("checkpoint_sha256")
        if declared_checkpoint_sha and str(declared_checkpoint_sha) != actual_checkpoint_sha:
            raise AggregationError(
                f"client {record['client_id']}: checkpoint SHA differs from the aggregation manifest"
            )
        checkpoint = torch_load(checkpoint_path)
        model, active_key = active_model_from_checkpoint(checkpoint, checkpoint_path)
        head_signature = promptable_head_signature(model, checkpoint_path)
        if head_signature != template_head_signature:
            raise AggregationError(
                f"client {record['client_id']}: promptable head signature differs from previous global template"
            )
        state = model.state_dict()
        candidate_spec = state_spec(state)
        compare_specs(template_spec, candidate_spec, f"client {record['client_id']}")
        ensure_finite(state, f"client {record['client_id']}")

        weight = float(record["sample_count"]) / float(total_samples)
        norm_sq = 0.0
        for key, value in state.items():
            value = value.detach().cpu()
            norm_sq += tensor_l2_sq(value)
            if value.is_floating_point() or value.is_complex():
                work = value.to(dtype=tensor_accumulation_dtype(value))
                if key not in accumulators:
                    accumulators[key] = work.mul(weight)
                else:
                    accumulators[key].add_(work, alpha=weight)
            elif key not in non_floating:
                non_floating[key] = value.clone()
            elif non_floating_policy == "require-equal" and not torch.equal(non_floating[key], value):
                raise AggregationError(
                    f"client {record['client_id']}: non-floating tensor {key!r} differs; "
                    "use equal local step counts or explicitly select a different policy"
                )

        client_metrics.append(
            {
                "client_id": int(record["client_id"]),
                "sample_count": int(record["sample_count"]),
                "weight": weight,
                "checkpoint": str(checkpoint_path),
                "checkpoint_sha256": actual_checkpoint_sha,
                "active_checkpoint_key": active_key,
                "state_l2_norm": math.sqrt(norm_sq),
                "head_signature": head_signature,
            }
        )
        del state, model, checkpoint

    aggregated: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key, template_value in template_state.items():
        if template_value.is_floating_point() or template_value.is_complex():
            aggregated[key] = accumulators[key].to(dtype=template_value.dtype)
        elif non_floating_policy == "template":
            aggregated[key] = template_value.detach().cpu().clone()
        else:
            aggregated[key] = non_floating[key].to(dtype=template_value.dtype)
    ensure_finite(aggregated, "aggregated state")
    return aggregated, client_metrics


def state_metrics(
    template_state: dict[str, torch.Tensor],
    aggregated: dict[str, torch.Tensor],
) -> dict[str, float]:
    global_sq = 0.0
    delta_sq = 0.0
    max_abs_delta = 0.0
    for key, global_value in aggregated.items():
        if not (global_value.is_floating_point() or global_value.is_complex()):
            continue
        original = template_state[key].detach().cpu().to(dtype=tensor_accumulation_dtype(global_value))
        current = global_value.detach().cpu().to(dtype=tensor_accumulation_dtype(global_value))
        delta = current - original
        global_sq += tensor_l2_sq(current)
        delta_sq += tensor_l2_sq(delta)
        if delta.numel():
            max_abs_delta = max(max_abs_delta, float(delta.abs().max().item()))
    return {
        "global_l2_norm": math.sqrt(global_sq),
        "delta_l2_norm": math.sqrt(delta_sq),
        "max_abs_delta": max_abs_delta,
    }


def validate_destination_module(
    module: nn.Module,
    reference_spec: OrderedDict[str, dict[str, Any]],
    label: str,
) -> None:
    compare_specs(reference_spec, state_spec(module.state_dict()), label)


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True, help="THU-MIG/yoloe checkout for checkpoint imports")
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--client-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metrics-out", type=Path, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--condition", choices=["iid", "mild", "medium", "severe"], required=True)
    parser.add_argument("--expected-clients", type=int, default=4)
    parser.add_argument(
        "--non-floating-policy",
        choices=["require-equal", "template"],
        default="require-equal",
        help="require-equal is the fail-closed protocol default",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    repo_root = args.repo_root.expanduser().resolve()
    template_path = args.template.expanduser().resolve()
    client_manifest_path = args.client_manifest.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    metrics_path = args.metrics_out.expanduser().resolve()

    if args.expected_clients != 4:
        raise AggregationError(f"this protocol requires exactly 4 clients, got {args.expected_clients}")
    if args.round < 1:
        raise AggregationError("round must be >= 1")
    if not repo_root.is_dir():
        raise AggregationError(f"YOLOE repo root not found: {repo_root}")
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    if not template_path.is_file():
        raise AggregationError(f"template checkpoint not found: {template_path}")
    if not client_manifest_path.is_file():
        raise AggregationError(f"client manifest not found: {client_manifest_path}")
    if output_path.exists() and not args.overwrite:
        raise AggregationError(f"refusing to overwrite output checkpoint: {output_path}")

    clients = parse_client_manifest(client_manifest_path, args.expected_clients)
    template_checkpoint = torch_load(template_path)
    template_model, template_active_key = active_model_from_checkpoint(template_checkpoint, template_path)
    template_head = promptable_head_signature(template_model, template_path)
    template_state = template_model.state_dict()
    template_spec = state_spec(template_state)
    ensure_finite(template_state, "template")
    signature_hash = state_signature_hash(template_spec)

    aggregated, client_metrics = aggregate_client_states(
        template_state,
        template_spec,
        template_head,
        clients,
        args.non_floating_policy,
    )
    numerical_metrics = state_metrics(template_state, aggregated)

    # Current Ultralytics save_model emits model=None and an EMA module.  Use a
    # guarded client checkpoint as the serialization container, normalize its
    # active module into `ema`, and replace tensor values only.  No YOLOE model
    # constructor, fusion, export, class reset, or head replacement occurs.
    first_client_checkpoint = torch_load(clients[0]["checkpoint"])
    first_client_model, first_client_active_key = active_model_from_checkpoint(
        first_client_checkpoint,
        clients[0]["checkpoint"],
    )
    output_checkpoint = copy.deepcopy(first_client_checkpoint)
    output_model = copy.deepcopy(first_client_model)
    validate_destination_module(output_model, template_spec, "output model before load")
    incompatible = output_model.load_state_dict(aggregated, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise AggregationError(
            f"strict load unexpectedly returned missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    output_model.eval()

    output_checkpoint["ema"] = output_model
    output_checkpoint["model"] = None

    output_head = promptable_head_signature(output_model, output_path)
    if output_head != template_head:
        raise AggregationError("output promptable head signature changed during aggregation")
    output_spec = state_spec(output_model.state_dict())
    compare_specs(template_spec, output_spec, "output model after load")

    total_samples = sum(record["sample_count"] for record in clients)
    fl_metadata = {
        "protocol": "strict_sample_weighted_fedavg",
        "round": int(args.round),
        "condition": args.condition,
        "client_count": int(args.expected_clients),
        "participation_rate": 1.0,
        "local_epochs": 1,
        "total_samples": int(total_samples),
        "template_checkpoint": str(template_path),
        "template_sha256": sha256_file(template_path),
        "repo_root": str(repo_root),
        "template_active_checkpoint_key": template_active_key,
        "output_container_checkpoint": str(clients[0]["checkpoint"]),
        "output_container_active_checkpoint_key": first_client_active_key,
        "output_active_checkpoint_key": "ema",
        "state_signature_sha256": signature_hash,
        "head_signature": output_head,
        "unfused_promptable_architecture_preserved": True,
        "created_utc": utc_now(),
    }
    output_checkpoint["fl_metadata"] = fl_metadata
    output_checkpoint["fl_aggregated"] = True
    output_checkpoint["optimizer"] = None
    output_checkpoint["epoch"] = int(args.round)

    atomic_torch_save(output_path, output_checkpoint)
    output_sha256 = sha256_file(output_path)
    elapsed = time.monotonic() - started
    metrics = {
        **fl_metadata,
        **numerical_metrics,
        "aggregation_seconds": elapsed,
        "output_checkpoint": str(output_path),
        "output_sha256": output_sha256,
        "client_manifest": str(client_manifest_path),
        "client_weights_sum": sum(record["weight"] for record in client_metrics),
        "clients": client_metrics,
        "non_floating_policy": args.non_floating_policy,
        "environment": {
            "hostname": platform.node(),
            "python": sys.version,
            "torch": torch.__version__,
        },
    }
    atomic_write_json(metrics_path, metrics)
    return metrics


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        metrics = run(args)
    except AggregationError as exc:
        print(f"STRICT_FEDAVG_PROTOCOL_FAILED: {exc}", file=sys.stderr, flush=True)
        return 2
    except Exception as exc:
        print(f"STRICT_FEDAVG_FAILED: {exc}", file=sys.stderr, flush=True)
        return 1
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)
    print(f"STRICT_FEDAVG_COMPLETE output={metrics['output_checkpoint']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
