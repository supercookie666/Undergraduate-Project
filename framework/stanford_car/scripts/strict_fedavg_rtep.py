#!/usr/bin/env python3
"""Strict sample-weighted FedAvg plus Fed-RTEP aggregate safety projection."""

from __future__ import annotations

import argparse
import copy
import json
import math
import platform
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch

import strict_fedavg as core


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--client-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metrics-out", type=Path, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--local-epochs", type=int, required=True)
    parser.add_argument("--expected-clients", type=int, default=4)
    parser.add_argument("--server-trigger-ratio", type=float, default=0.8)
    return parser.parse_args()


def _block(name: str) -> str:
    match = re.search(r"(?:^|\.)model\.(\d+)\.", name)
    if not match:
        return "other"
    layer = int(match.group(1))
    if layer < 10:
        return "backbone"
    if layer < 22:
        return "neck_pan"
    if ".cv2." in name or ".dfl." in name:
        return "box_head"
    return "semantic_head"


def main() -> int:
    args = parse_args()
    started = time.monotonic()
    repo = args.repo_root.expanduser().resolve()
    template_path = args.template.expanduser().resolve()
    manifest_path = args.client_manifest.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    metrics_path = args.metrics_out.expanduser().resolve()
    if args.expected_clients != 4 or args.round < 1 or args.local_epochs < 1:
        raise core.AggregationError("Protocol requires 4 clients and positive round/epochs")
    if not 0 < args.server_trigger_ratio <= 1:
        raise core.AggregationError("server-trigger-ratio must be in (0,1]")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    clients = core.parse_client_manifest(manifest_path, args.expected_clients)
    template_checkpoint = core.torch_load(template_path)
    template_model, template_active_key = core.active_model_from_checkpoint(
        template_checkpoint, template_path
    )
    template_signature = core.promptable_head_signature(template_model, template_path)
    template_state = template_model.state_dict()
    template_spec = core.state_spec(template_state)
    core.ensure_finite(template_state, "global template")
    total_samples = sum(int(record["sample_count"]) for record in clients)

    floating: OrderedDict[str, torch.Tensor] = OrderedDict()
    non_floating: OrderedDict[str, torch.Tensor] = OrderedDict()
    guard_average: OrderedDict[str, torch.Tensor] = OrderedDict()
    client_metrics: list[dict[str, Any]] = []
    budget_values: list[float] = []
    guard_rms_values: list[float] = []

    for record in clients:
        checkpoint_path = Path(record["checkpoint"])
        checkpoint = core.torch_load(checkpoint_path)
        model, active_key = core.active_model_from_checkpoint(checkpoint, checkpoint_path)
        if core.promptable_head_signature(model, checkpoint_path) != template_signature:
            raise core.AggregationError(
                f"client {record['client_id']}: promptable YOLOE architecture differs"
            )
        state = model.state_dict()
        core.compare_specs(template_spec, core.state_spec(state), f"client {record['client_id']}")
        core.ensure_finite(state, f"client {record['client_id']}")
        weight = float(record["sample_count"]) / float(total_samples)
        norm_sq = 0.0
        for key, value in state.items():
            cpu = value.detach().cpu()
            norm_sq += core.tensor_l2_sq(cpu)
            if cpu.is_floating_point() or cpu.is_complex():
                work = cpu.to(dtype=core.tensor_accumulation_dtype(cpu))
                if key not in floating:
                    floating[key] = work.mul(weight)
                else:
                    floating[key].add_(work, alpha=weight)
            elif key not in non_floating:
                non_floating[key] = cpu.clone()
            elif not torch.equal(non_floating[key], cpu):
                raise core.AggregationError(
                    f"client {record['client_id']}: non-floating tensor {key!r} differs"
                )

        guard_path = Path(record["guard_gradient"])
        if not guard_path.is_file():
            raise FileNotFoundError(f"Missing client guard gradient: {guard_path}")
        guard_payload = torch.load(guard_path, map_location="cpu", weights_only=False)
        guard = guard_payload.get("gradient") if isinstance(guard_payload, dict) else None
        if not isinstance(guard, dict) or not guard:
            raise core.AggregationError(f"Malformed guard gradient: {guard_path}")
        budget = float(guard_payload["budget_rms"])
        guard_rms = float(guard_payload["latest_metrics"]["guard_rms"])
        budget_values.append(budget)
        guard_rms_values.append(guard_rms)
        for key, value in guard.items():
            if key not in template_state or not isinstance(value, torch.Tensor):
                raise core.AggregationError(f"Unknown guard tensor {key!r}")
            if tuple(value.shape) != tuple(template_state[key].shape):
                raise core.AggregationError(f"Guard tensor shape mismatch for {key!r}")
            work = value.float().mul(weight)
            if key not in guard_average:
                guard_average[key] = work
            else:
                guard_average[key].add_(work)

        client_metrics.append(
            {
                "client_id": int(record["client_id"]),
                "sample_count": int(record["sample_count"]),
                "weight": weight,
                "checkpoint": str(checkpoint_path),
                "checkpoint_sha256": core.sha256_file(checkpoint_path),
                "guard_gradient": str(guard_path),
                "guard_gradient_sha256": core.sha256_file(guard_path),
                "guard_rms": guard_rms,
                "budget_rms": budget,
                "active_checkpoint_key": active_key,
                "state_l2_norm": math.sqrt(norm_sq),
            }
        )
        del state, model, checkpoint, guard_payload, guard

    if max(budget_values) - min(budget_values) > 1e-12:
        raise core.AggregationError("Clients used inconsistent Fed-RTEP budgets")
    budget_rms = budget_values[0]
    aggregated: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key, template_value in template_state.items():
        if template_value.is_floating_point() or template_value.is_complex():
            aggregated[key] = floating[key].to(dtype=template_value.dtype)
        else:
            aggregated[key] = non_floating[key].to(dtype=template_value.dtype)
    core.ensure_finite(aggregated, "pre-projection aggregate")
    pre_projection = core.state_metrics(template_state, aggregated)

    block_stats: dict[str, dict[str, float | bool]] = {}
    mean_guard_rms = sum(
        metric["weight"] * metric["guard_rms"] for metric in client_metrics
    )
    server_active = mean_guard_rms >= args.server_trigger_ratio * budget_rms
    if server_active:
        for key, q in guard_average.items():
            if not (aggregated[key].is_floating_point() or aggregated[key].is_complex()):
                continue
            delta = aggregated[key].float() - template_state[key].detach().cpu().float()
            block = _block(key)
            stats = block_stats.setdefault(
                block, {"dot": 0.0, "q2": 0.0, "d2": 0.0, "projected": False}
            )
            stats["dot"] = float(stats["dot"]) + float(torch.sum(q * delta))
            stats["q2"] = float(stats["q2"]) + float(torch.sum(q.square()))
            stats["d2"] = float(stats["d2"]) + float(torch.sum(delta.square()))

        with torch.no_grad():
            for block, stats in block_stats.items():
                dot = float(stats["dot"])
                q2 = float(stats["q2"])
                if dot <= 0.0 or q2 <= 1e-20:
                    continue
                coefficient = dot / (q2 + 1e-20)
                for key, q in guard_average.items():
                    if _block(key) != block:
                        continue
                    corrected = aggregated[key].float().add(q, alpha=-coefficient)
                    aggregated[key] = corrected.to(dtype=template_state[key].dtype)
                stats["projected"] = True
                stats["coefficient"] = coefficient

    core.ensure_finite(aggregated, "Fed-RTEP projected aggregate")
    numerical = core.state_metrics(template_state, aggregated)
    output_model = copy.deepcopy(template_model)
    incompatible = output_model.load_state_dict(aggregated, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise core.AggregationError("Strict state load returned incompatible keys")
    output_model.eval()
    if core.promptable_head_signature(output_model, output_path) != template_signature:
        raise core.AggregationError("Output promptable architecture changed")

    output_checkpoint = copy.deepcopy(template_checkpoint)
    output_checkpoint["ema"] = output_model
    output_checkpoint["model"] = None
    output_checkpoint["optimizer"] = None
    output_checkpoint["epoch"] = int(args.round)
    metadata = {
        "protocol": "fed_rtep_strict_fedavg_with_server_safety_projection",
        "condition": "iid",
        "round": int(args.round),
        "local_epochs": int(args.local_epochs),
        "client_count": 4,
        "participation_rate": 1.0,
        "total_samples": int(total_samples),
        "template_checkpoint": str(template_path),
        "template_sha256": core.sha256_file(template_path),
        "template_active_checkpoint_key": template_active_key,
        "output_active_checkpoint_key": "ema",
        "teacher_saved_or_aggregated": False,
        "probe_bank_saved_or_aggregated": False,
        "inference_router": False,
        "COCO_or_LVIS_used_for_training": False,
        "old_class_names_used_for_training": False,
        "unfused_promptable_architecture_preserved": True,
        "head_signature": template_signature,
        "state_signature_sha256": core.state_signature_hash(template_spec),
        "mean_client_guard_rms": mean_guard_rms,
        "guard_budget_rms": budget_rms,
        "server_trigger_ratio": args.server_trigger_ratio,
        "server_projection_active": server_active,
        "server_projection_blocks": block_stats,
        "clients": client_metrics,
    }
    output_checkpoint["fl_metadata"] = metadata
    output_checkpoint["fl_aggregated"] = True
    core.atomic_torch_save(output_path, output_checkpoint)
    metrics = {
        **metadata,
        **numerical,
        "pre_projection": pre_projection,
        "aggregation_seconds": time.monotonic() - started,
        "output_checkpoint": str(output_path),
        "output_sha256": core.sha256_file(output_path),
        "client_weights_sum": sum(item["weight"] for item in client_metrics),
        "environment": {
            "hostname": platform.node(),
            "python": sys.version,
            "torch": torch.__version__,
        },
    }
    core.atomic_write_json(metrics_path, metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

