#!/usr/bin/env python3
"""Strict sample-weighted FedAvg for full-FT Fed-ZeroGuard clients.

Client training uses a temporary YOLOE subclass only to attach the local
retention loss.  Aggregation validates identical tensor/head structures while
intentionally ignoring that Python subclass name, then writes the averaged
tensors into the previous ordinary global YOLOE container.  Thus the promoted
global checkpoint has no teacher, adapter, custom head, or inference-time hook.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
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
    return parser.parse_args()


def architecture_signature(model: torch.nn.Module, path: Path) -> dict[str, Any]:
    signature = core.promptable_head_signature(model, path)
    signature.pop("model_class", None)
    return signature


def main() -> int:
    args = parse_args()
    started = time.monotonic()
    repo = args.repo_root.expanduser().resolve()
    template_path = args.template.expanduser().resolve()
    manifest_path = args.client_manifest.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    metrics_path = args.metrics_out.expanduser().resolve()
    if args.expected_clients != 4 or args.round < 1 or args.local_epochs < 1:
        raise core.AggregationError("Protocol requires 4 clients, round>=1, local_epochs>=1")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    # Register the temporary client class before torch.load unpickles it.
    import fed_zeroguard_modules  # noqa: F401

    clients = core.parse_client_manifest(manifest_path, args.expected_clients)
    template_checkpoint = core.torch_load(template_path)
    template_model, template_active_key = core.active_model_from_checkpoint(
        template_checkpoint, template_path
    )
    template_signature = architecture_signature(template_model, template_path)
    template_state = template_model.state_dict()
    template_spec = core.state_spec(template_state)
    core.ensure_finite(template_state, "global template")

    total_samples = sum(int(record["sample_count"]) for record in clients)
    floating: OrderedDict[str, torch.Tensor] = OrderedDict()
    non_floating: OrderedDict[str, torch.Tensor] = OrderedDict()
    client_metrics: list[dict[str, Any]] = []
    for record in clients:
        checkpoint_path = Path(record["checkpoint"])
        checkpoint = core.torch_load(checkpoint_path)
        model, active_key = core.active_model_from_checkpoint(checkpoint, checkpoint_path)
        if architecture_signature(model, checkpoint_path) != template_signature:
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
        client_metrics.append(
            {
                "client_id": int(record["client_id"]),
                "sample_count": int(record["sample_count"]),
                "weight": weight,
                "checkpoint": str(checkpoint_path),
                "checkpoint_sha256": core.sha256_file(checkpoint_path),
                "active_checkpoint_key": active_key,
                "state_l2_norm": math.sqrt(norm_sq),
            }
        )
        del state, model, checkpoint

    aggregated: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key, template_value in template_state.items():
        if template_value.is_floating_point() or template_value.is_complex():
            aggregated[key] = floating[key].to(dtype=template_value.dtype)
        else:
            aggregated[key] = non_floating[key].to(dtype=template_value.dtype)
    core.ensure_finite(aggregated, "aggregated state")
    numerical = core.state_metrics(template_state, aggregated)

    # Promote into the ordinary previous-global class, not the training-only subclass.
    output_model = copy.deepcopy(template_model)
    incompatible = output_model.load_state_dict(aggregated, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise core.AggregationError("Strict state load returned incompatible keys")
    output_model.eval()
    if architecture_signature(output_model, output_path) != template_signature:
        raise core.AggregationError("Output promptable architecture changed")

    output_checkpoint = copy.deepcopy(template_checkpoint)
    output_checkpoint["ema"] = output_model
    output_checkpoint["model"] = None
    output_checkpoint["optimizer"] = None
    output_checkpoint["epoch"] = int(args.round)
    metadata = {
        "protocol": "fed_zeroguard_strict_sample_weighted_fedavg",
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
        "training_only_subclass_removed": True,
        "unfused_promptable_architecture_preserved": True,
        "head_signature": template_signature,
        "state_signature_sha256": core.state_signature_hash(template_spec),
        "clients": client_metrics,
    }
    output_checkpoint["fl_metadata"] = metadata
    output_checkpoint["fl_aggregated"] = True
    core.atomic_torch_save(output_path, output_checkpoint)
    metrics = {
        **metadata,
        **numerical,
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
