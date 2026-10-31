#!/usr/bin/env python3
"""Fed-RTEP v3 sample-weighted consensus aggregation.

The server never sees Cars images, old images, labels, or vocabulary.  It
attenuates a coordinate only when the four client deltas disagree in sign.
The result is one ordinary promptable YOLOE checkpoint.
"""

from __future__ import annotations

import argparse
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
from strict_fedavg_rtep_v2 import save_checkpoint
from strict_fedavg_rtep_v21 import head_branch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--client-manifest", type=Path, required=True)
    parser.add_argument("--raw-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metrics-out", type=Path, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--local-epochs", type=int, required=True)
    parser.add_argument("--expected-clients", type=int, default=4)
    parser.add_argument("--consensus-floor", type=float, default=0.50)
    parser.add_argument("--consensus-power", type=float, default=2.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.monotonic()
    if args.expected_clients != 4 or args.round < 1 or args.local_epochs < 1:
        raise core.AggregationError("Fed-RTEP v3 requires four clients and positive round/epochs")
    if not 0.0 <= args.consensus_floor <= 1.0 or args.consensus_power <= 0.0:
        raise core.AggregationError("invalid consensus parameters")
    repo = args.repo_root.expanduser().resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    manifest_path = args.client_manifest.expanduser().resolve()
    clients = core.parse_client_manifest(manifest_path, args.expected_clients)
    template_path = args.template.expanduser().resolve()
    template_checkpoint = core.torch_load(template_path)
    template_model, template_key = core.active_model_from_checkpoint(template_checkpoint, template_path)
    signature = core.promptable_head_signature(template_model, template_path)
    template_state = template_model.state_dict()
    specification = core.state_spec(template_state)

    # Preserve an ordinary FedAvg diagnostic, then independently calculate
    # sample-weighted sign agreement around the previous global checkpoint.
    raw_state, client_metrics = core.aggregate_client_states(
        template_state, specification, signature, clients, "require-equal"
    )
    core.ensure_finite(raw_state, "Fed-RTEP v3 raw FedAvg")
    sign_votes: dict[str, torch.Tensor] = {}
    for record in clients:
        path = Path(record["checkpoint"]).expanduser().resolve()
        payload = core.torch_load(path)
        model, _ = core.active_model_from_checkpoint(payload, path)
        if core.promptable_head_signature(model, path) != signature:
            raise core.AggregationError(f"client {record['client_id']} head signature changed")
        state = model.state_dict()
        core.compare_specs(specification, core.state_spec(state), f"client {record['client_id']}")
        core.ensure_finite(state, f"client {record['client_id']}")
        weight = float(record["sample_count"]) / sum(float(item["sample_count"]) for item in clients)
        for name, anchor in template_state.items():
            if not (anchor.is_floating_point() or anchor.is_complex()):
                continue
            delta = state[name].detach().cpu().float() - anchor.detach().cpu().float()
            vote = delta.sign().mul_(weight)
            if name not in sign_votes:
                sign_votes[name] = vote
            else:
                sign_votes[name].add_(vote)
        del state, model, payload

    # Prompt alignment and localization stay at the previous global state.
    # The adaptable path receives the FedAvg delta multiplied by a continuous
    # agreement gate: 1.0 for unanimous coordinates, floor for a 2-vs-2 split.
    protected = {"protected_prompt_alignment", "protected_localization"}
    safe_state: OrderedDict[str, torch.Tensor] = OrderedDict()
    agreement_sum = 0.0
    scale_sum = 0.0
    elements = 0
    unanimous = 0
    split = 0
    branch_stats: dict[str, dict[str, float]] = {}
    for name, anchor in template_state.items():
        branch = head_branch(name)
        if anchor.is_floating_point() or anchor.is_complex():
            delta = raw_state[name].detach().cpu().float() - anchor.detach().cpu().float()
            agreement = sign_votes[name].abs().clamp_(0.0, 1.0)
            scale = args.consensus_floor + (1.0 - args.consensus_floor) * agreement.pow(
                args.consensus_power
            )
            if branch in protected:
                scale.zero_()
            safe_state[name] = anchor.detach().cpu().float().add(delta * scale).to(anchor.dtype)
            count = agreement.numel()
            agreement_sum += float(agreement.sum())
            scale_sum += float(scale.sum())
            elements += count
            unanimous += int((agreement > 0.999).sum())
            split += int((agreement < 0.001).sum())
            stats = branch_stats.setdefault(
                branch, {"elements": 0.0, "agreement_sum": 0.0, "scale_sum": 0.0, "delta_sq": 0.0}
            )
            stats["elements"] += float(count)
            stats["agreement_sum"] += float(agreement.sum())
            stats["scale_sum"] += float(scale.sum())
            stats["delta_sq"] += float(delta.square().sum())
        else:
            safe_state[name] = anchor.detach().cpu().clone()
    core.ensure_finite(safe_state, "Fed-RTEP v3 consensus aggregate")

    summarized_branches: dict[str, dict[str, float]] = {}
    for branch, stats in branch_stats.items():
        count = max(stats.pop("elements"), 1.0)
        summarized_branches[branch] = {
            "mean_sign_agreement": stats["agreement_sum"] / count,
            "mean_applied_scale": stats["scale_sum"] / count,
            "raw_delta_l2": math.sqrt(stats["delta_sq"]),
        }

    calibration: list[dict[str, Any]] = []
    for record in clients:
        report_path = Path(record["safe_alpha_report"]).expanduser().resolve()
        report = json.loads(report_path.read_text(encoding="utf-8"))
        calibration.append(
            {
                "client_id": int(record["client_id"]),
                "selected_alpha": float(report["selected_alpha"]),
                "anchor_guard_rms": float(report["anchor_guard_rms"]),
                "candidate_guard_rms": float(report["candidate_guard_rms"]),
                "effective_limit_rms": float(report["effective_limit_rms"]),
            }
        )

    first_path = Path(clients[0]["checkpoint"]).expanduser().resolve()
    first_container = core.torch_load(first_path)
    first_model, first_key = core.active_model_from_checkpoint(first_container, first_path)
    metadata = {
        "protocol": "fed_rtep_v3_adaptive_semantic_proximal_consensus",
        "condition": "iid",
        "round": int(args.round),
        "local_epochs": int(args.local_epochs),
        "client_count": 4,
        "participation_rate": 1.0,
        "template_checkpoint": str(template_path),
        "template_active_key": template_key,
        "serialization_container_client_key": first_key,
        "server_alpha": 1.0,
        "consensus_floor": float(args.consensus_floor),
        "consensus_power": float(args.consensus_power),
        "mean_sign_agreement": agreement_sum / max(elements, 1),
        "mean_applied_scale": scale_sum / max(elements, 1),
        "unanimous_coordinate_ratio": unanimous / max(elements, 1),
        "split_coordinate_ratio": split / max(elements, 1),
        "branch_statistics": summarized_branches,
        "client_calibration": calibration,
        "server_extrapolation": False,
        "post_step_parameter_edit": False,
        "teacher_saved_or_aggregated": False,
        "probe_bank_saved_or_aggregated": False,
        "COCO_or_LVIS_used_for_training_calibration_or_selection": False,
        "old_class_names_used_for_guard": False,
        "one_ordinary_promptable_YOLOE_checkpoint": True,
    }
    save_checkpoint(
        container=first_container,
        model_template=first_model,
        state=raw_state,
        path=args.raw_output.expanduser().resolve(),
        metadata={**metadata, "variant": "raw_fedavg_diagnostic"},
        expected_signature=signature,
    )
    save_checkpoint(
        container=first_container,
        model_template=first_model,
        state=safe_state,
        path=args.output.expanduser().resolve(),
        metadata={**metadata, "variant": "fed_rtep_v3_consensus"},
        expected_signature=signature,
    )
    metrics = {
        **metadata,
        "raw_fedavg": core.state_metrics(template_state, raw_state),
        "safe_aggregate": core.state_metrics(template_state, safe_state),
        "client_metrics": client_metrics,
        "raw_output": str(args.raw_output.expanduser().resolve()),
        "output": str(args.output.expanduser().resolve()),
        "elapsed_seconds": time.monotonic() - started,
        "environment": {"hostname": platform.node(), "python": sys.version},
    }
    metrics_path = args.metrics_out.expanduser().resolve()
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = metrics_path.with_name(f".{metrics_path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, metrics_path)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
