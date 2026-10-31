#!/usr/bin/env python3
"""FedAvg plus bounded convex global update for Fed-RTEP v2."""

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
    parser.add_argument("--raw-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metrics-out", type=Path, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--local-epochs", type=int, required=True)
    parser.add_argument("--expected-clients", type=int, default=4)
    return parser.parse_args()


def save_checkpoint(
    *,
    container: dict[str, Any],
    model_template: torch.nn.Module,
    state: OrderedDict[str, torch.Tensor],
    path: Path,
    metadata: dict[str, Any],
    expected_signature: dict[str, Any],
) -> None:
    model = copy.deepcopy(model_template)
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise core.AggregationError("Strict state load returned incompatible keys")
    model.eval()
    if core.promptable_head_signature(model, path) != expected_signature:
        raise core.AggregationError("Fed-RTEP v2 output promptable architecture changed")
    checkpoint = copy.deepcopy(container)
    checkpoint["ema"] = model
    checkpoint["model"] = None
    checkpoint["optimizer"] = None
    checkpoint["epoch"] = int(metadata["round"])
    checkpoint["fl_metadata"] = metadata
    checkpoint["fl_aggregated"] = True
    core.atomic_torch_save(path, checkpoint)


def main() -> int:
    args = parse_args()
    started = time.monotonic()
    if args.expected_clients != 4 or args.round < 1 or args.local_epochs < 1:
        raise core.AggregationError("Fed-RTEP v2 requires four clients and positive round/epochs")
    repo = args.repo_root.expanduser().resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    clients = core.parse_client_manifest(args.client_manifest.expanduser().resolve(), args.expected_clients)
    template_path = args.template.expanduser().resolve()
    template_checkpoint = core.torch_load(template_path)
    template_model, template_key = core.active_model_from_checkpoint(template_checkpoint, template_path)
    template_signature = core.promptable_head_signature(template_model, template_path)
    template_state = template_model.state_dict()
    template_spec = core.state_spec(template_state)
    core.ensure_finite(template_state, "Fed-RTEP v2 template")

    raw_state, client_metrics = core.aggregate_client_states(
        template_state,
        template_spec,
        template_signature,
        clients,
        "require-equal",
    )
    core.ensure_finite(raw_state, "raw FedAvg")
    alpha_rows: list[dict[str, Any]] = []
    for record in clients:
        report_path = Path(record["safe_alpha_report"]).expanduser().resolve()
        report = json.loads(report_path.read_text(encoding="utf-8"))
        alpha = float(report["selected_alpha"])
        if not 0.0 <= alpha <= 1.0 or bool(report.get("extrapolation_allowed", True)):
            raise core.AggregationError(f"Invalid client safe alpha report: {report_path}")
        alpha_rows.append(
            {
                "client_id": int(record["client_id"]),
                "selected_alpha": alpha,
                "anchor_guard_rms": float(report["anchor_guard_rms"]),
                "candidate_guard_rms": float(report["candidate_guard_rms"]),
                "effective_limit_rms": float(report["effective_limit_rms"]),
                "report": str(report_path),
                "report_sha256": core.sha256_file(report_path),
            }
        )

    # With four clients, the second-smallest coefficient is the largest value
    # supported by at least three clients.  It is always in [0,1], so the
    # server stays on the line segment between the prior global and raw FedAvg.
    ordered_alphas = sorted(row["selected_alpha"] for row in alpha_rows)
    server_alpha = ordered_alphas[1]
    safe_state: OrderedDict[str, torch.Tensor] = OrderedDict()
    for name, anchor in template_state.items():
        raw = raw_state[name]
        if anchor.is_floating_point() or anchor.is_complex():
            value = anchor.detach().cpu().float().lerp(raw.detach().cpu().float(), server_alpha)
            safe_state[name] = value.to(dtype=anchor.dtype)
        else:
            safe_state[name] = raw.detach().cpu().to(dtype=anchor.dtype)
    core.ensure_finite(safe_state, "bounded Fed-RTEP v2 aggregate")

    first_checkpoint_path = Path(clients[0]["checkpoint"])
    first_container = core.torch_load(first_checkpoint_path)
    first_model, first_key = core.active_model_from_checkpoint(first_container, first_checkpoint_path)
    metadata = {
        "protocol": "fed_rtep_v2_gradient_projection_and_convex_server_update",
        "condition": "iid",
        "round": int(args.round),
        "local_epochs": int(args.local_epochs),
        "client_count": 4,
        "participation_rate": 1.0,
        "template_checkpoint": str(template_path),
        "template_active_key": template_key,
        "serialization_container_client_key": first_key,
        "server_alpha": server_alpha,
        "server_alpha_rule": "second-smallest: largest coefficient supported by >=3/4 clients",
        "server_extrapolation": False,
        "post_step_parameter_edit": False,
        "teacher_saved_or_aggregated": False,
        "probe_bank_saved_or_aggregated": False,
        "COCO_or_LVIS_used_for_training_calibration_or_selection": False,
        "old_class_names_used_for_guard": False,
        "one_ordinary_promptable_YOLOE_checkpoint": True,
        "client_calibration": alpha_rows,
    }
    save_checkpoint(
        container=first_container,
        model_template=first_model,
        state=raw_state,
        path=args.raw_output.expanduser().resolve(),
        metadata={**metadata, "variant": "raw_fedavg_diagnostic"},
        expected_signature=template_signature,
    )
    save_checkpoint(
        container=first_container,
        model_template=first_model,
        state=safe_state,
        path=args.output.expanduser().resolve(),
        metadata={**metadata, "variant": "fed_rtep_v2_safe"},
        expected_signature=template_signature,
    )
    metrics = {
        **metadata,
        "raw_fedavg": core.state_metrics(template_state, raw_state),
        "safe_aggregate": core.state_metrics(template_state, safe_state),
        "client_metrics": client_metrics,
        "raw_output": str(args.raw_output.expanduser().resolve()),
        "output": str(args.output.expanduser().resolve()),
        "elapsed_seconds": time.monotonic() - started,
        "environment": {"hostname": platform.node(), "python": sys.version, "torch": torch.__version__},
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
