#!/usr/bin/env python3
"""Branch-protected aggregation for the Fed-RTEP v2.1 bootstrap."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path

import strict_fedavg as core
from strict_fedavg_rtep_v2 import save_checkpoint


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


def head_branch(name: str) -> str:
    match = re.search(r"(?:^|\.)model\.(\d+)\.", name)
    if not match or int(match.group(1)) < 22:
        return "adaptable_visual_path"
    if any(token in name for token in (".reprta.", ".cv4.", ".savpe.")):
        return "protected_prompt_alignment"
    if any(token in name for token in (".cv2.", ".dfl.")):
        return "protected_localization"
    return "adaptable_visual_semantic_cv3"


def main() -> int:
    args = parse_args()
    started = time.monotonic()
    if args.expected_clients != 4 or args.round < 1 or args.local_epochs < 1:
        raise core.AggregationError("Fed-RTEP v2.1 requires four clients and positive round/epochs")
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
    raw_state, client_metrics = core.aggregate_client_states(
        template_state, specification, signature, clients, "require-equal"
    )
    core.ensure_finite(raw_state, "Fed-RTEP v2.1 raw FedAvg")

    # Keep text calibration, text matching and localization exactly at the
    # previous global checkpoint.  Backbone, PAN and the 512-D visual semantic
    # branch receive the full FedAvg update.  No block is extrapolated.
    branch_alpha = {
        "adaptable_visual_path": 1.0,
        "adaptable_visual_semantic_cv3": 1.0,
        "protected_prompt_alignment": 0.0,
        "protected_localization": 0.0,
    }
    safe_state: OrderedDict = OrderedDict()
    block_delta_sq = {name: 0.0 for name in branch_alpha}
    for name, anchor in template_state.items():
        candidate = raw_state[name]
        branch = head_branch(name)
        alpha = branch_alpha[branch]
        if anchor.is_floating_point() or anchor.is_complex():
            delta = candidate.detach().cpu().float() - anchor.detach().cpu().float()
            block_delta_sq[branch] += float(delta.square().sum())
            safe_state[name] = anchor.detach().cpu().float().add(delta, alpha=alpha).to(anchor.dtype)
        else:
            safe_state[name] = (
                candidate.detach().cpu().to(anchor.dtype)
                if alpha == 1.0 else anchor.detach().cpu().clone()
            )
    core.ensure_finite(safe_state, "Fed-RTEP v2.1 branch-protected aggregate")

    calibration = []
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
                "report": str(report_path),
                "report_sha256": core.sha256_file(report_path),
            }
        )
    first_path = Path(clients[0]["checkpoint"])
    first_container = core.torch_load(first_path)
    first_model, first_key = core.active_model_from_checkpoint(first_container, first_path)
    metadata = {
        "protocol": "fed_rtep_v2_1_branch_protected_bootstrap",
        "condition": "iid",
        "round": int(args.round),
        "local_epochs": int(args.local_epochs),
        "client_count": 4,
        "participation_rate": 1.0,
        "template_checkpoint": str(template_path),
        "template_active_key": template_key,
        "serialization_container_client_key": first_key,
        "server_alpha": 1.0,
        "server_alpha_rule": "blockwise: visual adaptation=1, prompt/localization protection=0",
        "branch_alpha": branch_alpha,
        "branch_raw_delta_l2": {key: value**0.5 for key, value in block_delta_sq.items()},
        "server_extrapolation": False,
        "post_step_parameter_edit": False,
        "teacher_saved_or_aggregated": False,
        "probe_bank_saved_or_aggregated": False,
        "COCO_or_LVIS_used_for_training_calibration_or_selection": False,
        "old_class_names_used_for_guard": False,
        "one_ordinary_promptable_YOLOE_checkpoint": True,
        "client_calibration": calibration,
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
        metadata={**metadata, "variant": "fed_rtep_v2_1_branch_protected"},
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

