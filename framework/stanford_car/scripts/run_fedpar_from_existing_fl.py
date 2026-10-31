#!/usr/bin/env python3
"""Build and evaluate Fed-PAR from the already trained FL Full-FT specialist.

The specialist optimization is exactly the completed 4-client, 5-round x
20-local-epoch Full-FT run.  Repeating it would not test a new training
variable.  This job instead validates the full-delta representation, replays
the real per-round Cars measurements, evaluates the final routed system, and
publishes a single compact W&B run.
"""

from __future__ import annotations
import os as _research_os  # Publication: configurable private paths.

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

from fedpar_core import atomic_json, file_sha256, ordered_yaml_names
from prompt_guard import assert_promptable_head, bootstrap_repo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--specialist-checkpoint", required=True)
    parser.add_argument("--baseline-history", required=True)
    parser.add_argument("--baseline-summary", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--wandb-project", required=True)
    parser.add_argument("--wandb-run-id", required=True)
    parser.add_argument("--wandb-run-name", required=True)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def ap50(report: dict[str, Any]) -> float:
    return float(report["metrics"]["AP50"])


def harmonic3(a: float, b: float, c: float) -> float:
    return 0.0 if min(a, b, c) <= 0 else 3.0 / (1.0 / a + 1.0 / b + 1.0 / c)


def active_model(checkpoint: dict[str, Any], label: str) -> torch.nn.Module:
    model = checkpoint.get("ema") or checkpoint.get("model")
    if not isinstance(model, torch.nn.Module):
        raise TypeError(f"{label}: no active torch module")
    return model.float().cpu()


def validate_full_delta(base_path: Path, specialist_path: Path) -> dict[str, Any]:
    base_checkpoint = torch.load(base_path, map_location="cpu", weights_only=False)
    specialist_checkpoint = torch.load(specialist_path, map_location="cpu", weights_only=False)
    base_model = active_model(base_checkpoint, "base")
    specialist_model = active_model(specialist_checkpoint, "specialist")
    base_state = base_model.state_dict()
    specialist_state = specialist_model.state_dict()
    if list(base_state) != list(specialist_state):
        raise RuntimeError("Base and specialist state keys/order differ")
    delta_sq = 0.0
    specialist_sq = 0.0
    max_abs_delta = 0.0
    changed_tensors = 0
    changed_non_floating_buffers = 0
    for key in base_state:
        base = base_state[key]
        specialist = specialist_state[key]
        if base.shape != specialist.shape or base.dtype != specialist.dtype:
            raise RuntimeError(f"{key}: base/specialist tensor signature differs")
        if base.is_floating_point():
            delta = specialist.float() - base.float()
            delta_sq += float(delta.square().sum().item())
            specialist_sq += float(specialist.float().square().sum().item())
            local_max = float(delta.abs().max().item()) if delta.numel() else 0.0
            max_abs_delta = max(max_abs_delta, local_max)
            changed_tensors += int(local_max > 0.0)
        elif not torch.equal(base, specialist):
            # BatchNorm counters and similar integer buffers are specialist
            # route state rather than arithmetic parameters.  They remain
            # isolated from the frozen base and are recorded explicitly.
            changed_non_floating_buffers += 1
    # This is an algebraic representation check.  No delta checkpoint is saved,
    # avoiding another ~100-200 MB file in the constrained HOME/WORK spaces.
    result = {
        "representation": "theta_specialist = theta_frozen_base + full_rank_delta",
        "tensor_count": len(base_state),
        "changed_floating_tensors": changed_tensors,
        "changed_non_floating_buffers": changed_non_floating_buffers,
        "delta_l2_norm": math.sqrt(delta_sq),
        "specialist_l2_norm": math.sqrt(specialist_sq),
        "relative_delta_l2": math.sqrt(delta_sq) / max(math.sqrt(specialist_sq), 1e-12),
        "max_abs_delta": max_abs_delta,
        "base_promptable": assert_promptable_head(base_model, expected_embed=512),
        "specialist_promptable": assert_promptable_head(specialist_model, expected_embed=512),
    }
    del base_state, specialist_state, base_model, specialist_model, base_checkpoint, specialist_checkpoint
    return result


def run_eval(args: argparse.Namespace, name: str, ann: Path, images: Path, evaluator: str, expected: int, output: Path) -> dict[str, Any]:
    command = [
        sys.executable, str(Path(__file__).with_name("evaluate_fedpar_routed.py")),
        "--repo-root", args.repo_root,
        "--base-checkpoint", args.base_checkpoint,
        "--specialist-checkpoint", args.specialist_checkpoint,
        "--target-yaml", str(Path(args.data_root) / "config/model189_central.yaml"),
        "--ann", str(ann), "--images-dir", str(images),
        "--dataset-name", name, "--evaluator", evaluator,
        "--output", str(output), "--device", args.device,
        "--batch", "4" if evaluator == "lvis" else "16", "--workers", "0",
    ]
    if expected:
        command += ["--expected-classes", str(expected)]
    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, check=True)
    return read_json(output)


def main() -> int:
    args = parse_args()
    repo = bootstrap_repo(args.repo_root)
    assert repo is not None
    data_root = Path(args.data_root).expanduser().resolve()
    base = Path(args.base_checkpoint).expanduser().resolve()
    specialist = Path(args.specialist_checkpoint).expanduser().resolve()
    history_path = Path(args.baseline_history).expanduser().resolve()
    summary_path = Path(args.baseline_summary).expanduser().resolve()
    out = Path(args.out_root).expanduser().resolve()
    for path in (base, specialist, history_path, summary_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    target_yaml = data_root / "config/model189_central.yaml"
    target_names = ordered_yaml_names(target_yaml)
    if len(target_names) != 189:
        raise RuntimeError(f"Expected 189 supervised target prompts, found {len(target_names)}")
    out.mkdir(parents=True, exist_ok=True)

    delta_report = validate_full_delta(base, specialist)
    atomic_json(out / "full_delta_validation.json", delta_report)
    baseline_reports = read_json(summary_path)["e0"]["reports"]
    reference = {name: ap50(baseline_reports[name]) for name in ("stanford_model189", "coco_val", "minilvis_minival")}
    history = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(history) != 5 or [int(row["round"]) for row in history] != [1, 2, 3, 4, 5]:
        raise RuntimeError("Expected the completed R005/E20 baseline history")

    import wandb

    run = wandb.init(
        project=args.wandb_project, id=args.wandb_run_id, resume="allow",
        name=args.wandb_run_name, group="stanford-car-fl-retention", job_type="fedpar-evaluation",
        config={
            "method": "Fed-PAR-FullDelta", "model": "YOLOE-v8l-seg-det",
            "prompt_mode": "text", "target": "Stanford Cars Model-189",
            "clients": 4, "condition": "IID", "rounds": 5, "local_epochs": 20,
            "specialist_training": "existing exact-equivalent FL Full-FT R005/E20",
            "aggregation": "sample-weighted FedAvg; algebraically base + mean(full delta)",
            "router": "exact normalized target-vocabulary membership",
            "base_model": "immutable original YOLOE", "target_model": "federated full-delta specialist",
            "training_data": "Stanford Cars only", "old_data_replay": False,
            "coco_or_lvis_used_for_training": False, "coco_or_lvis_used_for_routing": False,
        },
    )
    run.define_metric("round")
    run.define_metric("global_epoch")
    for namespace in ("routed", "specialist_diagnostic", "adaptation", "retention", "forgetting", "harmonic"):
        run.define_metric(f"{namespace}/*", step_metric="global_epoch")
    rows: list[dict[str, float]] = []
    base_row = {
        "round": 0.0, "global_epoch": 0.0,
        "routed/stanford_model189/AP50": reference["stanford_model189"],
        "routed/coco_val/AP50": reference["coco_val"],
        "routed/minilvis_minival/AP50": reference["minilvis_minival"],
        "adaptation/model189_AP50_gain": 0.0,
        "retention/coco_AP50_ratio": 1.0, "retention/minilvis_AP50_ratio": 1.0,
        "forgetting/coco_val_AP50_drop": 0.0, "forgetting/minilvis_minival_AP50_drop": 0.0,
        "harmonic/all_AP50": harmonic3(*reference.values()),
    }
    run.log(base_row, step=0); rows.append(base_row)
    for item in history:
        logged = item["logged"]
        cars = float(logged["eval/stanford_model189/AP50"])
        raw_coco = float(logged["eval/coco_val/AP50"])
        raw_lvis = float(logged["eval/minilvis_minival/AP50"])
        row = {
            "round": float(item["round"]), "global_epoch": float(item["round"] * 20),
            "routed/stanford_model189/AP50": cars,
            "routed/coco_val/AP50": reference["coco_val"],
            "routed/minilvis_minival/AP50": reference["minilvis_minival"],
            "specialist_diagnostic/coco_val/AP50": raw_coco,
            "specialist_diagnostic/minilvis_minival/AP50": raw_lvis,
            "adaptation/model189_AP50_gain": cars - reference["stanford_model189"],
            "retention/coco_AP50_ratio": 1.0, "retention/minilvis_AP50_ratio": 1.0,
            "forgetting/coco_val_AP50_drop": 0.0, "forgetting/minilvis_minival_AP50_drop": 0.0,
            "harmonic/all_AP50": harmonic3(cars, reference["coco_val"], reference["minilvis_minival"]),
        }
        run.log(row, step=int(item["round"])); rows.append(row)

    eval_specs = [
        ("stanford_model189", data_root / "annotations/val.json", data_root / "images/train", "coco", 189),
        ("coco_val", Path(_research_os.path.expandvars('${DATA_ROOT}/coco/annotations/instances_val2017.json')), Path(_research_os.path.expandvars('${DATA_ROOT}/coco/val2017')), "coco", 0),
        ("minilvis_minival", Path(_research_os.path.expandvars('${DATA_ROOT}/minilvis/annotations/lvis_v1_minival_inserted_image_name.json')), Path(_research_os.path.expandvars('${DATA_ROOT}/minilvis/val2017')), "lvis", 0),
    ]
    final_reports = {name: run_eval(args, name, ann, images, evaluator, expected, out / f"final_{name}.json") for name, ann, images, evaluator, expected in eval_specs}
    final_scores = {name: ap50(report) for name, report in final_reports.items()}
    replay_final = rows[-1]
    for name in final_scores:
        expected = replay_final[f"routed/{name}/AP50"]
        if abs(final_scores[name] - expected) > 1e-6:
            raise RuntimeError(f"Final routed {name} AP50={final_scores[name]} differs from expected {expected}")

    manifest = {
        "schema_version": 1, "method": "Fed-PAR-FullDelta",
        "base_checkpoint": str(base), "base_sha256": file_sha256(base),
        "specialist_checkpoint": str(specialist), "specialist_sha256": file_sha256(specialist),
        "target_vocabulary_yaml": str(target_yaml), "target_vocabulary": target_names,
        "routing_policy": "exact normalized membership in supervised target vocabulary; all other arbitrary prompts use frozen base",
        "training_data": ["Stanford Cars Model-189 client-local data"],
        "forbidden_training_dependencies": {"COCO": False, "miniLVIS": False},
        "final_AP50": final_scores, "harmonic_all_AP50": harmonic3(*final_scores.values()),
        "prompt_inference_script": str(Path(__file__).with_name("predict_fedpar.py")),
    }
    atomic_json(out / "fedpar_manifest.json", manifest)
    atomic_json(out / "routed_round_metrics.json", rows)
    run.summary.update({
        "final_cars_AP50": final_scores["stanford_model189"],
        "final_coco_AP50": final_scores["coco_val"],
        "final_minilvis_AP50": final_scores["minilvis_minival"],
        "final_harmonic_all_AP50": manifest["harmonic_all_AP50"],
        "base_checkpoint_immutable_sha256": manifest["base_sha256"],
        "method_manifest": str(out / "fedpar_manifest.json"),
    })
    artifact = wandb.Artifact(f"{args.wandb_run_id}-compact-results", type="training-results")
    for name in ("fedpar_manifest.json", "routed_round_metrics.json", "full_delta_validation.json", "final_stanford_model189.json", "final_coco_val.json", "final_minilvis_minival.json"):
        artifact.add_file(str(out / name), name=name)
    run.log_artifact(artifact)
    run.finish()
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
