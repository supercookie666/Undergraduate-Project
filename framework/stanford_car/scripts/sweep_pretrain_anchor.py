#!/usr/bin/env python3
"""Low-cost pretrained-anchor sweep for a round-2 fine-tuned YOLOE model."""

from __future__ import annotations
import os as _research_os  # Publication: configurable private paths.

import argparse
import copy
import csv
import json
import os
import shutil
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch

import strict_fedavg as core


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--original", required=True)
    parser.add_argument("--adapted", required=True)
    parser.add_argument("--history", "--osp-history", dest="history", required=True)
    parser.add_argument("--method-label", default="Fed-OSP")
    parser.add_argument("--reference-round", type=int, default=2)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.85, 0.90, 0.95])
    parser.add_argument("--cars-upper-ap50", type=float, default=0.75669)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--wandb-project", required=True)
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-run-id", required=True)
    parser.add_argument("--wandb-run-name", required=True)
    parser.add_argument(
        "--keep-best-checkpoint",
        action="store_true",
        help="Persist the best interpolated checkpoint. By default only metrics are kept.",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    temporary.unlink(missing_ok=True)
    shutil.copy2(source, temporary)
    if core.sha256_file(source) != core.sha256_file(temporary):
        temporary.unlink(missing_ok=True)
        raise OSError("Checkpoint copy verification failed")
    os.replace(temporary, destination)


def harmonic3(a: float, b: float, c: float) -> float:
    return 0.0 if min(a, b, c) <= 0 else 3.0 / (1.0 / a + 1.0 / b + 1.0 / c)


def score_row(
    alpha: float,
    cars: float,
    coco: float,
    lvis: float,
    baseline: dict[str, float],
    cars_upper: float,
    reused: bool,
) -> dict[str, Any]:
    cars_progress = max(
        0.0,
        min(1.0, (cars - baseline["stanford_model189"]) / (cars_upper - baseline["stanford_model189"])),
    )
    coco_retention = max(0.0, min(1.0, coco / baseline["coco_val"]))
    lvis_retention = max(0.0, min(1.0, lvis / baseline["minilvis_minival"]))
    return {
        "alpha": alpha,
        "reused_existing_evaluation": reused,
        "cars_AP50": cars,
        "coco_AP50": coco,
        "minilvis_AP50": lvis,
        "cars_AP50_gain": cars - baseline["stanford_model189"],
        "coco_AP50_drop": baseline["coco_val"] - coco,
        "minilvis_AP50_drop": baseline["minilvis_minival"] - lvis,
        "cars_progress": cars_progress,
        "coco_retention": coco_retention,
        "minilvis_retention": lvis_retention,
        "harmonic_raw_AP50": harmonic3(cars, coco, lvis),
        "harmonic_normalized_AP50": harmonic3(cars_progress, coco_retention, lvis_retention),
    }


def round_record(history_path: Path, reference_round: int) -> dict[str, Any]:
    rows = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line]
    matches = [row for row in rows if int(row.get("round", -1)) == reference_round]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one round-{reference_round} record, found {len(matches)}"
        )
    return matches[0]


def validate_compatible(
    original_model: torch.nn.Module,
    adapted_model: torch.nn.Module,
    original_path: Path,
    adapted_path: Path,
) -> None:
    original_signature = core.promptable_head_signature(original_model, original_path)
    adapted_signature = core.promptable_head_signature(adapted_model, adapted_path)
    original_signature.pop("model_class", None)
    adapted_signature.pop("model_class", None)
    if original_signature != adapted_signature:
        raise core.AggregationError("Original and adapted promptable head architectures differ")
    original_state = original_model.state_dict()
    adapted_state = adapted_model.state_dict()
    if list(original_state) != list(adapted_state):
        raise core.AggregationError("Original and Fed-OSP state keys/order differ")
    for key in original_state:
        if original_state[key].shape != adapted_state[key].shape:
            raise core.AggregationError(f"State shape differs at {key!r}")
        if original_state[key].layout != adapted_state[key].layout:
            raise core.AggregationError(f"State layout differs at {key!r}")
        if original_state[key].is_floating_point() != adapted_state[key].is_floating_point():
            raise core.AggregationError(f"State tensor kind differs at {key!r}")
    core.ensure_finite(original_state, "original model")
    core.ensure_finite(adapted_state, "adapted model")


def make_candidate(
    alpha: float,
    original_checkpoint: dict[str, Any],
    original_model: torch.nn.Module,
    adapted_model: torch.nn.Module,
    destination: Path,
    original_path: Path,
    adapted_path: Path,
) -> None:
    original_state = original_model.state_dict()
    adapted_state = adapted_model.state_dict()
    merged: OrderedDict[str, torch.Tensor] = OrderedDict()
    with torch.no_grad():
        for key, original_value in original_state.items():
            adapted_value = adapted_state[key]
            if original_value.is_floating_point() or original_value.is_complex():
                accumulation_dtype = core.tensor_accumulation_dtype(original_value)
                base = original_value.detach().cpu().to(accumulation_dtype)
                task = adapted_value.detach().cpu().to(accumulation_dtype)
                merged[key] = (base + alpha * (task - base)).to(original_value.dtype)
            else:
                merged[key] = adapted_value.detach().cpu().to(original_value.dtype).clone()
    core.ensure_finite(merged, f"anchor candidate alpha={alpha}")
    output_model = copy.deepcopy(original_model)
    incompatible = output_model.load_state_dict(merged, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise core.AggregationError("Strict merged-state load returned incompatible keys")
    output_model.eval()
    core.promptable_head_signature(output_model, destination)
    output_checkpoint = copy.deepcopy(original_checkpoint)
    output_checkpoint["ema"] = output_model
    output_checkpoint["model"] = None
    output_checkpoint["optimizer"] = None
    output_checkpoint["epoch"] = -1
    output_checkpoint["anchor_metadata"] = {
        "method": "single-checkpoint pretrained-anchor interpolation",
        "alpha_task": alpha,
        "formula": "theta_original + alpha * (theta_adapted - theta_original)",
        "original_checkpoint": str(original_path),
        "original_sha256": core.sha256_file(original_path),
        "adapted_checkpoint": str(adapted_path),
        "adapted_sha256": core.sha256_file(adapted_path),
        "one_ordinary_YOLOE_checkpoint": True,
        "inference_router": False,
        "source_data_used_for_weight_construction": False,
    }
    core.atomic_torch_save(destination, output_checkpoint)


def evaluate(
    script: Path,
    repo: Path,
    checkpoint: Path,
    output: Path,
    annotation: Path,
    images: Path,
    name: str,
    evaluator: str,
    batch: int,
    expected_classes: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    command = [
        sys.executable,
        str(script),
        "--repo-root", str(repo),
        "--checkpoint", str(checkpoint),
        "--ann", str(annotation),
        "--images-dir", str(images),
        "--dataset-name", name,
        "--evaluator", evaluator,
        "--output", str(output),
        "--device", args.device,
        "--batch", str(batch),
        "--imgsz", str(args.imgsz),
        "--workers", "6",
    ]
    if expected_classes:
        command += ["--expected-classes", str(expected_classes)]
    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, check=True)
    return read_json(output)


def main() -> int:
    args = parse_args()
    alphas = sorted(set(args.alphas))
    if not alphas or any(not 0.0 < alpha < 1.0 for alpha in alphas):
        raise ValueError("Diagnostic alphas must be unique values strictly between 0 and 1")
    repo = Path(args.repo_root).expanduser().resolve()
    original_path = Path(args.original).expanduser().resolve()
    adapted_path = Path(args.adapted).expanduser().resolve()
    history_path = Path(args.history).expanduser().resolve()
    baseline_path = Path(args.baseline).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    out = Path(args.out_root).expanduser().resolve()
    for path in (original_path, adapted_path, history_path, baseline_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not repo.is_dir() or not data_root.is_dir():
        raise FileNotFoundError(repo if not repo.is_dir() else data_root)
    if args.cars_upper_ap50 <= 0:
        raise ValueError("cars-upper-ap50 must be positive")
    if args.reference_round < 1:
        raise ValueError("reference-round must be positive")
    sys.path.insert(0, str(repo))
    from prompt_guard import assert_ultralytics_origin

    assert_ultralytics_origin(repo)
    original_checkpoint = core.torch_load(original_path)
    adapted_checkpoint = core.torch_load(adapted_path)
    original_model, _ = core.active_model_from_checkpoint(original_checkpoint, original_path)
    adapted_model, _ = core.active_model_from_checkpoint(adapted_checkpoint, adapted_path)
    validate_compatible(original_model, adapted_model, original_path, adapted_path)

    baseline_reports = read_json(baseline_path)["e0"]["reports"]
    baseline_scores = {
        name: float(baseline_reports[name]["metrics"]["AP50"])
        for name in ("stanford_model189", "coco_val", "minilvis_minival")
    }
    if args.cars_upper_ap50 <= baseline_scores["stanford_model189"]:
        raise ValueError("Cars upper AP50 must exceed zero-shot Cars AP50")
    reference_record = round_record(history_path, args.reference_round)["logged"]
    reference = score_row(
        1.0,
        float(reference_record["eval/stanford_model189/AP50"]),
        float(reference_record["eval/coco_val/AP50"]),
        float(reference_record["eval/minilvis_minival/AP50"]),
        baseline_scores,
        args.cars_upper_ap50,
        True,
    )
    pretrained_reference = score_row(
        0.0,
        baseline_scores["stanford_model189"],
        baseline_scores["coco_val"],
        baseline_scores["minilvis_minival"],
        baseline_scores,
        args.cars_upper_ap50,
        True,
    )

    out.mkdir(parents=True, exist_ok=True)
    scratch = Path(os.environ.get("TMPDIR", f"/tmp/osp_anchor_{os.getpid()}")) / "anchor_sweep"
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    best_checkpoint = out / "anchor_best_harmonic.pt"
    if args.keep_best_checkpoint:
        atomic_copy(adapted_path, best_checkpoint)
    rows: list[dict[str, Any]] = []
    best_row = reference
    eval_script = Path(__file__).with_name("evaluate_open_vocab.py")
    eval_specs = (
        (
            "stanford_model189", data_root / "annotations/val.json",
            data_root / "images/train", "coco", 16, 189,
        ),
        (
            "coco_val", Path(_research_os.path.expandvars('${DATA_ROOT}/coco/annotations/instances_val2017.json')),
            Path(_research_os.path.expandvars('${DATA_ROOT}/coco/val2017')), "coco", 16, 0,
        ),
        (
            "minilvis_minival",
            Path(_research_os.path.expandvars('${DATA_ROOT}/minilvis/annotations/lvis_v1_minival_inserted_image_name.json')),
            Path(_research_os.path.expandvars('${DATA_ROOT}/minilvis/val2017')), "lvis", 4, 0,
        ),
    )
    for _, annotation, images, *_ in eval_specs:
        if not annotation.is_file() or not images.is_dir():
            raise FileNotFoundError(f"Missing evaluation input: {annotation}, {images}")

    import wandb

    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        id=args.wandb_run_id,
        resume="allow",
        name=args.wandb_run_name,
        group="stanford-car-single-checkpoint-retention",
        job_type="low-cost-anchor-sweep",
        config={
            "diagnostic_only": True,
            "training_performed": False,
            "adapted_source": f"{args.method_label} round {args.reference_round}",
            "alphas_evaluated": alphas,
            "alpha_1_evaluation_reused": True,
            "final_inference_models": 1,
            "router": False,
        },
    )
    run.define_metric("alpha")
    run.define_metric("metrics/*", step_metric="alpha")
    try:
        rows.append(pretrained_reference)
        run.log(
            {f"metrics/{key}": value for key, value in pretrained_reference.items() if isinstance(value, (int, float))}
            | {"alpha": 0.0}
        )
        for alpha in alphas:
            tag = f"a{int(round(alpha * 1000)):04d}"
            candidate = scratch / f"anchor_{tag}.pt"
            make_candidate(
                alpha, original_checkpoint, original_model, adapted_model,
                candidate, original_path, adapted_path,
            )
            reports: dict[str, Any] = {}
            for name, annotation, images, evaluator, batch, expected in eval_specs:
                reports[name] = evaluate(
                    eval_script, repo, candidate, scratch / f"{tag}_{name}.json",
                    annotation, images, name, evaluator, batch, expected, args,
                )
            row = score_row(
                alpha,
                float(reports["stanford_model189"]["metrics"]["AP50"]),
                float(reports["coco_val"]["metrics"]["AP50"]),
                float(reports["minilvis_minival"]["metrics"]["AP50"]),
                baseline_scores,
                args.cars_upper_ap50,
                False,
            )
            rows.append(row)
            run.log({f"metrics/{key}": value for key, value in row.items() if isinstance(value, (int, float))} | {"alpha": alpha})
            if row["harmonic_normalized_AP50"] > best_row["harmonic_normalized_AP50"]:
                if args.keep_best_checkpoint:
                    atomic_copy(candidate, best_checkpoint)
                best_row = row
            candidate.unlink(missing_ok=True)
        rows.append(reference)
        run.log(
            {f"metrics/{key}": value for key, value in reference.items() if isinstance(value, (int, float))}
            | {"alpha": 1.0}
        )
        rows.sort(key=lambda item: float(item["alpha"]))
        csv_path = out / "anchor_sweep.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summary = {
            "status": "complete",
            "method": f"single-checkpoint pretrained-anchor diagnostic: {args.method_label}",
            "training_performed": False,
            "alpha_definition": (
                f"0=original YOLOE, "
                f"1={args.method_label} round {args.reference_round}"
            ),
            "reference_round": args.reference_round,
            "baseline_AP50": baseline_scores,
            "cars_upper_AP50_for_normalization": args.cars_upper_ap50,
            "rows": rows,
            "best": best_row,
            "best_checkpoint": str(best_checkpoint) if args.keep_best_checkpoint else None,
            "best_checkpoint_sha256": core.sha256_file(best_checkpoint) if args.keep_best_checkpoint else None,
            "one_ordinary_YOLOE_checkpoint": True,
            "inference_router": False,
            "note": "COCO/miniLVIS are used only to diagnose the interpolation curve, not to train weights.",
        }
        write_json(out / "anchor_sweep_summary.json", summary)
        run.summary.update(summary)
        artifact = wandb.Artifact(f"{args.wandb_run_id}-compact-results", type="evaluation-results")
        artifact.add_file(str(csv_path), name="anchor_sweep.csv")
        artifact.add_file(str(out / "anchor_sweep_summary.json"), name="anchor_sweep_summary.json")
        run.log_artifact(artifact)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    finally:
        run.finish()
        shutil.rmtree(scratch, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
