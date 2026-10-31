#!/usr/bin/env python3
"""Run one 60-epoch, single-factor central forgetting ablation.

The three supported conditions differ from the completed full-fine-tuning
baseline in exactly one factor:

* low_lr_1e5: all trainable layers, lr0=1e-5
* freeze_backbone: freeze YOLOE-v8 layers 0-9, lr0=1e-4
* head_only: freeze YOLOE-v8 layers 0-21, lr0=1e-4

Every retained periodic checkpoint is evaluated with arbitrary text
vocabularies on Model-189, COCO val and miniLVIS minival. Pairwise and
three-way AP50 harmonic means are written to CSV/JSON and W&B. Temporary
epoch checkpoints are deleted after evaluation; only final, best-Model189 and
best-harmonic prompt-preserving checkpoints remain.
"""

from __future__ import annotations
import os as _research_os  # Publication: configurable private paths.

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


CONDITIONS: dict[str, dict[str, Any]] = {
    "low_lr_1e5": {
        "lr0": 1e-5,
        "freeze": 0,
        "run_name": "Central60_LowLR1e5_Lr0Only",
        "description": "Full prompt-preserving fine-tuning with lr0=1e-5 and standard warm-up",
    },
    "freeze_backbone": {
        "lr0": 1e-4,
        "freeze": 10,
        "run_name": "Central60_FreezeBackbone",
        "description": "Freeze YOLOE-v8 backbone layers 0-9; train PAN and YOLOEDetect",
    },
    "head_only": {
        "lr0": 1e-4,
        "freeze": 22,
        "run_name": "Central60_HeadOnly",
        "description": "Freeze YOLOE-v8 layers 0-21; train only YOLOEDetect/RepRTA head",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=sorted(CONDITIONS), required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--eval-period", type=int, default=5)
    parser.add_argument("--wandb-project", default="fgovd_stanford_central_forgetting_ablation")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-run-id", required=True)
    parser.add_argument(
        "--postprocess-only",
        action="store_true",
        help="Reuse a completed training directory and run only external OVOD evaluation/W&B postprocessing.",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def run_checked(command: list[str], env: dict[str, str]) -> None:
    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, env=env, check=True)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_epoch(path: Path) -> int:
    match = re.fullmatch(r"epoch(\d+)\.pt", path.name)
    if match:
        return int(match.group(1)) + 1
    import torch

    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    epoch = int(payload.get("epoch", -1)) + 1
    if epoch < 1:
        raise ValueError(f"Cannot determine training epoch from {path}")
    return epoch


def load_training_rows(path: Path) -> dict[int, dict[str, float]]:
    rows: dict[int, dict[str, float]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for fallback, source in enumerate(csv.DictReader(handle), start=1):
            values: dict[str, float] = {}
            for raw_key, raw_value in source.items():
                if raw_key is None or raw_value is None or not raw_value.strip():
                    continue
                try:
                    values[raw_key.strip()] = float(raw_value)
                except ValueError:
                    continue
            epoch = int(values.get("epoch", fallback))
            rows[epoch] = values
    return rows


def harmonic2(left: float, right: float) -> float:
    if left <= 0.0 or right <= 0.0:
        return 0.0
    return 2.0 * left * right / (left + right)


def harmonic3(first: float, second: float, third: float) -> float:
    if first <= 0.0 or second <= 0.0 or third <= 0.0:
        return 0.0
    return 3.0 / (1.0 / first + 1.0 / second + 1.0 / third)


def eval_one(
    *, script: Path, repo: Path, checkpoint: Path, annotation: Path,
    images: Path, dataset: str, evaluator: str, output: Path,
    expected_classes: int, batch: int, imgsz: int, env: dict[str, str],
) -> dict[str, Any]:
    command = [
        sys.executable, str(script), "--repo-root", str(repo),
        "--checkpoint", str(checkpoint), "--ann", str(annotation),
        "--images-dir", str(images), "--dataset-name", dataset,
        "--evaluator", evaluator, "--output", str(output),
        "--device", "0", "--batch", str(batch), "--imgsz", str(imgsz),
        "--workers", "0",
    ]
    if expected_classes:
        command += ["--expected-classes", str(expected_classes)]
    run_checked(command, env)
    report = read_json(output)
    if "AP50" not in report.get("metrics", {}):
        raise RuntimeError(f"Invalid AP50 report: {output}")
    return report


def layer_number(name: str) -> int | None:
    match = re.search(r"(?:^|\.)model\.(\d+)\.", name)
    return int(match.group(1)) if match else None


def audit_frozen_layers(repo: Path, initial: Path, final: Path, freeze: int) -> dict[str, Any]:
    """Verify frozen layer tensors, including BN buffers, did not change."""
    if freeze == 0:
        return {"freeze": 0, "checked_tensors": 0, "changed_tensors": 0, "status": "not_applicable"}
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    from ultralytics import YOLOE

    before = YOLOE(str(initial), task="detect").model.state_dict()
    after = YOLOE(str(final), task="detect").model.state_dict()
    checked = 0
    changed: list[dict[str, Any]] = []
    for name, left in before.items():
        index = layer_number(name)
        if index is None or index >= freeze or name not in after:
            continue
        right = after[name]
        checked += 1
        left_cpu = left.detach().cpu()
        right_cpu = right.detach().cpu()
        if left_cpu.dtype.is_floating_point:
            left_cpu = left_cpu.to(right_cpu.dtype)
        same = left_cpu.shape == right_cpu.shape
        if same and left_cpu.dtype.is_floating_point:
            import torch

            same = bool(torch.allclose(left_cpu, right_cpu, rtol=1e-3, atol=1e-3))
        elif same:
            same = left_cpu.equal(right_cpu)
        if not same:
            max_abs = math.inf
            if left_cpu.shape == right_cpu.shape and left_cpu.dtype.is_floating_point:
                max_abs = float((left_cpu.float() - right_cpu.float()).abs().max())
            changed.append({"name": name, "max_abs_difference": max_abs})
    if checked == 0:
        raise RuntimeError("Freeze audit did not find any YOLOE layer tensors")
    if changed:
        raise RuntimeError(f"Freeze audit failed: {len(changed)}/{checked} frozen tensors changed")
    return {
        "freeze": freeze,
        "checked_tensors": checked,
        "changed_tensors": 0,
        "status": "pass",
    }


def main() -> int:
    args = parse_args()
    if args.epochs != 60 and not args.postprocess_only:
        raise ValueError("The central ablation protocol is fixed to exactly 60 epochs")
    if args.device != "0":
        raise ValueError("Central ablations must use exactly one allocated GPU: --device 0")
    if args.batch != 64:
        raise ValueError("The ablation protocol is fixed to global batch 64")
    if args.eval_period < 1 or args.epochs % args.eval_period:
        raise ValueError("eval-period must be a positive divisor of epochs")

    condition = CONDITIONS[args.condition]
    repo = Path(args.repo_root).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    initial = Path(args.checkpoint).expanduser().resolve()
    baseline_path = Path(args.baseline).expanduser().resolve()
    out = Path(args.out_root).expanduser().resolve()
    train_project = out / "train"
    train_name = args.condition
    train_dir = train_project / train_name
    weights_dir = train_dir / "weights"
    results_csv = train_dir / "results.csv"
    evaluation_dir = out / "periodic_evaluations"
    curve_csv = out / "central_forgetting_curve.csv"
    summary_path = out / "summary.json"
    checkpoint_dir = out / "selected_checkpoints"

    required = [
        repo, initial, baseline_path,
        data_root / "config/model189_central.yaml",
        data_root / "annotations/val.json",
        data_root / "images/train",
        Path(_research_os.path.expandvars('${DATA_ROOT}/coco/annotations/instances_val2017.json')),
        Path(_research_os.path.expandvars('${DATA_ROOT}/coco/val2017')),
        Path(_research_os.path.expandvars('${DATA_ROOT}/minilvis/annotations/lvis_v1_minival_inserted_image_name.json')),
        Path(_research_os.path.expandvars('${DATA_ROOT}/minilvis/val2017')),
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required input(s): " + ", ".join(missing))
    if train_dir.exists() and not args.postprocess_only:
        raise FileExistsError(f"Refusing to mix with an existing run: {train_dir}")
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("WANDB_MODE", "online")
    tmpdir = Path(env.get("TMPDIR", f"/tmp/{args.wandb_run_id}"))
    tmpdir.mkdir(parents=True, exist_ok=True)
    env["TMPDIR"] = str(tmpdir)
    env.setdefault("WANDB_DIR", str(tmpdir / "wandb"))
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    train_script = Path(__file__).with_name("train_prompt_preserving.py")
    evaluate_script = Path(__file__).with_name("evaluate_open_vocab.py")
    train_command = [
        sys.executable, str(train_script), "--repo-root", str(repo),
        "--checkpoint", str(initial), "--data", str(data_root / "config/model189_central.yaml"),
        "--mode", "central", "--project", str(train_project), "--name", train_name,
        "--epochs", str(args.epochs), "--batch", str(args.batch), "--nbs", str(args.batch),
        "--imgsz", str(args.imgsz), "--device", args.device, "--workers", str(args.workers),
        "--optimizer", "AdamW", "--lr0", str(condition["lr0"]), "--lrf", "0.01",
        "--weight-decay", "0.0005", "--warmup-epochs", "1.0", "--warmup-bias-lr", "0.1",
        "--close-mosaic", "5",
        "--freeze", str(condition["freeze"]), "--save-period", str(args.eval_period),
        "--val-interval", "1", "--no-plots", "--expected-classes", "189",
        "--text-model", "mobileclip:blt", "--embedding-cache-policy", "ensure",
        "--wandb-project", args.wandb_project, "--wandb-run-id", args.wandb_run_id,
        "--wandb-run-name", condition["run_name"],
        "--wandb-group", "stanford-car-central-single-factor-ablation",
        "--wandb-job-type", args.condition, "--wandb-mode", "online",
        "--no-trainer-wandb",
    ]
    if args.wandb_entity:
        train_command += ["--wandb-entity", args.wandb_entity]
    if args.postprocess_only:
        print(f"POSTPROCESS_ONLY: reusing {train_dir}", flush=True)
    else:
        run_checked(train_command, env)

    training = load_training_rows(results_csv)
    if len(training) != args.epochs:
        raise RuntimeError(f"Expected {args.epochs} rows in {results_csv}, found {len(training)}")
    best_file = weights_dir / "best.pt"
    last_file = weights_dir / "last.pt"
    if not best_file.is_file() or not last_file.is_file():
        raise FileNotFoundError("Training did not produce best.pt and last.pt")

    candidates: dict[int, Path] = {}
    for checkpoint in weights_dir.glob("epoch*.pt"):
        candidates[checkpoint_epoch(checkpoint)] = checkpoint
    # Ultralytics strips optimizer metadata from best.pt/last.pt after final
    # validation, which resets their embedded epoch to -1.  Infer the best
    # epoch from the same validation fitness series and map last.pt explicitly
    # to the requested final epoch instead of parsing the stripped files.
    fitness_key = "tp_metrics/mAP50-95(B)"
    best_epoch = max(training, key=lambda epoch: training[epoch].get(fitness_key, -math.inf))
    candidates.setdefault(best_epoch, best_file)
    candidates.setdefault(args.epochs, last_file)
    expected_periodic = set(range(args.eval_period, args.epochs + 1, args.eval_period))
    absent = sorted(expected_periodic.difference(candidates))
    if absent:
        if not args.postprocess_only:
            raise FileNotFoundError(f"Missing periodic checkpoints for epochs: {absent}")
        print(
            "POSTPROCESS_ONLY_WARNING: periodic checkpoints were removed by the failed job; "
            f"evaluating recoverable epochs {sorted(candidates)}; missing={absent}",
            flush=True,
        )

    baseline_reports = read_json(baseline_path)["e0"]["reports"]
    baseline_ap50 = {
        "model189": float(baseline_reports["stanford_model189"]["metrics"]["AP50"]),
        "coco": float(baseline_reports["coco_val"]["metrics"]["AP50"]),
        "minilvis": float(baseline_reports["minilvis_minival"]["metrics"]["AP50"]),
    }
    eval_specs = [
        ("model189", data_root / "annotations/val.json", data_root / "images/train", "coco", 32, 189),
        ("coco", Path(_research_os.path.expandvars('${DATA_ROOT}/coco/annotations/instances_val2017.json')), Path(_research_os.path.expandvars('${DATA_ROOT}/coco/val2017')), "coco", 32, 0),
        ("minilvis", Path(_research_os.path.expandvars('${DATA_ROOT}/minilvis/annotations/lvis_v1_minival_inserted_image_name.json')), Path(_research_os.path.expandvars('${DATA_ROOT}/minilvis/val2017')), "lvis", 4, 0),
    ]

    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError("wandb is required for the ablation record") from exc
    run = wandb.init(
        project=args.wandb_project, entity=args.wandb_entity, id=args.wandb_run_id,
        resume="allow", name=condition["run_name"],
        group="stanford-car-central-single-factor-ablation", job_type=args.condition,
        config={
            "condition": args.condition,
            "single_changed_factor": "lr0" if args.condition == "low_lr_1e5" else "trainable_scope",
            "description": condition["description"],
            "model": "YOLOE-v8l-seg-det", "prompt_mode": "text",
            "prompt_preserving": True, "epochs": args.epochs, "global_batch": args.batch,
            "gpus": 1, "device": args.device, "optimizer": "AdamW",
            "lr0": condition["lr0"], "lrf": 0.01, "weight_decay": 0.0005,
            "warmup_epochs": 1.0, "warmup_bias_lr": 0.1,
            "freeze_first_n_layers": condition["freeze"], "eval_period": args.eval_period,
        },
    )
    run.define_metric("epoch")
    for namespace in ("central/train", "central/model189", "central/coco", "central/minilvis", "central/harmonic", "central/retention"):
        run.define_metric(f"{namespace}/*", step_metric="epoch")

    run.log({
        "epoch": 0,
        "central/model189/AP50": baseline_ap50["model189"],
        "central/coco/AP50": baseline_ap50["coco"],
        "central/minilvis/AP50": baseline_ap50["minilvis"],
        "central/harmonic/model189_coco_AP50": harmonic2(baseline_ap50["model189"], baseline_ap50["coco"]),
        "central/harmonic/model189_minilvis_AP50": harmonic2(baseline_ap50["model189"], baseline_ap50["minilvis"]),
        "central/harmonic/all_AP50": harmonic3(baseline_ap50["model189"], baseline_ap50["coco"], baseline_ap50["minilvis"]),
        "central/retention/coco_AP50_ratio": 1.0,
        "central/retention/minilvis_AP50_ratio": 1.0,
    })
    for epoch in sorted(training):
        row = training[epoch]
        payload: dict[str, float] = {"epoch": float(epoch)}
        for source, target in (
            ("train/box", "central/train/box"),
            ("train/cls", "central/train/cls"),
            ("train/dfl", "central/train/dfl"),
            ("lr/pg0", "central/train/lr_pg0"),
            ("lr/pg1", "central/train/lr_pg1"),
            ("lr/pg2", "central/train/lr_pg2"),
        ):
            if source in row:
                payload[target] = row[source]
        run.log(payload)

    curve_rows: list[dict[str, Any]] = []
    selected_sources: dict[int, Path] = {}
    try:
        for epoch in sorted(candidates):
            checkpoint = candidates[epoch]
            epoch_dir = evaluation_dir / f"epoch_{epoch:03d}"
            reports: dict[str, Any] = {}
            for name, ann, images, evaluator, batch, expected in eval_specs:
                output = epoch_dir / f"{name}.json"
                reports[name] = eval_one(
                    script=evaluate_script, repo=repo, checkpoint=checkpoint,
                    annotation=ann, images=images, dataset=name, evaluator=evaluator,
                    output=output, expected_classes=expected, batch=batch,
                    imgsz=args.imgsz, env=env,
                )
            model_ap50 = float(reports["model189"]["metrics"]["AP50"])
            coco_ap50 = float(reports["coco"]["metrics"]["AP50"])
            minilvis_ap50 = float(reports["minilvis"]["metrics"]["AP50"])
            h_coco = harmonic2(model_ap50, coco_ap50)
            h_minilvis = harmonic2(model_ap50, minilvis_ap50)
            h_all = harmonic3(model_ap50, coco_ap50, minilvis_ap50)
            row = {
                "epoch": epoch,
                "checkpoint_sha256": file_sha256(checkpoint),
                "model189_AP": reports["model189"]["metrics"].get("AP"),
                "model189_AP50": model_ap50,
                "model189_AP75": reports["model189"]["metrics"].get("AP75"),
                "coco_AP": reports["coco"]["metrics"].get("AP"),
                "coco_AP50": coco_ap50,
                "coco_AP75": reports["coco"]["metrics"].get("AP75"),
                "minilvis_AP": reports["minilvis"]["metrics"].get("AP"),
                "minilvis_AP50": minilvis_ap50,
                "minilvis_AP75": reports["minilvis"]["metrics"].get("AP75"),
                "H_model189_coco_AP50": h_coco,
                "H_model189_minilvis_AP50": h_minilvis,
                "H_all_AP50": h_all,
                "coco_retention_ratio": coco_ap50 / baseline_ap50["coco"],
                "minilvis_retention_ratio": minilvis_ap50 / baseline_ap50["minilvis"],
            }
            curve_rows.append(row)
            selected_sources[epoch] = checkpoint
            run.log({
                "epoch": epoch,
                "central/model189/AP": row["model189_AP"],
                "central/model189/AP50": model_ap50,
                "central/model189/AP75": row["model189_AP75"],
                "central/coco/AP": row["coco_AP"],
                "central/coco/AP50": coco_ap50,
                "central/coco/AP75": row["coco_AP75"],
                "central/minilvis/AP": row["minilvis_AP"],
                "central/minilvis/AP50": minilvis_ap50,
                "central/minilvis/AP75": row["minilvis_AP75"],
                "central/harmonic/model189_coco_AP50": h_coco,
                "central/harmonic/model189_minilvis_AP50": h_minilvis,
                "central/harmonic/all_AP50": h_all,
                "central/retention/coco_AP50_ratio": row["coco_retention_ratio"],
                "central/retention/minilvis_AP50_ratio": row["minilvis_retention_ratio"],
            })
            print(f"Evaluated epoch {epoch}: Model189={model_ap50:.6f}, COCO={coco_ap50:.6f}, miniLVIS={minilvis_ap50:.6f}, H_all={h_all:.6f}", flush=True)

        best_harmonic = max(curve_rows, key=lambda row: float(row["H_all_AP50"]))
        best_model189 = max(curve_rows, key=lambda row: float(row["model189_AP50"]))
        final_checkpoint = checkpoint_dir / f"final_epoch{args.epochs}.pt"
        best_harmonic_checkpoint = checkpoint_dir / "best_harmonic.pt"
        best_model189_checkpoint = checkpoint_dir / "best_model189.pt"
        shutil.copy2(last_file, final_checkpoint)
        shutil.copy2(selected_sources[int(best_harmonic["epoch"])], best_harmonic_checkpoint)
        shutil.copy2(selected_sources[int(best_model189["epoch"])], best_model189_checkpoint)

        freeze_audit = audit_frozen_layers(
            repo, initial, final_checkpoint, int(condition["freeze"])
        )
        write_json(out / "freeze_audit.json", freeze_audit)

        with curve_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(curve_rows[0]))
            writer.writeheader()
            writer.writerows(curve_rows)

        summary = {
            "experiment": args.condition,
            "description": condition["description"],
            "single_changed_factor": "lr0" if args.condition == "low_lr_1e5" else "trainable_scope",
            "configuration": {
                "model": "YOLOE-v8l-seg-det", "prompt_mode": "text",
                "epochs": args.epochs, "batch": args.batch, "gpus": 1,
                "optimizer": "AdamW", "lr0": condition["lr0"], "lrf": 0.01,
                "weight_decay": 0.0005, "freeze_first_n_layers": condition["freeze"],
                "evaluation_period": args.eval_period,
                "postprocess_only": args.postprocess_only,
                "evaluated_epochs": sorted(candidates),
                "missing_periodic_epochs": absent,
            },
            "zero_shot_AP50": baseline_ap50,
            "best_harmonic": best_harmonic,
            "best_model189": best_model189,
            "selected_checkpoints": {
                "best_harmonic": str(best_harmonic_checkpoint),
                "best_model189": str(best_model189_checkpoint),
                f"final_epoch{args.epochs}": str(final_checkpoint),
            },
            "freeze_audit": freeze_audit,
            "curve_csv": str(curve_csv),
        }
        write_json(summary_path, summary)
        run.summary["best_harmonic_epoch"] = int(best_harmonic["epoch"])
        run.summary["best_harmonic_all_AP50"] = float(best_harmonic["H_all_AP50"])
        run.summary["best_harmonic_model189_AP50"] = float(best_harmonic["model189_AP50"])
        run.summary["best_harmonic_coco_AP50"] = float(best_harmonic["coco_AP50"])
        run.summary["best_harmonic_minilvis_AP50"] = float(best_harmonic["minilvis_AP50"])
        run.summary["best_model189_epoch"] = int(best_model189["epoch"])
        run.summary["freeze_audit_status"] = freeze_audit["status"]
        artifact = wandb.Artifact(f"{args.wandb_run_id}-compact-results", type="training-results")
        artifact.add_file(str(curve_csv), name="central_forgetting_curve.csv")
        artifact.add_file(str(results_csv), name="ultralytics_results.csv")
        artifact.add_file(str(summary_path), name="summary.json")
        artifact.add_file(str(out / "freeze_audit.json"), name="freeze_audit.json")
        run.log_artifact(artifact)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    finally:
        run.finish()
        shutil.rmtree(weights_dir, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
