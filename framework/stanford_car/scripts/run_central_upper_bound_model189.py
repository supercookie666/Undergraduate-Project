#!/usr/bin/env python3
"""Train and evaluate the 100-epoch prompt-preserving central upper bound."""

from __future__ import annotations
import os as _research_os  # Publication: configurable private paths.

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--baseline", required=True, help="Existing E0/E1 central_summary.json")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="0,1,2,3")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--wandb-project", default="fgovd_stanford_central_upper_bound")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-run-id", default="stanford_model189_prompt_preserving_100ep")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def run_checked(command: list[str], env: dict[str, str] | None = None) -> None:
    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, env=env, check=True)


def one_gpu_step(command: list[str]) -> list[str]:
    if not os.environ.get("SLURM_JOB_ID"):
        return command
    return [
        "srun", "--exclusive", "--exact", "--nodes=1", "--ntasks=1",
        "--gres=gpu:1", "--cpus-per-task=12", "--mem=64G", *command,
    ]


def run_parallel_retry(commands: list[list[str]], env: dict[str, str], attempts: int = 3) -> None:
    pending = list(commands)
    for attempt in range(1, attempts + 1):
        processes = [(command, subprocess.Popen(command, env=env)) for command in pending]
        failed = [command for command, process in processes if process.wait() != 0]
        if not failed:
            return
        if attempt == attempts:
            raise RuntimeError(f"parallel evaluation failed after {attempts} attempts: {len(failed)} command(s)")
        print(f"WARNING: retrying {len(failed)} failed evaluation step(s), attempt {attempt + 1}/{attempts}", flush=True)
        pending = failed
        time.sleep(15 * attempt)


def count_csv_rows(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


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


def epoch_number(path: Path) -> int:
    match = re.fullmatch(r"epoch(\d+)\.pt", path.name)
    if not match:
        raise ValueError(f"Unexpected epoch checkpoint name: {path.name}")
    return int(match.group(1)) + 1


def eval_command(
    *, script: Path, repo: Path, checkpoint: Path, annotation: Path,
    images: Path, dataset: str, evaluator: str, output: Path,
    expected_classes: int = 0, batch: int = 16, imgsz: int = 640,
) -> list[str]:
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
    return one_gpu_step(command)


def main() -> int:
    args = parse_args()
    if args.epochs != 100:
        raise ValueError("This upper-bound protocol is fixed to exactly 100 epochs")
    if args.batch < 1 or args.workers < 0:
        raise ValueError("batch must be positive and workers non-negative")

    repo = Path(args.repo_root).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    initial = Path(args.checkpoint).expanduser().resolve()
    baseline_path = Path(args.baseline).expanduser().resolve()
    out = Path(args.out_root).expanduser().resolve()
    train_project = out / "train"
    train_dir = train_project / "model189_100ep"
    weights_dir = train_dir / "weights"
    results_csv = train_dir / "results.csv"
    per_epoch_dir = out / "per_epoch_model189"
    curves_csv = out / "model189_epoch_metrics.csv"
    summary_path = out / "central_upper_bound_summary.json"
    final_checkpoint = out / "model189_central_100ep_final.pt"
    best_checkpoint = out / "model189_central_100ep_best_custom.pt"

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
    out.mkdir(parents=True, exist_ok=True)
    per_epoch_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["TMPDIR"] = os.environ.get("TMPDIR", "/tmp/stanford_car_central100")
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    train_script = Path(__file__).with_name("train_prompt_preserving.py")
    evaluate_script = Path(__file__).with_name("evaluate_open_vocab.py")

    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError("wandb is required for the upper-bound record") from exc
    baseline = read_json(baseline_path)["e0"]["reports"]
    run = wandb.init(
        project=args.wandb_project, entity=args.wandb_entity, id=args.wandb_run_id,
        resume="allow", name="Central100_Model189_PromptPreserving",
        group="stanford-car-model189-upper-bound", job_type="central-upper-bound",
        config={
            "model": "YOLOE-v8l-seg-det", "backbone_family": "YOLOv8-L",
            "prompt_mode": "text", "text_encoder": "MobileCLIP-BLT",
            "prompt_preserving": True, "dataset": "Stanford Cars Model-189",
            "epochs": args.epochs, "global_batch": args.batch, "gpus": args.device,
            "optimizer": "AdamW", "lr0": 1e-4, "lrf": 0.01,
        },
    )
    run.define_metric("epoch")
    run.define_metric("central/model189/*", step_metric="epoch")
    run.define_metric("central/train/*", step_metric="epoch")
    e0_model = baseline["stanford_model189"]["metrics"]
    run.log({
        "epoch": 0,
        "central/model189/AP": float(e0_model["AP"]),
        "central/model189/AP50": float(e0_model["AP50"]),
        "central/model189/AP75": float(e0_model["AP75"]),
        "central/model189/AR100": float(e0_model["AR_100"]),
        "progress/training_started": 1,
    })

    completed_training = count_csv_rows(results_csv) == args.epochs and (weights_dir / "last.pt").is_file()
    if not completed_training:
        if train_dir.exists():
            raise RuntimeError(
                f"Incomplete existing training directory: {train_dir}. "
                "Move/remove it before submitting a clean 100-epoch upper-bound run."
            )
        train_command = [
            sys.executable, str(train_script), "--repo-root", str(repo),
            "--checkpoint", str(initial), "--data", str(data_root / "config/model189_central.yaml"),
            "--mode", "central", "--project", str(train_project), "--name", "model189_100ep",
            "--epochs", str(args.epochs), "--batch", str(args.batch), "--nbs", str(args.batch),
            "--imgsz", str(args.imgsz), "--device", args.device, "--workers", str(args.workers),
            "--optimizer", "AdamW", "--lr0", "0.0001", "--lrf", "0.01",
            "--weight-decay", "0.0005", "--warmup-epochs", "1.0", "--close-mosaic", "5",
            "--save-period", "1", "--val-interval", "1", "--no-plots",
            "--expected-classes", "189", "--text-model", "mobileclip:blt",
            "--embedding-cache-policy", "ensure", "--wandb-project", args.wandb_project,
            "--wandb-run-id", args.wandb_run_id, "--wandb-run-name", "Central100_Model189_PromptPreserving",
            "--wandb-group", "stanford-car-model189-upper-bound", "--wandb-job-type", "central-upper-bound",
            "--wandb-mode", "disabled", "--no-wandb-required", "--no-trainer-wandb",
        ]
        run_checked(train_command, env)
    if count_csv_rows(results_csv) != args.epochs:
        raise RuntimeError(f"Expected {args.epochs} training rows in {results_csv}")
    training = load_training_rows(results_csv)

    def log_epoch(epoch: int, report: dict[str, Any]) -> None:
        metrics = report["metrics"]
        train = training[epoch]
        run.log({
            "epoch": epoch,
            "central/model189/AP": float(metrics["AP"]),
            "central/model189/AP50": float(metrics["AP50"]),
            "central/model189/AP75": float(metrics["AP75"]),
            "central/model189/AR100": float(metrics["AR_100"]),
            "central/train/box": float(train["train/box"]),
            "central/train/cls": float(train["train/cls"]),
            "central/train/dfl": float(train["train/dfl"]),
            "central/train/lr_pg0": float(train["lr/pg0"]),
        })

    epoch_checkpoints = {epoch_number(path): path for path in weights_dir.glob("epoch*.pt")}
    existing_reports = {int(path.stem.split("_")[-1]): path for path in per_epoch_dir.glob("epoch_*.json")}
    missing_epochs = [epoch for epoch in range(1, args.epochs + 1) if epoch not in existing_reports]
    unavailable = [epoch for epoch in missing_epochs if epoch not in epoch_checkpoints]
    if unavailable:
        raise FileNotFoundError(f"Missing epoch checkpoints/reports for epochs: {unavailable}")

    for epoch in sorted(existing_reports):
        log_epoch(epoch, read_json(existing_reports[epoch]))

    annotation = data_root / "annotations/val.json"
    images = data_root / "images/train"
    for start in range(0, len(missing_epochs), 4):
        group = missing_epochs[start : start + 4]
        commands = []
        for epoch in group:
            output = per_epoch_dir / f"epoch_{epoch:03d}.json"
            commands.append(eval_command(
                script=evaluate_script, repo=repo, checkpoint=epoch_checkpoints[epoch],
                annotation=annotation, images=images, dataset="stanford_model189",
                evaluator="coco", output=output, expected_classes=189,
                batch=16, imgsz=args.imgsz,
            ))
        run_parallel_retry(commands, env)
        for epoch in group:
            report_path = per_epoch_dir / f"epoch_{epoch:03d}.json"
            report = read_json(report_path)
            if "AP50" not in report.get("metrics", {}):
                raise RuntimeError(f"Invalid evaluation report: {report_path}")
            score = float(report["metrics"]["AP50"])
            previous_best = -1.0
            if best_checkpoint.is_file() and (out / "best_custom.json").is_file():
                previous_best = float(read_json(out / "best_custom.json")["metrics"]["AP50"])
            if score > previous_best:
                shutil.copy2(epoch_checkpoints[epoch], best_checkpoint)
                write_json(out / "best_custom.json", {"epoch": epoch, **report})
            log_epoch(epoch, report)
            epoch_checkpoints[epoch].unlink(missing_ok=True)
        print(f"Evaluated Model189 epochs {group[0]}-{group[-1]} and removed temporary checkpoints", flush=True)

    reports = {epoch: read_json(per_epoch_dir / f"epoch_{epoch:03d}.json") for epoch in range(1, args.epochs + 1)}
    best_epoch = max(reports, key=lambda epoch: float(reports[epoch]["metrics"]["AP50"]))
    best_model_report = reports[best_epoch]
    if not best_checkpoint.is_file():
        raise FileNotFoundError(best_checkpoint)
    shutil.copy2(weights_dir / "last.pt", final_checkpoint)

    with curves_csv.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "epoch", "AP", "AP50", "AP75", "AR_100",
            "train_box", "train_cls", "train_dfl", "lr_pg0", "lr_pg1", "lr_pg2",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            metrics = reports[epoch]["metrics"]
            train = training[epoch]
            writer.writerow({
                "epoch": epoch,
                "AP": metrics.get("AP"), "AP50": metrics.get("AP50"),
                "AP75": metrics.get("AP75"), "AR_100": metrics.get("AR_100"),
                "train_box": train.get("train/box"), "train_cls": train.get("train/cls"),
                "train_dfl": train.get("train/dfl"), "lr_pg0": train.get("lr/pg0"),
                "lr_pg1": train.get("lr/pg1"), "lr_pg2": train.get("lr/pg2"),
            })

    general_specs = [
        ("coco_val", Path(_research_os.path.expandvars('${DATA_ROOT}/coco/annotations/instances_val2017.json')), Path(_research_os.path.expandvars('${DATA_ROOT}/coco/val2017')), "coco", 16),
        ("minilvis_minival", Path(_research_os.path.expandvars('${DATA_ROOT}/minilvis/annotations/lvis_v1_minival_inserted_image_name.json')), Path(_research_os.path.expandvars('${DATA_ROOT}/minilvis/val2017')), "lvis", 4),
    ]
    general_commands = []
    for name, ann, image_dir, evaluator, batch in general_specs:
        general_commands.append(eval_command(
            script=evaluate_script, repo=repo, checkpoint=best_checkpoint,
            annotation=ann, images=image_dir, dataset=name, evaluator=evaluator,
            output=out / f"best_{name}.json", batch=batch, imgsz=args.imgsz,
        ))
    run_parallel_retry(general_commands, env)
    general_reports = {name: read_json(out / f"best_{name}.json") for name, *_ in general_specs}

    run.summary["best_epoch"] = best_epoch
    run.summary["best_model189_AP50"] = float(best_model_report["metrics"]["AP50"])
    run.summary["adaptation/model189_AP50_gain"] = float(best_model_report["metrics"]["AP50"] - e0_model["AP50"])
    for name in ("coco_val", "minilvis_minival"):
        value = float(general_reports[name]["metrics"]["AP50"])
        run.summary[f"best/{name}_AP50"] = value
        run.summary[f"forgetting/{name}_AP50_drop"] = float(baseline[name]["metrics"]["AP50"] - value)
    artifact = wandb.Artifact("stanford-model189-central100-curves", type="training-results")
    artifact.add_file(str(curves_csv), name="model189_epoch_metrics.csv")
    artifact.add_file(str(results_csv), name="ultralytics_results.csv")
    run.log_artifact(artifact)

    summary = {
        "experiment": "Central upper bound: prompt-preserving YOLOE-v8l on Stanford Cars Model-189",
        "epochs": args.epochs, "global_batch": args.batch, "best_epoch": best_epoch,
        "best_model189": best_model_report, "best_generalization": general_reports,
        "best_checkpoint": str(best_checkpoint), "final_checkpoint": str(final_checkpoint),
        "epoch_metrics_csv": str(curves_csv),
    }
    write_json(summary_path, summary)
    run.summary["summary_json"] = str(summary_path)
    run.summary["best_checkpoint"] = str(best_checkpoint)
    run.finish()

    shutil.rmtree(weights_dir, ignore_errors=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
