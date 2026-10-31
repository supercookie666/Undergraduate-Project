#!/usr/bin/env python3
"""Run Fed-OSP: four IID Cars clients, five rounds x twenty local epochs."""

from __future__ import annotations
import os as _research_os  # Publication: configurable private paths.

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--nbs", type=int, default=16)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lr0", type=float, default=1e-4)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--warmup-epochs", type=float, default=1.0)
    parser.add_argument("--semantic-batch", type=int, default=2)
    parser.add_argument("--max-points-per-level", type=int, default=1024)
    parser.add_argument("--balance-ratio", type=float, default=0.5)
    parser.add_argument("--lambda-min", type=float, default=0.01)
    parser.add_argument("--lambda-max", type=float, default=100.0)
    parser.add_argument("--cars-upper-ap50", type=float, default=0.75669)
    parser.add_argument("--wandb-project", required=True)
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-run-id", required=True)
    parser.add_argument("--wandb-run-name", required=True)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def one_gpu_step(command: list[str]) -> list[str]:
    if not os.environ.get("SLURM_JOB_ID"):
        return command
    return [
        "srun", "--exclusive", "--exact", "--nodes=1", "--ntasks=1",
        "--gres=gpu:1", "--cpus-per-task=12", "--mem=64G", *command,
    ]


def run_parallel(commands: list[list[str]], environments: list[dict[str, str]]) -> None:
    processes = [
        subprocess.Popen(command, env=environment)
        for command, environment in zip(commands, environments)
    ]
    codes = [process.wait() for process in processes]
    if any(code != 0 for code in codes):
        raise RuntimeError(f"Parallel steps failed: exit codes={codes}")


def run_checked(command: list[str], environment: dict[str, str]) -> None:
    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, env=environment, check=True)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def stage_checkpoint(source: Path, destination: Path) -> Path:
    staged = destination.with_name(f".{destination.name}.staged")
    staged.unlink(missing_ok=True)
    shutil.copy2(source, staged)
    if sha256_file(staged) != sha256_file(source):
        staged.unlink(missing_ok=True)
        raise OSError("Checkpoint copy verification failed")
    return staged


def last_csv_row(path: Path) -> dict[str, float]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    values: dict[str, float] = {}
    if rows:
        for key, raw in rows[-1].items():
            try:
                values[key.strip()] = float(raw) if raw is not None else 0.0
            except ValueError:
                pass
    return values


def ap50(report: dict[str, Any]) -> float:
    return float(report["metrics"]["AP50"])


def harmonic3(a: float, b: float, c: float) -> float:
    return 0.0 if min(a, b, c) <= 0 else 3.0 / (1.0 / a + 1.0 / b + 1.0 / c)


def main() -> int:
    args = parse_args()
    if (args.rounds, args.local_epochs) != (5, 20):
        raise ValueError("Comparable protocol is fixed to 5 rounds x 20 local epochs")
    if (args.batch, args.nbs) != (16, 16):
        raise ValueError("Protocol requires batch=nbs=16 per client")
    repo = Path(args.repo_root).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    initial = Path(args.checkpoint).expanduser().resolve()
    baseline_path = Path(args.baseline).expanduser().resolve()
    out = Path(args.out_root).expanduser().resolve()
    for path in (repo, data_root):
        if not path.is_dir():
            raise FileNotFoundError(path)
    for path in (initial, baseline_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    for client in range(4):
        for path in (
            data_root / f"config/model189_client_{client}_isolated.yaml",
            data_root / f"manifests/client_{client}_train.txt",
        ):
            if not path.is_file():
                raise FileNotFoundError(path)

    eval_specs = (
        (
            "stanford_model189", data_root / "annotations/val.json",
            data_root / "images/train", "coco", 0, 16, 189,
        ),
        (
            "coco_val", Path(_research_os.path.expandvars('${DATA_ROOT}/coco/annotations/instances_val2017.json')),
            Path(_research_os.path.expandvars('${DATA_ROOT}/coco/val2017')), "coco", 1, 16, 0,
        ),
        (
            "minilvis_minival",
            Path(_research_os.path.expandvars('${DATA_ROOT}/minilvis/annotations/lvis_v1_minival_inserted_image_name.json')),
            Path(_research_os.path.expandvars('${DATA_ROOT}/minilvis/val2017')), "lvis", 2, 4, 0,
        ),
    )
    for _, ann, images, *_ in eval_specs:
        if not ann.is_file() or not images.is_dir():
            raise FileNotFoundError(f"Missing evaluation input: {ann}, {images}")
    baseline_reports = read_json(baseline_path)["e0"]["reports"]
    baseline_scores = {
        name: ap50(baseline_reports[name])
        for name in ("stanford_model189", "coco_val", "minilvis_minival")
    }
    if args.cars_upper_ap50 <= baseline_scores["stanford_model189"]:
        raise ValueError("Cars upper bound must exceed zero-shot Cars AP50")

    out.mkdir(parents=True, exist_ok=True)
    global_path = out / "global.pt"
    history_path = out / "fl_metrics.jsonl"
    if not args.resume or not global_path.is_file():
        shutil.copy2(initial, global_path)
        history_path.unlink(missing_ok=True)
    history = (
        [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line]
        if args.resume and history_path.is_file()
        else []
    )
    start_round = int(history[-1]["round"]) + 1 if history else 1
    best_score = max(
        (float(item["logged"]["harmonic/normalized_AP50"]) for item in history), default=-1.0
    )
    best_path = out / "fed_osp_best_harmonic.pt"

    environment = os.environ.copy()
    environment.setdefault("WANDB_MODE", "online")
    temp_root = Path(environment.get("TMPDIR", f"/tmp/fed_osp_{os.getpid()}"))
    scratch = temp_root / "fed_osp_rounds"
    scratch.mkdir(parents=True, exist_ok=True)
    train_script = Path(__file__).with_name("train_fed_osp.py")
    aggregate_script = Path(__file__).with_name("strict_fedavg_osp.py")
    eval_script = Path(__file__).with_name("evaluate_open_vocab.py")

    import wandb

    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        id=args.wandb_run_id,
        resume="allow",
        name=args.wandb_run_name,
        group="stanford-car-single-checkpoint-retention",
        job_type="fed-osp",
        config={
            "method": "Fed-OSP",
            "model": "ordinary unfused YOLOE-v8l-seg-det",
            "prompt_mode": "text",
            "clients": 4,
            "condition": "IID",
            "rounds": 5,
            "local_epochs": 20,
            "total_local_epochs": 100,
            "aggregation": "strict sample-weighted FedAvg",
            "batch_per_client": 16,
            "teacher": "frozen original YOLOE, local-training only",
            "training_data": "Stanford Cars only",
            "COCO_or_LVIS_used_for_training": False,
            "semantic_preservation": "orthogonal complement of Cars-189 text span",
            "balance_ratio": args.balance_ratio,
            "semantic_batch": args.semantic_batch,
            "protected_parameters": "RepRTA + cv2 box + cv4 calibration + DFL",
            "final_inference_models": 1,
            "router": False,
        },
    )
    run.define_metric("round")
    run.define_metric("global_epoch")
    for namespace in (
        "eval", "adaptation", "retention", "forgetting", "harmonic", "schedule",
        "client_1", "client_2", "client_3", "client_4",
    ):
        run.define_metric(f"{namespace}/*", step_metric="global_epoch")
    if not history:
        run.log(
            {
                "round": 0.0,
                "global_epoch": 0.0,
                "eval/stanford_model189/AP50": baseline_scores["stanford_model189"],
                "eval/coco_val/AP50": baseline_scores["coco_val"],
                "eval/minilvis_minival/AP50": baseline_scores["minilvis_minival"],
                "adaptation/model189_AP50_gain": 0.0,
                "adaptation/cars_progress": 0.0,
                "retention/coco_AP50_ratio": 1.0,
                "retention/minilvis_AP50_ratio": 1.0,
                "forgetting/coco_val_AP50_drop": 0.0,
                "forgetting/minilvis_minival_AP50_drop": 0.0,
                "harmonic/normalized_AP50": 0.0,
            },
            step=0,
        )

    try:
        for rnd in range(start_round, args.rounds + 1):
            round_dir = scratch / f"round_{rnd:03d}"
            shutil.rmtree(round_dir, ignore_errors=True)
            round_dir.mkdir(parents=True)
            global_epoch_start = (rnd - 1) * args.local_epochs
            total_epochs = args.rounds * args.local_epochs
            schedule = lambda epoch: max(1.0 - epoch / total_epochs, 0.0) * (1.0 - args.lrf) + args.lrf
            start_factor = schedule(global_epoch_start)
            round_lr0 = args.lr0 * start_factor
            desired_last = schedule(global_epoch_start + args.local_epochs - 1) / start_factor
            round_lrf = (args.local_epochs * desired_last - 1.0) / (args.local_epochs - 1.0)
            warmup = args.warmup_epochs if rnd == 1 else 0.0
            global_close_epoch = total_epochs - 5
            if global_epoch_start >= global_close_epoch:
                close_mosaic = args.local_epochs
            elif global_epoch_start + args.local_epochs > global_close_epoch:
                close_mosaic = global_epoch_start + args.local_epochs - global_close_epoch
            else:
                close_mosaic = 0

            commands: list[list[str]] = []
            environments: list[dict[str, str]] = []
            records: list[dict[str, Any]] = []
            for index in range(4):
                client_id = index + 1
                client_dir = round_dir / f"client_{client_id}"
                command = [
                    sys.executable, str(train_script),
                    "--repo-root", str(repo), "--checkpoint", str(global_path),
                    "--teacher-checkpoint", str(initial),
                    "--data", str(data_root / f"config/model189_client_{index}_isolated.yaml"),
                    "--project", str(client_dir), "--name", "local",
                    "--client-id", str(client_id), "--epochs", str(args.local_epochs),
                    "--batch", str(args.batch), "--nbs", str(args.nbs),
                    "--imgsz", str(args.imgsz), "--device", "0", "--workers", str(args.workers),
                    "--lr0", str(round_lr0), "--lrf", str(round_lrf),
                    "--warmup-epochs", str(warmup), "--close-mosaic", str(close_mosaic),
                    "--semantic-batch", str(args.semantic_batch),
                    "--max-points-per-level", str(args.max_points_per_level),
                    "--balance-ratio", str(args.balance_ratio),
                    "--lambda-min", str(args.lambda_min), "--lambda-max", str(args.lambda_max),
                    "--seed", str(1000 * rnd + index),
                ]
                client_environment = environment.copy()
                client_environment["TMPDIR"] = str(round_dir / f"tmp_client_{client_id}")
                client_environment["YOLO_CONFIG_DIR"] = str(round_dir / f"ultralytics_client_{client_id}")
                Path(client_environment["TMPDIR"]).mkdir(parents=True, exist_ok=True)
                Path(client_environment["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
                client_environment["RANK"] = "-1"
                commands.append(one_gpu_step(command))
                environments.append(client_environment)
                manifest = data_root / f"manifests/client_{index}_train.txt"
                records.append(
                    {
                        "client_id": client_id,
                        "checkpoint": str(client_dir / "local/weights/last.pt"),
                        "sample_count": sum(1 for line in manifest.open(encoding="utf-8") if line.strip()),
                        "training_csv": str(client_dir / "local/results.csv"),
                        "aux_csv": str(client_dir / "local/osp_aux.csv"),
                    }
                )
            print(f"Round {rnd}: launching four Cars-only Fed-OSP clients", flush=True)
            run_parallel(commands, environments)
            if any(not Path(record["checkpoint"]).is_file() for record in records):
                raise FileNotFoundError("One or more Fed-OSP client checkpoints are missing")
            client_manifest = round_dir / "clients.json"
            write_json(client_manifest, {"round": rnd, "clients": records})
            pending = round_dir / "global_pending.pt"
            run_checked(
                [
                    sys.executable, str(aggregate_script), "--repo-root", str(repo),
                    "--template", str(global_path), "--client-manifest", str(client_manifest),
                    "--output", str(pending), "--metrics-out", str(round_dir / "fedavg.json"),
                    "--round", str(rnd), "--local-epochs", str(args.local_epochs),
                ],
                environment,
            )

            eval_commands: list[list[str]] = []
            eval_environments: list[dict[str, str]] = []
            eval_outputs: list[Path] = []
            for name, ann, images, evaluator, _gpu, batch, expected in eval_specs:
                output = round_dir / f"{name}.json"
                command = [
                    sys.executable, str(eval_script), "--repo-root", str(repo),
                    "--checkpoint", str(pending), "--ann", str(ann),
                    "--images-dir", str(images), "--dataset-name", name,
                    "--evaluator", evaluator, "--output", str(output), "--device", "0",
                    "--batch", str(batch), "--imgsz", str(args.imgsz), "--workers", "0",
                ]
                if expected:
                    command += ["--expected-classes", str(expected)]
                eval_environment = environment.copy()
                eval_environment["TMPDIR"] = str(round_dir / f"tmp_eval_{name}")
                eval_environment["YOLO_CONFIG_DIR"] = str(round_dir / f"ultralytics_eval_{name}")
                Path(eval_environment["TMPDIR"]).mkdir(parents=True, exist_ok=True)
                Path(eval_environment["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
                eval_commands.append(one_gpu_step(command))
                eval_environments.append(eval_environment)
                eval_outputs.append(output)
            run_parallel(eval_commands, eval_environments)
            reports = {spec[0]: read_json(path) for spec, path in zip(eval_specs, eval_outputs)}
            cars = ap50(reports["stanford_model189"])
            coco = ap50(reports["coco_val"])
            lvis = ap50(reports["minilvis_minival"])
            cars_progress = max(
                0.0,
                min(
                    1.0,
                    (cars - baseline_scores["stanford_model189"])
                    / (args.cars_upper_ap50 - baseline_scores["stanford_model189"]),
                ),
            )
            coco_retention = max(0.0, min(1.0, coco / baseline_scores["coco_val"]))
            lvis_retention = max(0.0, min(1.0, lvis / baseline_scores["minilvis_minival"]))
            normalized_h = harmonic3(cars_progress, coco_retention, lvis_retention)
            row: dict[str, float] = {
                "round": float(rnd), "global_epoch": float(rnd * args.local_epochs),
                "schedule/lr0": float(round_lr0), "schedule/local_lrf": float(round_lrf),
                "schedule/warmup_epochs": float(warmup),
                "eval/stanford_model189/AP50": cars, "eval/coco_val/AP50": coco,
                "eval/minilvis_minival/AP50": lvis,
                "adaptation/model189_AP50_gain": cars - baseline_scores["stanford_model189"],
                "adaptation/cars_progress": cars_progress,
                "forgetting/coco_val_AP50_drop": baseline_scores["coco_val"] - coco,
                "forgetting/minilvis_minival_AP50_drop": baseline_scores["minilvis_minival"] - lvis,
                "retention/coco_AP50_ratio": coco_retention,
                "retention/minilvis_AP50_ratio": lvis_retention,
                "harmonic/raw_AP50": harmonic3(cars, coco, lvis),
                "harmonic/normalized_AP50": normalized_h,
            }
            for name, report in reports.items():
                if "AP" in report.get("metrics", {}):
                    row[f"eval/{name}/AP"] = float(report["metrics"]["AP"])
            for record in records:
                for key, value in last_csv_row(Path(record["aux_csv"])).items():
                    if key != "epoch":
                        row[f"client_{record['client_id']}/osp_{key}"] = value
            if normalized_h > best_score:
                shutil.copy2(pending, best_path)
                best_score = normalized_h
                run.summary["best_round"] = rnd
                run.summary["best_normalized_harmonic"] = normalized_h
                run.summary["best_cars_AP50"] = cars
                run.summary["best_coco_AP50"] = coco
                run.summary["best_minilvis_AP50"] = lvis
            record = {
                "round": rnd, "logged": row, "reports": reports,
                "fedavg": read_json(round_dir / "fedavg.json"),
            }
            staged = stage_checkpoint(pending, global_path)
            os.replace(staged, global_path)
            with history_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            write_json(out / "latest.json", record)
            run.log(row, step=rnd)
            shutil.rmtree(round_dir, ignore_errors=True)

        final_path = out / "fed_osp_final.pt"
        final_path.unlink(missing_ok=True)
        try:
            os.link(global_path, final_path)
        except OSError:
            shutil.copy2(global_path, final_path)
        summary = {
            "status": "complete",
            "method": "Fed-OSP",
            "protocol": "IID 4 clients, 5 rounds x 20 local epochs, strict sample-weighted FedAvg",
            "training_data": "Stanford Cars only; COCO/miniLVIS evaluation only",
            "one_ordinary_YOLOE_checkpoint": True,
            "inference_router": False,
            "best_harmonic_checkpoint": str(best_path),
            "final_checkpoint": str(final_path),
            "history": str(history_path),
        }
        write_json(out / "summary.json", summary)
        run.summary.update(summary)
        artifact = wandb.Artifact(f"{args.wandb_run_id}-compact-results", type="training-results")
        artifact.add_file(str(history_path), name="fl_metrics.jsonl")
        artifact.add_file(str(out / "summary.json"), name="summary.json")
        run.log_artifact(artifact)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    finally:
        run.finish()
        shutil.rmtree(scratch, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
