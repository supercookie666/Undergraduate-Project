#!/usr/bin/env python3
"""Run Fed-RTEP with four IID Cars clients and one ordinary YOLOE checkpoint."""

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
    parser.add_argument("--probe-candidates", type=int, default=1024)
    parser.add_argument("--probe-count", type=int, default=64)
    parser.add_argument("--probe-seed", type=int, default=20260914)
    parser.add_argument("--semantic-batch", type=int, default=2)
    parser.add_argument("--max-points-per-region", type=int, default=512)
    parser.add_argument("--background-weight", type=float, default=1.0)
    parser.add_argument("--foreground-weight", type=float, default=0.25)
    parser.add_argument("--budget-rms", type=float, default=0.05)
    parser.add_argument("--trigger-ratio", type=float, default=0.8)
    parser.add_argument("--max-repair-ratio", type=float, default=2.0)
    parser.add_argument("--cars-upper-ap50", type=float, default=0.902569)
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
    processes = [subprocess.Popen(command, env=env) for command, env in zip(commands, environments)]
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
        raise ValueError("Protocol requires batch=nbs=16 per client (total batch 64)")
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
        ("stanford_model189", data_root / "annotations/val.json", data_root / "images/train", "coco", 16, 189),
        ("coco_val", Path(_research_os.path.expandvars('${DATA_ROOT}/coco/annotations/instances_val2017.json')), Path(_research_os.path.expandvars('${DATA_ROOT}/coco/val2017')), "coco", 16, 0),
        ("minilvis_minival", Path(_research_os.path.expandvars('${DATA_ROOT}/minilvis/annotations/lvis_v1_minival_inserted_image_name.json')), Path(_research_os.path.expandvars('${DATA_ROOT}/minilvis/val2017')), "lvis", 4, 0),
    )
    for _, ann, images, *_ in eval_specs:
        if not ann.is_file() or not images.is_dir():
            raise FileNotFoundError(f"Missing evaluation input: {ann}, {images}")
    baseline_reports = read_json(baseline_path)["e0"]["reports"]
    baseline_scores = {name: ap50(baseline_reports[name]) for name, *_ in eval_specs}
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
        if args.resume and history_path.is_file() else []
    )
    start_round = int(history[-1]["round"]) + 1 if history else 1
    best_safe_cars = max(
        (
            float(item["logged"]["eval/stanford_model189/AP50"])
            for item in history if float(item["logged"].get("guard/server_guard_to_budget", 99)) <= 1.25
        ),
        default=-1.0,
    )
    best_path = out / "fed_rtep_best_cars_safe.pt"

    environment = os.environ.copy()
    environment.setdefault("WANDB_MODE", "online")
    temp_root = Path(environment.get("TMPDIR", f"/tmp/fed_rtep_{os.getpid()}"))
    scratch = temp_root / "fed_rtep_rounds"
    scratch.mkdir(parents=True, exist_ok=True)
    scripts = Path(__file__).resolve().parent
    train_script = scripts / "train_fed_rtep.py"
    aggregate_script = scripts / "strict_fedavg_rtep.py"
    eval_script = scripts / "evaluate_open_vocab.py"
    for path in (train_script, aggregate_script, eval_script):
        if not path.is_file():
            raise FileNotFoundError(path)

    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    from fed_rtep_modules import build_random_text_probe_bank
    import torch

    probe_payload = build_random_text_probe_bank(
        text_model="mobileclip:blt",
        candidates=args.probe_candidates,
        probes=args.probe_count,
        seed=args.probe_seed,
        device="cpu",
    )
    probe_path = scratch / "random_text_probe_bank.pt"
    torch.save(probe_payload, probe_path)
    probe_metadata = {key: value for key, value in probe_payload.items() if not isinstance(value, torch.Tensor)}
    write_json(out / "probe_bank_metadata.json", probe_metadata)

    import wandb

    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        id=args.wandb_run_id,
        resume="allow",
        name=args.wandb_run_name,
        group="stanford-car-single-checkpoint-retention",
        job_type="fed-rtep",
        config={
            "method": "Fed-RTEP",
            "model": "ordinary unfused YOLOE-v8l-seg-det",
            "prompt_mode": "text",
            "clients": 4,
            "condition": "IID",
            "rounds": 5,
            "local_epochs": 20,
            "total_local_epochs": 100,
            "aggregation": "strict sample-weighted FedAvg + aggregate safety projection",
            "batch_per_client": 16,
            "total_parallel_batch": 64,
            "teacher": "frozen original YOLOE, training only",
            "training_data": "Stanford Cars only",
            "COCO_or_LVIS_used_for_training_or_selection": False,
            "random_text_probe_count": args.probe_count,
            "random_text_candidate_count": args.probe_candidates,
            "random_text_seed": args.probe_seed,
            "dense_guard": "P3/P4/P5 pre-NMS random-text energy",
            "guard_budget_rms": args.budget_rms,
            "final_inference_models": 1,
            "router": False,
        },
    )
    run.define_metric("round")
    run.define_metric("global_epoch")
    for namespace in (
        "eval", "adaptation", "retention", "forgetting", "harmonic", "schedule", "guard",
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
                "retention/coco_AP50_ratio": 1.0,
                "retention/minilvis_AP50_ratio": 1.0,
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
                    "--teacher-checkpoint", str(initial), "--probe-bank", str(probe_path),
                    "--data", str(data_root / f"config/model189_client_{index}_isolated.yaml"),
                    "--project", str(client_dir), "--name", "local",
                    "--client-id", str(client_id), "--epochs", str(args.local_epochs),
                    "--batch", str(args.batch), "--nbs", str(args.nbs),
                    "--imgsz", str(args.imgsz), "--device", "0", "--workers", str(args.workers),
                    "--lr0", str(round_lr0), "--lrf", str(round_lrf),
                    "--warmup-epochs", str(warmup), "--close-mosaic", str(close_mosaic),
                    "--semantic-batch", str(args.semantic_batch),
                    "--max-points-per-region", str(args.max_points_per_region),
                    "--background-weight", str(args.background_weight),
                    "--foreground-weight", str(args.foreground_weight),
                    "--budget-rms", str(args.budget_rms),
                    "--trigger-ratio", str(args.trigger_ratio),
                    "--max-repair-ratio", str(args.max_repair_ratio),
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
                        "guard_gradient": str(client_dir / "local/rtep_server_guard.pt"),
                        "sample_count": sum(1 for line in manifest.open(encoding="utf-8") if line.strip()),
                        "training_csv": str(client_dir / "local/results.csv"),
                        "aux_csv": str(client_dir / "local/rtep_aux.csv"),
                    }
                )
            print(f"Round {rnd}: launching four Cars-only Fed-RTEP clients", flush=True)
            run_parallel(commands, environments)
            for record in records:
                for key in ("checkpoint", "guard_gradient", "aux_csv"):
                    if not Path(record[key]).is_file():
                        raise FileNotFoundError(record[key])
            client_manifest = round_dir / "clients.json"
            write_json(client_manifest, {"round": rnd, "clients": records})
            pending = round_dir / "global_pending.pt"
            run_checked(
                [
                    sys.executable, str(aggregate_script), "--repo-root", str(repo),
                    "--template", str(global_path), "--client-manifest", str(client_manifest),
                    "--output", str(pending), "--metrics-out", str(round_dir / "fedavg_rtep.json"),
                    "--round", str(rnd), "--local-epochs", str(args.local_epochs),
                    "--server-trigger-ratio", str(args.trigger_ratio),
                ],
                environment,
            )

            eval_commands: list[list[str]] = []
            eval_environments: list[dict[str, str]] = []
            eval_outputs: list[Path] = []
            for name, ann, images, evaluator, batch, expected in eval_specs:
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
            fedavg = read_json(round_dir / "fedavg_rtep.json")
            cars = ap50(reports["stanford_model189"])
            coco = ap50(reports["coco_val"])
            lvis = ap50(reports["minilvis_minival"])
            cars_progress = max(0.0, min(1.0, (cars - baseline_scores["stanford_model189"]) / (args.cars_upper_ap50 - baseline_scores["stanford_model189"])))
            coco_retention = max(0.0, min(1.0, coco / baseline_scores["coco_val"]))
            lvis_retention = max(0.0, min(1.0, lvis / baseline_scores["minilvis_minival"]))
            normalized_h = harmonic3(cars_progress, coco_retention, lvis_retention)
            guard_to_budget = float(fedavg["mean_client_guard_rms"]) / float(fedavg["guard_budget_rms"])
            row: dict[str, float] = {
                "round": float(rnd), "global_epoch": float(rnd * args.local_epochs),
                "schedule/lr0": float(round_lr0), "schedule/local_lrf": float(round_lrf),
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
                "guard/mean_client_guard_rms": float(fedavg["mean_client_guard_rms"]),
                "guard/budget_rms": float(fedavg["guard_budget_rms"]),
                "guard/server_guard_to_budget": guard_to_budget,
                "guard/server_projection_active": float(bool(fedavg["server_projection_active"])),
            }
            for name, report in reports.items():
                if "AP" in report.get("metrics", {}):
                    row[f"eval/{name}/AP"] = float(report["metrics"]["AP"])
            for record in records:
                for key, value in last_csv_row(Path(record["aux_csv"])).items():
                    if key != "epoch":
                        row[f"client_{record['client_id']}/rtep_{key}"] = value

            # Checkpoint selection is independent of COCO/LVIS.  They are
            # evaluation-only curves and never choose the promoted model.
            if guard_to_budget <= 1.25 and cars > best_safe_cars:
                shutil.copy2(pending, best_path)
                best_safe_cars = cars
                run.summary["best_safe_round"] = rnd
                run.summary["best_safe_cars_AP50"] = cars
            record = {"round": rnd, "logged": row, "reports": reports, "fedavg": fedavg}
            staged = global_path.with_name(f".{global_path.name}.staged")
            shutil.copy2(pending, staged)
            if sha256_file(staged) != sha256_file(pending):
                raise OSError("Checkpoint staging verification failed")
            os.replace(staged, global_path)
            with history_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            write_json(out / "latest.json", record)
            run.log(row, step=rnd)
            shutil.rmtree(round_dir, ignore_errors=True)

        final_path = out / "fed_rtep_final.pt"
        final_path.unlink(missing_ok=True)
        try:
            os.link(global_path, final_path)
        except OSError:
            shutil.copy2(global_path, final_path)
        summary = {
            "status": "complete",
            "method": "Fed-RTEP",
            "protocol": "IID 4 clients, 5 rounds x 20 local epochs, total batch 64",
            "training_data": "Stanford Cars only; COCO/miniLVIS evaluation only",
            "COCO_or_LVIS_used_for_checkpoint_selection": False,
            "one_ordinary_YOLOE_checkpoint": True,
            "inference_router": False,
            "best_safe_cars_checkpoint": str(best_path) if best_path.is_file() else None,
            "final_checkpoint": str(final_path),
            "history": str(history_path),
        }
        write_json(out / "summary.json", summary)
        run.summary.update(summary)
        artifact = wandb.Artifact(f"{args.wandb_run_id}-compact-results", type="training-results")
        for path, name in (
            (history_path, "fl_metrics.jsonl"),
            (out / "summary.json", "summary.json"),
            (out / "probe_bank_metadata.json", "probe_bank_metadata.json"),
        ):
            artifact.add_file(str(path), name=name)
        run.log_artifact(artifact)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    finally:
        run.finish()
        shutil.rmtree(scratch, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

