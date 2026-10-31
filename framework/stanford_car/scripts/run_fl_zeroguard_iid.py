#!/usr/bin/env python3
"""Run Fed-ZeroGuard: 4-client IID, 5 rounds x 20 local epochs."""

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
    parser.add_argument("--source-batch", type=int, default=2)
    parser.add_argument("--lambda-feature", type=float, default=1.0)
    parser.add_argument("--lambda-response", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--topk", type=int, default=128)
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
        "srun",
        "--exclusive",
        "--exact",
        "--nodes=1",
        "--ntasks=1",
        "--gres=gpu:1",
        "--cpus-per-task=12",
        "--mem=64G",
        *command,
    ]


def run_parallel(commands: list[list[str]], envs: list[dict[str, str]]) -> None:
    processes = [subprocess.Popen(command, env=env) for command, env in zip(commands, envs)]
    codes = [process.wait() for process in processes]
    if any(code != 0 for code in codes):
        raise RuntimeError(f"Parallel steps failed: exit codes={codes}")


def run_checked(command: list[str], env: dict[str, str]) -> None:
    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, env=env, check=True)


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
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def stage_checkpoint(source: Path, destination: Path) -> Path:
    """Copy across filesystems, then leave an atomic-rename-ready HOME file."""

    staged = destination.with_name(f".{destination.name}.staged")
    staged.unlink(missing_ok=True)
    shutil.copy2(source, staged)
    if sha256_file(staged) != sha256_file(source):
        staged.unlink(missing_ok=True)
        raise OSError(f"Checkpoint copy verification failed: {source} -> {staged}")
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


def harmonic3(first: float, second: float, third: float) -> float:
    if min(first, second, third) <= 0:
        return 0.0
    return 3.0 / (1.0 / first + 1.0 / second + 1.0 / third)


def main() -> int:
    args = parse_args()
    if (args.rounds, args.local_epochs) != (5, 20):
        raise ValueError("This comparable baseline protocol is fixed to 5 rounds x 20 epochs")
    if args.batch != 16 or args.nbs != 16:
        raise ValueError("Protocol requires batch=nbs=16 per client (combined batch 64)")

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

    source_images = Path(_research_os.path.expandvars('${DATA_ROOT}/coco/train2017'))
    source_ann = Path(_research_os.path.expandvars('${DATA_ROOT}/coco/annotations/instances_train2017.json'))
    eval_specs = [
        (
            "stanford_model189",
            data_root / "annotations/val.json",
            data_root / "images/train",
            "coco",
            0,
            16,
            189,
        ),
        (
            "coco_val",
            Path(_research_os.path.expandvars('${DATA_ROOT}/coco/annotations/instances_val2017.json')),
            Path(_research_os.path.expandvars('${DATA_ROOT}/coco/val2017')),
            "coco",
            1,
            16,
            0,
        ),
        (
            "minilvis_minival",
            Path(
                _research_os.path.expandvars('${DATA_ROOT}/minilvis/annotations/lvis_v1_minival_inserted_image_name.json')
            ),
            Path(_research_os.path.expandvars('${DATA_ROOT}/minilvis/val2017')),
            "lvis",
            2,
            4,
            0,
        ),
    ]
    for path in (source_images, *[spec[2] for spec in eval_specs]):
        if not path.is_dir():
            raise FileNotFoundError(path)
    for path in (source_ann, *[spec[1] for spec in eval_specs]):
        if not path.is_file():
            raise FileNotFoundError(path)

    baseline_reports = read_json(baseline_path)["e0"]["reports"]
    baseline_scores = {
        "stanford_model189": ap50(baseline_reports["stanford_model189"]),
        "coco_val": ap50(baseline_reports["coco_val"]),
        "minilvis_minival": ap50(baseline_reports["minilvis_minival"]),
    }
    out.mkdir(parents=True, exist_ok=True)
    global_path = out / "global.pt"
    history_path = out / "fl_metrics.jsonl"
    if not args.resume or not global_path.is_file():
        shutil.copy2(initial, global_path)
        history_path.unlink(missing_ok=True)

    env_base = os.environ.copy()
    env_base.setdefault("WANDB_MODE", "online")
    temp_root = Path(env_base.get("TMPDIR", f"/tmp/fed_zeroguard_{os.getpid()}"))
    scratch = temp_root / "fed_zeroguard_rounds"
    scratch.mkdir(parents=True, exist_ok=True)
    train_script = Path(__file__).with_name("train_fed_zeroguard.py")
    fedavg_script = Path(__file__).with_name("strict_fedavg_zeroguard.py")
    eval_script = Path(__file__).with_name("evaluate_open_vocab.py")

    import wandb

    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        id=args.wandb_run_id,
        resume="allow",
        name=args.wandb_run_name,
        group="stanford-car-fl-retention",
        job_type="fed-zeroguard",
        config={
            "method": "Fed-ZeroGuard",
            "model": "YOLOE-v8l-seg-det",
            "prompt_mode": "text",
            "target": "Stanford Cars Model-189",
            "clients": 4,
            "condition": "IID",
            "rounds": 5,
            "local_epochs": 20,
            "total_local_epochs": 100,
            "aggregation": "strict sample-weighted FedAvg",
            "batch_per_client": 16,
            "combined_client_batch": 64,
            "student_trainable": "full model",
            "teacher": "frozen original YOLOE; local training only",
            "public_source": "unlabeled COCO train2017 images + COCO80 text vocabulary",
            "miniLVIS_used_for_training": False,
            "lambda_feature": args.lambda_feature,
            "lambda_response": args.lambda_response,
            "temperature": args.temperature,
            "topk_per_level": args.topk,
        },
    )
    run.define_metric("round")
    run.define_metric("global_epoch")
    for namespace in (
        "eval",
        "adaptation",
        "forgetting",
        "retention",
        "harmonic",
        "schedule",
        "client_1",
        "client_2",
        "client_3",
        "client_4",
    ):
        run.define_metric(f"{namespace}/*", step_metric="global_epoch")
    baseline_row: dict[str, float] = {
        "round": 0.0,
        "global_epoch": 0.0,
        "eval/stanford_model189/AP50": baseline_scores["stanford_model189"],
        "eval/coco_val/AP50": baseline_scores["coco_val"],
        "eval/minilvis_minival/AP50": baseline_scores["minilvis_minival"],
        "adaptation/model189_AP50_gain": 0.0,
        "forgetting/coco_val_AP50_drop": 0.0,
        "forgetting/minilvis_minival_AP50_drop": 0.0,
        "retention/coco_AP50_ratio": 1.0,
        "retention/minilvis_AP50_ratio": 1.0,
        "harmonic/all_AP50": harmonic3(*baseline_scores.values()),
    }
    run.log(baseline_row, step=0)

    history: list[dict[str, Any]] = []
    if args.resume and history_path.is_file():
        history = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line]
    # Recover a round that completed training, aggregation, evaluation and
    # JSONL logging but was interrupted while promoting /tmp -> HOME.  The
    # exact evaluated SHA is mandatory, so this cannot silently select a
    # different checkpoint.  In particular, job 380095 can continue at round
    # 2 without paying to recompute its valid first round.
    if history:
        expected_sha = str(
            history[-1]["reports"]["stanford_model189"]["checkpoint_sha256"]
        )
        current_sha = sha256_file(global_path)
        if current_sha != expected_sha:
            recovery_candidates = (
                global_path.with_name(f".{global_path.name}.staged"),
                out / "fed_zeroguard_best_harmonic.pt",
                out / "fed_zeroguard_best_cars.pt",
            )
            recovered = next(
                (
                    candidate
                    for candidate in recovery_candidates
                    if candidate.is_file() and sha256_file(candidate) == expected_sha
                ),
                None,
            )
            if recovered is None:
                raise RuntimeError(
                    "The latest logged round is not the current global checkpoint and "
                    "no SHA-matching recovery checkpoint exists"
                )
            canonical_stage = global_path.with_name(f".{global_path.name}.staged")
            staged_recovery = (
                recovered
                if recovered == canonical_stage
                else stage_checkpoint(recovered, global_path)
            )
            os.replace(staged_recovery, global_path)
            print(
                f"RECOVERED_COMMITTED_ROUND={history[-1]['round']} SHA256={expected_sha}",
                flush=True,
            )
        write_json(out / "latest.json", history[-1])
    start_round = int(history[-1]["round"]) + 1 if history else 1
    best_h = max((float(item["logged"]["harmonic/all_AP50"]) for item in history), default=-1.0)
    best_cars = max((float(item["logged"]["eval/stanford_model189/AP50"]) for item in history), default=-1.0)
    best_h_path = out / "fed_zeroguard_best_harmonic.pt"
    best_cars_path = out / "fed_zeroguard_best_cars.pt"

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
            round_warmup = args.warmup_epochs if rnd == 1 else 0.0
            global_close = total_epochs - 5
            if global_epoch_start >= global_close:
                close_mosaic = args.local_epochs
            elif global_epoch_start + args.local_epochs > global_close:
                close_mosaic = global_epoch_start + args.local_epochs - global_close
            else:
                close_mosaic = 0

            commands: list[list[str]] = []
            environments: list[dict[str, str]] = []
            records: list[dict[str, Any]] = []
            for index in range(4):
                client_id = index + 1
                client_dir = round_dir / f"client_{client_id}"
                command = [
                    sys.executable,
                    str(train_script),
                    "--repo-root",
                    str(repo),
                    "--checkpoint",
                    str(global_path),
                    "--teacher-checkpoint",
                    str(initial),
                    "--data",
                    str(data_root / f"config/model189_client_{index}_isolated.yaml"),
                    "--project",
                    str(client_dir),
                    "--name",
                    "local",
                    "--client-id",
                    str(client_id),
                    "--source-images",
                    str(source_images),
                    "--source-ann",
                    str(source_ann),
                    "--epochs",
                    str(args.local_epochs),
                    "--batch",
                    str(args.batch),
                    "--nbs",
                    str(args.nbs),
                    "--imgsz",
                    str(args.imgsz),
                    "--device",
                    "0",
                    "--workers",
                    str(args.workers),
                    "--lr0",
                    str(round_lr0),
                    "--lrf",
                    str(round_lrf),
                    "--warmup-epochs",
                    str(round_warmup),
                    "--close-mosaic",
                    str(close_mosaic),
                    "--source-batch",
                    str(args.source_batch),
                    "--lambda-feature",
                    str(args.lambda_feature),
                    "--lambda-response",
                    str(args.lambda_response),
                    "--temperature",
                    str(args.temperature),
                    "--topk",
                    str(args.topk),
                    "--seed",
                    str(1000 * rnd + index),
                ]
                client_env = env_base.copy()
                client_env["TMPDIR"] = str(round_dir / f"tmp_client_{client_id}")
                Path(client_env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
                client_env["RANK"] = "-1"
                commands.append(one_gpu_step(command))
                environments.append(client_env)
                manifest = data_root / f"manifests/client_{index}_train.txt"
                records.append(
                    {
                        "client_id": client_id,
                        "checkpoint": str(client_dir / "local/weights/last.pt"),
                        "sample_count": sum(1 for line in manifest.open(encoding="utf-8") if line.strip()),
                        "training_csv": str(client_dir / "local/results.csv"),
                        "aux_csv": str(client_dir / "local/zeroguard_aux.csv"),
                    }
                )
            print(f"Round {rnd}: launching four one-GPU clients", flush=True)
            run_parallel(commands, environments)
            client_manifest = round_dir / "clients.json"
            write_json(client_manifest, {"round": rnd, "clients": records})
            pending = round_dir / "global_pending.pt"
            run_checked(
                [
                    sys.executable,
                    str(fedavg_script),
                    "--repo-root",
                    str(repo),
                    "--template",
                    str(global_path),
                    "--client-manifest",
                    str(client_manifest),
                    "--output",
                    str(pending),
                    "--metrics-out",
                    str(round_dir / "fedavg.json"),
                    "--round",
                    str(rnd),
                    "--local-epochs",
                    str(args.local_epochs),
                ],
                env_base,
            )

            eval_commands: list[list[str]] = []
            eval_envs: list[dict[str, str]] = []
            eval_outputs: list[Path] = []
            for name, ann, images, evaluator, gpu, batch, expected in eval_specs:
                output = round_dir / f"{name}.json"
                command = [
                    sys.executable,
                    str(eval_script),
                    "--repo-root",
                    str(repo),
                    "--checkpoint",
                    str(pending),
                    "--ann",
                    str(ann),
                    "--images-dir",
                    str(images),
                    "--dataset-name",
                    name,
                    "--evaluator",
                    evaluator,
                    "--output",
                    str(output),
                    "--device",
                    "0" if os.environ.get("SLURM_JOB_ID") else str(gpu),
                    "--batch",
                    str(batch),
                    "--imgsz",
                    str(args.imgsz),
                    "--workers",
                    "0",
                ]
                if expected:
                    command += ["--expected-classes", str(expected)]
                evaluation_env = env_base.copy()
                evaluation_env["TMPDIR"] = str(round_dir / f"tmp_eval_{name}")
                Path(evaluation_env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
                eval_commands.append(one_gpu_step(command))
                eval_envs.append(evaluation_env)
                eval_outputs.append(output)
            run_parallel(eval_commands, eval_envs)
            reports = {
                spec[0]: read_json(path) for spec, path in zip(eval_specs, eval_outputs)
            }
            cars = ap50(reports["stanford_model189"])
            coco = ap50(reports["coco_val"])
            lvis = ap50(reports["minilvis_minival"])
            row: dict[str, float] = {
                "round": float(rnd),
                "global_epoch": float(rnd * args.local_epochs),
                "schedule/lr0": float(round_lr0),
                "schedule/local_lrf": float(round_lrf),
                "schedule/warmup_epochs": float(round_warmup),
                "eval/stanford_model189/AP50": cars,
                "eval/coco_val/AP50": coco,
                "eval/minilvis_minival/AP50": lvis,
                "adaptation/model189_AP50_gain": cars - baseline_scores["stanford_model189"],
                "forgetting/coco_val_AP50_drop": baseline_scores["coco_val"] - coco,
                "forgetting/minilvis_minival_AP50_drop": baseline_scores["minilvis_minival"] - lvis,
                "retention/coco_AP50_ratio": coco / baseline_scores["coco_val"],
                "retention/minilvis_AP50_ratio": lvis / baseline_scores["minilvis_minival"],
                "harmonic/all_AP50": harmonic3(cars, coco, lvis),
            }
            for name, report in reports.items():
                if "AP" in report.get("metrics", {}):
                    row[f"eval/{name}/AP"] = float(report["metrics"]["AP"])
            for record in records:
                values = last_csv_row(Path(record["aux_csv"]))
                for key, value in values.items():
                    if key != "epoch":
                        row[f"client_{record['client_id']}/zeroguard_{key}"] = value

            if row["harmonic/all_AP50"] > best_h:
                shutil.copy2(pending, best_h_path)
                best_h = row["harmonic/all_AP50"]
                run.summary["best_harmonic_round"] = rnd
                run.summary["best_harmonic_all_AP50"] = best_h
            if cars > best_cars:
                shutil.copy2(pending, best_cars_path)
                best_cars = cars
                run.summary["best_cars_round"] = rnd
                run.summary["best_cars_AP50"] = cars
            fedavg = read_json(round_dir / "fedavg.json")
            record = {"round": rnd, "logged": row, "reports": reports, "fedavg": fedavg}
            # Copy the evaluated checkpoint to the HOME filesystem before
            # committing the small history record.  The final rename is now
            # same-filesystem and atomic (unlike os.replace from /tmp).
            staged_global = stage_checkpoint(pending, global_path)
            with history_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            run.log(row, step=rnd)
            os.replace(staged_global, global_path)
            pending.unlink(missing_ok=True)
            write_json(out / "latest.json", record)
            shutil.rmtree(round_dir, ignore_errors=True)

        final_path = out / "fed_zeroguard_final.pt"
        final_path.unlink(missing_ok=True)
        try:
            os.link(global_path, final_path)
        except OSError:
            shutil.copy2(global_path, final_path)
        summary = {
            "status": "complete",
            "method": "Fed-ZeroGuard",
            "protocol": "IID 4 clients, 5 rounds x 20 local epochs, strict sample-weighted FedAvg",
            "best_harmonic_checkpoint": str(best_h_path),
            "best_cars_checkpoint": str(best_cars_path),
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
