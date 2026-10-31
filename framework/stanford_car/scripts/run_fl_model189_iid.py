#!/usr/bin/env python3
"""Run E3: four-client IID FedAvg for Stanford Cars Model-189.

Each round launches four independent one-GPU local trainings in parallel,
strictly averages them, evaluates the new global checkpoint, and writes one
W&B run (one step per round).  Client checkpoints and prediction files are
deleted after successful aggregation/evaluation.
"""

from __future__ import annotations
import os as _research_os  # Publication: configurable private paths.

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--baseline", required=True, help="central_summary.json produced by E0+E1")
    p.add_argument("--out-root", required=True)
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--nbs", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--lr0", type=float, default=1e-4)
    p.add_argument("--lrf", type=float, default=0.01)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--match-central-schedule", action="store_true")
    p.add_argument("--warmup-first-round-only", action="store_true")
    p.add_argument("--wandb-project", default="fgovd_stanford_fl_iid")
    p.add_argument("--wandb-entity")
    p.add_argument("--wandb-run-id", default="stanford_model189_fl_iid")
    p.add_argument("--wandb-run-name", default="E3v2_Model189_FL_IID_Matched")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def run_checked(command: list[str], env: dict[str, str]) -> None:
    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, env=env, check=True)


def run_parallel(commands: list[list[str]], envs: list[dict[str, str]]) -> None:
    processes = [subprocess.Popen(cmd, env=env) for cmd, env in zip(commands, envs)]
    codes = [proc.wait() for proc in processes]
    if any(code != 0 for code in codes):
        raise RuntimeError(f"one or more parallel processes failed: exit codes={codes}")


def one_gpu_step(command: list[str]) -> list[str]:
    """Give one subprocess an exclusive Slurm GPU inside a multi-GPU job."""
    if not os.environ.get("SLURM_JOB_ID"):
        return command
    return [
        "srun", "--exclusive", "--exact", "--nodes=1", "--ntasks=1",
        "--gres=gpu:1", "--cpus-per-task=12", "--mem=64G", *command,
    ]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def last_training_values(csv_path: Path) -> dict[str, float]:
    if not csv_path.is_file():
        return {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    out: dict[str, float] = {}
    for key, raw in rows[-1].items():
        if raw is None:
            continue
        try:
            out[key.strip()] = float(raw)
        except ValueError:
            continue
    return out


def metric(report: dict[str, Any], key: str = "AP50") -> float:
    value = report.get("metrics", {}).get(key)
    if value is None:
        raise KeyError(f"{report.get('dataset')}: evaluator did not return {key}")
    return float(value)


def main() -> int:
    args = parse_args()
    if args.rounds < 1 or args.local_epochs < 1 or args.batch < 1 or args.nbs < 1 or args.workers < 0:
        raise ValueError("rounds/local-epochs/batch/nbs must be positive and workers non-negative")
    repo = Path(args.repo_root).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    initial = Path(args.checkpoint).expanduser().resolve()
    baseline_path = Path(args.baseline).expanduser().resolve()
    out = Path(args.out_root).expanduser().resolve()
    if not repo.is_dir() or not initial.is_file() or not baseline_path.is_file():
        raise FileNotFoundError(f"Missing repo/checkpoint/baseline: {repo}, {initial}, {baseline_path}")
    for i in range(4):
        if not (data_root / f"config/model189_client_{i}_isolated.yaml").is_file() or not (data_root / f"manifests/client_{i}_train.txt").is_file():
            raise FileNotFoundError(f"Missing IID client view {i} under {data_root}")
    baseline = load_json(baseline_path)
    e0 = baseline["e0"]["reports"]
    out.mkdir(parents=True, exist_ok=True)
    global_path = out / "global.pt"
    if not args.resume or not global_path.is_file():
        shutil.copy2(initial, global_path)

    env_base = os.environ.copy()
    env_base.setdefault("WANDB_MODE", "online")
    env_base.setdefault("TMPDIR", f"/tmp/stanford_model189_fl_iid_{os.getpid()}")
    tmp_root = Path(env_base["TMPDIR"])
    tmp_root.mkdir(parents=True, exist_ok=True)
    train_script = Path(__file__).with_name("train_prompt_preserving.py")
    eval_script = Path(__file__).with_name("evaluate_open_vocab.py")
    fedavg_script = Path(__file__).with_name("strict_fedavg.py")
    eval_specs = [("stanford_model189", data_root / "annotations/val.json", data_root / "images/train", "coco", 0, 16, 189), ("coco_val", Path(_research_os.path.expandvars('${DATA_ROOT}/coco/annotations/instances_val2017.json')), Path(_research_os.path.expandvars('${DATA_ROOT}/coco/val2017')), "coco", 1, 16, 0), ("minilvis_minival", Path(_research_os.path.expandvars('${DATA_ROOT}/minilvis/annotations/lvis_v1_minival_inserted_image_name.json')), Path(_research_os.path.expandvars('${DATA_ROOT}/minilvis/val2017')), "lvis", 2, 4, 0)]
    for _, ann, images, _, _, _, _ in eval_specs:
        if not ann.is_file() or not images.is_dir():
            raise FileNotFoundError(f"Missing evaluation input: {ann}, {images}")

    try:
        import wandb
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("wandb is required; install/configure it in the yoloe environment") from exc
    run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, id=args.wandb_run_id, resume="allow", name=args.wandb_run_name, job_type="federated", config={"clients": 4, "rounds": args.rounds, "local_epochs": args.local_epochs, "total_local_epochs": args.rounds * args.local_epochs, "batch_per_client": args.batch, "combined_client_batch": 4 * args.batch, "nbs_per_client": args.nbs, "lr0": args.lr0, "lrf": args.lrf, "match_central_schedule": args.match_central_schedule, "warmup_first_round_only": args.warmup_first_round_only, "aggregation": "sample-weighted strict FedAvg", "client_participation": "4/4 (100%)", "dataset": "Stanford Cars Model-189"})
    run.define_metric("round")
    run.define_metric("global_epoch")
    run.define_metric("eval/*", step_metric="global_epoch")
    run.define_metric("adaptation/*", step_metric="global_epoch")
    run.define_metric("forgetting/*", step_metric="global_epoch")
    run.summary["protocol"] = f"4 clients x 1 GPU, IID, {args.rounds} rounds x {args.local_epochs} local epochs, batch {args.batch}/client, nbs {args.nbs}"

    # Include the pretrained reference at round 0 so the same W&B charts show
    # both the starting point and every federated round.
    baseline_row: dict[str, float] = {"round": 0.0, "global_epoch": 0.0, "adaptation/model189_AP50_gain": 0.0}
    for name in ("stanford_model189", "coco_val", "minilvis_minival"):
        if name in e0:
            for key in ("AP", "AP50"):
                if key in e0[name].get("metrics", {}):
                    baseline_row[f"eval/{name}/{key}"] = float(e0[name]["metrics"][key])
            if name != "stanford_model189" and "AP50" in e0[name].get("metrics", {}):
                baseline_row[f"forgetting/{name}_AP50_drop"] = 0.0
    run.log(baseline_row, step=0)

    history: list[dict[str, Any]] = []
    start_round = 1
    existing = out / "fl_metrics.jsonl"
    if args.resume and existing.is_file():
        for line in existing.read_text(encoding="utf-8").splitlines():
            if line.strip():
                history.append(json.loads(line))
        if history:
            start_round = int(history[-1]["round"]) + 1
    best_score = max((float(item["logged"]["eval/stanford_model189/AP50"]) for item in history), default=float("-inf"))
    best_path = out / "model189_fl_iid_best.pt"

    try:
        for rnd in range(start_round, args.rounds + 1):
            round_dir = out / f"round_{rnd:03d}"
            if args.resume and round_dir.exists():
                shutil.rmtree(round_dir)
            round_dir.mkdir(parents=True, exist_ok=True)
            global_epoch_start = (rnd - 1) * args.local_epochs
            total_epochs = args.rounds * args.local_epochs
            if args.match_central_schedule:
                factor = lambda epoch: max(1.0 - epoch / total_epochs, 0.0) * (1.0 - args.lrf) + args.lrf
                start_factor = factor(global_epoch_start)
                round_lr0 = args.lr0 * start_factor
                if args.local_epochs > 1:
                    desired_last = factor(global_epoch_start + args.local_epochs - 1) / start_factor
                    round_lrf = (args.local_epochs * desired_last - 1.0) / (args.local_epochs - 1.0)
                else:
                    round_lrf = 1.0
            else:
                round_lr0, round_lrf = args.lr0, args.lrf
            round_warmup = args.warmup_epochs
            if args.warmup_first_round_only and rnd > 1:
                round_warmup = 0.0
            round_close_mosaic = 0
            if args.match_central_schedule:
                global_close_epoch = max(total_epochs - 5, 0)
                if global_epoch_start >= global_close_epoch:
                    round_close_mosaic = args.local_epochs
                elif global_epoch_start + args.local_epochs > global_close_epoch:
                    round_close_mosaic = global_epoch_start + args.local_epochs - global_close_epoch
            commands: list[list[str]] = []; envs: list[dict[str, str]] = []; client_records: list[dict[str, Any]] = []
            for i in range(4):
                client_dir = round_dir / f"client_{i+1}"
                command = [sys.executable, str(train_script), "--repo-root", str(repo), "--checkpoint", str(global_path), "--data", str(data_root / f"config/model189_client_{i}_isolated.yaml"), "--mode", "client", "--client-id", str(i + 1), "--project", str(client_dir), "--name", "local", "--epochs", str(args.local_epochs), "--batch", str(args.batch), "--nbs", str(args.nbs), "--imgsz", str(args.imgsz), "--device", "0", "--workers", str(args.workers), "--lr0", str(round_lr0), "--lrf", str(round_lrf), "--warmup-epochs", str(round_warmup), "--close-mosaic", str(round_close_mosaic), "--seed", str(1000 * rnd + i), "--save-period", "-1", "--val-interval", "1", "--no-plots", "--expected-classes", "189", "--embedding-cache-policy", "check", "--wandb-project", args.wandb_project, "--wandb-run-name", f"E3v2_round{rnd:03d}_client{i+1}", "--wandb-mode", "disabled", "--no-wandb-required", "--no-trainer-wandb"]
                client_env = env_base.copy()
                client_env["TMPDIR"] = str(tmp_root / f"round_{rnd:03d}_client_{i+1}")
                Path(client_env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
                if not os.environ.get("SLURM_JOB_ID"):
                    client_env["CUDA_VISIBLE_DEVICES"] = str(i)
                client_env["RANK"] = "-1"
                commands.append(one_gpu_step(command)); envs.append(client_env)
                client_records.append({"client_id": i + 1, "checkpoint": str(client_dir / "local/weights/last.pt"), "sample_count": sum(1 for _ in (data_root / f"manifests/client_{i}_train.txt").open("r", encoding="utf-8") if _.strip()), "csv": str(client_dir / "local/results.csv")})
            print(f"Round {rnd}: launching four clients in parallel", flush=True)
            run_parallel(commands, envs)
            for record in client_records:
                if not Path(record["checkpoint"]).is_file():
                    raise FileNotFoundError(record["checkpoint"])
            client_manifest = round_dir / "clients.json"; write_json(client_manifest, {"round": rnd, "clients": client_records})
            pending = round_dir / "global_pending.pt"
            fed_cmd = [sys.executable, str(fedavg_script), "--repo-root", str(repo), "--template", str(global_path), "--client-manifest", str(client_manifest), "--output", str(pending), "--metrics-out", str(round_dir / "fedavg.json"), "--round", str(rnd), "--condition", "iid", "--expected-clients", "4", "--non-floating-policy", "require-equal"]
            run_checked(fed_cmd, env_base)

            eval_commands: list[list[str]] = []; eval_envs: list[dict[str, str]] = []; eval_outputs: list[Path] = []
            for name, ann, images, evaluator, gpu, batch, expected in eval_specs:
                output = round_dir / f"{name}.json"; eval_outputs.append(output)
                device = "0" if os.environ.get("SLURM_JOB_ID") else str(gpu)
                cmd = [sys.executable, str(eval_script), "--repo-root", str(repo), "--checkpoint", str(pending), "--ann", str(ann), "--images-dir", str(images), "--dataset-name", name, "--evaluator", evaluator, "--output", str(output), "--device", device, "--batch", str(batch), "--imgsz", str(args.imgsz), "--workers", "0"]
                if expected: cmd += ["--expected-classes", str(expected)]
                eval_env = env_base.copy()
                eval_env["TMPDIR"] = str(tmp_root / f"round_{rnd:03d}_eval_{name}")
                Path(eval_env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
                eval_commands.append(one_gpu_step(cmd)); eval_envs.append(eval_env)
            run_parallel(eval_commands, eval_envs)
            reports = {name: load_json(path) for (name, *_), path in zip(eval_specs, eval_outputs)}
            current = {"round": rnd, "reports": reports, "fedavg": load_json(round_dir / "fedavg.json")}
            row: dict[str, float] = {"round": float(rnd), "global_epoch": float(rnd * args.local_epochs), "schedule/global_epoch_start": float(global_epoch_start), "schedule/lr0": float(round_lr0), "schedule/local_lrf": float(round_lrf), "schedule/warmup_epochs": float(round_warmup), "schedule/close_mosaic": float(round_close_mosaic)}
            for name, report in reports.items():
                for key in ("AP", "AP50"):
                    if key in report.get("metrics", {}): row[f"eval/{name}/{key}"] = metric(report, key)
            row["adaptation/model189_AP50_gain"] = row["eval/stanford_model189/AP50"] - float(e0["stanford_model189"]["metrics"]["AP50"])
            for name in ("coco_val", "minilvis_minival"):
                if f"eval/{name}/AP50" in row:
                    row[f"forgetting/{name}_AP50_drop"] = float(e0[name]["metrics"]["AP50"]) - row[f"eval/{name}/AP50"]
            for record in client_records:
                vals = last_training_values(Path(record["csv"]))
                for key in ("train/box_loss", "train/cls_loss", "train/dfl_loss", "box_loss", "cls_loss", "dfl_loss"):
                    if key in vals: row[f"client_{record['client_id']}/{key.replace('/', '_')}"] = vals[key]
            model_score = row["eval/stanford_model189/AP50"]
            if model_score > best_score:
                shutil.copy2(pending, best_path)
                best_score = model_score
                run.summary["best_model189_AP50"] = model_score
                run.summary["best_round"] = rnd
                run.summary["best_global_epoch"] = rnd * args.local_epochs
            run.log(row, step=rnd)
            history.append(current | {"logged": row})
            with (out / "fl_metrics.jsonl").open("a", encoding="utf-8") as f: f.write(json.dumps(history[-1], ensure_ascii=False) + "\n")
            os.replace(pending, global_path)
            shutil.rmtree(round_dir, ignore_errors=True)
            write_json(out / "latest.json", {"round": rnd, "checkpoint": str(global_path), "logged": row})
        final_path = out / "model189_fl_iid_final.pt"
        final_path.unlink(missing_ok=True)
        try:
            os.link(global_path, final_path)
        except OSError:
            shutil.copy2(global_path, final_path)
        run.summary["final_round"] = args.rounds
        run.summary["final_checkpoint"] = str(final_path)
        run.summary["best_checkpoint"] = str(best_path)
    finally:
        run.finish()
    print(json.dumps({"experiment": "E3 FL IID Model-189", "rounds": args.rounds, "output": str(out / "model189_fl_iid_final.pt")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
