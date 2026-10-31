#!/usr/bin/env python3
"""Run one All-65 OV-COCO prediction pass across four GPUs, then merge.

Each worker sees exactly one GPU and writes a disjoint image shard.  Metrics are
computed only after all four manifests pass the evaluator's coverage/hash
checks.  ``--report-output`` is useful to hand the resulting report back to the
federated orchestrator for a single W&B server curve.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-script", type=Path, default=Path(__file__).with_name("evaluate_ovcoco.py"))
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--all-ann", required=True, type=Path)
    parser.add_argument("--base-ann", required=True, type=Path)
    parser.add_argument("--novel-ann", required=True, type=Path)
    parser.add_argument("--images-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--report-output", type=Path)
    parser.add_argument("--gpus", default="", help="four comma-separated visible GPU tokens")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--wandb-project", required=True)
    parser.add_argument("--wandb-entity", default="")
    parser.add_argument("--wandb-group", required=True)
    parser.add_argument("--wandb-run-name", required=True)
    parser.add_argument("--wandb-run-id", default="")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--wandb-required", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cleanup-shards", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def gpu_tokens(raw: str) -> list[str]:
    source = raw or os.getenv("CUDA_VISIBLE_DEVICES", "") or "0,1,2,3"
    tokens = [token.strip() for token in source.split(",") if token.strip()]
    if len(tokens) != 4 or len(set(tokens)) != 4:
        raise ValueError(f"Expected exactly four distinct GPU tokens, got {tokens}")
    return tokens


def common_command(args: argparse.Namespace) -> list[str]:
    command = [
        sys.executable,
        str(args.eval_script.resolve()),
        "--repo-root",
        str(args.repo_root.resolve()),
        "--checkpoint",
        str(args.checkpoint.resolve()),
        "--all-ann",
        str(args.all_ann.resolve()),
        "--base-ann",
        str(args.base_ann.resolve()),
        "--novel-ann",
        str(args.novel_ann.resolve()),
        "--images-dir",
        str(args.images_dir.resolve()),
        "--output-dir",
        str(args.output_dir.resolve()),
        "--batch",
        str(args.batch),
        "--imgsz",
        str(args.imgsz),
        "--conf",
        str(args.conf),
        "--iou",
        str(args.iou),
        "--max-det",
        str(args.max_det),
        "--workers",
        str(args.workers),
        "--limit",
        str(args.limit),
        "--wandb-project",
        args.wandb_project,
        "--wandb-group",
        args.wandb_group,
        "--wandb-run-name",
        args.wandb_run_name,
        "--wandb-mode",
        args.wandb_mode,
    ]
    if args.wandb_entity:
        command.extend(("--wandb-entity", args.wandb_entity))
    if args.wandb_run_id:
        command.extend(("--wandb-run-id", args.wandb_run_id))
    command.append("--wandb-required" if args.wandb_required else "--no-wandb-required")
    return command


def terminate(processes: list[subprocess.Popen[Any]]) -> None:
    for process in processes:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and any(process.poll() is None for process in processes):
        time.sleep(0.2)
    for process in processes:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    shutil.copy2(source, temporary)
    os.replace(temporary, destination)


def main() -> int:
    args = parse_args()
    if args.batch < 1 or args.workers < 0:
        raise ValueError("batch must be positive and workers non-negative")
    required_files = (
        args.eval_script,
        args.checkpoint,
        args.all_ann,
        args.base_ann,
        args.novel_ann,
    )
    missing = [str(path) for path in required_files if not path.expanduser().resolve().is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required files: {missing}")
    if not args.images_dir.expanduser().resolve().is_dir():
        raise FileNotFoundError(args.images_dir)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stale = list(output_dir.glob("predictions.shard-*-of-004.json"))
    if stale:
        raise FileExistsError(f"Refusing to mix with existing shard files: {stale}")

    tokens = gpu_tokens(args.gpus)
    base = common_command(args)
    processes: list[subprocess.Popen[Any]] = []
    handles: list[Any] = []
    try:
        for index, token in enumerate(tokens):
            command = base + (
                ["--device", "0", "--num-shards", "4", "--shard-index", str(index)]
            )
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = token
            environment["OVOD_NUM_SHARDS"] = "4"
            environment["OVOD_SHARD_INDEX"] = str(index)
            log = (output_dir / f"shard_{index}.log").open("w", encoding="utf-8", buffering=1)
            handles.append(log)
            processes.append(
                subprocess.Popen(
                    command,
                    cwd=args.repo_root.resolve(),
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            )
        while True:
            codes = [process.poll() for process in processes]
            failed = [(index, code) for index, code in enumerate(codes) if code not in (None, 0)]
            if failed:
                terminate(processes)
                raise RuntimeError(f"OV-COCO inference shard failure(s): {failed}")
            if all(code == 0 for code in codes):
                break
            time.sleep(0.5)
    finally:
        for handle in handles:
            handle.close()

    shards = [output_dir / f"predictions.shard-{index:03d}-of-004.json" for index in range(4)]
    missing_shards = [str(path) for path in shards if not path.is_file()]
    if missing_shards:
        raise RuntimeError(f"Workers returned success without shard manifests: {missing_shards}")

    merge = base + ["--merge-shards", *(str(path) for path in shards)]
    merge_log_path = output_dir / "merge.log"
    with merge_log_path.open("w", encoding="utf-8", buffering=1) as merge_log:
        result = subprocess.run(
            merge,
            cwd=args.repo_root.resolve(),
            stdout=merge_log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if result.returncode != 0:
        raise RuntimeError(f"OV-COCO merge/evaluation failed; see {merge_log_path}")

    metrics = output_dir / "metrics.base_novel_all.json"
    if not metrics.is_file():
        raise RuntimeError("Evaluator returned success without metrics.base_novel_all.json")
    report = json.loads(metrics.read_text(encoding="utf-8"))
    if not report.get("single_prediction_set") or not report.get("passed_prompt_guard"):
        raise RuntimeError("Evaluation report lacks the required prompt/single-prediction guarantees")
    if args.report_output:
        atomic_copy(metrics, args.report_output.expanduser().resolve())

    if args.cleanup_shards:
        for path in shards:
            path.unlink()

    compact = {
        "status": "PASS",
        "checkpoint": str(args.checkpoint.resolve()),
        "metrics": str(metrics),
        "report_output": str(args.report_output.resolve()) if args.report_output else None,
        "Base_AP50": report["evaluation"]["Base"]["metrics"]["AP50"],
        "Novel_AP50": report["evaluation"]["Novel"]["metrics"]["AP50"],
        "All_AP50": report["evaluation"]["All"]["metrics"]["AP50"],
        "harmonic_mean_AP50": report["tradeoff"]["harmonic_mean_AP50"],
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
