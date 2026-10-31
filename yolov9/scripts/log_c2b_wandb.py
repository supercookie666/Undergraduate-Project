#!/usr/bin/env python3
"""Best-effort W&B logging for C2B YOLOv9 runs.

This intentionally never fails the training job. If wandb is unavailable or the
node is not logged in, local YOLOv9 outputs remain the source of truth.
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--job-type", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--round", type=int)
    p.add_argument("--client", type=int)
    p.add_argument("--project", default=os.environ.get("WANDB_PROJECT", "c2b_yolov9_fedavg"))
    return p.parse_args()


def read_metrics(path: Path) -> list[dict]:
    if not path.exists():
        return []
    text = path.read_text(errors="ignore").splitlines()
    if not text:
        return []
    rows = []
    reader = csv.DictReader(text)
    for idx, row in enumerate(reader):
        metrics = {}
        for key, value in row.items():
            if key is None:
                continue
            clean_key = key.strip()
            try:
                metrics[clean_key] = float(str(value).strip())
            except (TypeError, ValueError):
                continue
        if "epoch" not in metrics:
            metrics["epoch"] = idx
        rows.append(metrics)
    return rows


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    try:
        import wandb
    except Exception as exc:
        print(f"[W&B] skipped: import failed: {exc}")
        return

    config = {
        "experiment": args.experiment,
        "round": args.round,
        "client": args.client,
        "run_dir": str(run_dir),
    }
    try:
        run = wandb.init(
            project=args.project,
            group=args.experiment,
            name=args.run_name,
            job_type=args.job_type,
            config={k: v for k, v in config.items() if v is not None},
            reinit=True,
        )
    except Exception as exc:
        print(f"[W&B] skipped: init failed: {exc}")
        return

    for metrics_file in [run_dir / "results.csv", run_dir / "results.txt"]:
        for metrics in read_metrics(metrics_file):
            step = int(metrics.get("epoch", 0))
            wandb.log(metrics, step=step)

    for rel in [
        "results.csv",
        "results.txt",
        "hyp.yaml",
        "opt.yaml",
        "weights/best.pt",
        "weights/last.pt",
    ]:
        path = run_dir / rel
        if path.exists():
            try:
                wandb.save(str(path), base_path=str(run_dir))
            except Exception as exc:
                print(f"[W&B] save skipped for {path}: {exc}")

    try:
        run.finish()
    except Exception:
        pass
    print(f"[W&B] logged {args.run_name} from {run_dir}")


if __name__ == "__main__":
    main()
