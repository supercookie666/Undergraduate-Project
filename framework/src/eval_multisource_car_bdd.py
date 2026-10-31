#!/usr/bin/env python3
"""Evaluate either pristine zero-shot YOLOE or a trained car-only global checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from ultralytics import YOLOE

from eval_yoloe_zero_shot_bdd import load_names, torch_device_name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--mode", choices=["zero-shot", "trained"], required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--wandb-project", required=True)
    parser.add_argument("--wandb-group", required=True)
    parser.add_argument("--baseline-summary", type=Path)
    args = parser.parse_args()

    names = load_names(args.data)
    model = YOLOE(str(args.checkpoint))
    if args.mode == "zero-shot":
        model.to(torch_device_name(args.device))
        model.set_classes(names, model.get_text_pe(names))

    metrics = model.val(
        data=str(args.data),
        split="val",
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        conf=0.001,
        iou=0.7,
        max_det=300,
        rect=False,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
        plots=True,
        save_json=True,
        verbose=True,
    )
    save_dir = Path(metrics.save_dir)
    box = metrics.box
    result = {
        "mode": args.mode,
        "checkpoint": str(args.checkpoint.resolve()),
        "data": str(args.data.resolve()),
        "class_names": names,
        "precision": float(box.mp),
        "recall": float(box.mr),
        "mAP50": float(box.map50),
        "mAP50-95": float(box.map),
        "speed_ms_per_image": {key: float(value) for key, value in metrics.speed.items()},
    }
    if args.baseline_summary and args.baseline_summary.is_file():
        baseline = json.loads(args.baseline_summary.read_text(encoding="utf-8"))
        result["baseline_mAP50"] = float(baseline["mAP50"])
        result["baseline_mAP50-95"] = float(baseline["mAP50-95"])
        result["delta_mAP50"] = result["mAP50"] - result["baseline_mAP50"]
        result["delta_mAP50-95"] = result["mAP50-95"] - result["baseline_mAP50-95"]

    summary_path = save_dir / "summary.json"
    summary_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    maps = np.asarray(box.maps, dtype=float)
    all_ap = np.asarray(box.all_ap, dtype=float)
    with (save_dir / "per_class_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class_id", "class_name", "AP50", "AP50-95"])
        for class_id, class_name in enumerate(names):
            writer.writerow([class_id, class_name, float(all_ap[class_id, 0]), float(maps[class_id])])

    try:
        import wandb
        run = wandb.init(
            project=args.wandb_project,
            entity=os.environ.get("WANDB_ENTITY") or None,
            group=args.wandb_group,
            job_type="evaluation",
            name=f"{args.wandb_group}_{args.name}",
            mode=os.environ.get("WANDB_MODE", "online"),
            config={"mode": args.mode, "checkpoint": str(args.checkpoint), "data": str(args.data)},
            reinit=True,
        )
        wandb.log({f"bdd/{key}": value for key, value in result.items() if isinstance(value, (int, float))})
        wandb.save(str(summary_path))
        wandb.save(str(save_dir / "per_class_metrics.csv"))
        run.finish()
    except Exception as exc:
        print(f"[WARN] Evaluation W&B logging failed: {exc}")

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
