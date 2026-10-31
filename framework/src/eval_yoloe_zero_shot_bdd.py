#!/usr/bin/env python3
"""Evaluate pretrained YOLOE on BDD100K without any source-domain training."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from ultralytics import YOLOE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="YOLOE text-prompt zero-shot evaluation on a YOLO detection dataset."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--rect", action="store_true")
    return parser.parse_args()


def load_names(data_yaml: Path) -> list[str]:
    with data_yaml.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    names = data.get("names")
    if isinstance(names, list):
        result = [str(name) for name in names]
    elif isinstance(names, dict):
        result = [str(names[key]) for key in sorted(names, key=lambda item: int(item))]
    else:
        raise ValueError(f"Dataset YAML has no valid names list/dict: {data_yaml}")
    if not result:
        raise ValueError(f"Dataset YAML has an empty class list: {data_yaml}")
    return result


def torch_device_name(device: str) -> str:
    """Translate Ultralytics GPU indices (for example, '0') for torch.nn.Module.to."""
    value = str(device).strip()
    if value.isdigit():
        return f"cuda:{value}"
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def git_revision(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_per_class_csv(save_dir: Path, names: list[str], metrics: Any) -> None:
    box = metrics.box
    maps = np.asarray(getattr(box, "maps", []), dtype=float)
    all_ap = np.asarray(getattr(box, "all_ap", []), dtype=float)
    with (save_dir / "per_class_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class_id", "class_name", "AP50", "AP50-95"])
        for class_id, class_name in enumerate(names):
            ap50 = all_ap[class_id, 0] if all_ap.ndim == 2 and class_id < len(all_ap) else float("nan")
            map_50_95 = maps[class_id] if class_id < len(maps) else float("nan")
            writer.writerow([class_id, class_name, float(ap50), float(map_50_95)])


def main() -> None:
    args = parse_args()
    args.checkpoint = args.checkpoint.resolve()
    args.data = args.data.resolve()
    args.project = args.project.resolve()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if not args.data.is_file():
        raise FileNotFoundError(args.data)

    names = load_names(args.data)
    args.project.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("YOLOE zero-shot BDD baseline")
    print(f"checkpoint: {args.checkpoint}")
    print(f"data:       {args.data}")
    print(f"classes:    {names}")
    print("training:   NONE (pretrained checkpoint + text prompts only)")
    print("=" * 72)

    model = YOLOE(str(args.checkpoint))
    model.to(torch_device_name(args.device))
    text_embeddings = model.get_text_pe(names)
    model.set_classes(names, text_embeddings)

    metrics = model.val(
        data=str(args.data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        rect=args.rect,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
        plots=True,
        save_json=True,
        verbose=True,
    )

    save_dir = Path(metrics.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    write_per_class_csv(save_dir, names, metrics)

    box = metrics.box
    summary = {
        "experiment": "YOLOE text-prompt zero-shot BDD100K 8-class baseline",
        "training_used": False,
        "source_datasets_used": [],
        "target_dataset": "BDD100K val",
        "prompt_mode": "text",
        "class_names": names,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "data_yaml": str(args.data),
        "split": args.split,
        "settings": vars(args),
        "metrics": {
            "precision": float(getattr(box, "mp", float("nan"))),
            "recall": float(getattr(box, "mr", float("nan"))),
            "mAP50": float(getattr(box, "map50", float("nan"))),
            "mAP50-95": float(getattr(box, "map", float("nan"))),
            "results_dict": jsonable(metrics.results_dict),
            "speed_ms_per_image": jsonable(metrics.speed),
        },
        "environment": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "hostname": platform.node(),
            "python": sys.version,
            "torch": torch.__version__,
            "cuda_build": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "yoloe_git_revision": git_revision(Path.cwd()),
        },
        "output_dir": str(save_dir),
    }
    with (save_dir / "zero_shot_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(jsonable(summary), handle, indent=2, ensure_ascii=False)

    print("\nZero-shot summary")
    print(f"Precision:  {summary['metrics']['precision']:.6f}")
    print(f"Recall:     {summary['metrics']['recall']:.6f}")
    print(f"mAP50:      {summary['metrics']['mAP50']:.6f}")
    print(f"mAP50-95:   {summary['metrics']['mAP50-95']:.6f}")
    print(f"Output:     {save_dir}")


if __name__ == "__main__":
    main()
