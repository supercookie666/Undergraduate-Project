#!/usr/bin/env python3
"""Evaluate an unfused YOLOE checkpoint with an arbitrary text vocabulary.

The evaluator never fuses or rebuilds the head.  It reads one COCO/LVIS JSON,
uses its category names as the text vocabulary, and returns compact AP/AP50
metrics.  Prediction JSON is temporary unless ``--predictions`` is supplied.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

from prompt_guard import (
    assert_promptable_head,
    assert_same_head_structure,
    bootstrap_repo,
    file_sha256,
    predict_no_fuse,
    set_text_vocabulary,
    state_digest,
    unwrap_network,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--ann", required=True)
    p.add_argument("--images-dir", required=True)
    p.add_argument("--dataset-name", required=True)
    p.add_argument("--evaluator", choices=("coco", "lvis"), default="coco")
    p.add_argument("--output", required=True)
    p.add_argument("--predictions", help="optional prediction JSON to retain")
    p.add_argument("--device", default="0")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--max-det", type=int, default=300)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--expected-classes", type=int, default=0)
    return p.parse_args()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_definition(path: Path, limit: int) -> tuple[list[dict[str, Any]], list[int], list[str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    categories = sorted(payload.get("categories", []), key=lambda x: int(x["id"]))
    ids = [int(c["id"]) for c in categories]
    names = [str(c["name"]).strip() for c in categories]
    if not ids or len(set(ids)) != len(ids) or len(set(names)) != len(names):
        raise ValueError(f"{path}: category IDs/names must be unique and non-empty")
    images = sorted(payload.get("images", []), key=lambda x: int(x["id"]))
    if limit:
        if limit < 1:
            raise ValueError("--limit must be positive or zero")
        images = images[:limit]
    if not images:
        raise ValueError(f"{path}: no images")
    return images, ids, names


def names_sha256(names: list[str]) -> str:
    return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()


def resolve_image(directory: Path, filename: str) -> Path:
    candidates = [directory / filename, directory / Path(filename).name]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Image not found for {filename!r} below {directory}")


def result_predictions(result: Any, image: Mapping[str, Any], category_ids: list[int]) -> list[dict[str, Any]]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.detach().cpu().float()
    conf = boxes.conf.detach().cpu().float()
    cls = boxes.cls.detach().cpu().float()
    width, height = float(image["width"]), float(image["height"])
    out: list[dict[str, Any]] = []
    for coords, score, raw_cls in zip(xyxy, conf, cls):
        c = int(round(float(raw_cls)))
        if not math.isclose(float(raw_cls), c, abs_tol=1e-5) or not 0 <= c < len(category_ids):
            raise ValueError(f"Invalid predicted class index {float(raw_cls)}")
        x1 = max(0.0, min(width, float(coords[0])))
        y1 = max(0.0, min(height, float(coords[1])))
        x2 = max(0.0, min(width, float(coords[2])))
        y2 = max(0.0, min(height, float(coords[3])))
        if x2 <= x1 or y2 <= y1:
            continue
        out.append({"image_id": int(image["id"]), "category_id": int(category_ids[c]), "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score)})
    return out


def evaluate_coco(ann: Path, predictions: list[dict[str, Any]]) -> dict[str, float]:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(predictions, f)
        pred_path = f.name
    try:
        gt = COCO(str(ann))
        if predictions:
            dt = gt.loadRes(pred_path)
        else:
            # Several pycocotools releases reject loadRes([]).  Build the
            # equivalent empty result index so catastrophic forgetting is
            # reported as AP=0 instead of crashing the experiment.
            dt = COCO()
            dt.dataset = {
                "images": list(gt.dataset.get("images", [])),
                "categories": list(gt.dataset.get("categories", [])),
                "annotations": [],
            }
            dt.createIndex()
        ev = COCOeval(gt, dt, "bbox")
        ev.evaluate(); ev.accumulate()
        stats = [float(x) for x in ev.stats] if ev.stats is not None else []
        # summarize() populates stats for pycocotools versions that delay it.
        if len(stats) < 12:
            ev.summarize(); stats = [float(x) for x in ev.stats]
        return {"AP": stats[0], "AP50": stats[1], "AP75": stats[2], "AP_small": stats[3], "AP_medium": stats[4], "AP_large": stats[5], "AR_1": stats[6], "AR_10": stats[7], "AR_100": stats[8], "AR_small": stats[9], "AR_medium": stats[10], "AR_large": stats[11]}
    finally:
        Path(pred_path).unlink(missing_ok=True)


def evaluate_lvis(ann: Path, predictions: list[dict[str, Any]]) -> dict[str, float]:
    from lvis import LVIS, LVISResults, LVISEval

    # lvis-api assumes at least one result and indexes result_anns[0].  An
    # empty detection list is a valid (albeit zero-score) model outcome, so
    # report it explicitly instead of aborting the complete FL experiment.
    if not predictions:
        return {
            "AP": 0.0,
            "AP50": 0.0,
            "AP75": 0.0,
            "APs": 0.0,
            "APm": 0.0,
            "APl": 0.0,
            "APr": 0.0,
            "APc": 0.0,
            "APf": 0.0,
            "AR@300": 0.0,
            "ARs@300": 0.0,
            "ARm@300": 0.0,
            "ARl@300": 0.0,
        }

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(predictions, f)
        pred_path = f.name
    try:
        gt = LVIS(str(ann))
        dt = LVISResults(gt, pred_path)
        ev = LVISEval(gt, dt, "bbox")
        ev.run()
        raw = getattr(ev, "results", {}) or {}
        # LVIS uses AP, AP50, AP75 and area/frequency breakdowns.  Keep all
        # numeric values so the report remains useful across lvis versions.
        return {str(k): float(v) for k, v in raw.items() if isinstance(v, (int, float))}
    finally:
        Path(pred_path).unlink(missing_ok=True)


def main() -> int:
    args = parse_args()
    if args.batch < 1 or args.workers < 0:
        raise ValueError("batch must be positive and workers non-negative")
    repo = bootstrap_repo(args.repo_root)
    assert repo is not None
    os.chdir(repo)
    # Register the stable custom class before torch deserializes a residual
    # checkpoint.  This is a no-op for ordinary YOLOE checkpoints.
    from retention_modules import get_retention_model_class

    get_retention_model_class()
    from ultralytics import YOLOE

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    ann = Path(args.ann).expanduser().resolve()
    images_dir = Path(args.images_dir).expanduser().resolve()
    if not checkpoint.is_file() or not ann.is_file() or not images_dir.is_dir():
        raise FileNotFoundError(f"Missing checkpoint/annotation/images: {checkpoint}, {ann}, {images_dir}")
    images, category_ids, names = load_definition(ann, args.limit)
    if args.expected_classes and len(names) != args.expected_classes:
        raise ValueError(f"Expected {args.expected_classes} classes, annotation has {len(names)}")

    model = YOLOE(str(checkpoint), task="detect")
    before_head = assert_promptable_head(model, expected_embed=512)
    before_state = state_digest(model)
    set_text_vocabulary(model, names)
    after_head = assert_promptable_head(model, expected_embed=512)
    assert_same_head_structure(before_head, after_head)
    if state_digest(model) != before_state:
        raise RuntimeError("Changing the text vocabulary changed learned tensors")

    network = unwrap_network(model)
    retention_method = getattr(network, "retention_method", None)
    retention: dict[str, Any] = {"method": retention_method or "ordinary_yoloe"}
    if retention_method == "gated":
        probabilities = network.prompt_gate_probabilities()
        if probabilities.numel() != len(names):
            raise RuntimeError(
                f"Prompt gate returned {probabilities.numel()} values for {len(names)} classes"
            )
        threshold = float(network.retention_gate_threshold)
        adapted = int((probabilities >= threshold).sum().item())
        retention.update(
            {
                "router": "learned_text_embedding_gate",
                "threshold": threshold,
                "adapted_classes": adapted,
                "frozen_base_classes": len(names) - adapted,
                "gate_probability_min": float(probabilities.min().item()),
                "gate_probability_mean": float(probabilities.mean().item()),
                "gate_probability_max": float(probabilities.max().item()),
            }
        )
    elif retention_method == "zira_kd":
        retention.update(
            {
                "router": "residual_path_for_all_prompts",
                "teacher": "frozen_original_yoloe_path",
            }
        )

    predictions: list[dict[str, Any]] = []
    for start in range(0, len(images), args.batch):
        batch_images = images[start : start + args.batch]
        paths = [resolve_image(images_dir, str(row["file_name"])) for row in batch_images]
        results = predict_no_fuse(model, [str(p) for p in paths], device=args.device, batch=args.batch, imgsz=args.imgsz, conf=args.conf, iou=args.iou, max_det=args.max_det, agnostic_nms=False, augment=False, half=False, save=False, verbose=False, workers=args.workers)
        if len(results) != len(batch_images):
            raise RuntimeError(f"Prediction count mismatch: {len(results)} != {len(batch_images)}")
        for result, row, expected in zip(results, batch_images, paths):
            if Path(result.path).expanduser().resolve() != expected:
                raise RuntimeError("Ultralytics changed prediction order/path")
            predictions.extend(result_predictions(result, row, category_ids))

    assert_same_head_structure(before_head, assert_promptable_head(model, expected_embed=512))
    if state_digest(model) != before_state:
        raise RuntimeError("Inference changed learned tensors")
    metrics = evaluate_coco(ann, predictions) if args.evaluator == "coco" else evaluate_lvis(ann, predictions)
    report = {"schema_version": 2, "dataset": args.dataset_name, "evaluator": args.evaluator, "checkpoint": str(checkpoint), "checkpoint_sha256": file_sha256(checkpoint), "annotation": str(ann), "annotation_sha256": file_sha256(ann), "classes": len(names), "class_names_sha256": names_sha256(names), "images": len(images), "predictions": len(predictions), "metrics": metrics, "retention": retention, "inference": {"device": args.device, "batch": args.batch, "imgsz": args.imgsz, "conf": args.conf, "iou": args.iou, "max_det": args.max_det, "fuse": False}}
    if args.predictions:
        atomic_json(Path(args.predictions).expanduser().resolve(), predictions)
        report["predictions_path"] = str(Path(args.predictions).expanduser().resolve())
    atomic_json(Path(args.output).expanduser().resolve(), report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
