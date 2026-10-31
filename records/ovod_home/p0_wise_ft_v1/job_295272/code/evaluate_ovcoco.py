#!/usr/bin/env python3
"""Prompt-preserving OV-COCO Base/Novel/All detection evaluation.

Inference is performed once with the ordered All-65 vocabulary.  The exact same
COCO prediction list is then evaluated three times by changing only
``COCOeval.params.catIds``.  Multi-GPU use is process-level sharding: produce
one shard per GPU and run this script again with ``--merge-shards``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch

from prompt_guard import (
    PromptabilityError,
    assert_promptable_head,
    assert_same_head_structure,
    assert_ultralytics_origin,
    bootstrap_repo,
    file_sha256,
    normalize_vocabulary,
    predict_no_fuse,
    set_text_vocabulary,
    state_digest,
)


COCO_STAT_NAMES = (
    "AP",
    "AP50",
    "AP75",
    "AP_small",
    "AP_medium",
    "AP_large",
    "AR_1",
    "AR_10",
    "AR_100",
    "AR_small",
    "AR_medium",
    "AR_large",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--all-ann", required=True, help="OV-COCO All-65 validation JSON")
    parser.add_argument("--base-ann", required=True, help="JSON identifying the 48 Base category IDs")
    parser.add_argument("--novel-ann", required=True, help="JSON identifying the 17 Novel category IDs")
    parser.add_argument("--base-category-ids", nargs="*", type=int)
    parser.add_argument("--novel-category-ids", nargs="*", type=int)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="0", help="GPU visible to this shard, or auto")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--expected-base", type=int, default=48)
    parser.add_argument("--expected-novel", type=int, default=17)
    parser.add_argument("--expected-all", type=int, default=65)
    parser.add_argument("--expected-embed", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0, help="first N images; 0 is full val")
    parser.add_argument("--num-shards", type=int)
    parser.add_argument("--shard-index", type=int)
    parser.add_argument(
        "--merge-shards",
        nargs="+",
        help="merge shard manifest JSONs and evaluate; skips model inference",
    )
    parser.add_argument("--wandb-project", required=True)
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-group", default="ovcoco-evaluation")
    parser.add_argument("--wandb-run-name", required=True)
    parser.add_argument("--wandb-run-id")
    parser.add_argument(
        "--wandb-mode", choices=("online", "offline", "disabled"), default="online"
    )
    parser.add_argument("--wandb-required", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _atomic_json_dump(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _integer_ids(values: Iterable[Any], *, label: str) -> list[int]:
    result = [int(value) for value in values]
    if len(set(result)) != len(result):
        raise ValueError(f"Duplicate {label} category IDs")
    return result


def _split_ids(
    split_payload: Mapping[str, Any], all_ids: set[int], explicit: Sequence[int] | None
) -> list[int]:
    if explicit:
        return sorted(_integer_ids(explicit, label="explicit split"))
    listed = {
        int(category["id"])
        for category in split_payload.get("categories", [])
        if int(category["id"]) in all_ids
    }
    used = {
        int(annotation["category_id"])
        for annotation in split_payload.get("annotations", [])
        if int(annotation["category_id"]) in all_ids
    }
    # Some split JSONs retain all category metadata while filtering annotations.
    selected = used if listed == all_ids and used and used != all_ids else listed
    if not selected:
        selected = used
    return sorted(selected)


def load_ovcoco_definition(args: argparse.Namespace) -> dict[str, Any]:
    paths = {
        "all": Path(args.all_ann).expanduser().resolve(),
        "base": Path(args.base_ann).expanduser().resolve(),
        "novel": Path(args.novel_ann).expanduser().resolve(),
    }
    for label, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {label} annotation JSON: {path}")
    all_payload = _load_json(paths["all"])
    categories = sorted(all_payload.get("categories", []), key=lambda item: int(item["id"]))
    all_ids = _integer_ids((item["id"] for item in categories), label="All")
    all_names = normalize_vocabulary(item["name"] for item in categories)
    if len(all_ids) != args.expected_all:
        raise ValueError(f"Expected {args.expected_all} All classes, found {len(all_ids)}")
    base_ids = _split_ids(_load_json(paths["base"]), set(all_ids), args.base_category_ids)
    novel_ids = _split_ids(_load_json(paths["novel"]), set(all_ids), args.novel_category_ids)
    if len(base_ids) != args.expected_base:
        raise ValueError(
            f"Expected {args.expected_base} Base IDs, derived {len(base_ids)}; "
            "pass --base-category-ids explicitly if split metadata is ambiguous"
        )
    if len(novel_ids) != args.expected_novel:
        raise ValueError(
            f"Expected {args.expected_novel} Novel IDs, derived {len(novel_ids)}; "
            "pass --novel-category-ids explicitly if split metadata is ambiguous"
        )
    if set(base_ids) & set(novel_ids):
        raise ValueError("Base and Novel category IDs overlap")
    if set(base_ids) | set(novel_ids) != set(all_ids):
        raise ValueError("Base and Novel IDs must partition All-65 exactly")
    images = sorted(all_payload.get("images", []), key=lambda item: int(item["id"]))
    if args.limit:
        if args.limit < 1:
            raise ValueError("--limit must be positive or zero")
        images = images[: args.limit]
    if not images:
        raise ValueError("All annotation JSON contains no selected images")
    image_ids = _integer_ids((item["id"] for item in images), label="image")
    return {
        "paths": paths,
        "all_payload": all_payload,
        "categories": categories,
        "all_ids": all_ids,
        "all_names": all_names,
        "base_ids": base_ids,
        "novel_ids": novel_ids,
        "images": images,
        "image_ids": image_ids,
    }


def _sequence_sha256(values: Sequence[int]) -> str:
    return hashlib.sha256(",".join(map(str, values)).encode("ascii")).hexdigest()


def _resolve_image(images_dir: Path, file_name: str) -> Path:
    relative = Path(file_name)
    candidates = [images_dir / relative, images_dir / relative.name]
    existing = []
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_file() and resolved not in existing:
            existing.append(resolved)
    if len(existing) != 1:
        raise FileNotFoundError(
            f"Could not resolve exactly one image for COCO file_name={file_name!r}; "
            f"candidates={candidates}, existing={existing}"
        )
    return existing[0]


def _result_names(result: Any) -> list[str]:
    names = result.names
    if isinstance(names, Mapping):
        return [str(names[index]) for index in range(len(names))]
    return [str(value) for value in names]


def _to_coco_predictions(
    result: Any,
    image: Mapping[str, Any],
    category_ids: Sequence[int],
    vocabulary: Sequence[str],
) -> list[dict[str, Any]]:
    if _result_names(result) != list(vocabulary):
        raise PromptabilityError("Predictor names do not match the active All-65 vocabulary")
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.detach().cpu().float()
    confidence = boxes.conf.detach().cpu().float()
    classes = boxes.cls.detach().cpu().float()
    width, height = float(image["width"]), float(image["height"])
    predictions: list[dict[str, Any]] = []
    for coordinates, score, raw_class in zip(xyxy, confidence, classes):
        class_value = float(raw_class)
        class_index = int(round(class_value))
        if not math.isclose(class_value, class_index, abs_tol=1e-6):
            raise PromptabilityError(f"Non-integer class index: {class_value}")
        if not 0 <= class_index < len(category_ids):
            raise PromptabilityError(f"Class index outside All vocabulary: {class_index}")
        x1 = max(0.0, min(width, float(coordinates[0])))
        y1 = max(0.0, min(height, float(coordinates[1])))
        x2 = max(0.0, min(width, float(coordinates[2])))
        y2 = max(0.0, min(height, float(coordinates[3])))
        box_width, box_height = x2 - x1, y2 - y1
        if box_width <= 0.0 or box_height <= 0.0:
            continue
        predictions.append(
            {
                "image_id": int(image["id"]),
                "category_id": int(category_ids[class_index]),
                "bbox": [x1, y1, box_width, box_height],
                "score": float(score),
            }
        )
    return predictions


def _device_for_process(requested: str) -> str:
    if requested != "auto":
        return requested
    local_rank = int(os.getenv("LOCAL_RANK", os.getenv("SLURM_LOCALID", "0")))
    return str(local_rank)


def resolve_sharding(args: argparse.Namespace) -> tuple[int, int]:
    num_shards = args.num_shards
    if num_shards is None:
        num_shards = int(os.getenv("OVOD_NUM_SHARDS", "1"))
    shard_index = args.shard_index
    if shard_index is None:
        shard_index = int(os.getenv("OVOD_SHARD_INDEX", "0"))
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError(f"Invalid shard {shard_index}/{num_shards}")
    return num_shards, shard_index


def predict_shard(
    args: argparse.Namespace,
    definition: Mapping[str, Any],
    checkpoint: Path,
    output_dir: Path,
) -> tuple[Path, dict[str, Any]]:
    from ultralytics import YOLOE

    num_shards, shard_index = resolve_sharding(args)
    selected_images = definition["images"][shard_index::num_shards]
    if not selected_images:
        raise ValueError(f"Shard {shard_index}/{num_shards} has no images")
    images_dir = Path(args.images_dir).expanduser().resolve()
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    checkpoint_sha256_before = file_sha256(checkpoint)
    model = YOLOE(str(checkpoint), task="detect")
    initial_head = assert_promptable_head(model, expected_embed=args.expected_embed)
    learned_state = state_digest(model)
    set_text_vocabulary(model, definition["all_names"])
    after_vocabulary = assert_promptable_head(model, expected_embed=args.expected_embed)
    assert_same_head_structure(initial_head, after_vocabulary)
    if state_digest(model) != learned_state:
        raise PromptabilityError("Setting All-65 vocabulary changed learned tensors")

    device = _device_for_process(args.device)
    predictions: list[dict[str, Any]] = []
    for start in range(0, len(selected_images), args.batch):
        image_batch = selected_images[start : start + args.batch]
        paths = [_resolve_image(images_dir, image["file_name"]) for image in image_batch]
        results = predict_no_fuse(
            model,
            [str(path) for path in paths],
            device=device,
            batch=args.batch,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            max_det=args.max_det,
            agnostic_nms=False,
            augment=False,
            half=False,
            save=False,
            verbose=False,
            workers=args.workers,
        )
        if len(results) != len(image_batch):
            raise PromptabilityError(
                f"Predict returned {len(results)} results for {len(image_batch)} images"
            )
        for result, image, expected_path in zip(results, image_batch, paths):
            result_path = Path(result.path).expanduser().resolve()
            if result_path != expected_path:
                raise PromptabilityError(
                    f"Prediction order/path mismatch: {result_path} != {expected_path}"
                )
            predictions.extend(
                _to_coco_predictions(
                    result,
                    image,
                    definition["all_ids"],
                    definition["all_names"],
                )
            )

    final_head = assert_promptable_head(model, expected_embed=args.expected_embed)
    assert_same_head_structure(initial_head, final_head)
    final_state = state_digest(model)
    if final_state != learned_state:
        raise PromptabilityError("No-fuse inference changed learned tensors")
    checkpoint_sha256_after = file_sha256(checkpoint)
    if checkpoint_sha256_after != checkpoint_sha256_before:
        raise PromptabilityError("Checkpoint file changed during read-only evaluation")
    image_ids = [int(image["id"]) for image in selected_images]
    shard_payload = {
        "schema_version": 1,
        "kind": "ovcoco_prediction_shard",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha256_before,
        "checkpoint_sha256_after": checkpoint_sha256_after,
        "all_ann": str(definition["paths"]["all"]),
        "all_ann_sha256": file_sha256(definition["paths"]["all"]),
        "category_ids": definition["all_ids"],
        "category_names": definition["all_names"],
        "base_category_ids": definition["base_ids"],
        "novel_category_ids": definition["novel_ids"],
        "evaluation_image_count": len(definition["image_ids"]),
        "evaluation_image_ids_sha256": _sequence_sha256(definition["image_ids"]),
        "num_shards": num_shards,
        "shard_index": shard_index,
        "image_ids": image_ids,
        "prediction_count": len(predictions),
        "predictions": predictions,
        "learned_state_sha256_before": learned_state,
        "learned_state_sha256_after": final_state,
        "head_before": initial_head,
        "head_after": final_head,
        "inference": {
            "vocabulary": "All-65",
            "fuse": False,
            "half": False,
            "device": device,
            "batch": args.batch,
            "imgsz": args.imgsz,
            "conf": args.conf,
            "iou": args.iou,
            "max_det": args.max_det,
            "agnostic_nms": False,
            "augment": False,
        },
    }
    shard_path = output_dir / f"predictions.shard-{shard_index:03d}-of-{num_shards:03d}.json"
    _atomic_json_dump(shard_payload, shard_path)
    return shard_path, shard_payload


def merge_shard_payloads(
    shard_paths: Sequence[Path], definition: Mapping[str, Any], checkpoint: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payloads = [_load_json(path) for path in shard_paths]
    if not payloads:
        raise ValueError("No shard files supplied")
    reference = payloads[0]
    invariant_keys = (
        "schema_version",
        "kind",
        "checkpoint_sha256",
        "all_ann_sha256",
        "category_ids",
        "category_names",
        "base_category_ids",
        "novel_category_ids",
        "evaluation_image_count",
        "evaluation_image_ids_sha256",
        "num_shards",
    )
    for path, payload in zip(shard_paths, payloads):
        for key in invariant_keys:
            if payload.get(key) != reference.get(key):
                raise ValueError(f"Shard invariant {key!r} differs in {path}")
        reference_inference = dict(reference["inference"])
        payload_inference = dict(payload["inference"])
        reference_inference.pop("device", None)
        payload_inference.pop("device", None)
        if payload_inference != reference_inference:
            raise ValueError(f"Shard inference settings differ in {path}")
    if reference["checkpoint_sha256"] != file_sha256(checkpoint):
        raise ValueError("Shard checkpoint digest differs from --checkpoint")
    if reference["all_ann_sha256"] != file_sha256(definition["paths"]["all"]):
        raise ValueError("Shard annotation digest differs from --all-ann")
    if reference["category_ids"] != definition["all_ids"]:
        raise ValueError("Shard All category order differs from current annotation")
    if reference["base_category_ids"] != definition["base_ids"]:
        raise ValueError("Shard Base category IDs differ from current split")
    if reference["novel_category_ids"] != definition["novel_ids"]:
        raise ValueError("Shard Novel category IDs differ from current split")

    expected_num_shards = int(reference["num_shards"])
    indices = [int(payload["shard_index"]) for payload in payloads]
    if len(payloads) != expected_num_shards or set(indices) != set(range(expected_num_shards)):
        raise ValueError(
            f"Need exactly shard indices 0..{expected_num_shards - 1}, got {sorted(indices)}"
        )
    seen_images: set[int] = set()
    predictions: list[dict[str, Any]] = []
    for path, payload in zip(shard_paths, payloads):
        image_ids = {int(value) for value in payload["image_ids"]}
        overlap = seen_images & image_ids
        if overlap:
            raise ValueError(f"Shard image overlap in {path}: {sorted(overlap)[:10]}")
        seen_images |= image_ids
        for prediction in payload["predictions"]:
            if int(prediction["image_id"]) not in image_ids:
                raise ValueError(f"Prediction belongs to another shard in {path}")
        predictions.extend(payload["predictions"])
    if seen_images != set(definition["image_ids"]):
        missing = sorted(set(definition["image_ids"]) - seen_images)
        extra = sorted(seen_images - set(definition["image_ids"]))
        raise ValueError(f"Merged shard image coverage mismatch; missing={missing[:10]}, extra={extra[:10]}")
    predictions.sort(
        key=lambda item: (
            int(item["image_id"]),
            int(item["category_id"]),
            -float(item["score"]),
            tuple(float(value) for value in item["bbox"]),
        )
    )
    manifest = {
        "schema_version": 1,
        "kind": "ovcoco_merged_predictions",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": reference["checkpoint_sha256"],
        "all_ann": str(definition["paths"]["all"]),
        "all_ann_sha256": reference["all_ann_sha256"],
        "category_ids": reference["category_ids"],
        "category_names": reference["category_names"],
        "base_category_ids": reference["base_category_ids"],
        "novel_category_ids": reference["novel_category_ids"],
        "image_ids": definition["image_ids"],
        "prediction_count": len(predictions),
        "source_shards": [str(path) for path in shard_paths],
        "inference": {
            **{
                key: value
                for key, value in reference["inference"].items()
                if key != "device"
            },
            "devices": [payload["inference"].get("device") for payload in payloads],
        },
    }
    return predictions, manifest


def _empty_coco_results(coco_gt: Any) -> Any:
    from pycocotools.coco import COCO

    coco_dt = COCO()
    coco_dt.dataset = {
        "images": list(coco_gt.dataset.get("images", [])),
        "categories": list(coco_gt.dataset.get("categories", [])),
        "annotations": [],
    }
    coco_dt.createIndex()
    return coco_dt


def coco_evaluate_once(
    coco_gt: Any,
    predictions: Sequence[Mapping[str, Any]],
    image_ids: Sequence[int],
    category_ids: Sequence[int],
) -> dict[str, Any]:
    from pycocotools.cocoeval import COCOeval

    # COCO.loadRes mutates each annotation dict.  Give every split a fresh,
    # identical copy so Base/Novel/All truly consume the same raw predictions.
    fresh_predictions = [
        {
            "image_id": int(item["image_id"]),
            "category_id": int(item["category_id"]),
            "bbox": [float(value) for value in item["bbox"]],
            "score": float(item["score"]),
        }
        for item in predictions
    ]
    coco_dt = coco_gt.loadRes(fresh_predictions) if fresh_predictions else _empty_coco_results(coco_gt)
    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.params.imgIds = list(image_ids)
    evaluator.params.catIds = list(category_ids)
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    summary = capture.getvalue().strip()
    print(summary)
    values = [float(value) for value in evaluator.stats.tolist()]
    return {
        "category_count": len(category_ids),
        "category_ids": list(category_ids),
        "image_count": len(image_ids),
        "metrics": dict(zip(COCO_STAT_NAMES, values)),
        "summary": summary,
        "coco_max_dets": list(evaluator.params.maxDets),
    }


def harmonic_mean(left: float, right: float) -> float:
    if left <= 0.0 or right <= 0.0:
        return 0.0
    return 2.0 * left * right / (left + right)


def evaluate_same_predictions(
    args: argparse.Namespace,
    definition: Mapping[str, Any],
    predictions: Sequence[Mapping[str, Any]],
    predictions_path: Path,
    manifest: Mapping[str, Any],
    output_dir: Path,
) -> tuple[Path, dict[str, Any]]:
    from pycocotools.coco import COCO

    coco_gt = COCO(str(definition["paths"]["all"]))
    evaluations = {
        "Base": coco_evaluate_once(
            coco_gt, predictions, definition["image_ids"], definition["base_ids"]
        ),
        "Novel": coco_evaluate_once(
            coco_gt, predictions, definition["image_ids"], definition["novel_ids"]
        ),
        "All": coco_evaluate_once(
            coco_gt, predictions, definition["image_ids"], definition["all_ids"]
        ),
    }
    tradeoff = {
        "harmonic_mean_AP": harmonic_mean(
            evaluations["Base"]["metrics"]["AP"], evaluations["Novel"]["metrics"]["AP"]
        ),
        "harmonic_mean_AP50": harmonic_mean(
            evaluations["Base"]["metrics"]["AP50"],
            evaluations["Novel"]["metrics"]["AP50"],
        ),
    }
    report = {
        "schema_version": 1,
        "passed_prompt_guard": True,
        "single_prediction_set": True,
        "predictions": {
            "path": str(predictions_path),
            "sha256": file_sha256(predictions_path),
            "count": len(predictions),
        },
        "manifest": manifest,
        "evaluation": evaluations,
        "tradeoff": tradeoff,
        "partial_evaluation": bool(args.limit),
    }
    metrics_path = output_dir / "metrics.base_novel_all.json"
    _atomic_json_dump(report, metrics_path)
    return metrics_path, report


def upload_evaluation_to_wandb(
    args: argparse.Namespace,
    report: Mapping[str, Any],
    predictions_path: Path,
    metrics_path: Path,
) -> None:
    if args.wandb_mode == "disabled":
        if args.wandb_required:
            raise ValueError("--wandb-required conflicts with --wandb-mode disabled")
        return
    if importlib.util.find_spec("wandb") is None:
        if args.wandb_required:
            raise ModuleNotFoundError("wandb is required for OV-COCO evaluation")
        return
    import wandb

    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        group=args.wandb_group,
        name=args.wandb_run_name,
        id=args.wandb_run_id,
        resume="allow" if args.wandb_run_id else None,
        job_type="ovcoco-evaluation",
        mode=args.wandb_mode,
        config=report["manifest"],
    )
    try:
        metrics: dict[str, float] = {}
        for split, result in report["evaluation"].items():
            for name, value in result["metrics"].items():
                metrics[f"ovcoco/{split}/{name}"] = float(value)
        for name, value in report["tradeoff"].items():
            metrics[f"ovcoco/tradeoff/{name}"] = float(value)
        run.log(metrics)
        artifact = wandb.Artifact(f"{args.wandb_run_name}-ovcoco", type="evaluation")
        artifact.add_file(str(predictions_path), name="predictions.json")
        artifact.add_file(str(metrics_path), name="metrics.base_novel_all.json")
        run.log_artifact(artifact)
        run.summary["predictions_sha256"] = report["predictions"]["sha256"]
        run.summary["same_predictions_for_all_splits"] = True
    finally:
        run.finish()


def main() -> int:
    args = parse_args()
    if args.batch < 1 or args.workers < 0:
        raise ValueError("batch must be positive and workers non-negative")
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint.is_file() or checkpoint.suffix != ".pt":
        raise FileNotFoundError(f"Checkpoint is not a local .pt file: {checkpoint}")
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    definition = load_ovcoco_definition(args)

    repo_root = bootstrap_repo(args.repo_root)
    assert repo_root is not None
    os.chdir(repo_root)
    origin = assert_ultralytics_origin(repo_root)

    if args.merge_shards:
        shard_paths = [Path(value).expanduser().resolve() for value in args.merge_shards]
        for path in shard_paths:
            if not path.is_file():
                raise FileNotFoundError(f"Shard file not found: {path}")
        predictions, manifest = merge_shard_payloads(shard_paths, definition, checkpoint)
    else:
        shard_path, shard_payload = predict_shard(args, definition, checkpoint, output_dir)
        if int(shard_payload["num_shards"]) > 1:
            print(
                json.dumps(
                    {
                        "status": "shard_complete",
                        "shard": str(shard_path),
                        "next": "rerun with --merge-shards and every shard JSON",
                    },
                    indent=2,
                )
            )
            return 0
        predictions = shard_payload["predictions"]
        manifest = {
            key: value
            for key, value in shard_payload.items()
            if key not in {"predictions"}
        }
        manifest["source_shards"] = [str(shard_path)]

    manifest = dict(manifest)
    manifest["ultralytics_origin"] = str(origin)
    predictions_path = output_dir / "predictions.all65.json"
    _atomic_json_dump(predictions, predictions_path)
    merged_manifest_path = output_dir / "predictions.all65.manifest.json"
    manifest["predictions_sha256"] = file_sha256(predictions_path)
    _atomic_json_dump(manifest, merged_manifest_path)
    metrics_path, report = evaluate_same_predictions(
        args,
        definition,
        predictions,
        predictions_path,
        manifest,
        output_dir,
    )
    upload_evaluation_to_wandb(args, report, predictions_path, metrics_path)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
