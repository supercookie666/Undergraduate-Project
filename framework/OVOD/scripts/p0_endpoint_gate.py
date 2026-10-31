#!/usr/bin/env python3
"""P0 endpoint-only forgetting decomposition for text-prompt YOLOE.

This program deliberately does not train, interpolate, fuse, export, or mutate a
checkpoint.  It separates five stages that ordinary post-NMS AP conflates:

1. raw decoded-box geometry before confidence filtering and NMS;
2. score-ranked proposal recall without NMS;
3. correct-text discrimination at score-independent spatial locations;
4. class-agnostic versus class-aware NMS;
5. the already-completed formal All-65 AP evaluation (manifest reuse only).

The ``evaluate`` command can be sharded for the zero-shot teacher.  Adapted
endpoints then consume the teacher's per-GT anchor choices, so teacher-fixed and
per-model best-IoU cohorts can both be reported without survivor ambiguity.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from prompt_guard import (
    assert_promptable_head,
    assert_same_head_structure,
    assert_ultralytics_origin,
    bootstrap_repo,
    file_sha256,
    get_head,
    set_text_vocabulary,
    state_digest,
    unwrap_network,
)


GT_FIELDS = (
    "endpoint",
    "ann_id",
    "image_id",
    "split",
    "category_id",
    "category_index",
    "category_name",
    "area",
    "size",
    "own_anchor_index",
    "own_best_iou",
    "own_correct_logit",
    "own_correct_probability",
    "own_correct_rank",
    "own_top1",
    "own_margin_wrong_logit",
    "own_margin_base_logit",
    "own_correct_cosine",
    "own_margin_wrong_cosine",
    "teacher_anchor_index",
    "teacher_best_iou",
    "fixed_anchor_iou",
    "fixed_correct_logit",
    "fixed_correct_probability",
    "fixed_correct_rank",
    "fixed_top1",
    "fixed_margin_wrong_logit",
    "fixed_margin_base_logit",
    "fixed_correct_cosine",
    "fixed_margin_wrong_cosine",
)

IMAGE_FIELDS = (
    "endpoint",
    "image_id",
    "split",
    "size",
    "gt_count",
    "raw_oracle_r50_matches",
    "raw_oracle_r75_matches",
    "raw_oracle_ar_matches_sum",
    "ranked100_r50_matches",
    "ranked100_r75_matches",
    "ranked300_r50_matches",
    "ranked300_r75_matches",
    "ranked1000_r50_matches",
    "ranked1000_r75_matches",
    "agnostic_nms_r50_matches",
    "agnostic_nms_r75_matches",
    "classaware_nms_spatial_r50_matches",
    "classaware_nms_spatial_r75_matches",
    "classaware_nms_correct_r50_matches",
    "classaware_nms_correct_r75_matches",
)

IOU_GRID = tuple(round(value, 2) for value in np.arange(0.50, 0.96, 0.05))


def atomic_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def json_load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sequence_sha256(values: Sequence[int]) -> str:
    return hashlib.sha256(",".join(map(str, values)).encode("ascii")).hexdigest()


def csv_writer(path: Path, fields: Sequence[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = gzip.open(path, "wt", encoding="utf-8", newline="", compresslevel=6)
    writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="raise")
    writer.writeheader()
    return handle, writer


def csv_rows(path: Path) -> Iterable[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def fnum(value: float) -> str:
    if not math.isfinite(float(value)):
        return "nan"
    return f"{float(value):.8g}"


def size_name(area: float) -> str:
    if area < 32.0**2:
        return "small"
    if area < 96.0**2:
        return "medium"
    return "large"


def derive_split_ids(payload: Mapping[str, Any], all_ids: set[int]) -> list[int]:
    listed = {int(item["id"]) for item in payload.get("categories", []) if int(item["id"]) in all_ids}
    used = {
        int(item["category_id"])
        for item in payload.get("annotations", [])
        if int(item["category_id"]) in all_ids
    }
    selected = used if listed == all_ids and used and used != all_ids else listed
    return sorted(selected or used)


def load_definition(all_ann: Path, base_ann: Path, novel_ann: Path) -> dict[str, Any]:
    all_payload = json_load(all_ann)
    categories = sorted(all_payload["categories"], key=lambda item: int(item["id"]))
    all_ids = [int(item["id"]) for item in categories]
    all_names = [str(item["name"]).strip() for item in categories]
    if len(all_ids) != 65 or len(set(all_ids)) != 65 or len(set(all_names)) != 65:
        raise ValueError("P0 requires exactly 65 unique ordered OV-COCO categories")
    base_ids = derive_split_ids(json_load(base_ann), set(all_ids))
    novel_ids = derive_split_ids(json_load(novel_ann), set(all_ids))
    if len(base_ids) != 48 or len(novel_ids) != 17:
        raise ValueError(f"Expected Base=48 and Novel=17, got {len(base_ids)} and {len(novel_ids)}")
    if set(base_ids) & set(novel_ids) or set(base_ids) | set(novel_ids) != set(all_ids):
        raise ValueError("Base and Novel IDs do not partition All-65")
    images = sorted(all_payload["images"], key=lambda item: int(item["id"]))
    image_ids = [int(item["id"]) for item in images]
    if len(image_ids) != len(set(image_ids)):
        raise ValueError("Duplicate image IDs")
    by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    excluded_crowd = 0
    excluded_invalid = 0
    allowed = set(all_ids)
    for ann in all_payload["annotations"]:
        if int(ann["category_id"]) not in allowed:
            continue
        if int(ann.get("iscrowd", 0)):
            excluded_crowd += 1
            continue
        x, y, w, h = map(float, ann["bbox"])
        if w <= 0.0 or h <= 0.0:
            excluded_invalid += 1
            continue
        normalized = dict(ann)
        normalized["bbox_xyxy"] = [x, y, x + w, y + h]
        normalized["area_eval"] = float(ann.get("area", w * h))
        by_image[int(ann["image_id"])].append(normalized)
    return {
        "categories": categories,
        "all_ids": all_ids,
        "all_names": all_names,
        "base_ids": base_ids,
        "novel_ids": novel_ids,
        "images": images,
        "image_ids": image_ids,
        "annotations_by_image": by_image,
        "excluded_crowd": excluded_crowd,
        "excluded_invalid": excluded_invalid,
        "all_ann_sha256": file_sha256(all_ann),
    }


def resolve_image(images_dir: Path, file_name: str) -> Path:
    relative = Path(file_name)
    candidates = (images_dir / relative, images_dir / relative.name)
    found = [path.resolve() for path in candidates if path.is_file()]
    found = list(dict.fromkeys(found))
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one image for {file_name!r}, found {found}")
    return found[0]


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return boxes1.new_zeros((boxes1.shape[0], boxes2.shape[0]))
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp_min(0) * (boxes1[:, 3] - boxes1[:, 1]).clamp_min(0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp_min(0) * (boxes2[:, 3] - boxes2[:, 1]).clamp_min(0)
    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp_min(0)
    inter = wh[..., 0] * wh[..., 1]
    return inter / (area1[:, None] + area2[None, :] - inter).clamp_min(1e-9)


def maximum_matches(
    ious: torch.Tensor,
    threshold: float,
    pred_classes: torch.Tensor | None = None,
    gt_classes: torch.Tensor | None = None,
) -> int:
    """Exact maximum-cardinality bipartite matching at one IoU threshold."""

    num_pred, num_gt = ious.shape
    if num_pred == 0 or num_gt == 0:
        return 0
    eligible = ious >= threshold
    if pred_classes is not None:
        if gt_classes is None:
            raise ValueError("gt_classes is required with pred_classes")
        eligible &= pred_classes[:, None] == gt_classes[None, :]
    adjacency = [torch.where(eligible[:, gt])[0].tolist() for gt in range(num_gt)]
    order = sorted(range(num_gt), key=lambda gt: len(adjacency[gt]))
    owner = [-1] * num_pred

    def augment(gt: int, seen: set[int]) -> bool:
        for pred in adjacency[gt]:
            if pred in seen:
                continue
            seen.add(pred)
            if owner[pred] < 0 or augment(owner[pred], seen):
                owner[pred] = gt
                return True
        return False

    return sum(1 for gt in order if augment(gt, set()))


def nms_variants(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    conf: float,
    iou: float,
    max_det: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from torchvision.ops import batched_nms, nms

    best_score, best_class = scores.max(dim=1)
    keep = best_score > conf
    candidate = torch.where(keep)[0]
    if candidate.numel() > 30000:
        candidate = candidate[best_score[candidate].argsort(descending=True)[:30000]]
    if not candidate.numel():
        empty_box = boxes.new_zeros((0, 4))
        empty_cls = best_class.new_zeros((0,))
        return empty_box, empty_cls, empty_box.clone(), empty_cls.clone()
    cb = boxes[candidate]
    cs = best_score[candidate]
    cc = best_class[candidate]
    ag_keep = nms(cb, cs, iou)[:max_det]
    ca_keep = batched_nms(cb, cs, cc, iou)[:max_det]
    return cb[ag_keep], cc[ag_keep], cb[ca_keep], cc[ca_keep]


def semantic_values(
    logits: torch.Tensor,
    visual: torch.Tensor,
    text: torch.Tensor,
    anchor_index: int,
    class_index: int,
    base_indices: torch.Tensor,
) -> dict[str, float | int]:
    row = logits[anchor_index]
    correct = row[class_index]
    other = row.clone()
    other[class_index] = -torch.inf
    cosine = visual[anchor_index] @ text.T
    other_cos = cosine.clone()
    other_cos[class_index] = -torch.inf
    result: dict[str, float | int] = {
        "correct_logit": float(correct.item()),
        "correct_probability": float(correct.sigmoid().item()),
        "correct_rank": int((row > correct).sum().item()) + 1,
        "top1": int(row.argmax().item() == class_index),
        "margin_wrong_logit": float((correct - other.max()).item()),
        "correct_cosine": float(cosine[class_index].item()),
        "margin_wrong_cosine": float((cosine[class_index] - other_cos.max()).item()),
    }
    result["margin_base_logit"] = float((correct - row[base_indices].max()).item())
    return result


def teacher_targets(path: Path | None) -> dict[int, tuple[int, float]]:
    if path is None:
        return {}
    targets: dict[int, tuple[int, float]] = {}
    for row in csv_rows(path):
        ann_id = int(row["ann_id"])
        if ann_id in targets:
            raise ValueError(f"Duplicate teacher ann_id {ann_id}")
        targets[ann_id] = (int(row["own_anchor_index"]), float(row["own_best_iou"]))
    if not targets:
        raise ValueError(f"Teacher target file is empty: {path}")
    return targets


def command_audit(args: argparse.Namespace) -> int:
    repo = Path(args.repo_root).resolve()
    all_ann = Path(args.all_ann).resolve()
    references = []
    annotation_sha = file_sha256(all_ann)
    for raw in args.reference:
        parts = raw.split("|", 2)
        if len(parts) != 3:
            raise ValueError("--reference must be LABEL|CHECKPOINT|REPORT")
        label, checkpoint_raw, report_raw = parts
        checkpoint = Path(checkpoint_raw).resolve()
        report_path = Path(report_raw).resolve()
        report = json_load(report_path)
        manifest = report["manifest"]
        digest = file_sha256(checkpoint)
        checks = {
            "checkpoint_exists": checkpoint.is_file(),
            "checkpoint_sha_matches_manifest": digest == manifest.get("checkpoint_sha256"),
            "annotation_sha_matches": annotation_sha == manifest.get("all_ann_sha256"),
            "all65": len(manifest.get("category_ids", [])) == 65,
            "validation_images_4836": len(manifest.get("image_ids", [])) == 4836,
            "single_prediction_set": bool(report.get("single_prediction_set")),
            "prompt_guard": bool(report.get("passed_prompt_guard")),
            "imgsz_640": manifest.get("inference", {}).get("imgsz") == 640,
            "conf_0001": manifest.get("inference", {}).get("conf") == 0.001,
            "nms_iou_07": manifest.get("inference", {}).get("iou") == 0.7,
            "max_det_300": manifest.get("inference", {}).get("max_det") == 300,
            "unfused": manifest.get("inference", {}).get("fuse") is False,
        }
        references.append(
            {
                "label": label,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": digest,
                "formal_report": str(report_path),
                "formal_metrics": {
                    split: report["evaluation"][split]["metrics"] for split in ("Base", "Novel", "All")
                },
                "checks": checks,
                "status": "REUSED_PASS" if all(checks.values()) else "REUSED_FAIL",
            }
        )
    payload = {
        "schema_version": 1,
        "kind": "p0_inventory_and_formal_eval_reuse_audit",
        "created_unix": time.time(),
        "hostname": platform.node(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "yoloe_repo": str(repo),
        "yoloe_git_commit": subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),
        "all_ann": str(all_ann),
        "all_ann_sha256": annotation_sha,
        "references": references,
        "status": "PASS" if references and all(item["status"] == "REUSED_PASS" for item in references) else "FAIL",
    }
    atomic_json(payload, Path(args.output).resolve())
    print(json.dumps({"status": payload["status"], "references": len(references)}, indent=2))
    if payload["status"] != "PASS":
        raise RuntimeError("Existing formal evaluation audit failed; P0 raw diagnostics are blocked")
    return 0


@torch.inference_mode()
def command_evaluate(args: argparse.Namespace) -> int:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, args.cpu_threads))
    repo = bootstrap_repo(args.repo_root)
    assert repo is not None
    os.chdir(repo)
    import cv2
    from ultralytics import YOLOE
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import ops

    origin = assert_ultralytics_origin(repo)
    definition = load_definition(
        Path(args.all_ann).resolve(), Path(args.base_ann).resolve(), Path(args.novel_ann).resolve()
    )
    selected_images = definition["images"][args.shard_index :: args.num_shards]
    if args.limit:
        selected_images = selected_images[: args.limit]
    if not selected_images:
        raise ValueError("Selected shard has no images")
    checkpoint = Path(args.checkpoint).resolve()
    checkpoint_sha_before = file_sha256(checkpoint)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    targets = teacher_targets(Path(args.teacher_targets).resolve() if args.teacher_targets else None)
    if args.endpoint != "zero_shot" and not targets:
        raise ValueError("Adapted endpoints require --teacher-targets")

    device = torch.device(args.device)
    model = YOLOE(str(checkpoint), task="detect")
    before_head = assert_promptable_head(model)
    model.to(device)
    network = unwrap_network(model)
    network.eval()
    learned_before = state_digest(model)
    text_pe = set_text_vocabulary(model, definition["all_names"])
    after_vocab_head = assert_promptable_head(model)
    assert_same_head_structure(before_head, after_vocab_head)
    network.eval()
    head = get_head(model)
    text = F.normalize(text_pe[0].to(device=device, dtype=torch.float32), dim=-1)
    cat_to_index = {cat_id: index for index, cat_id in enumerate(definition["all_ids"])}
    base_id_set = set(definition["base_ids"])
    base_indices = torch.tensor(
        [cat_to_index[value] for value in definition["base_ids"]], device=device, dtype=torch.long
    )

    captures: list[torch.Tensor | None] = [None] * len(head.cv3)
    hooks = []
    for level, branch in enumerate(head.cv3):
        def capture(_module, _inputs, output, index=level):
            captures[index] = output

        hooks.append(branch.register_forward_hook(capture))

    gt_path = output_dir / f"{args.endpoint}.per_gt.csv.gz"
    image_path = output_dir / f"{args.endpoint}.per_image.csv.gz"
    gt_handle, gt_writer = csv_writer(gt_path, GT_FIELDS)
    image_handle, image_writer = csv_writer(image_path, IMAGE_FIELDS)
    gt_rows = 0
    image_rows_count = 0
    selected_gt_ids: set[int] = set()
    max_logit_reconstruction_error = 0.0
    feature_shapes: list[list[int]] | None = None
    logit_parameters = None
    images_dir = Path(args.images_dir).resolve()
    letterbox = LetterBox(new_shape=(args.imgsz, args.imgsz), auto=False, stride=32)

    try:
        for batch_start in range(0, len(selected_images), args.batch):
            batch_records = selected_images[batch_start : batch_start + args.batch]
            originals = []
            paths = []
            transformed = []
            for record in batch_records:
                path = resolve_image(images_dir, str(record["file_name"]))
                image = cv2.imread(str(path))
                if image is None:
                    raise ValueError(f"OpenCV failed to read {path}")
                originals.append(image)
                paths.append(path)
                transformed.append(letterbox(image=image))
            array = np.stack(transformed)[..., ::-1].transpose(0, 3, 1, 2)
            tensor = torch.from_numpy(np.ascontiguousarray(array)).to(device).float().div_(255.0)
            captures[:] = [None] * len(captures)
            output = network(tensor)
            if not isinstance(output, tuple) or len(output) != 2:
                raise TypeError(f"Unexpected YOLOE inference output: {type(output)}")
            decoded, raw_levels = output
            if not isinstance(raw_levels, (list, tuple)) or len(raw_levels) != len(head.cv3):
                raise TypeError("YOLOE raw pyramid outputs are unavailable")
            if any(value is None for value in captures):
                raise RuntimeError("Failed to capture every prompt-aligned cv3 feature scale")
            feature_tensors = [value for value in captures if value is not None]
            raw_logits = torch.cat(
                [raw[:, head.reg_max * 4 :].flatten(2) for raw in raw_levels], dim=2
            ).permute(0, 2, 1).float()
            decoded_scores = decoded[:, 4:, :].permute(0, 2, 1).float()
            error = float((raw_logits.sigmoid() - decoded_scores).abs().max().item())
            max_logit_reconstruction_error = max(max_logit_reconstruction_error, error)
            if error > 2e-5:
                raise RuntimeError(f"Raw logits do not align with decoded scores (max error {error})")
            decoded_boxes = decoded[:, :4, :].permute(0, 2, 1).float()
            normalized_visual_levels = []
            reconstructed_levels = []
            for level, feature in enumerate(feature_tensors):
                bn_feature = head.cv4[level].norm(feature.float())
                normalized_visual_levels.append(F.normalize(bn_feature, dim=1).flatten(2).permute(0, 2, 1))
                reconstructed_levels.append(
                    torch.einsum("bchw,kc->bkhw", bn_feature, text)
                    * head.cv4[level].logit_scale.float().exp()
                    + head.cv4[level].bias.float()
                )
            visual = torch.cat(normalized_visual_levels, dim=1)
            reconstructed_logits = torch.cat([value.flatten(2) for value in reconstructed_levels], dim=2).permute(0, 2, 1)
            recon_error = float((reconstructed_logits - raw_logits).abs().max().item())
            max_logit_reconstruction_error = max(max_logit_reconstruction_error, recon_error)
            if recon_error > 2e-4:
                raise RuntimeError(f"Prompt-aligned logit reconstruction failed (max error {recon_error})")
            if feature_shapes is None:
                feature_shapes = [list(value.shape) for value in feature_tensors]
                logit_parameters = [
                    {
                        "scale": level,
                        "logit_scale": float(head.cv4[level].logit_scale.item()),
                        "exp_logit_scale": float(head.cv4[level].logit_scale.exp().item()),
                        "bias": float(head.cv4[level].bias.item()),
                    }
                    for level in range(len(head.cv4))
                ]

            for batch_index, (record, original) in enumerate(zip(batch_records, originals)):
                image_id = int(record["id"])
                anns = definition["annotations_by_image"].get(image_id, [])
                boxes = ops.xywh2xyxy(decoded_boxes[batch_index].clone())
                boxes = ops.scale_boxes(tensor.shape[2:], boxes, original.shape).float()
                logits = raw_logits[batch_index]
                scores = decoded_scores[batch_index]
                visual_image = visual[batch_index]
                ag_boxes, ag_cls, ca_boxes, ca_cls = nms_variants(
                    boxes, scores, args.conf, args.nms_iou, args.max_det
                )
                best_scores, best_classes = scores.max(dim=1)
                ranking = best_scores.argsort(descending=True)

                if anns:
                    gt_boxes = torch.tensor(
                        [ann["bbox_xyxy"] for ann in anns], device=device, dtype=torch.float32
                    )
                    gt_class = torch.tensor(
                        [cat_to_index[int(ann["category_id"])] for ann in anns],
                        device=device,
                        dtype=torch.long,
                    )
                    ious_all = box_iou(boxes, gt_boxes)
                    own_best_iou, own_anchor = ious_all.max(dim=0)
                else:
                    gt_boxes = boxes.new_zeros((0, 4))
                    gt_class = torch.zeros((0,), device=device, dtype=torch.long)
                    ious_all = boxes.new_zeros((boxes.shape[0], 0))
                    own_best_iou = boxes.new_zeros((0,))
                    own_anchor = torch.zeros((0,), device=device, dtype=torch.long)

                for gt_index, ann in enumerate(anns):
                    ann_id = int(ann["id"])
                    if ann_id in selected_gt_ids:
                        raise ValueError(f"Duplicate annotation ID in shard: {ann_id}")
                    selected_gt_ids.add(ann_id)
                    class_id = int(ann["category_id"])
                    class_index = int(gt_class[gt_index].item())
                    own_index = int(own_anchor[gt_index].item())
                    own_sem = semantic_values(
                        logits, visual_image, text, own_index, class_index, base_indices
                    )
                    if targets:
                        if ann_id not in targets:
                            raise KeyError(f"Teacher target missing annotation {ann_id}")
                        fixed_index, teacher_iou = targets[ann_id]
                    else:
                        fixed_index = own_index
                        teacher_iou = float(own_best_iou[gt_index].item())
                    if fixed_index < 0 or fixed_index >= boxes.shape[0]:
                        raise IndexError(
                            f"Teacher anchor {fixed_index} is outside 0..{boxes.shape[0] - 1} for ann {ann_id}"
                        )
                    fixed_sem = semantic_values(
                        logits, visual_image, text, fixed_index, class_index, base_indices
                    )
                    fixed_iou = float(ious_all[fixed_index, gt_index].item())
                    area = float(ann["area_eval"])
                    gt_writer.writerow(
                        {
                            "endpoint": args.endpoint,
                            "ann_id": ann_id,
                            "image_id": image_id,
                            "split": "Base" if class_id in base_id_set else "Novel",
                            "category_id": class_id,
                            "category_index": class_index,
                            "category_name": definition["all_names"][class_index],
                            "area": fnum(area),
                            "size": size_name(area),
                            "own_anchor_index": own_index,
                            "own_best_iou": fnum(float(own_best_iou[gt_index].item())),
                            "own_correct_logit": fnum(float(own_sem["correct_logit"])),
                            "own_correct_probability": fnum(float(own_sem["correct_probability"])),
                            "own_correct_rank": int(own_sem["correct_rank"]),
                            "own_top1": int(own_sem["top1"]),
                            "own_margin_wrong_logit": fnum(float(own_sem["margin_wrong_logit"])),
                            "own_margin_base_logit": fnum(float(own_sem["margin_base_logit"])),
                            "own_correct_cosine": fnum(float(own_sem["correct_cosine"])),
                            "own_margin_wrong_cosine": fnum(float(own_sem["margin_wrong_cosine"])),
                            "teacher_anchor_index": fixed_index,
                            "teacher_best_iou": fnum(teacher_iou),
                            "fixed_anchor_iou": fnum(fixed_iou),
                            "fixed_correct_logit": fnum(float(fixed_sem["correct_logit"])),
                            "fixed_correct_probability": fnum(float(fixed_sem["correct_probability"])),
                            "fixed_correct_rank": int(fixed_sem["correct_rank"]),
                            "fixed_top1": int(fixed_sem["top1"]),
                            "fixed_margin_wrong_logit": fnum(float(fixed_sem["margin_wrong_logit"])),
                            "fixed_margin_base_logit": fnum(float(fixed_sem["margin_base_logit"])),
                            "fixed_correct_cosine": fnum(float(fixed_sem["correct_cosine"])),
                            "fixed_margin_wrong_cosine": fnum(float(fixed_sem["margin_wrong_cosine"])),
                        }
                    )
                    gt_rows += 1

                for split, split_ids in (("Base", base_id_set), ("Novel", set(definition["novel_ids"]))):
                    split_indices = [
                        index for index, ann in enumerate(anns) if int(ann["category_id"]) in split_ids
                    ]
                    for size in ("all", "small", "medium", "large"):
                        chosen = [
                            index
                            for index in split_indices
                            if size == "all" or size_name(float(anns[index]["area_eval"])) == size
                        ]
                        chosen_tensor = torch.tensor(chosen, device=device, dtype=torch.long)
                        count = len(chosen)
                        if count:
                            selected_gt_boxes = gt_boxes[chosen_tensor]
                            selected_gt_classes = gt_class[chosen_tensor]
                            selected_ious = ious_all[:, chosen_tensor]
                            maxima = selected_ious.max(dim=0).values
                        else:
                            selected_gt_boxes = gt_boxes.new_zeros((0, 4))
                            selected_gt_classes = gt_class.new_zeros((0,))
                            selected_ious = ious_all.new_zeros((ious_all.shape[0], 0))
                            maxima = ious_all.new_zeros((0,))

                        row: dict[str, Any] = {
                            "endpoint": args.endpoint,
                            "image_id": image_id,
                            "split": split,
                            "size": size,
                            "gt_count": count,
                            "raw_oracle_r50_matches": int((maxima >= 0.50).sum().item()),
                            "raw_oracle_r75_matches": int((maxima >= 0.75).sum().item()),
                            "raw_oracle_ar_matches_sum": sum(
                                int((maxima >= threshold).sum().item()) for threshold in IOU_GRID
                            ),
                        }
                        for budget in (100, 300, 1000):
                            ranked_boxes = boxes[ranking[: min(budget, len(ranking))]]
                            ranked_iou = box_iou(ranked_boxes, selected_gt_boxes)
                            row[f"ranked{budget}_r50_matches"] = maximum_matches(ranked_iou, 0.50)
                            row[f"ranked{budget}_r75_matches"] = maximum_matches(ranked_iou, 0.75)
                        ag_iou = box_iou(ag_boxes, selected_gt_boxes)
                        ca_iou = box_iou(ca_boxes, selected_gt_boxes)
                        row["agnostic_nms_r50_matches"] = maximum_matches(ag_iou, 0.50)
                        row["agnostic_nms_r75_matches"] = maximum_matches(ag_iou, 0.75)
                        row["classaware_nms_spatial_r50_matches"] = maximum_matches(ca_iou, 0.50)
                        row["classaware_nms_spatial_r75_matches"] = maximum_matches(ca_iou, 0.75)
                        row["classaware_nms_correct_r50_matches"] = maximum_matches(
                            ca_iou, 0.50, ca_cls, selected_gt_classes
                        )
                        row["classaware_nms_correct_r75_matches"] = maximum_matches(
                            ca_iou, 0.75, ca_cls, selected_gt_classes
                        )
                        image_writer.writerow(row)
                        image_rows_count += 1

            completed = min(batch_start + len(batch_records), len(selected_images))
            if completed % 250 < len(batch_records) or completed == len(selected_images):
                print(
                    f"[{args.endpoint}] shard {args.shard_index}/{args.num_shards}: "
                    f"{completed}/{len(selected_images)} images",
                    flush=True,
                )
    finally:
        gt_handle.close()
        image_handle.close()
        for hook in hooks:
            hook.remove()

    learned_after = state_digest(model)
    after_head = assert_promptable_head(model)
    assert_same_head_structure(before_head, after_head)
    if learned_after != learned_before:
        raise RuntimeError("Read-only P0 inference changed learned checkpoint tensors")
    checkpoint_sha = file_sha256(checkpoint)
    if checkpoint_sha != checkpoint_sha_before:
        raise RuntimeError("Checkpoint file SHA changed during read-only P0 evaluation")
    manifest = {
        "schema_version": 1,
        "kind": "p0_endpoint_raw_decomposition_shard",
        "endpoint": args.endpoint,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha,
        "all_ann": str(Path(args.all_ann).resolve()),
        "all_ann_sha256": definition["all_ann_sha256"],
        "category_ids": definition["all_ids"],
        "category_names": definition["all_names"],
        "base_category_ids": definition["base_ids"],
        "novel_category_ids": definition["novel_ids"],
        "full_image_count": len(definition["image_ids"]),
        "full_image_ids_sha256": sequence_sha256(definition["image_ids"]),
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "selected_image_count": len(selected_images),
        "selected_image_ids": [int(item["id"]) for item in selected_images],
        "gt_rows": gt_rows,
        "per_image_rows": image_rows_count,
        "excluded_crowd_annotations": definition["excluded_crowd"],
        "excluded_invalid_annotations": definition["excluded_invalid"],
        "teacher_targets": str(Path(args.teacher_targets).resolve()) if args.teacher_targets else None,
        "teacher_target_sha256": file_sha256(args.teacher_targets) if args.teacher_targets else None,
        "inference": {
            "vocabulary": "All-65",
            "imgsz": args.imgsz,
            "batch": args.batch,
            "conf": args.conf,
            "nms_iou": args.nms_iou,
            "max_det": args.max_det,
            "limit_per_shard": args.limit,
            "half": False,
            "fuse": False,
            "raw_anchor_count": int(decoded_boxes.shape[1]),
            "feature_shapes_first_batch": feature_shapes,
            "logit_parameters": logit_parameters,
            "max_logit_reconstruction_error": max_logit_reconstruction_error,
        },
        "matching": {
            "raw_geometry": "per-GT independent best IoU over every decoded anchor before scoring/NMS",
            "ranked_and_nms": "exact maximum-cardinality one-to-one bipartite matching",
            "semantic_own": "per-model score-independent best-IoU anchor",
            "semantic_fixed": "zero-shot teacher best-IoU anchor index reused in student",
            "crowd": "excluded and counted",
        },
        "head_before": before_head,
        "head_after": after_head,
        "learned_state_sha256_before": learned_before,
        "learned_state_sha256_after": learned_after,
        "ultralytics_origin": str(origin),
        "outputs": {
            "per_gt": str(gt_path),
            "per_gt_sha256": file_sha256(gt_path),
            "per_image": str(image_path),
            "per_image_sha256": file_sha256(image_path),
        },
    }
    atomic_json(manifest, output_dir / f"{args.endpoint}.manifest.json")
    print(json.dumps({"status": "PASS", "endpoint": args.endpoint, "images": len(selected_images), "gt": gt_rows}, indent=2))
    return 0


def concatenate_gzip_csv(inputs: Sequence[Path], output: Path, fields: Sequence[str]) -> int:
    handle, writer = csv_writer(output, fields)
    count = 0
    try:
        for path in inputs:
            for row in csv_rows(path):
                writer.writerow(row)
                count += 1
    finally:
        handle.close()
    return count


def command_merge(args: argparse.Namespace) -> int:
    shard_dirs = [Path(value).resolve() for value in args.shard_dir]
    manifests = [json_load(path / f"{args.endpoint}.manifest.json") for path in shard_dirs]
    reference = manifests[0]
    invariant = (
        "endpoint",
        "checkpoint_sha256",
        "all_ann_sha256",
        "category_ids",
        "base_category_ids",
        "novel_category_ids",
        "full_image_count",
        "full_image_ids_sha256",
        "num_shards",
    )
    for manifest in manifests:
        for key in invariant:
            if manifest[key] != reference[key]:
                raise ValueError(f"Shard invariant differs: {key}")
    expected = int(reference["num_shards"])
    indices = [int(item["shard_index"]) for item in manifests]
    if len(manifests) != expected or set(indices) != set(range(expected)):
        raise ValueError(f"Expected shard indices 0..{expected - 1}, got {indices}")
    image_ids = [int(value) for item in manifests for value in item["selected_image_ids"]]
    if len(image_ids) != len(set(image_ids)) or len(image_ids) != int(reference["full_image_count"]):
        raise ValueError("Shard image union is not disjoint and complete")
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    gt_inputs = [path / f"{args.endpoint}.per_gt.csv.gz" for path in shard_dirs]
    image_inputs = [path / f"{args.endpoint}.per_image.csv.gz" for path in shard_dirs]
    gt_path = output_dir / f"{args.endpoint}.per_gt.csv.gz"
    image_path = output_dir / f"{args.endpoint}.per_image.csv.gz"
    gt_count = concatenate_gzip_csv(gt_inputs, gt_path, GT_FIELDS)
    image_count = concatenate_gzip_csv(image_inputs, image_path, IMAGE_FIELDS)
    if gt_count != sum(int(item["gt_rows"]) for item in manifests):
        raise RuntimeError("Merged GT row count mismatch")
    if image_count != sum(int(item["per_image_rows"]) for item in manifests):
        raise RuntimeError("Merged per-image row count mismatch")
    merged = dict(reference)
    merged.update(
        {
            "kind": "p0_endpoint_raw_decomposition_merged",
            "shard_index": None,
            "selected_image_count": len(image_ids),
            "selected_image_ids": sorted(image_ids),
            "gt_rows": gt_count,
            "per_image_rows": image_count,
            "source_shards": [str(path) for path in shard_dirs],
            "outputs": {
                "per_gt": str(gt_path),
                "per_gt_sha256": file_sha256(gt_path),
                "per_image": str(image_path),
                "per_image_sha256": file_sha256(image_path),
            },
        }
    )
    atomic_json(merged, output_dir / f"{args.endpoint}.manifest.json")
    print(json.dumps({"status": "PASS", "endpoint": args.endpoint, "images": len(image_ids), "gt": gt_count}, indent=2))
    return 0


def safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else float("nan")


def summarize_gt(rows: Sequence[Mapping[str, str]], split: str) -> dict[str, float]:
    chosen = [row for row in rows if row["split"] == split]
    count = len(chosen)
    own_valid = [row for row in chosen if float(row["own_best_iou"]) >= 0.50]
    teacher_valid = [row for row in chosen if float(row["teacher_best_iou"]) >= 0.50]
    fixed_common = [row for row in teacher_valid if float(row["fixed_anchor_iou"]) >= 0.50]
    return {
        "gt_count": float(count),
        "raw_oracle_recall50": safe_ratio(sum(float(row["own_best_iou"]) >= 0.50 for row in chosen), count),
        "raw_oracle_recall75": safe_ratio(sum(float(row["own_best_iou"]) >= 0.75 for row in chosen), count),
        "raw_oracle_AR_50_95": safe_ratio(
            sum(sum(float(row["own_best_iou"]) >= threshold for threshold in IOU_GRID) for row in chosen),
            count * len(IOU_GRID),
        ),
        "own_spatial_cohort_n": float(len(own_valid)),
        "own_top1": safe_ratio(sum(int(row["own_top1"]) for row in own_valid), len(own_valid)),
        "own_mean_correct_rank": safe_ratio(sum(int(row["own_correct_rank"]) for row in own_valid), len(own_valid)),
        "own_mean_margin_wrong_logit": safe_ratio(
            sum(float(row["own_margin_wrong_logit"]) for row in own_valid), len(own_valid)
        ),
        "own_mean_margin_wrong_cosine": safe_ratio(
            sum(float(row["own_margin_wrong_cosine"]) for row in own_valid), len(own_valid)
        ),
        "teacher_spatial_cohort_n": float(len(teacher_valid)),
        "fixed_anchor_survival50": safe_ratio(len(fixed_common), len(teacher_valid)),
        "fixed_common_cohort_n": float(len(fixed_common)),
        "fixed_top1": safe_ratio(sum(int(row["fixed_top1"]) for row in fixed_common), len(fixed_common)),
        "fixed_mean_correct_rank": safe_ratio(
            sum(int(row["fixed_correct_rank"]) for row in fixed_common), len(fixed_common)
        ),
        "fixed_mean_margin_wrong_logit": safe_ratio(
            sum(float(row["fixed_margin_wrong_logit"]) for row in fixed_common), len(fixed_common)
        ),
        "fixed_mean_margin_wrong_cosine": safe_ratio(
            sum(float(row["fixed_margin_wrong_cosine"]) for row in fixed_common), len(fixed_common)
        ),
    }


def summarize_image(rows: Sequence[Mapping[str, str]], split: str) -> dict[str, float]:
    chosen = [row for row in rows if row["split"] == split and row["size"] == "all"]
    denominator = sum(int(row["gt_count"]) for row in chosen)
    fields = [field for field in IMAGE_FIELDS if field.endswith("_matches")]
    result = {field.removesuffix("_matches"): safe_ratio(sum(int(row[field]) for row in chosen), denominator) for field in fields}
    result["raw_oracle_AR_50_95"] = safe_ratio(
        sum(int(row["raw_oracle_ar_matches_sum"]) for row in chosen), denominator * len(IOU_GRID)
    )
    result["gt_count"] = float(denominator)
    return result


def rows_by_ann(rows: Sequence[Mapping[str, str]], split: str) -> dict[int, Mapping[str, str]]:
    return {int(row["ann_id"]): row for row in rows if row["split"] == split}


def bootstrap_drop(
    teacher_rows: Sequence[Mapping[str, str]],
    student_rows: Sequence[Mapping[str, str]],
    student_image_rows: Sequence[Mapping[str, str]],
    *,
    seed: int,
    replicates: int,
) -> dict[str, dict[str, float]]:
    teacher = rows_by_ann(teacher_rows, "Novel")
    student = rows_by_ann(student_rows, "Novel")
    if set(teacher) != set(student):
        raise ValueError("Teacher/student Novel annotation cohorts differ")
    image_ids = sorted({int(row["image_id"]) for row in teacher.values()} | {
        int(row["image_id"]) for row in student_image_rows if row["split"] == "Novel" and row["size"] == "all"
    })
    image_index = {value: index for index, value in enumerate(image_ids)}
    metric_names = (
        "raw_recall50_drop",
        "own_joint_top1_drop",
        "fixed_top1_drop",
        "fixed_anchor_survival_drop",
        "ranked300_recall50_drop",
        "classaware_spatial_recall50_drop",
        "classaware_correct_recall50_drop",
    )
    numerators = {name: np.zeros((2, len(image_ids)), dtype=np.float64) for name in metric_names}
    # Index 0 is the drop numerator's first term, index 1 its denominator or second term.
    # Ratio-vs-ratio metrics are stored separately as four component arrays.
    components: dict[str, np.ndarray] = {
        name: np.zeros((4, len(image_ids)), dtype=np.float64) for name in metric_names
    }
    for ann_id, teacher_row in teacher.items():
        student_row = student[ann_id]
        idx = image_index[int(teacher_row["image_id"])]
        # Raw recall uses the same complete GT denominator.
        components["raw_recall50_drop"][:, idx] += (
            float(teacher_row["own_best_iou"]) >= 0.50,
            1,
            float(student_row["own_best_iou"]) >= 0.50,
            1,
        )
        joint = float(teacher_row["own_best_iou"]) >= 0.50 and float(student_row["own_best_iou"]) >= 0.50
        if joint:
            components["own_joint_top1_drop"][:, idx] += (
                int(teacher_row["own_top1"]), 1, int(student_row["own_top1"]), 1
            )
        teacher_valid = float(teacher_row["own_best_iou"]) >= 0.50
        common = teacher_valid and float(student_row["fixed_anchor_iou"]) >= 0.50
        if common:
            components["fixed_top1_drop"][:, idx] += (
                int(teacher_row["own_top1"]), 1, int(student_row["fixed_top1"]), 1
            )
        if teacher_valid:
            components["fixed_anchor_survival_drop"][:, idx] += (
                1, 1, int(float(student_row["fixed_anchor_iou"]) >= 0.50), 1
            )
    image_lookup = {
        int(row["image_id"]): row
        for row in student_image_rows
        if row["split"] == "Novel" and row["size"] == "all"
    }
    # Teacher ranked/NMS components are supplied by its rows later in command_report.
    # Placeholders are overwritten there through attached private keys.
    teacher_image_lookup = getattr(bootstrap_drop, "teacher_image_lookup", {})
    for image_id in image_ids:
        if image_id not in image_lookup or image_id not in teacher_image_lookup:
            continue
        idx = image_index[image_id]
        srow = image_lookup[image_id]
        trow = teacher_image_lookup[image_id]
        for name, field in (
            ("ranked300_recall50_drop", "ranked300_r50_matches"),
            ("classaware_spatial_recall50_drop", "classaware_nms_spatial_r50_matches"),
            ("classaware_correct_recall50_drop", "classaware_nms_correct_r50_matches"),
        ):
            components[name][:, idx] += (
                int(trow[field]), int(trow["gt_count"]), int(srow[field]), int(srow["gt_count"])
            )

    def ratios(comp: np.ndarray, indices: np.ndarray | None = None) -> np.ndarray | float:
        values = comp if indices is None else comp[:, indices].sum(axis=2)
        if indices is None:
            sums = values.sum(axis=1)
            return safe_ratio(sums[0], sums[1]) - safe_ratio(sums[2], sums[3])
        first = np.divide(values[0], values[1], out=np.full_like(values[0], np.nan), where=values[1] > 0)
        second = np.divide(values[2], values[3], out=np.full_like(values[2], np.nan), where=values[3] > 0)
        return first - second

    rng = np.random.default_rng(seed)
    bootstrap_values = {name: [] for name in metric_names}
    remaining = replicates
    while remaining:
        batch = min(100, remaining)
        indices = rng.integers(0, len(image_ids), size=(batch, len(image_ids)))
        for name in metric_names:
            bootstrap_values[name].extend(np.asarray(ratios(components[name], indices)).tolist())
        remaining -= batch
    results = {}
    for name in metric_names:
        values = np.asarray(bootstrap_values[name], dtype=np.float64)
        values = values[np.isfinite(values)]
        results[name] = {
            "drop": float(ratios(components[name])),
            "ci95_low": float(np.quantile(values, 0.025)) if len(values) else float("nan"),
            "ci95_high": float(np.quantile(values, 0.975)) if len(values) else float("nan"),
            "bootstrap_replicates_valid": int(len(values)),
        }
    return results


def command_report(args: argparse.Namespace) -> int:
    endpoint_specs = {}
    for raw in args.endpoint:
        label, directory_raw = raw.split("|", 1)
        directory = Path(directory_raw).resolve()
        endpoint_specs[label] = directory
    if "zero_shot" not in endpoint_specs or len(endpoint_specs) < 2:
        raise ValueError("Report requires zero_shot plus at least one adapted endpoint")
    gt_data = {
        label: list(csv_rows(directory / f"{label}.per_gt.csv.gz"))
        for label, directory in endpoint_specs.items()
    }
    image_data = {
        label: list(csv_rows(directory / f"{label}.per_image.csv.gz"))
        for label, directory in endpoint_specs.items()
    }
    manifests = {
        label: json_load(directory / f"{label}.manifest.json") for label, directory in endpoint_specs.items()
    }
    teacher_image_lookup = {
        int(row["image_id"]): row
        for row in image_data["zero_shot"]
        if row["split"] == "Novel" and row["size"] == "all"
    }
    setattr(bootstrap_drop, "teacher_image_lookup", teacher_image_lookup)
    summaries = {}
    for label in endpoint_specs:
        summaries[label] = {
            split: {
                "raw_and_semantic": summarize_gt(gt_data[label], split),
                "ranked_and_postprocess": summarize_image(image_data[label], split),
            }
            for split in ("Base", "Novel")
        }
    bootstraps = {
        label: bootstrap_drop(
            gt_data["zero_shot"],
            gt_data[label],
            image_data[label],
            seed=args.seed + index,
            replicates=args.bootstrap_replicates,
        )
        for index, label in enumerate(endpoint_specs)
        if label != "zero_shot"
    }
    evidence = {}
    semantic_count = 0
    localization_count = 0
    for label, metrics in bootstraps.items():
        semantic = metrics["fixed_top1_drop"]
        localization_raw = metrics["raw_recall50_drop"]
        localization_fixed = metrics["fixed_anchor_survival_drop"]
        semantic_signal = semantic["drop"] >= args.semantic_drop_gate and semantic["ci95_low"] > 0.0
        localization_signal = (
            localization_raw["drop"] >= args.localization_drop_gate and localization_raw["ci95_low"] > 0.0
        ) or (
            localization_fixed["drop"] >= args.fixed_survival_drop_gate
            and localization_fixed["ci95_low"] > 0.0
        )
        semantic_count += int(semantic_signal)
        localization_count += int(localization_signal)
        evidence[label] = {
            "semantic_signal": semantic_signal,
            "localization_signal": localization_signal,
            "bootstrap": metrics,
        }
    if semantic_count >= 2 and localization_count == 0:
        decision = "GO-SEMANTIC"
    elif semantic_count >= 2 and localization_count >= 1:
        decision = "GO-MIXED"
    elif semantic_count == 0 and localization_count >= 2:
        decision = "PIVOT-LOCALIZATION"
    elif semantic_count == 0 and localization_count == 0:
        decision = "NO-GO-SEMANTIC"
    else:
        decision = "INCONCLUSIVE"

    audit = json_load(Path(args.audit).resolve())
    report = {
        "schema_version": 1,
        "kind": "p0_endpoint_forgetting_decomposition_report",
        "decision": decision,
        "decision_is_internal_engineering_gate_not_literature_threshold": True,
        "gates": {
            "semantic": f"teacher-fixed Novel top-1 drop >= {args.semantic_drop_gate:.3f}, paired image bootstrap CI low > 0, in >=2 adapted endpoints",
            "localization": f"raw Novel R50 drop >= {args.localization_drop_gate:.3f} or fixed-anchor survival drop >= {args.fixed_survival_drop_gate:.3f}, CI low > 0",
        },
        "formal_evaluation_reuse_audit": audit,
        "summaries": summaries,
        "evidence": evidence,
        "manifests": manifests,
        "limitations": [
            "P0 is endpoint-only, single-seed mechanism screening; it does not establish training-seed uncertainty or causality.",
            "Novel GT is used only for offline evaluation and never for training, checkpoint selection, or method tuning.",
            "Raw geometry recall is an availability diagnostic, not a replacement for COCO AP.",
            "WiSE/module interpolation and trajectory drift are deferred until this gate supports a semantic or mixed mechanism.",
        ],
    }
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(report, output_dir / "p0_endpoint_gate_summary.json")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(endpoint_specs)
    display = [label.replace("_", " ") for label in labels]
    raw_r50 = [summaries[label]["Novel"]["raw_and_semantic"]["raw_oracle_recall50"] for label in labels]
    ranked_r50 = [summaries[label]["Novel"]["ranked_and_postprocess"]["ranked300_r50"] for label in labels]
    official_spatial = [
        summaries[label]["Novel"]["ranked_and_postprocess"]["classaware_nms_spatial_r50"] for label in labels
    ]
    official_correct = [
        summaries[label]["Novel"]["ranked_and_postprocess"]["classaware_nms_correct_r50"] for label in labels
    ]
    x = np.arange(len(labels))
    width = 0.20
    fig, ax = plt.subplots(figsize=(12, 6.5))
    for offset, values, name in (
        (-1.5 * width, raw_r50, "Raw geometry oracle"),
        (-0.5 * width, ranked_r50, "Score-ranked top 300, no NMS"),
        (0.5 * width, official_spatial, "Class-aware NMS, spatial"),
        (1.5 * width, official_correct, "Class-aware NMS, correct label"),
    ):
        ax.bar(x + offset, values, width, label=name)
    ax.set_xticks(x, display, rotation=15, ha="right")
    ax.set_ylabel("Novel recall @ IoU 0.50")
    ax.set_ylim(0, 1)
    ax.set_title("P0 Novel forgetting decomposition")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "p0_novel_recall_decomposition.png", dpi=180)
    plt.close(fig)

    own_top1 = [summaries[label]["Novel"]["raw_and_semantic"]["own_top1"] for label in labels]
    fixed_top1 = [summaries[label]["Novel"]["raw_and_semantic"]["fixed_top1"] for label in labels]
    fixed_survival = [
        summaries[label]["Novel"]["raw_and_semantic"]["fixed_anchor_survival50"] for label in labels
    ]
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.plot(x, own_top1, "o-", linewidth=2, label="Per-model best-IoU anchor: correct text top-1")
    ax.plot(x, fixed_top1, "s-", linewidth=2, label="Teacher-fixed common cohort: correct text top-1")
    ax.plot(x, fixed_survival, "^-", linewidth=2, label="Teacher-fixed anchor localization survival")
    ax.set_xticks(x, display, rotation=15, ha="right")
    ax.set_ylabel("Fraction")
    ax.set_ylim(0, 1)
    ax.set_title("Score-independent Novel semantic and localization diagnostics")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "p0_novel_semantic_fixed_cohort.png", dpi=180)
    plt.close(fig)

    lines = [
        "# P0 Endpoint Forgetting Decomposition",
        "",
        f"**Internal screening decision: `{decision}`**",
        "",
        "Formal All-65 AP was reused only after checkpoint/annotation/inference-manifest SHA audit. No training and no formal AP rerun occurred.",
        "",
        "## Novel endpoint summary",
        "",
        "| Endpoint | Raw R50 | Ranked@300 R50 | NMS spatial R50 | NMS correct-label R50 | Own top-1 | Fixed top-1 | Fixed survival |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in labels:
        raw = summaries[label]["Novel"]["raw_and_semantic"]
        post = summaries[label]["Novel"]["ranked_and_postprocess"]
        lines.append(
            f"| {label} | {raw['raw_oracle_recall50']:.4f} | {post['ranked300_r50']:.4f} | "
            f"{post['classaware_nms_spatial_r50']:.4f} | {post['classaware_nms_correct_r50']:.4f} | "
            f"{raw['own_top1']:.4f} | {raw['fixed_top1']:.4f} | {raw['fixed_anchor_survival50']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Statistical interpretation",
            "",
            "Paired image bootstrap intervals quantify evaluation-set uncertainty only. Checkpoints within one training path are not treated as independent replicates.",
            "",
        ]
    )
    for label, item in evidence.items():
        sem = item["bootstrap"]["fixed_top1_drop"]
        loc = item["bootstrap"]["raw_recall50_drop"]
        lines.append(
            f"- **{label}:** fixed-cohort semantic top-1 drop {sem['drop']:.4f} "
            f"(95% CI {sem['ci95_low']:.4f}, {sem['ci95_high']:.4f}); raw-R50 drop "
            f"{loc['drop']:.4f} (95% CI {loc['ci95_low']:.4f}, {loc['ci95_high']:.4f})."
        )
    lines.extend(
        [
            "",
            "## Scope",
            "",
            "This is a single-seed endpoint diagnostic. It screens the next mechanism experiment; it is not final causal evidence and does not authorize a full training run by itself.",
            "",
        ]
    )
    (output_dir / "P0_ENDPOINT_DIAGNOSTIC_REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    if args.wandb_mode != "disabled":
        try:
            import wandb

            run = wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity or None,
                name=args.wandb_run_name,
                job_type="p0-endpoint-gate",
                mode=args.wandb_mode,
                config={"gates": report["gates"], "endpoints": labels},
            )
            flat = {"p0/decision_code": float(("NO-GO-SEMANTIC", "PIVOT-LOCALIZATION", "INCONCLUSIVE", "GO-MIXED", "GO-SEMANTIC").index(decision))}
            for label in labels:
                raw = summaries[label]["Novel"]["raw_and_semantic"]
                post = summaries[label]["Novel"]["ranked_and_postprocess"]
                flat[f"p0/{label}/novel_raw_R50"] = raw["raw_oracle_recall50"]
                flat[f"p0/{label}/novel_ranked300_R50"] = post["ranked300_r50"]
                flat[f"p0/{label}/novel_official_correct_R50"] = post["classaware_nms_correct_r50"]
                flat[f"p0/{label}/novel_fixed_top1"] = raw["fixed_top1"]
            run.log(flat)
            artifact = wandb.Artifact(args.wandb_run_name, type="p0-diagnostic")
            for name in (
                "p0_endpoint_gate_summary.json",
                "P0_ENDPOINT_DIAGNOSTIC_REPORT.md",
                "p0_novel_recall_decomposition.png",
                "p0_novel_semantic_fixed_cohort.png",
            ):
                artifact.add_file(str(output_dir / name), name=name)
            run.log_artifact(artifact)
            run.summary["decision"] = decision
            run.finish()
        except Exception as exc:  # W&B must not invalidate completed scientific outputs.
            atomic_json({"wandb_error": repr(exc)}, output_dir / "wandb_upload_error.json")
            print(f"WARNING: W&B upload failed after local report completion: {exc}", file=sys.stderr)

    print(json.dumps({"status": "PASS", "decision": decision, "output": str(output_dir)}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    audit = sub.add_parser("audit")
    audit.add_argument("--repo-root", required=True)
    audit.add_argument("--all-ann", required=True)
    audit.add_argument("--reference", action="append", required=True)
    audit.add_argument("--output", required=True)
    audit.set_defaults(func=command_audit)

    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--endpoint", required=True)
    evaluate.add_argument("--repo-root", required=True)
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--all-ann", required=True)
    evaluate.add_argument("--base-ann", required=True)
    evaluate.add_argument("--novel-ann", required=True)
    evaluate.add_argument("--images-dir", required=True)
    evaluate.add_argument("--output-dir", required=True)
    evaluate.add_argument("--teacher-targets")
    evaluate.add_argument("--device", default="cuda:0")
    evaluate.add_argument("--batch", type=int, default=4)
    evaluate.add_argument("--imgsz", type=int, default=640)
    evaluate.add_argument("--conf", type=float, default=0.001)
    evaluate.add_argument("--nms-iou", type=float, default=0.7)
    evaluate.add_argument("--max-det", type=int, default=300)
    evaluate.add_argument("--num-shards", type=int, default=1)
    evaluate.add_argument("--shard-index", type=int, default=0)
    evaluate.add_argument("--seed", type=int, default=3407)
    evaluate.add_argument("--cpu-threads", type=int, default=3)
    evaluate.add_argument("--limit", type=int, default=0, help="first N selected images; 0 means all")
    evaluate.set_defaults(func=command_evaluate)

    merge = sub.add_parser("merge")
    merge.add_argument("--endpoint", required=True)
    merge.add_argument("--shard-dir", action="append", required=True)
    merge.add_argument("--output-dir", required=True)
    merge.set_defaults(func=command_merge)

    report = sub.add_parser("report")
    report.add_argument("--endpoint", action="append", required=True, help="LABEL|DIRECTORY")
    report.add_argument("--audit", required=True)
    report.add_argument("--output-dir", required=True)
    report.add_argument("--bootstrap-replicates", type=int, default=2000)
    report.add_argument("--seed", type=int, default=3407)
    report.add_argument("--semantic-drop-gate", type=float, default=0.05)
    report.add_argument("--localization-drop-gate", type=float, default=0.03)
    report.add_argument("--fixed-survival-drop-gate", type=float, default=0.05)
    report.add_argument("--wandb-project", default="ovod_p0_endpoint_gate_v1")
    report.add_argument("--wandb-entity", default="")
    report.add_argument("--wandb-run-name", required=True)
    report.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    report.set_defaults(func=command_report)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if getattr(args, "num_shards", 1) < 1:
        raise ValueError("--num-shards must be positive")
    if getattr(args, "shard_index", 0) not in range(getattr(args, "num_shards", 1)):
        raise ValueError("--shard-index is outside --num-shards")
    if getattr(args, "batch", 1) < 1:
        raise ValueError("--batch must be positive")
    if getattr(args, "limit", 0) < 0:
        raise ValueError("--limit cannot be negative")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
