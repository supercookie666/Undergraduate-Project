#!/usr/bin/env python3
"""P0-2 cached robustness analysis for the YOLOE OV-COCO endpoint gate.

No model is loaded and no inference or training is performed.  The program
audits and reads the compact per-GT/per-image outputs from P0-1, then tests
whether the apparent Novel failure is robust across classes, object sizes,
score budgets, scale-invariant semantic margins, and paired image bootstrap.

Important interpretation rule: only per-model raw decoded-box geometry can
trigger the localization gate.  A zero-shot teacher anchor that moves to a
neighboring dense location is reported as anchor migration, never by itself as
localization forgetting.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


ENDPOINTS = ("zero_shot", "central", "fl_iid", "dirichlet_severe", "owner_extreme")
ADAPTED = ENDPOINTS[1:]
IOU_GRID_COUNT = 10

PIPELINE_FIELDS = {
    "raw_R50": "raw_oracle_r50_matches",
    "raw_R75": "raw_oracle_r75_matches",
    "ranked100_R50": "ranked100_r50_matches",
    "ranked300_R50": "ranked300_r50_matches",
    "ranked1000_R50": "ranked1000_r50_matches",
    "agnostic_nms_R50": "agnostic_nms_r50_matches",
    "classaware_spatial_R50": "classaware_nms_spatial_r50_matches",
    "classaware_correct_R50": "classaware_nms_correct_r50_matches",
}

GT_NUMERIC_FLOATS = (
    "area",
    "own_best_iou",
    "own_correct_logit",
    "own_correct_probability",
    "own_margin_wrong_logit",
    "own_margin_base_logit",
    "own_correct_cosine",
    "own_margin_wrong_cosine",
    "teacher_best_iou",
    "fixed_anchor_iou",
    "fixed_correct_logit",
    "fixed_correct_probability",
    "fixed_margin_wrong_logit",
    "fixed_margin_base_logit",
    "fixed_correct_cosine",
    "fixed_margin_wrong_cosine",
)

GT_NUMERIC_INTS = (
    "ann_id",
    "image_id",
    "category_id",
    "category_index",
    "own_correct_rank",
    "own_top1",
    "fixed_correct_rank",
    "fixed_top1",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    # Some result tables intentionally combine rows from related estimators
    # (for example image-micro and class-macro bootstrap).  Preserve the
    # caller's preferred order, then append any estimator-specific columns so
    # DictWriter cannot silently discard scientifically relevant metadata.
    ordered_fields = list(dict.fromkeys(fields))
    seen = set(ordered_fields)
    for row in rows:
        for field in row:
            if field not in seen:
                ordered_fields.append(field)
                seen.add(field)
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ordered_fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def finite(value: float | int) -> float:
    number = float(value)
    return number if math.isfinite(number) else 0.0


def ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else 0.0


def mean(rows: Sequence[Mapping[str, Any]], field: str) -> float:
    return ratio(sum(float(row[field]) for row in rows), len(rows))


def load_gt(path: Path) -> list[dict[str, Any]]:
    rows = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, Any] = dict(raw)
            for field in GT_NUMERIC_FLOATS:
                row[field] = float(raw[field])
            for field in GT_NUMERIC_INTS:
                row[field] = int(raw[field])
            rows.append(row)
    return rows


def load_image(path: Path) -> list[dict[str, Any]]:
    rows = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, Any] = dict(raw)
            row["image_id"] = int(raw["image_id"])
            for field in raw:
                if field not in {"endpoint", "split", "size", "image_id"}:
                    row[field] = int(raw[field])
            rows.append(row)
    return rows


def audit_source(root: Path) -> dict[str, Any]:
    artifact_path = root / "ARTIFACT_MANIFEST.json"
    summary_path = root / "report" / "p0_endpoint_gate_summary.json"
    if not artifact_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError("P0-1 source lacks artifact manifest or summary")
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    expected = {str(item["path"]): item for item in artifact.get("files", [])}
    checks = []
    manifests: dict[str, Mapping[str, Any]] = {}
    for endpoint in ENDPOINTS:
        for suffix in ("per_gt.csv.gz", "per_image.csv.gz", "manifest.json"):
            relative = f"endpoints/{endpoint}/{endpoint}.{suffix}"
            path = root / relative
            item = expected.get(relative)
            checks.append(
                {
                    "path": relative,
                    "exists": path.is_file(),
                    "bytes_match": bool(item) and path.is_file() and path.stat().st_size == int(item["bytes"]),
                    "sha256_match": bool(item) and path.is_file() and sha256(path) == item["sha256"],
                }
            )
        manifest_path = root / "endpoints" / endpoint / f"{endpoint}.manifest.json"
        manifests[endpoint] = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not checks or not all(all(item[key] for key in ("exists", "bytes_match", "sha256_match")) for item in checks):
        raise RuntimeError("P0-1 cached artifact audit failed")
    source_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    reference = manifests["zero_shot"]
    invariant_fields = (
        "all_ann_sha256",
        "base_category_ids",
        "novel_category_ids",
        "category_ids",
        "full_image_count",
        "full_image_ids_sha256",
        "gt_rows",
        "per_image_rows",
        "matching",
    )
    manifest_checks = []
    for endpoint, manifest in manifests.items():
        endpoint_ok = manifest.get("endpoint") == endpoint
        shared_ok = all(manifest.get(field) == reference.get(field) for field in invariant_fields)
        inference = manifest.get("inference", {})
        reference_inference = reference.get("inference", {})
        inference_fields = ("imgsz", "conf", "nms_iou", "max_det", "raw_anchor_count", "vocabulary")
        inference_ok = all(inference.get(field) == reference_inference.get(field) for field in inference_fields)
        endpoint_root = root / "endpoints" / endpoint
        outputs = manifest.get("outputs", {})
        output_hash_ok = (
            outputs.get("per_gt_sha256") == sha256(endpoint_root / f"{endpoint}.per_gt.csv.gz")
            and outputs.get("per_image_sha256") == sha256(endpoint_root / f"{endpoint}.per_image.csv.gz")
        )
        manifest_checks.append(
            {
                "endpoint": endpoint,
                "endpoint_label_match": endpoint_ok,
                "shared_dataset_matching_invariants": shared_ok,
                "shared_inference_protocol": inference_ok,
                "manifest_output_hashes_match": output_hash_ok,
            }
        )
    if not all(all(value for key, value in row.items() if key != "endpoint") for row in manifest_checks):
        raise RuntimeError(f"P0-1 endpoint manifest invariant audit failed: {manifest_checks}")
    return {
        "status": "PASS",
        "root": str(root),
        "artifact_manifest_sha256": sha256(artifact_path),
        "source_summary_sha256": sha256(summary_path),
        "source_decision": source_summary.get("decision"),
        "checks": checks,
        "endpoint_manifest_checks": manifest_checks,
    }


def index_unique(rows: Sequence[Mapping[str, Any]], key: str) -> dict[int, Mapping[str, Any]]:
    result: dict[int, Mapping[str, Any]] = {}
    for row in rows:
        value = int(row[key])
        if value in result:
            raise ValueError(f"Duplicate {key}={value}")
        result[value] = row
    return result


def image_lookup(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[int, str, str], Mapping[str, Any]]:
    result = {}
    for row in rows:
        key = (int(row["image_id"]), str(row["split"]), str(row["size"]))
        if key in result:
            raise ValueError(f"Duplicate per-image key {key}")
        result[key] = row
    return result


def cache_qc(
    gt_data: Mapping[str, Sequence[Mapping[str, Any]]],
    image_data: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    """Fail-closed invariants before any scientific decision is emitted."""

    checks: list[dict[str, Any]] = []

    def add(endpoint: str, check: str, passed: bool, detail: str) -> None:
        checks.append({"endpoint": endpoint, "check": check, "passed": bool(passed), "detail": detail})

    teacher_gt_keys = {(row["ann_id"], row["image_id"], row["split"], row["category_id"], row["size"]) for row in gt_data["zero_shot"]}
    teacher_image_keys = {(row["image_id"], row["split"], row["size"]) for row in image_data["zero_shot"]}
    for endpoint in ENDPOINTS:
        gt_rows = gt_data[endpoint]
        image_rows = image_data[endpoint]
        keys = {(row["ann_id"], row["image_id"], row["split"], row["category_id"], row["size"]) for row in gt_rows}
        image_keys = {(row["image_id"], row["split"], row["size"]) for row in image_rows}
        add(endpoint, "GT key universe", keys == teacher_gt_keys, f"rows={len(gt_rows)} unique={len(keys)}")
        add(endpoint, "image key universe", image_keys == teacher_image_keys, f"rows={len(image_rows)} unique={len(image_keys)}")
        finite_ok = all(
            math.isfinite(float(row[field]))
            for row in gt_rows
            for field in GT_NUMERIC_FLOATS
        )
        add(endpoint, "finite GT numeric fields", finite_ok, f"numeric_fields={len(GT_NUMERIC_FLOATS)}")
        range_ok = all(
            0.0 <= row["own_best_iou"] <= 1.000001
            and 0.0 <= row["fixed_anchor_iou"] <= 1.000001
            and 0.0 <= row["own_correct_probability"] <= 1.0
            and 0.0 <= row["fixed_correct_probability"] <= 1.0
            and 1 <= row["own_correct_rank"] <= 65
            and 1 <= row["fixed_correct_rank"] <= 65
            for row in gt_rows
        )
        add(endpoint, "IoU/probability/rank ranges", range_ok, "IoU∈[0,1], probability∈[0,1], rank∈[1,65]")
        own_dominates_fixed = all(row["own_best_iou"] + 2e-6 >= row["fixed_anchor_iou"] for row in gt_rows)
        add(endpoint, "own best-IoU dominates fixed anchor", own_dominates_fixed, "required by exhaustive own-anchor argmax")
        funnel_ok = True
        for row in image_rows:
            gt = int(row["gt_count"])
            for threshold in ("r50", "r75"):
                raw = int(row[f"raw_oracle_{threshold}_matches"])
                r100 = int(row[f"ranked100_{threshold}_matches"])
                r300 = int(row[f"ranked300_{threshold}_matches"])
                r1000 = int(row[f"ranked1000_{threshold}_matches"])
                if not (0 <= r100 <= r300 <= r1000 <= raw <= gt):
                    funnel_ok = False
                    break
            if not funnel_ok:
                break
        add(endpoint, "score-budget monotonicity", funnel_ok, "R@100≤R@300≤R@1000≤raw oracle≤GT")
        totals_ok = True
        total_details = []
        for split in ("Base", "Novel"):
            for size in ("all", "small", "medium", "large"):
                image_total = sum(
                    int(row["gt_count"])
                    for row in image_rows
                    if row["split"] == split and row["size"] == size
                )
                gt_total = sum(
                    1 for row in gt_rows
                    if row["split"] == split and (size == "all" or row["size"] == size)
                )
                totals_ok = totals_ok and image_total == gt_total
                total_details.append(f"{split}/{size}:{image_total}={gt_total}")
        add(endpoint, "per-image/per-GT totals", totals_ok, "; ".join(total_details))
    if not all(item["passed"] for item in checks):
        failures = [item for item in checks if not item["passed"]]
        raise RuntimeError(f"P0-2 cache QC failed: {failures[:5]}")
    return checks


def aggregate_pipeline(rows: Sequence[Mapping[str, Any]], split: str, size: str) -> dict[str, float]:
    chosen = [row for row in rows if row["split"] == split and row["size"] == size]
    denominator = sum(int(row["gt_count"]) for row in chosen)
    result = {
        name: ratio(sum(int(row[field]) for row in chosen), denominator)
        for name, field in PIPELINE_FIELDS.items()
    }
    result["raw_AR_50_95"] = ratio(
        sum(int(row["raw_oracle_ar_matches_sum"]) for row in chosen),
        denominator * IOU_GRID_COUNT,
    )
    result["gt_count"] = float(denominator)
    result["spatial_to_correct_gap_R50"] = result["classaware_spatial_R50"] - result["classaware_correct_R50"]
    result["raw_to_ranked300_gap_R50"] = result["raw_R50"] - result["ranked300_R50"]
    result["ranked300_to_1000_recovery_R50"] = result["ranked1000_R50"] - result["ranked300_R50"]
    return result


def aggregate_semantic(
    rows: Sequence[Mapping[str, Any]], split: str, size: str = "all"
) -> dict[str, float]:
    chosen = [
        row for row in rows
        if row["split"] == split and (size == "all" or row["size"] == size)
    ]
    own = [row for row in chosen if row["own_best_iou"] >= 0.50]
    teacher_valid = [row for row in chosen if row["teacher_best_iou"] >= 0.50]
    fixed = [row for row in teacher_valid if row["fixed_anchor_iou"] >= 0.50]
    return {
        "gt_count": float(len(chosen)),
        "raw_R50": ratio(sum(row["own_best_iou"] >= 0.50 for row in chosen), len(chosen)),
        "raw_R75": ratio(sum(row["own_best_iou"] >= 0.75 for row in chosen), len(chosen)),
        "own_cohort_n": float(len(own)),
        "own_top1": mean(own, "own_top1"),
        "own_MRR": mean([{**row, "mrr": 1.0 / row["own_correct_rank"]} for row in own], "mrr"),
        "own_mean_rank": mean(own, "own_correct_rank"),
        "own_probability": mean(own, "own_correct_probability"),
        "own_correct_logit": mean(own, "own_correct_logit"),
        "own_margin_wrong_logit": mean(own, "own_margin_wrong_logit"),
        "own_margin_base_logit": mean(own, "own_margin_base_logit"),
        "own_correct_cosine": mean(own, "own_correct_cosine"),
        "own_margin_wrong_cosine": mean(own, "own_margin_wrong_cosine"),
        "teacher_valid_n": float(len(teacher_valid)),
        "fixed_anchor_survival_R50": ratio(len(fixed), len(teacher_valid)),
        "fixed_common_n": float(len(fixed)),
        "fixed_top1": mean(fixed, "fixed_top1"),
        "fixed_MRR": mean([{**row, "mrr": 1.0 / row["fixed_correct_rank"]} for row in fixed], "mrr"),
        "fixed_mean_rank": mean(fixed, "fixed_correct_rank"),
        "fixed_probability": mean(fixed, "fixed_correct_probability"),
        "fixed_correct_logit": mean(fixed, "fixed_correct_logit"),
        "fixed_margin_wrong_logit": mean(fixed, "fixed_margin_wrong_logit"),
        "fixed_margin_base_logit": mean(fixed, "fixed_margin_base_logit"),
        "fixed_correct_cosine": mean(fixed, "fixed_correct_cosine"),
        "fixed_margin_wrong_cosine": mean(fixed, "fixed_margin_wrong_cosine"),
    }


def aggregate_paired_semantic(
    teacher_rows: Sequence[Mapping[str, Any]],
    student_rows: Sequence[Mapping[str, Any]],
    split: str,
    size: str = "all",
) -> dict[str, float]:
    """Same-GT, teacher-fixed semantic comparison for a split/size stratum."""

    def selected(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
        return [
            row for row in rows
            if row["split"] == split and (size == "all" or row["size"] == size)
        ]

    teacher = index_unique(selected(teacher_rows), "ann_id")
    student = index_unique(selected(student_rows), "ann_id")
    if set(teacher) != set(student):
        raise ValueError(f"Paired semantic cohort differs for split={split}, size={size}")
    pairs = [(teacher[key], student[key]) for key in sorted(teacher)]
    fixed_common = [
        (tr, sr) for tr, sr in pairs
        if tr["own_best_iou"] >= 0.50 and sr["fixed_anchor_iou"] >= 0.50
    ]

    def paired_means(teacher_field: str, student_field: str) -> tuple[float, float, float]:
        teacher_value = ratio(sum(float(tr[teacher_field]) for tr, _ in fixed_common), len(fixed_common))
        student_value = ratio(sum(float(sr[student_field]) for _, sr in fixed_common), len(fixed_common))
        return teacher_value, student_value, teacher_value - student_value

    t_top1, s_top1, d_top1 = paired_means("own_top1", "fixed_top1")
    t_cos, s_cos, d_cos = paired_means("own_margin_wrong_cosine", "fixed_margin_wrong_cosine")
    t_logit, s_logit, d_logit = paired_means("own_margin_wrong_logit", "fixed_margin_wrong_logit")
    teacher_mrr = ratio(sum(1.0 / tr["own_correct_rank"] for tr, _ in fixed_common), len(fixed_common))
    student_mrr = ratio(sum(1.0 / sr["fixed_correct_rank"] for _, sr in fixed_common), len(fixed_common))
    raw_teacher = ratio(sum(tr["own_best_iou"] >= 0.50 for tr, _ in pairs), len(pairs))
    raw_student = ratio(sum(sr["own_best_iou"] >= 0.50 for _, sr in pairs), len(pairs))
    teacher_valid = sum(tr["own_best_iou"] >= 0.50 for tr, _ in pairs)
    return {
        "gt_count": float(len(pairs)),
        "raw_R50_zero_shot": raw_teacher,
        "raw_R50_endpoint": raw_student,
        "raw_R50_drop": raw_teacher - raw_student,
        "teacher_valid_n": float(teacher_valid),
        "fixed_common_n": float(len(fixed_common)),
        "fixed_anchor_survival_R50": ratio(len(fixed_common), teacher_valid),
        "fixed_top1_zero_shot": t_top1,
        "fixed_top1_endpoint": s_top1,
        "fixed_top1_drop": d_top1,
        "fixed_MRR_zero_shot": teacher_mrr,
        "fixed_MRR_endpoint": student_mrr,
        "fixed_MRR_drop": teacher_mrr - student_mrr,
        "fixed_margin_wrong_cosine_zero_shot": t_cos,
        "fixed_margin_wrong_cosine_endpoint": s_cos,
        "fixed_margin_wrong_cosine_drop": d_cos,
        "fixed_margin_wrong_logit_zero_shot": t_logit,
        "fixed_margin_wrong_logit_endpoint": s_logit,
        "fixed_margin_wrong_logit_drop": d_logit,
    }


def bootstrap_ratio_drop(
    components: np.ndarray,
    *,
    rng: np.random.Generator,
    replicates: int,
) -> tuple[float, float, float, int]:
    """Teacher ratio minus student ratio, resampling images as clusters."""

    if components.shape[0] != 4:
        raise ValueError("Bootstrap components must be [t_num,t_den,s_num,s_den]")

    def evaluate(values: np.ndarray) -> np.ndarray:
        teacher = np.divide(values[0], values[1], out=np.zeros_like(values[0]), where=values[1] > 0)
        student = np.divide(values[2], values[3], out=np.zeros_like(values[2]), where=values[3] > 0)
        return teacher - student

    sums = components.sum(axis=1)
    point = float(evaluate(sums[:, None])[0])
    collected = []
    remaining = replicates
    n_images = components.shape[1]
    while remaining:
        batch = min(100, remaining)
        indices = rng.integers(0, n_images, size=(batch, n_images))
        sampled = components[:, indices].sum(axis=2)
        collected.extend(evaluate(sampled).tolist())
        remaining -= batch
    values = np.asarray(collected, dtype=np.float64)
    values = values[np.isfinite(values)]
    return point, float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975)), len(values)


def bootstrap_endpoint(
    teacher_gt: Sequence[Mapping[str, Any]],
    student_gt: Sequence[Mapping[str, Any]],
    teacher_image: Sequence[Mapping[str, Any]],
    student_image: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    replicates: int,
) -> list[dict[str, Any]]:
    teacher_map = index_unique([row for row in teacher_gt if row["split"] == "Novel"], "ann_id")
    student_map = index_unique([row for row in student_gt if row["split"] == "Novel"], "ann_id")
    if set(teacher_map) != set(student_map):
        raise ValueError("Novel annotation cohorts differ across endpoints")
    t_image = image_lookup(teacher_image)
    s_image = image_lookup(student_image)
    image_ids = sorted({key[0] for key in t_image if key[1:] == ("Novel", "all")})
    if image_ids != sorted({key[0] for key in s_image if key[1:] == ("Novel", "all")}):
        raise ValueError("Novel per-image cohorts differ")
    image_index = {image_id: index for index, image_id in enumerate(image_ids)}
    components: dict[str, np.ndarray] = {}

    def component(name: str) -> np.ndarray:
        if name not in components:
            components[name] = np.zeros((4, len(image_ids)), dtype=np.float64)
        return components[name]

    for metric, field in PIPELINE_FIELDS.items():
        values = component(metric)
        for image_id in image_ids:
            idx = image_index[image_id]
            tr = t_image[(image_id, "Novel", "all")]
            sr = s_image[(image_id, "Novel", "all")]
            values[:, idx] = (tr[field], tr["gt_count"], sr[field], sr["gt_count"])

    # Primary ranking evidence compares Rank@1000 and Rank@300, which use the
    # same one-to-one matcher and differ only in score budget. Raw oracle uses
    # independent per-GT matching, so raw→Rank@300 is retained as supporting
    # funnel evidence but cannot trigger the ranking mechanism gate.
    ranking_budget_excess = component("ranking_budget_excess300_vs1000_R50")
    raw_funnel_excess = component("raw_to_ranked300_excess_R50_supporting")
    label_gap_excess = component("semantic_label_gap_excess_R50")
    for image_id in image_ids:
        idx = image_index[image_id]
        tr = t_image[(image_id, "Novel", "all")]
        sr = s_image[(image_id, "Novel", "all")]
        ranking_budget_excess[:, idx] = (
            sr["ranked1000_r50_matches"] - sr["ranked300_r50_matches"], sr["gt_count"],
            tr["ranked1000_r50_matches"] - tr["ranked300_r50_matches"], tr["gt_count"],
        )
        raw_funnel_excess[:, idx] = (
            sr["raw_oracle_r50_matches"] - sr["ranked300_r50_matches"], sr["gt_count"],
            tr["raw_oracle_r50_matches"] - tr["ranked300_r50_matches"], tr["gt_count"],
        )
        label_gap_excess[:, idx] = (
            sr["classaware_nms_spatial_r50_matches"] - sr["classaware_nms_correct_r50_matches"], sr["gt_count"],
            tr["classaware_nms_spatial_r50_matches"] - tr["classaware_nms_correct_r50_matches"], tr["gt_count"],
        )
    raw_ar = component("raw_AR_50_95")
    for image_id in image_ids:
        idx = image_index[image_id]
        tr = t_image[(image_id, "Novel", "all")]
        sr = s_image[(image_id, "Novel", "all")]
        raw_ar[:, idx] = (
            tr["raw_oracle_ar_matches_sum"], tr["gt_count"] * IOU_GRID_COUNT,
            sr["raw_oracle_ar_matches_sum"], sr["gt_count"] * IOU_GRID_COUNT,
        )

    for ann_id, tr in teacher_map.items():
        sr = student_map[ann_id]
        idx = image_index[int(tr["image_id"])]
        joint_own = tr["own_best_iou"] >= 0.50 and sr["own_best_iou"] >= 0.50
        fixed_common = tr["own_best_iou"] >= 0.50 and sr["fixed_anchor_iou"] >= 0.50
        if joint_own:
            for name, t_value, s_value in (
                ("own_joint_top1", tr["own_top1"], sr["own_top1"]),
                ("own_joint_MRR", 1.0 / tr["own_correct_rank"], 1.0 / sr["own_correct_rank"]),
                ("own_joint_margin_wrong_cosine", tr["own_margin_wrong_cosine"], sr["own_margin_wrong_cosine"]),
            ):
                component(name)[:, idx] += (t_value, 1, s_value, 1)
        if fixed_common:
            for name, t_value, s_value in (
                ("fixed_top1", tr["own_top1"], sr["fixed_top1"]),
                ("fixed_MRR", 1.0 / tr["own_correct_rank"], 1.0 / sr["fixed_correct_rank"]),
                ("fixed_probability", tr["own_correct_probability"], sr["fixed_correct_probability"]),
                ("fixed_correct_logit", tr["own_correct_logit"], sr["fixed_correct_logit"]),
                ("fixed_margin_wrong_logit", tr["own_margin_wrong_logit"], sr["fixed_margin_wrong_logit"]),
                ("fixed_margin_base_logit", tr["own_margin_base_logit"], sr["fixed_margin_base_logit"]),
                ("fixed_correct_cosine", tr["own_correct_cosine"], sr["fixed_correct_cosine"]),
                ("fixed_margin_wrong_cosine", tr["own_margin_wrong_cosine"], sr["fixed_margin_wrong_cosine"]),
            ):
                component(name)[:, idx] += (t_value, 1, s_value, 1)
        if tr["own_best_iou"] >= 0.50:
            component("fixed_anchor_survival")[:, idx] += (
                1, 1, int(sr["fixed_anchor_iou"] >= 0.50), 1
            )
            # Positive migration excess means a usable box moved away from the
            # teacher's dense anchor while the student's own best anchor still
            # covers the GT. It is explicitly not localization failure.
            component("anchor_migration_excess_R50")[:, idx] += (
                int(sr["own_best_iou"] >= 0.50) - int(sr["fixed_anchor_iou"] >= 0.50), 1,
                int(tr["own_best_iou"] >= 0.50) - int(tr["fixed_anchor_iou"] >= 0.50), 1,
            )

    rng = np.random.default_rng(seed)
    results = []
    for metric, values in components.items():
        point, low, high, valid = bootstrap_ratio_drop(values, rng=rng, replicates=replicates)
        if metric in {
            "ranking_budget_excess300_vs1000_R50",
            "raw_to_ranked300_excess_R50_supporting",
            "semantic_label_gap_excess_R50",
            "anchor_migration_excess_R50",
        }:
            effect_definition = "student_gap_minus_zero_shot_gap"
        else:
            effect_definition = "zero_shot_minus_student"
        results.append(
            {
                "metric": metric,
                "effect_definition": effect_definition,
                "effect_estimate": point,
                "ci95_low": low,
                "ci95_high": high,
                "replicates": valid,
                "resampling_unit": "image",
            }
        )
    return results


def bootstrap_class_macro(
    teacher_rows: Sequence[Mapping[str, Any]],
    student_rows: Sequence[Mapping[str, Any]],
    image_universe: Sequence[int],
    *,
    seed: int,
    replicates: int,
) -> list[dict[str, Any]]:
    """Class-equal Novel effects with images resampled as clusters."""

    teacher = index_unique([row for row in teacher_rows if row["split"] == "Novel"], "ann_id")
    student = index_unique([row for row in student_rows if row["split"] == "Novel"], "ann_id")
    # Include zero-Novel-GT images in the cluster resampling universe. They
    # contribute zeros but are part of the fixed OV-COCO Novel evaluation set.
    image_ids = sorted({int(value) for value in image_universe})
    gt_image_ids = {int(row["image_id"]) for row in teacher.values()}
    if not gt_image_ids.issubset(set(image_ids)):
        raise ValueError("Class-macro bootstrap image universe omits Novel GT images")
    image_index = {value: index for index, value in enumerate(image_ids)}
    class_ids = sorted({int(row["category_id"]) for row in teacher.values()})
    class_index = {value: index for index, value in enumerate(class_ids)}
    metrics = {
        "macro_fixed_top1": np.zeros((4, len(class_ids), len(image_ids)), dtype=np.float64),
        "macro_fixed_MRR": np.zeros((4, len(class_ids), len(image_ids)), dtype=np.float64),
        "macro_fixed_margin_wrong_cosine": np.zeros((4, len(class_ids), len(image_ids)), dtype=np.float64),
        "macro_fixed_margin_wrong_logit": np.zeros((4, len(class_ids), len(image_ids)), dtype=np.float64),
    }
    for ann_id, tr in teacher.items():
        sr = student[ann_id]
        if not (tr["own_best_iou"] >= 0.50 and sr["fixed_anchor_iou"] >= 0.50):
            continue
        ci = class_index[int(tr["category_id"])]
        ii = image_index[int(tr["image_id"])]
        values = {
            "macro_fixed_top1": (tr["own_top1"], sr["fixed_top1"]),
            "macro_fixed_MRR": (1.0 / tr["own_correct_rank"], 1.0 / sr["fixed_correct_rank"]),
            "macro_fixed_margin_wrong_cosine": (tr["own_margin_wrong_cosine"], sr["fixed_margin_wrong_cosine"]),
            "macro_fixed_margin_wrong_logit": (tr["own_margin_wrong_logit"], sr["fixed_margin_wrong_logit"]),
        }
        for name, (teacher_value, student_value) in values.items():
            metrics[name][:, ci, ii] += (teacher_value, 1, student_value, 1)
    eligible = np.array([metrics["macro_fixed_top1"][1, index].sum() >= 20 for index in range(len(class_ids))])
    if int(eligible.sum()) < 12:
        raise RuntimeError(f"Only {int(eligible.sum())} Novel classes have >=20 fixed-common GT")
    rng = np.random.default_rng(seed)
    output = []
    for name, values in metrics.items():
        sums = values.sum(axis=2)
        point_by_class = np.divide(sums[0], sums[1], out=np.zeros_like(sums[0]), where=sums[1] > 0) - np.divide(
            sums[2], sums[3], out=np.zeros_like(sums[2]), where=sums[3] > 0
        )
        point = float(point_by_class[eligible].mean())
        draws = []
        remaining = replicates
        while remaining:
            batch = min(20, remaining)
            indices = rng.integers(0, len(image_ids), size=(batch, len(image_ids)))
            # [4,class,batch,image] → [4,class,batch]
            sampled = values[:, :, indices].sum(axis=3)
            teacher_ratio = np.divide(sampled[0], sampled[1], out=np.zeros_like(sampled[0]), where=sampled[1] > 0)
            student_ratio = np.divide(sampled[2], sampled[3], out=np.zeros_like(sampled[2]), where=sampled[3] > 0)
            draws.extend((teacher_ratio - student_ratio)[eligible].mean(axis=0).tolist())
            remaining -= batch
        distribution = np.asarray(draws, dtype=np.float64)
        output.append(
            {
                "metric": name,
                "effect_definition": "zero_shot_minus_student_class_equal_macro",
                "effect_estimate": point,
                "ci95_low": float(np.quantile(distribution, 0.025)),
                "ci95_high": float(np.quantile(distribution, 0.975)),
                "replicates": len(distribution),
                "eligible_class_count": int(eligible.sum()),
                "minimum_class_support": 20,
                "resampling_unit": "image_then_class_equal_macro",
            }
        )
    return output


def per_class_analysis(
    teacher_rows: Sequence[Mapping[str, Any]], student_rows: Sequence[Mapping[str, Any]], endpoint: str
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    teacher = index_unique([row for row in teacher_rows if row["split"] == "Novel"], "ann_id")
    student = index_unique([row for row in student_rows if row["split"] == "Novel"], "ann_id")
    class_ids = sorted({int(row["category_id"]) for row in teacher.values()})
    result = []
    for class_id in class_ids:
        ids = [ann_id for ann_id, row in teacher.items() if int(row["category_id"]) == class_id]
        pairs = [(teacher[ann_id], student[ann_id]) for ann_id in ids]
        own_joint = [(tr, sr) for tr, sr in pairs if tr["own_best_iou"] >= 0.50 and sr["own_best_iou"] >= 0.50]
        fixed_common = [(tr, sr) for tr, sr in pairs if tr["own_best_iou"] >= 0.50 and sr["fixed_anchor_iou"] >= 0.50]
        row0 = pairs[0][0]
        result.append(
            {
                "endpoint": endpoint,
                "category_id": class_id,
                "category_name": row0["category_name"],
                "gt_n": len(pairs),
                "own_joint_n": len(own_joint),
                "fixed_common_n": len(fixed_common),
                "raw_R50_teacher": ratio(sum(tr["own_best_iou"] >= 0.50 for tr, _ in pairs), len(pairs)),
                "raw_R50_student": ratio(sum(sr["own_best_iou"] >= 0.50 for _, sr in pairs), len(pairs)),
                "raw_R50_drop": ratio(sum(tr["own_best_iou"] >= 0.50 for tr, _ in pairs), len(pairs))
                - ratio(sum(sr["own_best_iou"] >= 0.50 for _, sr in pairs), len(pairs)),
                "fixed_top1_teacher": ratio(sum(tr["own_top1"] for tr, _ in fixed_common), len(fixed_common)),
                "fixed_top1_student": ratio(sum(sr["fixed_top1"] for _, sr in fixed_common), len(fixed_common)),
                "fixed_top1_drop": ratio(sum(tr["own_top1"] for tr, _ in fixed_common), len(fixed_common))
                - ratio(sum(sr["fixed_top1"] for _, sr in fixed_common), len(fixed_common)),
                "fixed_MRR_drop": ratio(sum(1.0 / tr["own_correct_rank"] for tr, _ in fixed_common), len(fixed_common))
                - ratio(sum(1.0 / sr["fixed_correct_rank"] for _, sr in fixed_common), len(fixed_common)),
                "fixed_margin_logit_drop": ratio(sum(tr["own_margin_wrong_logit"] for tr, _ in fixed_common), len(fixed_common))
                - ratio(sum(sr["fixed_margin_wrong_logit"] for _, sr in fixed_common), len(fixed_common)),
                "fixed_margin_cosine_drop": ratio(sum(tr["own_margin_wrong_cosine"] for tr, _ in fixed_common), len(fixed_common))
                - ratio(sum(sr["fixed_margin_wrong_cosine"] for _, sr in fixed_common), len(fixed_common)),
                "fixed_base_margin_drop": ratio(sum(tr["own_margin_base_logit"] for tr, _ in fixed_common), len(fixed_common))
                - ratio(sum(sr["fixed_margin_base_logit"] for _, sr in fixed_common), len(fixed_common)),
                "fixed_probability_drop": ratio(sum(tr["own_correct_probability"] for tr, _ in fixed_common), len(fixed_common))
                - ratio(sum(sr["fixed_correct_probability"] for _, sr in fixed_common), len(fixed_common)),
            }
        )
    macro_fields = (
        "raw_R50_drop",
        "fixed_top1_drop",
        "fixed_MRR_drop",
        "fixed_margin_logit_drop",
        "fixed_margin_cosine_drop",
        "fixed_base_margin_drop",
        "fixed_probability_drop",
    )
    eligible = [row for row in result if int(row["fixed_common_n"]) >= 20]
    if len(eligible) < 12:
        raise RuntimeError(f"Only {len(eligible)} Novel classes have >=20 fixed-common GT for {endpoint}")
    for row in result:
        row["macro_eligible"] = int(row["fixed_common_n"]) >= 20
    macro = {
        field: float(np.mean([float(row[field]) for row in eligible])) for field in macro_fields
    }
    macro.update(
        {
            "class_count": len(eligible),
            "total_novel_class_count": len(result),
            "excluded_low_support_class_count": len(result) - len(eligible),
            "minimum_fixed_common_support": 20,
            "top1_decline_class_count": sum(float(row["fixed_top1_drop"]) > 0 for row in eligible),
            "cosine_margin_decline_class_count": sum(float(row["fixed_margin_cosine_drop"]) > 0 for row in eligible),
        }
    )
    loo = []
    for omitted in eligible:
        kept = [row for row in eligible if row is not omitted]
        for field in macro_fields:
            loo.append(
                {
                    "endpoint": endpoint,
                    "omitted_category_id": omitted["category_id"],
                    "omitted_category_name": omitted["category_name"],
                    "metric": field,
                    "macro_without_class": float(np.mean([float(row[field]) for row in kept])),
                }
            )
    top1_loo = [row["macro_without_class"] for row in loo if row["metric"] == "fixed_top1_drop"]
    cosine_loo = [row["macro_without_class"] for row in loo if row["metric"] == "fixed_margin_cosine_drop"]
    macro.update(
        {
            "top1_LOO_over_005_count": sum(float(value) > 0.05 for value in top1_loo),
            "top1_LOO_direction_flip_count": sum(float(value) <= 0 for value in top1_loo),
            "cosine_LOO_positive_count": sum(float(value) > 0 for value in cosine_loo),
            "cosine_LOO_direction_flip_count": sum(float(value) <= 0 for value in cosine_loo),
        }
    )
    return result, macro, loo


def decision_gate(
    bootstraps: Mapping[str, Mapping[str, Mapping[str, float]]],
    class_macro: Mapping[str, Mapping[str, Any]],
) -> tuple[str, dict[str, Any]]:
    evidence = {}
    counts = defaultdict(int)

    def threshold_state(metric: Mapping[str, float], threshold: float) -> str:
        if metric["ci95_low"] > threshold:
            return "PASS"
        if metric["ci95_high"] <= threshold:
            return "STABLE"
        return "INCONCLUSIVE"

    for endpoint in ADAPTED:
        metrics = bootstraps[endpoint]
        raw_r50 = metrics["raw_R50"]
        raw_ar = metrics["raw_AR_50_95"]
        ranked = metrics["ranking_budget_excess300_vs1000_R50"]
        top1 = metrics["macro_fixed_top1"]
        cosine = metrics["macro_fixed_margin_wrong_cosine"]
        classes = class_macro[endpoint]
        raw_r50_state = threshold_state(raw_r50, 0.02)
        raw_ar_state = threshold_state(raw_ar, 0.02)
        if "PASS" in {raw_r50_state, raw_ar_state}:
            localization_state = "PASS"
        elif {raw_r50_state, raw_ar_state} == {"STABLE"}:
            localization_state = "STABLE"
        else:
            localization_state = "INCONCLUSIVE"
        ranking_state = threshold_state(ranked, 0.03)
        top1_state = threshold_state(top1, 0.05)
        cosine_state = threshold_state(cosine, 0.0)
        semantic_pass = (
            top1_state == "PASS"
            and cosine_state == "PASS"
            and classes["top1_decline_class_count"] >= 12
            and classes["cosine_margin_decline_class_count"] >= 12
            and classes["top1_LOO_over_005_count"] >= math.ceil(0.80 * classes["class_count"])
            and classes["top1_LOO_direction_flip_count"] == 0
            and classes["cosine_LOO_direction_flip_count"] == 0
        )
        semantic_state = "PASS" if semantic_pass else ("STABLE" if top1_state == "STABLE" else "INCONCLUSIVE")
        calibration_state = "UNAVAILABLE"  # Full top-class confidence is absent from the cache.
        for mechanism, state in (
            ("localization", localization_state),
            ("ranking", ranking_state),
            ("semantic", semantic_state),
        ):
            counts[mechanism] += int(state == "PASS")
            counts[f"{mechanism}_stable"] += int(state == "STABLE")
            counts[f"{mechanism}_inconclusive"] += int(state == "INCONCLUSIVE")
        evidence[endpoint] = {
            "localization_state": localization_state,
            "ranking_state": ranking_state,
            "semantic_discrimination_state": semantic_state,
            "calibration_state": calibration_state,
            "localization_signal": localization_state == "PASS",
            "ranking_signal": ranking_state == "PASS",
            "semantic_discrimination_signal": semantic_state == "PASS",
            "calibration_only_signal": False,
            "component_states": {
                "raw_R50": raw_r50_state,
                "raw_AR_50_95": raw_ar_state,
                "macro_fixed_top1": top1_state,
                "macro_fixed_margin_wrong_cosine": cosine_state,
            },
            "anchor_migration_excess": metrics["anchor_migration_excess_R50"],
            "class_direction": {
                "top1_decline": classes["top1_decline_class_count"],
                "cosine_margin_decline": classes["cosine_margin_decline_class_count"],
                "total": classes["class_count"],
            },
        }
    localization_resolved_stable = counts["localization_stable"] == len(ADAPTED)
    if counts["semantic"] >= 2 and counts["localization"] >= 2:
        decision = "GO-MIXED"
    elif counts["semantic"] >= 2 and counts["ranking"] >= 2 and localization_resolved_stable:
        decision = "GO-SEMANTIC-RANKING"
    elif counts["semantic"] >= 2 and counts["ranking"] >= 2:
        decision = "GO-SEMANTIC-RANKING_WITH_LOCALIZATION_UNRESOLVED"
    elif counts["semantic"] >= 2 and localization_resolved_stable:
        decision = "GO-SEMANTIC"
    elif counts["ranking"] >= 2 and counts["semantic"] < 2 and counts["localization"] < 2:
        decision = "PIVOT-SCORING-RANKING"
    elif counts["localization"] >= 2 and counts["semantic"] < 2:
        decision = "PIVOT-LOCALIZATION"
    elif (
        counts["semantic_stable"] == len(ADAPTED)
        and counts["ranking_stable"] == len(ADAPTED)
        and localization_resolved_stable
    ):
        decision = "PASS-STABLE"
    elif counts["semantic"] == 0 and counts["semantic_inconclusive"] == 0:
        decision = "NO-GO-SEMANTIC"
    else:
        decision = "INCONCLUSIVE"
    return decision, {
        "rules_are_internal_prespecified_screening_gates_not_literature_thresholds": True,
        "localization": "raw decoded-box R50 or AR paired-image CI lower bound > 0.02; fixed-anchor survival is excluded",
        "ranking": "added (Rank@1000−Rank@300) budget loss versus zero-shot has paired-image CI lower bound > 0.03; both terms use the same one-to-one matcher",
        "semantic": "class-equal teacher-fixed Top-1 macro-loss CI lower > 0.05; normalized cosine-margin macro-loss CI lower > 0; >=12/17 class directions; >=80% LOO Top-1 estimates remain >0.05 with no direction flip",
        "path_count_requirement": ">=2 adapted endpoints; localization must be STABLE on all four endpoints for an unqualified semantic-only label",
        "counts": dict(counts),
        "endpoint_evidence": evidence,
    }


def plot_results(
    output: Path,
    endpoint_summary: Mapping[str, Mapping[str, Any]],
    class_rows: Sequence[Mapping[str, Any]],
    size_rows: Sequence[Mapping[str, Any]],
) -> None:
    try:
        import matplotlib
    except ModuleNotFoundError as exc:
        atomic_json(
            {"status": "UNAVAILABLE", "reason": repr(exc), "scientific_tables_complete": True},
            output / "p0_2_plot_status.json",
        )
        return

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(ENDPOINTS)
    display = [label.replace("_", " ") for label in labels]
    metrics = ("raw_R50", "ranked100_R50", "ranked300_R50", "ranked1000_R50", "classaware_spatial_R50", "classaware_correct_R50")
    fig, ax = plt.subplots(figsize=(12, 6.5))
    for metric in metrics:
        ax.plot(
            range(len(labels)),
            [endpoint_summary[label]["Novel"]["pipeline"][metric] for label in labels],
            marker="o",
            linewidth=2,
            label=metric,
        )
    ax.set_xticks(range(len(labels)), display, rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Novel recall @ IoU 0.50")
    ax.set_title("P0-2: raw geometry → score budget → post-processing")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(output / "p0_2_novel_pipeline.png", dpi=180)
    plt.close(fig)

    paired_labels = list(ADAPTED)
    paired_display = [label.replace("_", " ") for label in paired_labels]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.3))
    axes[0].bar(
        range(len(paired_labels)),
        [endpoint_summary[label]["Novel"]["paired_semantic"]["fixed_top1_drop"] for label in paired_labels],
    )
    axes[0].set_title("Paired teacher-fixed Novel Top-1 loss")
    axes[0].axhline(0, color="black", linewidth=1)
    axes[1].bar(
        range(len(paired_labels)),
        [endpoint_summary[label]["Novel"]["paired_semantic"]["fixed_margin_wrong_cosine_drop"] for label in paired_labels],
    )
    axes[1].axhline(0, color="black", linewidth=1)
    axes[1].set_title("Paired scale-invariant cosine-margin loss")
    for ax in axes:
        ax.set_xticks(range(len(paired_labels)), paired_display, rotation=20, ha="right")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "p0_2_semantic_vs_calibration.png", dpi=180)
    plt.close(fig)

    categories = sorted(
        {(int(row["category_id"]), str(row["category_name"])) for row in class_rows}
    )
    matrix = np.zeros((len(ADAPTED), len(categories)), dtype=np.float64)
    lookup = {
        (str(row["endpoint"]), int(row["category_id"])): float(row["fixed_top1_drop"])
        for row in class_rows
    }
    for i, endpoint in enumerate(ADAPTED):
        for j, (category_id, _name) in enumerate(categories):
            matrix[i, j] = lookup[(endpoint, category_id)]
    fig, ax = plt.subplots(figsize=(14, 4.8))
    image = ax.imshow(matrix, aspect="auto", cmap="RdBu_r", vmin=-0.5, vmax=0.5)
    ax.set_yticks(range(len(ADAPTED)), [value.replace("_", " ") for value in ADAPTED])
    ax.set_xticks(range(len(categories)), [name for _, name in categories], rotation=55, ha="right")
    ax.set_title("Per-Novel-class teacher-fixed Top-1 drop (teacher − student)")
    fig.colorbar(image, ax=ax, label="Top-1 drop")
    fig.tight_layout()
    fig.savefig(output / "p0_2_per_class_top1_drop.png", dpi=180)
    plt.close(fig)

    size_labels = ("small", "medium", "large")
    size_lookup = {
        (str(row["endpoint"]), str(row["split"]), str(row["size"])): row
        for row in size_rows
    }
    endpoint_colors = {endpoint: plt.cm.tab10(index) for index, endpoint in enumerate(ENDPOINTS)}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for endpoint in ENDPOINTS:
        values = [size_lookup[(endpoint, "Novel", size)] for size in size_labels]
        axes[0].plot(
            size_labels,
            [row["pipeline_raw_R50"] for row in values],
            marker="o",
            color=endpoint_colors[endpoint],
            label=endpoint,
        )
        if endpoint in ADAPTED:
            axes[1].plot(
                size_labels,
                [row["paired_fixed_top1_drop"] for row in values],
                marker="o",
                color=endpoint_colors[endpoint],
                label=endpoint,
            )
    axes[0].set_title("Novel own raw R50 by object size")
    axes[1].set_title("Paired teacher-fixed Top-1 loss by size")
    axes[0].set_ylim(0, 1)
    for ax in axes:
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8, loc="best")
    axes[1].legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(output / "p0_2_novel_size_robustness.png", dpi=180)
    plt.close(fig)
    atomic_json(
        {
            "status": "PASS",
            "files": [
                "p0_2_novel_pipeline.png",
                "p0_2_semantic_vs_calibration.png",
                "p0_2_per_class_top1_drop.png",
                "p0_2_novel_size_robustness.png",
            ],
        },
        output / "p0_2_plot_status.json",
    )


def markdown_report(
    decision: str,
    endpoint_summary: Mapping[str, Mapping[str, Any]],
    class_macro: Mapping[str, Mapping[str, Any]],
    bootstraps: Mapping[str, Mapping[str, Mapping[str, float]]],
    gate: Mapping[str, Any],
) -> str:
    lines = [
        "# P0-2 Cached Robustness Validation",
        "",
        f"**Screening decision: `{decision}`**",
        "",
        "This stage reused P0-1 compact caches only. No model inference, training, checkpoint selection, or /work write occurred.",
        "",
        "## Novel pipeline",
        "",
        "| Endpoint | Raw R50 | Rank@100 | Rank@300 | Rank@1000 | NMS spatial | NMS correct |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for endpoint in ENDPOINTS:
        pipeline = endpoint_summary[endpoint]["Novel"]["pipeline"]
        lines.append(
            f"| {endpoint} | {pipeline['raw_R50']:.4f} | {pipeline['ranked100_R50']:.4f} | "
            f"{pipeline['ranked300_R50']:.4f} | {pipeline['ranked1000_R50']:.4f} | "
            f"{pipeline['classaware_spatial_R50']:.4f} | {pipeline['classaware_correct_R50']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Cross-class robustness",
            "",
            "| Endpoint | Classes with Top-1 decline | Classes with cosine-margin decline | Macro Top-1 loss [95% CI] | Macro cosine-margin loss [95% CI] |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for endpoint in ADAPTED:
        item = class_macro[endpoint]
        top1 = bootstraps[endpoint]["macro_fixed_top1"]
        cosine = bootstraps[endpoint]["macro_fixed_margin_wrong_cosine"]
        lines.append(
            f"| {endpoint} | {item['top1_decline_class_count']}/{item['class_count']} | "
            f"{item['cosine_margin_decline_class_count']}/{item['class_count']} | "
            f"{item['fixed_top1_drop']:.4f} [{top1['ci95_low']:.4f}, {top1['ci95_high']:.4f}] | "
            f"{item['fixed_margin_cosine_drop']:.4f} [{cosine['ci95_low']:.4f}, {cosine['ci95_high']:.4f}] |"
        )
    lines.extend(
        [
            "",
            "## Interpretation guardrails",
            "",
            "- Localization is triggered only by per-model raw box geometry; fixed-anchor survival is anchor migration diagnostics only.",
            "- Rank and normalized cosine-margin changes distinguish discrimination drift from a sigmoid calibration shift.",
            "- Paired bootstrap resamples images, not boxes or checkpoints. It measures evaluation-set uncertainty only.",
            "- Per-class macro and leave-one-class-out results test whether frequent classes dominate the conclusion.",
            "- Absolute fixed-anchor endpoint means are survivor-conditioned and descriptive only; all semantic decisions use same-GT paired losses on each endpoint's fixed-common cohort.",
            "- ECE/NLL are marked unavailable because the cache lacks full top-class confidence and stores independent sigmoid scores; correct probability alone is not a valid multiclass calibration estimate.",
            "- Object-size tables are paired descriptive point estimates with support flags only; P0-2 does not apply a size-specific gate without stratified confidence intervals.",
            "- P0-2 is still single-seed endpoint screening, not a final causal or reproducibility claim.",
            "- The four adapted endpoints are consistency paths sharing one evaluation set, not four independent replications.",
            "",
            "## Gate counts",
            "",
            f"- Semantic paths: {gate['counts'].get('semantic', 0)}",
            f"- Ranking paths: {gate['counts'].get('ranking', 0)}",
            f"- Localization paths: {gate['counts'].get('localization', 0)}",
            "",
        ]
    )
    return "\n".join(lines)


def upload_wandb(args: argparse.Namespace, summary: Mapping[str, Any], output: Path) -> None:
    if args.wandb_required and args.wandb_mode != "online":
        raise ValueError("--wandb-required requires --wandb-mode online")
    if args.wandb_mode == "disabled":
        return
    try:
        import wandb

        run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity or None,
            name=args.wandb_run_name,
            job_type="p0-cached-robustness",
            mode=args.wandb_mode,
            config={"source_root": str(args.source_root), "gates": summary["gate"]},
        )
        codes = (
            "NO-GO-SEMANTIC",
            "PIVOT-LOCALIZATION",
            "PIVOT-SCORING-RANKING",
            "INCONCLUSIVE",
            "GO-MIXED",
            "GO-SEMANTIC",
            "GO-SEMANTIC-RANKING",
            "GO-SEMANTIC-RANKING_WITH_LOCALIZATION_UNRESOLVED",
            "PASS-STABLE",
        )
        code = codes.index(summary["decision"]) if summary["decision"] in codes else len(codes)
        metrics: dict[str, float] = {"p0_2/decision_code": float(code)}
        for endpoint in ENDPOINTS:
            novel = summary["endpoint_summary"][endpoint]["Novel"]
            metrics[f"p0_2/{endpoint}/raw_R50"] = novel["pipeline"]["raw_R50"]
            metrics[f"p0_2/{endpoint}/ranked300_R50"] = novel["pipeline"]["ranked300_R50"]
            metrics[f"p0_2/{endpoint}/fixed_top1"] = novel["semantic"]["fixed_top1"]
            metrics[f"p0_2/{endpoint}/paired_fixed_top1_loss"] = novel["paired_semantic"]["fixed_top1_drop"]
            metrics[f"p0_2/{endpoint}/cosine_margin"] = novel["semantic"]["fixed_margin_wrong_cosine"]
        run.log(metrics)
        artifact = wandb.Artifact(args.wandb_run_name, type="p0-diagnostic")
        for path in sorted(output.iterdir()):
            if path.is_file():
                artifact.add_file(str(path), name=path.name)
        run.log_artifact(artifact)
        run.summary["decision"] = summary["decision"]
        run.finish()
    except Exception as exc:  # Local scientific outputs remain authoritative.
        atomic_json({"wandb_error": repr(exc)}, output / "wandb_upload_error.json")
        print(f"WARNING: W&B upload failed after report completion: {exc}", file=sys.stderr)
        if args.wandb_required:
            raise RuntimeError("W&B upload is required but failed") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--wandb-project", default="ovod_p0_cached_robustness_v1")
    parser.add_argument("--wandb-entity", default="")
    parser.add_argument("--wandb-run-name", required=True)
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--wandb-required", action="store_true")
    args = parser.parse_args()
    if args.bootstrap_replicates < 100:
        raise ValueError("At least 100 bootstrap replicates are required")
    source = args.source_root.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    audit = audit_source(source)
    gt_data = {}
    image_data = {}
    for endpoint in ENDPOINTS:
        endpoint_root = source / "endpoints" / endpoint
        gt_data[endpoint] = load_gt(endpoint_root / f"{endpoint}.per_gt.csv.gz")
        image_data[endpoint] = load_image(endpoint_root / f"{endpoint}.per_image.csv.gz")
    teacher_ids = {row["ann_id"] for row in gt_data["zero_shot"]}
    if any({row["ann_id"] for row in gt_data[endpoint]} != teacher_ids for endpoint in ADAPTED):
        raise ValueError("Per-GT annotation universes differ")
    qc_rows = cache_qc(gt_data, image_data)

    endpoint_summary = {}
    endpoint_rows = []
    size_rows = []
    for endpoint in ENDPOINTS:
        endpoint_summary[endpoint] = {}
        for split in ("Base", "Novel"):
            endpoint_summary[endpoint][split] = {
                "pipeline": aggregate_pipeline(image_data[endpoint], split, "all"),
                "semantic": aggregate_semantic(gt_data[endpoint], split),
                "paired_semantic": aggregate_paired_semantic(
                    gt_data["zero_shot"], gt_data[endpoint], split, "all"
                ),
            }
            endpoint_rows.append(
                {
                    "endpoint": endpoint,
                    "split": split,
                    **{f"pipeline_{key}": value for key, value in endpoint_summary[endpoint][split]["pipeline"].items()},
                    **{f"semantic_{key}": value for key, value in endpoint_summary[endpoint][split]["semantic"].items()},
                    **{f"paired_{key}": value for key, value in endpoint_summary[endpoint][split]["paired_semantic"].items()},
                }
            )
            for size in ("all", "small", "medium", "large"):
                pipeline = aggregate_pipeline(image_data[endpoint], split, size)
                semantic = aggregate_semantic(gt_data[endpoint], split, size)
                paired = aggregate_paired_semantic(
                    gt_data["zero_shot"], gt_data[endpoint], split, size
                )
                support_n = int(paired["fixed_common_n"])
                size_rows.append(
                    {
                        "endpoint": endpoint,
                        "split": split,
                        "size": size,
                        "support_status": "SUPPORTED" if support_n >= 100 else "DESCRIPTIVE_LOW_SUPPORT",
                        **{f"pipeline_{key}": value for key, value in pipeline.items()},
                        **{f"semantic_{key}": value for key, value in semantic.items()},
                        **{f"paired_{key}": value for key, value in paired.items()},
                    }
                )

    bootstrap_rows = []
    bootstrap_map = {}
    class_rows = []
    class_macro = {}
    loo_rows = []
    novel_image_universe = sorted(
        int(row["image_id"])
        for row in image_data["zero_shot"]
        if row["split"] == "Novel" and row["size"] == "all"
    )
    for index, endpoint in enumerate(ADAPTED):
        values = bootstrap_endpoint(
            gt_data["zero_shot"], gt_data[endpoint],
            image_data["zero_shot"], image_data[endpoint],
            seed=args.seed + index, replicates=args.bootstrap_replicates,
        )
        bootstrap_map[endpoint] = {row["metric"]: row for row in values}
        bootstrap_rows.extend({"endpoint": endpoint, **row} for row in values)
        macro_bootstrap = bootstrap_class_macro(
            gt_data["zero_shot"], gt_data[endpoint],
            novel_image_universe,
            seed=args.seed + 100 + index, replicates=args.bootstrap_replicates,
        )
        for row in macro_bootstrap:
            bootstrap_map[endpoint][row["metric"]] = row
            bootstrap_rows.append({"endpoint": endpoint, **row})
        per_class, macro, loo = per_class_analysis(gt_data["zero_shot"], gt_data[endpoint], endpoint)
        class_rows.extend(per_class)
        class_macro[endpoint] = macro
        loo_rows.extend(loo)

    decision, gate = decision_gate(bootstrap_map, class_macro)
    summary = {
        "schema_version": 1,
        "kind": "p0_cached_robustness_validation",
        "decision": decision,
        "stage": "P0-2",
        "source_audit": audit,
        "endpoint_summary": endpoint_summary,
        "class_macro": class_macro,
        "paired_image_bootstrap": bootstrap_map,
        "gate": gate,
        "cache_qc": qc_rows,
        "calibration": {
            "status": "ECE_UNAVAILABLE",
            "reason": "P0-1 cache has correct-class independent sigmoid probability but not full top-class confidence/full-65 logits; correct probability cannot be used as a valid multiclass ECE or NLL.",
            "usable_discrimination_controls": ["correct rank", "MRR", "correct-vs-wrong logit margin", "correct-vs-wrong normalized cosine margin", "Novel-vs-best-Base logit margin"],
        },
        "scope": {
            "new_training": False,
            "new_inference": False,
            "novel_gt_use": "offline evaluation only",
            "training_seed_count": 1,
            "bootstrap_interpretation": "evaluation-set uncertainty only",
            "endpoint_count_interpretation": "four adapted conditions share one training seed and one evaluation set; they are mechanism-consistency paths, not independent replications",
            "size_strata_interpretation": "paired point estimates with support flags are descriptive only; no size-stratified CI or size gate is used in P0-2",
        },
        "analysis_provenance": {
            "script_path": str(Path(__file__).resolve()),
            "script_sha256": sha256(Path(__file__).resolve()),
            "argv": sys.argv[1:],
            "numpy_version": np.__version__,
        },
    }
    atomic_json(summary, output / "p0_2_summary.json")
    write_csv(output / "p0_2_cache_qc.csv", qc_rows, list(qc_rows[0]))
    write_csv(output / "p0_2_endpoint_overview.csv", endpoint_rows, list(endpoint_rows[0]))
    write_csv(output / "p0_2_per_size_pipeline.csv", size_rows, list(size_rows[0]))
    write_csv(output / "p0_2_paired_bootstrap.csv", bootstrap_rows, list(bootstrap_rows[0]))
    write_csv(output / "p0_2_per_class_semantic.csv", class_rows, list(class_rows[0]))
    write_csv(output / "p0_2_leave_one_class_out.csv", loo_rows, list(loo_rows[0]))
    macro_rows = [{"endpoint": endpoint, **values} for endpoint, values in class_macro.items()]
    write_csv(output / "p0_2_class_macro_summary.csv", macro_rows, list(macro_rows[0]))
    funnel_rows = []
    for endpoint in ADAPTED:
        for metric in (
            "ranking_budget_excess300_vs1000_R50",
            "raw_to_ranked300_excess_R50_supporting",
            "semantic_label_gap_excess_R50",
            "anchor_migration_excess_R50",
        ):
            funnel_rows.append({"endpoint": endpoint, **bootstrap_map[endpoint][metric]})
    write_csv(output / "p0_2_funnel_decomposition.csv", funnel_rows, list(funnel_rows[0]))
    write_csv(
        output / "p0_2_calibration_status.csv",
        [{"status": summary["calibration"]["status"], "reason": summary["calibration"]["reason"]}],
        ["status", "reason"],
    )
    decision_rows = []
    for endpoint in ADAPTED:
        item = gate["endpoint_evidence"][endpoint]
        decision_rows.append(
            {
                "endpoint": endpoint,
                "localization_state": item["localization_state"],
                "ranking_state": item["ranking_state"],
                "semantic_discrimination_state": item["semantic_discrimination_state"],
                "calibration_state": item["calibration_state"],
                "localization_signal": item["localization_signal"],
                "ranking_signal": item["ranking_signal"],
                "semantic_discrimination_signal": item["semantic_discrimination_signal"],
                "calibration_only_signal": item["calibration_only_signal"],
            }
        )
    write_csv(output / "p0_2_decision_gate.csv", decision_rows, list(decision_rows[0]))
    (output / "p0_2_decision.txt").write_text(decision + "\n", encoding="utf-8")
    plot_results(output, endpoint_summary, class_rows, size_rows)
    (output / "P0_2_ROBUSTNESS_REPORT.md").write_text(
        markdown_report(decision, endpoint_summary, class_macro, bootstrap_map, gate), encoding="utf-8"
    )
    upload_wandb(args, summary, output)
    print(json.dumps({"status": "PASS", "stage": "P0-2", "decision": decision, "output": str(output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
