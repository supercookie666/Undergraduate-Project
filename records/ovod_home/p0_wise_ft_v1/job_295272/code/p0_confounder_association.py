#!/usr/bin/env python3
"""P0-4 confounder-aware association for prompt-aligned OVOD forgetting.

P0-4 reuses the frozen outputs from P0-3 and the canonical formal OV-COCO
reports.  It adds only the four missing Central intermediate evaluations, then
asks whether prompt-aligned feature drift remains associated with Novel AP50
forgetting after Base adaptation and trajectory progress are accounted for.

This is mechanism screening from one training seed. Saved rounds are correlated
trajectory points, not independent experimental replicates. Robust regression
diagnostics and matched comparisons reduce obvious confounding; they do not
establish that representation drift causes forgetting.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


SCHEMA_VERSION = 1
EXPECTED_IDS = {
    "central_epoch0",
    "central_epoch3",
    "central_epoch6",
    "central_epoch9",
    "central_final",
    *(f"iid_r{round_id:02d}" for round_id in range(1, 13)),
    *(f"severe_r{round_id:02d}" for round_id in range(1, 13)),
    *(f"extreme_r{round_id:02d}" for round_id in range(1, 13)),
}
NEW_CENTRAL_IDS = {"central_epoch0", "central_epoch3", "central_epoch6", "central_epoch9"}
TRAJECTORIES = ("central", "iid", "severe", "extreme")
FL_TRAJECTORIES = ("iid", "severe", "extreme")
TRAJECTORY_ORDER = {name: index for index, name in enumerate(TRAJECTORIES)}
DEFAULT_K = (50, 100, 300)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): json_safe(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(child) for child in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def atomic_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(json_safe(payload), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        return "" if not math.isfinite(float(value)) else f"{float(value):.12g}"
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(json_safe(value), ensure_ascii=False, sort_keys=True)
    return value


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str] | None = None) -> None:
    if fields is None:
        ordered: list[str] = []
        for row in rows:
            for key in row:
                if key not in ordered:
                    ordered.append(key)
        fields = ordered
    if not fields:
        raise ValueError(f"Cannot write a CSV without fields: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(row.get(key)) for key in fields})


def parse_labeled_path(raw: str) -> tuple[str, Path]:
    parts = raw.split("|", 1)
    if len(parts) != 2 or not parts[0].strip():
        raise ValueError("Expected ID|PATH")
    return parts[0].strip(), Path(parts[1]).expanduser().resolve()


def require_file(path: Path, label: str) -> Path:
    if not path.is_file() or path.stat().st_size <= 0:
        raise FileNotFoundError(f"Missing or empty {label}: {path}")
    return path


def nested_items(value: Any, prefix: str = "") -> Iterable[tuple[str, Any]]:
    if isinstance(value, Mapping):
        for key, child in value.items():
            current = f"{prefix}.{key}" if prefix else str(key)
            yield current, child
            yield from nested_items(child, current)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            current = f"{prefix}[{index}]"
            yield current, child
            yield from nested_items(child, current)


def ap50(metrics: Mapping[str, Any]) -> float:
    values: list[float] = []
    for key, value in nested_items(metrics):
        leaf = re.sub(r"[^a-z0-9]", "", key.rsplit(".", 1)[-1].lower())
        if leaf in {"ap50", "map50"} and isinstance(value, (int, float)) and not isinstance(value, bool):
            values.append(float(value))
    unique = {round(value, 12) for value in values}
    if len(unique) != 1:
        raise ValueError(f"Expected exactly one unambiguous AP50 value, got {values}")
    result = values[0]
    if not 0.0 <= result <= 1.0:
        raise ValueError(f"AP50 is outside [0,1]: {result}")
    return result


def exact_float(value: Any, expected: float, tolerance: float = 1e-12) -> bool:
    try:
        return abs(float(value) - expected) <= tolerance
    except (TypeError, ValueError):
        return False


def structural_head(signature: Any) -> Any:
    if not isinstance(signature, Mapping):
        return signature
    return {key: value for key, value in signature.items() if key != "nc"}


def validate_formal_report(
    path: Path,
    *,
    expected_checkpoint_sha: str,
    expected_all_ann_sha: str,
    expected_category_ids: Sequence[int],
    require_predictions: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate the immutable All-65 protocol and read-only inference guards."""

    require_file(path, "formal OV-COCO report")
    report = json_load(path)
    manifest = report.get("manifest", {})
    inference = manifest.get("inference", {})
    prediction_record = report.get("predictions", {})
    image_ids = manifest.get("image_ids", [])
    has_direct_read_only_fields = bool(manifest.get("learned_state_sha256_before")) and bool(
        manifest.get("head_before")
    )
    direct_read_only_pass = (
        has_direct_read_only_fields
        and manifest.get("learned_state_sha256_before") == manifest.get("learned_state_sha256_after")
        and structural_head(manifest.get("head_before")) == structural_head(manifest.get("head_after"))
    )
    # Older canonical four-shard reports retain only the merged manifest after
    # compact cleanup. Their shard processes executed the same prompt/read-only
    # guards, and the merge accepted them before setting passed_prompt_guard.
    merged_guard_provenance = (
        manifest.get("kind") == "ovcoco_merged_predictions"
        and isinstance(manifest.get("source_shards"), list)
        and len(manifest.get("source_shards", [])) in {1, 4}
        and report.get("passed_prompt_guard") is True
    )
    checks: dict[str, bool] = {
        "prompt_guard": report.get("passed_prompt_guard") is True,
        "single_prediction_set": report.get("single_prediction_set") is True,
        "full_evaluation": report.get("partial_evaluation") is False,
        "checkpoint_sha": manifest.get("checkpoint_sha256") == expected_checkpoint_sha,
        "checkpoint_sha_after": manifest.get("checkpoint_sha256_after", expected_checkpoint_sha)
        == expected_checkpoint_sha,
        "annotation_sha": manifest.get("all_ann_sha256") == expected_all_ann_sha,
        "all65_order": list(manifest.get("category_ids", [])) == list(expected_category_ids),
        "images_4836": len(image_ids) == 4836 and len(set(map(int, image_ids))) == 4836,
        "vocabulary_all65": inference.get("vocabulary") == "All-65",
        "imgsz_640": inference.get("imgsz") == 640,
        "conf_0001": exact_float(inference.get("conf"), 0.001),
        "iou_07": exact_float(inference.get("iou"), 0.7),
        "max_det_300": inference.get("max_det") == 300,
        "unfused": inference.get("fuse") is False,
        "float32_inference": inference.get("half") is False,
        "class_aware_nms": inference.get("agnostic_nms") is False,
        "no_augmentation": inference.get("augment") is False,
        "read_only_guard": bool(direct_read_only_pass or merged_guard_provenance),
        "prediction_sha_recorded": isinstance(prediction_record.get("sha256"), str)
        and len(prediction_record.get("sha256", "")) == 64,
    }
    for split, count in (("Base", 48), ("Novel", 17), ("All", 65)):
        evaluation = report.get("evaluation", {}).get(split, {})
        checks[f"{split.lower()}_category_count"] = evaluation.get("category_count") == count
        checks[f"{split.lower()}_image_count"] = evaluation.get("image_count") == 4836
        try:
            ap50(evaluation.get("metrics", {}))
            checks[f"{split.lower()}_ap50_valid"] = True
        except Exception:
            checks[f"{split.lower()}_ap50_valid"] = False

    predictions_path: Path | None = None
    if prediction_record.get("path"):
        predictions_path = Path(str(prediction_record["path"])).expanduser()
    if require_predictions:
        checks["prediction_file_retained_during_validation"] = bool(
            predictions_path and predictions_path.is_file()
        )
        checks["prediction_file_sha"] = bool(
            predictions_path
            and predictions_path.is_file()
            and sha256(predictions_path) == prediction_record.get("sha256")
        )
    status = "VALID" if all(checks.values()) else "INVALID"
    record = {
        "status": status,
        "path": str(path),
        "sha256": sha256(path),
        "checkpoint_sha256": expected_checkpoint_sha,
        "prediction_sha256": prediction_record.get("sha256"),
        "checks": checks,
    }
    if status != "VALID":
        failed = sorted(key for key, passed in checks.items() if not passed)
        raise RuntimeError(f"Formal report validation failed for {path}: {failed}")
    metrics = {
        split: report["evaluation"][split]["metrics"] for split in ("Base", "Novel", "All")
    }
    return record, metrics


def validate_extreme_partition_provenance(
    checkpoints: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Prove that the legacy ``condition=severe`` label used owner shards."""

    first = checkpoints["extreme_r01"]
    experiment_root = Path(first["checkpoint_path"]).resolve().parent.parent
    run_path = require_file(experiment_root / "run_manifest.json", "Extreme run manifest")
    run = json_load(run_path)
    protocol = run.get("protocol", {})
    partition_path = require_file(
        Path(str(protocol.get("partition_manifest", ""))), "Extreme partition manifest"
    )
    partition_sha = sha256(partition_path)
    meta = json_load(partition_path)
    checks = {
        "run_complete": run.get("status") == "complete",
        "twelve_rounds": protocol.get("total_rounds") == 12,
        "one_local_epoch": protocol.get("local_epochs") == 1,
        "partition_sha": protocol.get("partition_manifest_sha256") == partition_sha,
        "owner_schema": meta.get("schema_version") == "ovcoco-owner-shard-partition/v1",
        "owner_method": meta.get("partition", {}).get("method")
        == "base_category_owner_shards_multilabel_whole_image_assignment",
        "whole_images": meta.get("partition", {}).get("atomic_unit") == "image",
        "four_clients": len(meta.get("clients", {})) == 4,
        "audit_pass": meta.get("audit_pass") is True,
        "assignment_sha_recorded": isinstance(meta.get("assignment_sha256"), str)
        and len(meta.get("assignment_sha256", "")) == 64,
        "no_image_duplication": meta.get("partition", {}).get("duplicates_images") is False,
        "no_annotation_masking": meta.get("partition", {}).get("deletes_or_masks_annotations")
        is False,
    }
    expected_yamls = {str(Path(item["yaml"]).resolve()) for item in meta.get("clients", {}).values()}
    observed_yamls: set[str] = set()
    legacy_conditions: set[str] = set()
    for round_id in range(1, 13):
        checkpoint = checkpoints[f"extreme_r{round_id:02d}"]
        round_record = checkpoint.get("round_manifest", {})
        round_path = require_file(Path(round_record["path"]), f"Extreme round {round_id} manifest")
        if sha256(round_path) != round_record.get("sha256"):
            raise RuntimeError(f"Extreme round {round_id} manifest changed since P0-3")
        round_manifest = json_load(round_path)
        legacy_conditions.add(str(round_manifest.get("condition")))
        observed_yamls.update(
            str(Path(str(item.get("data_yaml"))).resolve())
            for item in round_manifest.get("client_checkpoints", [])
        )
    checks["all_client_yamls_use_owner_partition"] = observed_yamls == expected_yamls
    if not all(checks.values()):
        failed = sorted(name for name, passed in checks.items() if not passed)
        raise RuntimeError(f"Extreme owner-shard provenance failed: {failed}")
    return {
        "status": "VALID",
        "experiment_root": str(experiment_root),
        "run_manifest": str(run_path),
        "run_manifest_sha256": sha256(run_path),
        "legacy_condition_labels": sorted(legacy_conditions),
        "legacy_label_interpretation": "framework label only; exact client YAMLs bind to owner-shard partition",
        "partition_manifest": str(partition_path),
        "partition_manifest_sha256": partition_sha,
        "assignment_sha256": meta["assignment_sha256"],
        "method": meta["partition"]["method"],
        "checks": checks,
    }


def validate_retained_inputs(root: Path) -> dict[str, Any]:
    inventory_path = require_file(root / "inventory.json", "P0-3 inventory")
    summary_path = require_file(root / "p0_3_summary.json", "P0-3 summary")
    feature_path = require_file(root / "p0_3_feature_summary.csv", "P0-3 feature CSV")
    bootstrap_path = require_file(root / "p0_3_image_bootstrap.csv", "P0-3 image-bootstrap CSV")
    teacher_path = require_file(root / "teacher_cache_manifest.json", "P0-3 teacher manifest")
    inventory = json_load(inventory_path)
    summary = json_load(summary_path)
    teacher = json_load(teacher_path)
    if inventory.get("kind") != "p0_3_checkpoint_inventory" or inventory.get("status") != "PASS":
        raise ValueError("Retained inventory is not a passing P0-3 inventory")
    if summary.get("kind") != "p0_3_prompt_aligned_feature_drift_report" or summary.get("status") != "PASS":
        raise ValueError("Retained summary is not a passing P0-3 report")
    if teacher.get("kind") != "p0_3_teacher_fixed_semantic_cache" or teacher.get("status") != "PASS":
        raise ValueError("Retained teacher manifest is not a passing P0-3 cache manifest")
    inventory_sha = sha256(inventory_path)
    teacher_sha = sha256(teacher_path)
    if summary.get("inventory", {}).get("sha256") != inventory_sha:
        raise RuntimeError("P0-3 summary does not authenticate retained inventory.json")
    if summary.get("teacher_cache", {}).get("manifest_sha256") != teacher_sha:
        raise RuntimeError("P0-3 summary does not authenticate retained teacher_cache_manifest.json")
    if teacher.get("all_ann_sha256") != inventory.get("all_ann_sha256"):
        raise RuntimeError("Teacher and inventory All-65 annotation SHA differ")
    if teacher.get("category_ids") != inventory.get("category_ids"):
        raise RuntimeError("Teacher and inventory category order differ")
    if teacher.get("teacher_checkpoint_sha256") != inventory.get("teacher_checkpoint_sha256"):
        raise RuntimeError("Teacher checkpoint SHA differs across P0-3 artifacts")
    if teacher.get("subset", {}).get("uses_ground_truth") is not False:
        raise RuntimeError("P0-3 teacher subset is not explicitly GT-free")
    if teacher.get("subset", {}).get("size") != 2000:
        raise RuntimeError("P0-3 teacher subset is not the pre-registered 2,000 images")

    checkpoints = inventory.get("checkpoints", [])
    by_id = {str(item.get("checkpoint_id")): item for item in checkpoints}
    if set(by_id) != EXPECTED_IDS or len(checkpoints) != 41:
        raise RuntimeError("P0-3 inventory is not the exact 41 adapted states")
    summary_rows = {str(item.get("checkpoint_id")): item for item in summary.get("checkpoints", [])}
    if set(summary_rows) != EXPECTED_IDS:
        raise RuntimeError("P0-3 summary is not the exact 41 adapted states")
    for checkpoint_id, record in by_id.items():
        row = summary_rows[checkpoint_id]
        if row.get("checkpoint_sha256") != record.get("checkpoint_sha256"):
            raise RuntimeError(f"P0-3 checkpoint SHA mismatch for {checkpoint_id}")
        if row.get("trajectory") != record.get("trajectory") or int(row.get("step")) != int(record.get("step")):
            raise RuntimeError(f"P0-3 trajectory metadata mismatch for {checkpoint_id}")
        checkpoint_path = require_file(Path(record["checkpoint_path"]), f"checkpoint {checkpoint_id}")
        if sha256(checkpoint_path) != record["checkpoint_sha256"]:
            raise RuntimeError(f"Checkpoint file changed since P0-3 inventory: {checkpoint_id}")
        if record["trajectory"] in FL_TRAJECTORIES:
            round_record = record.get("round_manifest", {})
            if round_record.get("status") != "VALID":
                raise RuntimeError(f"Round manifest is not VALID for {checkpoint_id}")
            round_path = require_file(Path(round_record["path"]), f"round manifest {checkpoint_id}")
            if sha256(round_path) != round_record.get("sha256"):
                raise RuntimeError(f"Round manifest changed since P0-3: {checkpoint_id}")

    feature_rows = read_csv(feature_path)
    feature_map: dict[tuple[str, int, str], dict[str, str]] = {}
    for row in feature_rows:
        key = (row["checkpoint_id"], int(row["k"]), row["scope"])
        if key in feature_map:
            raise RuntimeError(f"Duplicate P0-3 feature row: {key}")
        feature_map[key] = row
    for checkpoint_id in EXPECTED_IDS:
        for k in DEFAULT_K:
            for scope in ("overall", "scale0", "scale1", "scale2"):
                if (checkpoint_id, k, scope) not in feature_map:
                    raise RuntimeError(f"Missing P0-3 feature row {(checkpoint_id, k, scope)}")
            feature_value = float(feature_map[(checkpoint_id, k, "overall")]["drift_mean"])
            summary_value = float(summary_rows[checkpoint_id][f"drift_top{k}"])
            if not math.isclose(feature_value, summary_value, rel_tol=0.0, abs_tol=1e-12):
                raise RuntimeError(f"P0-3 drift mismatch for {checkpoint_id}, K={k}")
    bootstrap_rows = read_csv(bootstrap_path)
    bootstrap_map: dict[tuple[str, int], dict[str, float]] = {}
    for row in bootstrap_rows:
        key = (row["checkpoint_id"], int(row["k"]))
        if key in bootstrap_map:
            raise RuntimeError(f"Duplicate P0-3 bootstrap row: {key}")
        point, low, high = map(float, (row["point"], row["ci_low"], row["ci_high"]))
        if not (math.isfinite(point) and math.isfinite(low) and math.isfinite(high) and low <= point <= high):
            raise RuntimeError(f"Invalid P0-3 bootstrap interval: {key}")
        if (
            int(row["replicates"]) != 2000
            or int(row["image_count"]) != 2000
            or row.get("resampling_unit") != "image"
            or str(row.get("paired_resampling_plan", "")).lower() != "true"
        ):
            raise RuntimeError(f"Invalid P0-3 bootstrap design: {key}")
        bootstrap_map[key] = {"point": point, "ci_low": low, "ci_high": high}
    if set(bootstrap_map) != {(checkpoint_id, k) for checkpoint_id in EXPECTED_IDS for k in DEFAULT_K}:
        raise RuntimeError("P0-3 bootstrap table is not the exact 41 x 3 design")
    for key, interval in bootstrap_map.items():
        feature_value = float(feature_map[(key[0], key[1], "overall")]["drift_mean"])
        if not math.isclose(feature_value, interval["point"], rel_tol=0.0, abs_tol=1e-9):
            raise RuntimeError(f"Bootstrap point differs from feature drift: {key}")
    extreme_partition = validate_extreme_partition_provenance(by_id)
    return {
        "inventory_path": inventory_path,
        "inventory_sha256": inventory_sha,
        "summary_path": summary_path,
        "summary_sha256": sha256(summary_path),
        "feature_path": feature_path,
        "feature_sha256": sha256(feature_path),
        "bootstrap_path": bootstrap_path,
        "bootstrap_sha256": sha256(bootstrap_path),
        "teacher_path": teacher_path,
        "teacher_sha256": teacher_sha,
        "inventory": inventory,
        "summary": summary,
        "teacher": teacher,
        "checkpoints": by_id,
        "summary_rows": summary_rows,
        "feature_rows": feature_rows,
        "feature_map": feature_map,
        "bootstrap_map": bootstrap_map,
        "extreme_partition_provenance": extreme_partition,
    }


def finite_pair(left: Sequence[float], right: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(left, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError("Paired arrays differ in shape")
    keep = np.isfinite(x) & np.isfinite(y)
    return x[keep], y[keep]


def pearson(left: Sequence[float], right: Sequence[float]) -> float:
    x, y = finite_pair(left, right)
    if len(x) < 2 or np.ptp(x) <= 1e-15 or np.ptp(y) <= 1e-15:
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def rankdata(values: Sequence[float]) -> np.ndarray:
    source = np.asarray(values, dtype=np.float64)
    order = np.argsort(source, kind="mergesort")
    ranks = np.empty(len(source), dtype=np.float64)
    start = 0
    while start < len(source):
        stop = start + 1
        while stop < len(source) and source[order[stop]] == source[order[start]]:
            stop += 1
        ranks[order[start:stop]] = (start + stop - 1) / 2.0 + 1.0
        start = stop
    return ranks


def spearman(left: Sequence[float], right: Sequence[float]) -> float:
    x, y = finite_pair(left, right)
    if len(x) < 2:
        return math.nan
    return pearson(rankdata(x), rankdata(y))


def residualize(target: np.ndarray, controls: np.ndarray) -> np.ndarray:
    target = np.asarray(target, dtype=np.float64)
    controls = np.asarray(controls, dtype=np.float64)
    if controls.ndim == 1:
        controls = controls[:, None]
    design = np.column_stack([np.ones(len(target)), controls])
    return target - design @ (np.linalg.pinv(design) @ target)


def partial_spearman(left: Sequence[float], right: Sequence[float], controls: Sequence[Sequence[float]]) -> float:
    arrays = [np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)] + [
        np.asarray(value, dtype=np.float64) for value in controls
    ]
    shape = arrays[0].shape
    if any(value.shape != shape for value in arrays):
        raise ValueError("Partial-correlation arrays differ in shape")
    keep = np.logical_and.reduce([np.isfinite(value) for value in arrays])
    if int(keep.sum()) < len(controls) + 3:
        return math.nan
    ranked_x = rankdata(arrays[0][keep])
    ranked_y = rankdata(arrays[1][keep])
    ranked_controls = np.column_stack([rankdata(value[keep]) for value in arrays[2:]])
    return pearson(residualize(ranked_x, ranked_controls), residualize(ranked_y, ranked_controls))


def standardize(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    values = np.asarray(values, dtype=np.float64)
    mean = float(values.mean())
    scale = float(values.std(ddof=0))
    if scale <= 1e-15:
        return np.zeros_like(values), mean, scale
    return (values - mean) / scale, mean, scale


def r_squared(y: np.ndarray, fitted: np.ndarray) -> float:
    total = float(((y - y.mean()) ** 2).sum())
    if total <= 1e-15:
        return math.nan
    return 1.0 - float(((y - fitted) ** 2).sum()) / total


def vif_values(design_without_intercept: np.ndarray, names: Sequence[str]) -> dict[str, float]:
    matrix = np.asarray(design_without_intercept, dtype=np.float64)
    result: dict[str, float] = {}
    if matrix.ndim != 2 or matrix.shape[1] != len(names):
        raise ValueError("VIF matrix/name mismatch")
    for column, name in enumerate(names):
        target = matrix[:, column]
        if np.ptp(target) <= 1e-15:
            result[name] = math.inf
            continue
        others = np.delete(matrix, column, axis=1)
        candidate = np.column_stack([np.ones(len(target)), others])
        fitted = candidate @ (np.linalg.pinv(candidate) @ target)
        score = r_squared(target, fitted)
        if not math.isfinite(score) or 1.0 - score <= 1e-12:
            result[name] = math.inf
        else:
            result[name] = 1.0 / (1.0 - score)
    return result


def fit_hc3_model(
    rows: Sequence[Mapping[str, Any]],
    *,
    k: int,
    scope: str,
    model_name: str,
    include_progress: bool,
    fixed_effects: bool,
) -> dict[str, Any]:
    n = len(rows)
    y_raw = np.asarray([float(row["novel_forgetting"]) for row in rows], dtype=np.float64)
    drift_raw = np.asarray([float(row[f"drift_k{k}"]) for row in rows], dtype=np.float64)
    adaptation_raw = np.asarray([float(row["base_adaptation"]) for row in rows], dtype=np.float64)
    progress_raw = np.asarray([float(row["normalized_progress"]) for row in rows], dtype=np.float64)
    y, y_mean, y_scale = standardize(y_raw)
    drift, drift_mean, drift_scale = standardize(drift_raw)
    adaptation, adaptation_mean, adaptation_scale = standardize(adaptation_raw)
    columns = [np.ones(n), drift, adaptation]
    names = ["intercept", "drift", "base_adaptation"]
    continuous_names = ["drift", "base_adaptation"]
    if include_progress:
        progress, progress_mean, progress_scale = standardize(progress_raw)
        columns.append(progress)
        names.append("normalized_progress")
        continuous_names.append("normalized_progress")
    else:
        progress_mean = progress_scale = math.nan
    trajectories = [str(row["trajectory"]) for row in rows]
    dummy_names: list[str] = []
    if fixed_effects:
        present = [name for name in TRAJECTORIES if name in set(trajectories)]
        reference = present[0]
        for trajectory in present[1:]:
            columns.append(np.asarray([float(value == trajectory) for value in trajectories]))
            dummy_name = f"trajectory_{trajectory}"
            names.append(dummy_name)
            dummy_names.append(dummy_name)
    else:
        reference = None
    x = np.column_stack(columns)
    beta = np.linalg.pinv(x) @ y
    fitted = x @ beta
    residual = y - fitted
    xtx_inv = np.linalg.pinv(x.T @ x)
    leverage = np.einsum("ij,jk,ik->i", x, xtx_inv, x)
    denominators = np.clip(1.0 - leverage, 1e-8, None)
    adjusted = residual / denominators
    meat = x.T @ ((adjusted**2)[:, None] * x)
    covariance = xtx_inv @ meat @ xtx_inv
    covariance = (covariance + covariance.T) / 2.0
    diagonal = np.diag(covariance)
    standard_errors = np.sqrt(np.clip(diagonal, 0.0, None))
    predictor_matrix = x[:, 1:]
    predictor_names = names[1:]
    vifs = vif_values(predictor_matrix, predictor_names)
    standardized_for_condition = []
    for column in range(predictor_matrix.shape[1]):
        standardized_for_condition.append(standardize(predictor_matrix[:, column])[0])
    condition_matrix = np.column_stack(standardized_for_condition)
    condition = float(np.linalg.cond(condition_matrix)) if condition_matrix.size else math.nan
    rank = int(np.linalg.matrix_rank(x))
    drift_index = names.index("drift")
    drift_beta = float(beta[drift_index])
    drift_se = float(standard_errors[drift_index])
    vif_finite = [value for value in vifs.values() if math.isfinite(value)]
    max_vif = max(vif_finite) if len(vif_finite) == len(vifs) and vif_finite else math.inf
    severe_collinearity = (
        not math.isfinite(vifs.get("drift", math.inf))
        or vifs.get("drift", math.inf) > 10.0
        or not math.isfinite(condition)
        or condition > 30.0
        or rank < x.shape[1]
    )
    return {
        "k": k,
        "scope": scope,
        "model": model_name,
        "formula": "F ~ D + A" + (" + normalized_progress" if include_progress else "") + (" + trajectory_FE" if fixed_effects else ""),
        "n": n,
        "parameters": x.shape[1],
        "matrix_rank": rank,
        "trajectory_reference": reference,
        "standardized_outcome": True,
        "standardized_continuous_predictors": True,
        "coefficient_drift": drift_beta,
        "hc3_se_drift": drift_se,
        "hc3_ci_low_drift": drift_beta - 1.96 * drift_se,
        "hc3_ci_high_drift": drift_beta + 1.96 * drift_se,
        "r_squared": r_squared(y, fitted),
        "vif_drift": vifs.get("drift", math.nan),
        "max_vif": max_vif,
        "vif_all": vifs,
        "condition_number": condition,
        "severe_collinearity": severe_collinearity,
        "identifiability": "NON_IDENTIFIABLE" if severe_collinearity else "DESCRIPTIVE_IDENTIFIABLE",
        "scaling": {
            "outcome_mean": y_mean,
            "outcome_sd": y_scale,
            "drift_mean": drift_mean,
            "drift_sd": drift_scale,
            "adaptation_mean": adaptation_mean,
            "adaptation_sd": adaptation_scale,
            "progress_mean": progress_mean,
            "progress_sd": progress_scale,
        },
        "partial_spearman_drift_forgetting_given_adaptation": partial_spearman(
            drift_raw, y_raw, [adaptation_raw]
        ),
        "partial_spearman_drift_forgetting_given_adaptation_progress": partial_spearman(
            drift_raw, y_raw, [adaptation_raw, progress_raw]
        ),
        "hc3_caveat": "rounds are autocorrelated; HC3 is a sensitivity interval, not training-seed uncertainty",
    }


def load_all_formal_metrics(
    retained: Mapping[str, Any], central_args: Sequence[str]
) -> tuple[dict[str, dict[str, Mapping[str, Any]]], dict[str, Any]]:
    inventory = retained["inventory"]
    checkpoints = retained["checkpoints"]
    central_paths: dict[str, Path] = {}
    for raw in central_args:
        checkpoint_id, path = parse_labeled_path(raw)
        if checkpoint_id in central_paths:
            raise ValueError(f"Duplicate --central-report ID {checkpoint_id}")
        central_paths[checkpoint_id] = path
    if set(central_paths) != NEW_CENTRAL_IDS:
        raise ValueError(
            f"--central-report must provide exactly {sorted(NEW_CENTRAL_IDS)}, got {sorted(central_paths)}"
        )

    all_ann_sha = inventory["all_ann_sha256"]
    category_ids = inventory["category_ids"]
    metrics_by_id: dict[str, dict[str, Mapping[str, Any]]] = {}
    provenance: dict[str, Any] = {"adapted": {}, "teacher": None}

    teacher_record = inventory.get("teacher_formal_report", {})
    if teacher_record.get("status") != "VALID":
        raise RuntimeError("Inventory teacher formal report is not VALID")
    teacher_path = require_file(Path(teacher_record["path"]), "zero-shot formal report")
    if sha256(teacher_path) != teacher_record.get("sha256"):
        raise RuntimeError("Zero-shot formal report SHA differs from inventory")
    teacher_provenance, teacher_metrics = validate_formal_report(
        teacher_path,
        expected_checkpoint_sha=inventory["teacher_checkpoint_sha256"],
        expected_all_ann_sha=all_ann_sha,
        expected_category_ids=category_ids,
        require_predictions=False,
    )
    provenance["teacher"] = teacher_provenance
    metrics_by_id["zero_shot"] = teacher_metrics

    for checkpoint_id, checkpoint in checkpoints.items():
        if checkpoint_id in NEW_CENTRAL_IDS:
            report_path = central_paths[checkpoint_id]
            require_predictions = True
            expected_report_sha = None
        else:
            record = checkpoint.get("formal_report", {})
            if record.get("status") != "VALID":
                raise RuntimeError(f"Canonical formal report is not VALID for {checkpoint_id}")
            report_path = require_file(Path(record["path"]), f"formal report {checkpoint_id}")
            expected_report_sha = record.get("sha256")
            if sha256(report_path) != expected_report_sha:
                raise RuntimeError(f"Formal report SHA differs from inventory for {checkpoint_id}")
            require_predictions = False
        record, metrics = validate_formal_report(
            report_path,
            expected_checkpoint_sha=checkpoint["checkpoint_sha256"],
            expected_all_ann_sha=all_ann_sha,
            expected_category_ids=category_ids,
            require_predictions=require_predictions,
        )
        if expected_report_sha is not None and record["sha256"] != expected_report_sha:
            raise RuntimeError(f"Formal report SHA changed for {checkpoint_id}")
        metrics_by_id[checkpoint_id] = metrics
        provenance["adapted"][checkpoint_id] = record
    if set(metrics_by_id) != EXPECTED_IDS | {"zero_shot"}:
        raise RuntimeError("Formal metric coverage is not zero-shot plus all 41 adapted states")
    return metrics_by_id, provenance


def completed_updates(checkpoint: Mapping[str, Any]) -> int:
    """Return completed epochs/rounds, not the zero-based filename index."""

    trajectory = str(checkpoint["trajectory"])
    step = int(checkpoint["step"])
    if trajectory == "central":
        # Ultralytics epoch0.pt is saved after the first completed epoch.
        return 12 if checkpoint["checkpoint_id"] == "central_final" else step + 1
    return step


def normalized_progress_by_path(checkpoints: Mapping[str, Mapping[str, Any]]) -> dict[str, float]:
    result: dict[str, float] = {}
    for checkpoint_id, item in checkpoints.items():
        updates = completed_updates(item)
        if not 1 <= updates <= 12:
            raise RuntimeError(f"Invalid completed training progress for {checkpoint_id}: {updates}")
        result[checkpoint_id] = updates / 12.0
    return result


def build_checkpoint_table(
    retained: Mapping[str, Any],
    metrics: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    teacher_base = ap50(metrics["zero_shot"]["Base"])
    teacher_novel = ap50(metrics["zero_shot"]["Novel"])
    progress = normalized_progress_by_path(retained["checkpoints"])
    rows: list[dict[str, Any]] = []
    for checkpoint_id, checkpoint in retained["checkpoints"].items():
        base_value = ap50(metrics[checkpoint_id]["Base"])
        novel_value = ap50(metrics[checkpoint_id]["Novel"])
        all_value = ap50(metrics[checkpoint_id]["All"])
        row: dict[str, Any] = {
            "checkpoint_id": checkpoint_id,
            "trajectory": checkpoint["trajectory"],
            "step": int(checkpoint["step"]),
            "completed_updates": completed_updates(checkpoint),
            "normalized_progress": progress[checkpoint_id],
            "checkpoint_sha256": checkpoint["checkpoint_sha256"],
            "base_ap50": base_value,
            "novel_ap50": novel_value,
            "all_ap50": all_value,
            "base_adaptation": base_value - teacher_base,
            "novel_forgetting": teacher_novel - novel_value,
        }
        for k in DEFAULT_K:
            for scope in ("overall", "scale0", "scale1", "scale2"):
                source = retained["feature_map"][(checkpoint_id, k, scope)]
                suffix = "" if scope == "overall" else f"_{scope}"
                row[f"drift_k{k}{suffix}"] = float(source["drift_mean"])
            bootstrap = retained["bootstrap_map"][(checkpoint_id, k)]
            row[f"drift_k{k}_ci_low"] = float(bootstrap["ci_low"])
            row[f"drift_k{k}_ci_high"] = float(bootstrap["ci_high"])
        rows.append(row)
    rows.sort(key=lambda row: (TRAJECTORY_ORDER[row["trajectory"]], int(row["step"])))
    if len(rows) != 41:
        raise RuntimeError("Checkpoint table does not contain 41 adapted states")
    return rows


def rows_for(rows: Sequence[Mapping[str, Any]], trajectories: Sequence[str]) -> list[Mapping[str, Any]]:
    allowed = set(trajectories)
    return [row for row in rows if row["trajectory"] in allowed]


def correlation_row(
    rows: Sequence[Mapping[str, Any]],
    *,
    k: int,
    scope: str,
    analysis: str,
    x_name: str,
    y_name: str,
    x_values: Sequence[float],
    y_values: Sequence[float],
    controls: Sequence[Sequence[float]] = (),
    control_names: Sequence[str] = (),
    note: str = "",
) -> dict[str, Any]:
    x, y = finite_pair(x_values, y_values)
    result = {
        "k": k,
        "scope": scope,
        "analysis": analysis,
        "x": x_name,
        "y": y_name,
        "n": len(x),
        "pearson": pearson(x_values, y_values),
        "spearman": spearman(x_values, y_values),
        "partial_spearman": math.nan,
        "controls": "",
        "note": note,
    }
    if controls:
        result["partial_spearman"] = partial_spearman(x_values, y_values, controls)
        result["controls"] = "+".join(control_names) if control_names else "+".join(
            f"control_{index + 1}" for index in range(len(controls))
        )
    return result


def association_analyses(
    states: Sequence[Mapping[str, Any]], k_values: Sequence[int]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    correlations: list[dict[str, Any]] = []
    models: list[dict[str, Any]] = []
    for k in k_values:
        drift_key = f"drift_k{k}"
        for trajectory in TRAJECTORIES:
            subset = sorted(
                (row for row in states if row["trajectory"] == trajectory),
                key=lambda row: int(row["step"]),
            )
            d = [float(row[drift_key]) for row in subset]
            f = [float(row["novel_forgetting"]) for row in subset]
            a = [float(row["base_adaptation"]) for row in subset]
            p = [float(row["normalized_progress"]) for row in subset]
            for y_name, y_values in (
                ("novel_forgetting", f),
                ("normalized_progress", p),
                ("base_adaptation", a),
            ):
                correlations.append(
                    correlation_row(
                        subset,
                        k=k,
                        scope=trajectory,
                        analysis="within_raw",
                        x_name="drift",
                        y_name=y_name,
                        x_values=d,
                        y_values=y_values,
                        note="saved rounds are autocorrelated trajectory points",
                    )
                )
            correlations.append(
                correlation_row(
                    subset,
                    k=k,
                    scope=trajectory,
                    analysis="within_partial_rank",
                    x_name="drift",
                    y_name="novel_forgetting",
                    x_values=d,
                    y_values=f,
                    controls=[a],
                    control_names=["base_adaptation"],
                    note="rank residual association; descriptive only",
                )
            )
            correlations.append(
                correlation_row(
                    subset,
                    k=k,
                    scope=trajectory,
                    analysis="within_partial_rank_progress",
                    x_name="drift",
                    y_name="novel_forgetting",
                    x_values=d,
                    y_values=f,
                    controls=[a, p],
                    control_names=["base_adaptation", "normalized_progress"],
                    note=(
                        "Central n=5 is too small for inferential interpretation"
                        if trajectory == "central"
                        else "rank residual association; rounds remain correlated"
                    ),
                )
            )
            correlations.append(
                correlation_row(
                    subset[1:],
                    k=k,
                    scope=trajectory,
                    analysis="within_first_difference",
                    x_name="delta_drift",
                    y_name="delta_novel_forgetting",
                    x_values=np.diff(d),
                    y_values=np.diff(f),
                    note="consecutive saved-state differences reduce but do not remove time confounding",
                )
            )
            models.append(
                fit_hc3_model(
                    subset,
                    k=k,
                    scope=trajectory,
                    model_name="within_F_D_A",
                    include_progress=False,
                    fixed_effects=False,
                )
            )
            models.append(
                fit_hc3_model(
                    subset,
                    k=k,
                    scope=trajectory,
                    model_name="within_F_D_A_progress",
                    include_progress=True,
                    fixed_effects=False,
                )
            )

        fl = sorted(
            rows_for(states, FL_TRAJECTORIES),
            key=lambda row: (TRAJECTORY_ORDER[row["trajectory"]], int(row["step"])),
        )
        d = [float(row[drift_key]) for row in fl]
        f = [float(row["novel_forgetting"]) for row in fl]
        a = [float(row["base_adaptation"]) for row in fl]
        p = [float(row["normalized_progress"]) for row in fl]
        correlations.append(
            correlation_row(
                fl,
                k=k,
                scope="fl_pooled",
                analysis="pooled_raw_nonindependent",
                x_name="drift",
                y_name="novel_forgetting",
                x_values=d,
                y_values=f,
                note="36 rows are not 36 independent training replicates",
            )
        )
        correlations.append(
            correlation_row(
                fl,
                k=k,
                scope="fl_pooled",
                analysis="pooled_partial_rank_progress",
                x_name="drift",
                y_name="novel_forgetting",
                x_values=d,
                y_values=f,
                controls=[a, p],
                control_names=["base_adaptation", "normalized_progress"],
                note="trajectory fixed effects are handled in regression, not this partial rank",
            )
        )
        delta_d: list[float] = []
        delta_f: list[float] = []
        for trajectory in FL_TRAJECTORIES:
            path = sorted(
                (row for row in fl if row["trajectory"] == trajectory),
                key=lambda row: int(row["step"]),
            )
            delta_d.extend(np.diff([float(row[drift_key]) for row in path]).tolist())
            delta_f.extend(np.diff([float(row["novel_forgetting"]) for row in path]).tolist())
        correlations.append(
            correlation_row(
                fl,
                k=k,
                scope="fl_pooled",
                analysis="pooled_within_path_first_difference",
                x_name="delta_drift",
                y_name="delta_novel_forgetting",
                x_values=delta_d,
                y_values=delta_f,
                note="differences formed only within each FL trajectory",
            )
        )

        same_round_d: list[float] = []
        same_round_f: list[float] = []
        for step in range(1, 13):
            group = [row for row in fl if int(row["step"]) == step]
            if len(group) != 3:
                raise RuntimeError(f"FL round {step} does not contain IID/severe/extreme")
            drift = np.asarray([float(row[drift_key]) for row in group])
            forgetting = np.asarray([float(row["novel_forgetting"]) for row in group])
            same_round_d.extend((drift - drift.mean()).tolist())
            same_round_f.extend((forgetting - forgetting.mean()).tolist())
        correlations.append(
            correlation_row(
                fl,
                k=k,
                scope="fl_same_round",
                analysis="same_round_demeaned",
                x_name="within_round_drift",
                y_name="within_round_novel_forgetting",
                x_values=same_round_d,
                y_values=same_round_f,
                note="controls round exactly by subtracting each round's three-condition mean",
            )
        )

        for include_progress, suffix in ((False, "F_D_A_FE"), (True, "F_D_A_progress_FE")):
            models.append(
                fit_hc3_model(
                    fl,
                    k=k,
                    scope="fl_pooled",
                    model_name=f"fl_pooled_{suffix}",
                    include_progress=include_progress,
                    fixed_effects=True,
                )
            )
        all_rows = sorted(
            states,
            key=lambda row: (TRAJECTORY_ORDER[row["trajectory"]], int(row["step"])),
        )
        for include_progress, suffix in ((False, "F_D_A_FE"), (True, "F_D_A_progress_FE")):
            models.append(
                fit_hc3_model(
                    all_rows,
                    k=k,
                    scope="all_pooled_sensitivity",
                    model_name=f"all_pooled_{suffix}",
                    include_progress=include_progress,
                    fixed_effects=True,
                )
            )
    return correlations, models


def greedy_adaptation_matches(
    states: Sequence[Mapping[str, Any]],
    left_path: str,
    right_path: str,
    caliper: float,
    max_round_gap: int,
) -> list[tuple[Mapping[str, Any], Mapping[str, Any]]]:
    left = [row for row in states if row["trajectory"] == left_path]
    right = [row for row in states if row["trajectory"] == right_path]
    candidates = []
    for lrow in left:
        for rrow in right:
            adaptation_gap = abs(float(lrow["base_adaptation"]) - float(rrow["base_adaptation"]))
            round_gap = abs(int(lrow["step"]) - int(rrow["step"]))
            if adaptation_gap <= caliper + 1e-15 and round_gap <= max_round_gap:
                candidates.append(
                    (
                        round_gap,
                        adaptation_gap,
                        str(lrow["checkpoint_id"]),
                        str(rrow["checkpoint_id"]),
                        lrow,
                        rrow,
                    )
                )
    candidates.sort(key=lambda item: item[:4])
    used_left: set[str] = set()
    used_right: set[str] = set()
    matches = []
    for _round_gap, _adaptation_gap, left_id, right_id, lrow, rrow in candidates:
        if left_id in used_left or right_id in used_right:
            continue
        used_left.add(left_id)
        used_right.add(right_id)
        matches.append((lrow, rrow))
    return matches


def pair_record(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    *,
    k: int,
    design: str,
    caliper: float | None,
) -> dict[str, Any]:
    delta_d = float(left[f"drift_k{k}"]) - float(right[f"drift_k{k}"])
    delta_f = float(left["novel_forgetting"]) - float(right["novel_forgetting"])
    product = delta_d * delta_f
    left_low = float(left[f"drift_k{k}_ci_low"])
    left_high = float(left[f"drift_k{k}_ci_high"])
    right_low = float(right[f"drift_k{k}_ci_low"])
    right_high = float(right[f"drift_k{k}_ci_high"])
    drift_ci_nonoverlap = left_low > right_high or right_low > left_high
    tie = abs(product) <= 1e-15 or not drift_ci_nonoverlap
    return {
        "design": design,
        "k": k,
        "caliper": caliper,
        "left_trajectory": left["trajectory"],
        "right_trajectory": right["trajectory"],
        "path_pair": f"{left['trajectory']}|{right['trajectory']}",
        "left_checkpoint_id": left["checkpoint_id"],
        "right_checkpoint_id": right["checkpoint_id"],
        "left_round": left["step"],
        "right_round": right["step"],
        "round_gap": abs(int(left["step"]) - int(right["step"])),
        "adaptation_gap": abs(float(left["base_adaptation"]) - float(right["base_adaptation"])),
        "delta_drift_left_minus_right": delta_d,
        "delta_forgetting_left_minus_right": delta_f,
        "left_drift_ci_low": left_low,
        "left_drift_ci_high": left_high,
        "right_drift_ci_low": right_low,
        "right_drift_ci_high": right_high,
        "drift_ci_nonoverlap": drift_ci_nonoverlap,
        "concordant": bool(product > 0.0 and not tie),
        "tie": bool(tie),
        "tie_rule": "drift bootstrap CIs overlap or point-product is zero",
    }


def matched_analyses(
    states: Sequence[Mapping[str, Any]],
    k_values: Sequence[int],
    calipers: Sequence[float],
    max_round_gap: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pairs: list[dict[str, Any]] = []
    path_pairs = (("iid", "severe"), ("iid", "extreme"), ("severe", "extreme"))
    for k in k_values:
        for caliper in calipers:
            for left_path, right_path in path_pairs:
                for left, right in greedy_adaptation_matches(
                    states, left_path, right_path, caliper, max_round_gap
                ):
                    pairs.append(
                        pair_record(
                            left,
                            right,
                            k=k,
                            design="adaptation_matched_round_gap_limited",
                            caliper=caliper,
                        )
                    )
        for step in range(1, 13):
            by_path = {
                row["trajectory"]: row
                for row in states
                if row["trajectory"] in FL_TRAJECTORIES and int(row["step"]) == step
            }
            if set(by_path) != set(FL_TRAJECTORIES):
                raise RuntimeError(f"Missing cross-FL states at round {step}")
            for left_path, right_path in path_pairs:
                pairs.append(
                    pair_record(
                        by_path[left_path],
                        by_path[right_path],
                        k=k,
                        design="same_round_cross_fl",
                        caliper=None,
                    )
                )

    summaries: list[dict[str, Any]] = []
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in pairs:
        grouped[(row["design"], row["k"], row["caliper"], row["path_pair"])].append(row)
    for (design, k, caliper, path_pair), group in sorted(
        grouped.items(), key=lambda item: (item[0][0], item[0][1], -1.0 if item[0][2] is None else item[0][2], item[0][3])
    ):
        non_ties = [row for row in group if not row["tie"]]
        concordance = (
            sum(bool(row["concordant"]) for row in non_ties) / len(non_ties)
            if non_ties
            else math.nan
        )
        summaries.append(
            {
                "design": design,
                "k": k,
                "caliper": caliper,
                "path_pair": path_pair,
                "pair_count": len(group),
                "unique_checkpoint_count": len(
                    {
                        checkpoint_id
                        for row in group
                        for checkpoint_id in (row["left_checkpoint_id"], row["right_checkpoint_id"])
                    }
                ),
                "non_tie_count": len(non_ties),
                "concordance": concordance,
                "delta_spearman": spearman(
                    [float(row["delta_drift_left_minus_right"]) for row in group],
                    [float(row["delta_forgetting_left_minus_right"]) for row in group],
                ),
                "median_adaptation_gap": float(np.median([row["adaptation_gap"] for row in group]))
                if group
                else math.nan,
                "median_round_gap": float(np.median([row["round_gap"] for row in group]))
                if group
                else math.nan,
                "status": (
                    "INSUFFICIENT_NEAR_ROUND_MATCHES"
                    if design.startswith("adaptation") and len(group) < 10
                    else "DESCRIPTIVE_ONLY"
                ),
            }
        )
    # Aggregate each design/K/caliper across the three path pairs without
    # treating the resulting pairs as independent experimental replicates.
    aggregate_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in pairs:
        aggregate_groups[(row["design"], row["k"], row["caliper"])].append(row)
    for (design, k, caliper), group in sorted(
        aggregate_groups.items(), key=lambda item: (item[0][0], item[0][1], -1.0 if item[0][2] is None else item[0][2])
    ):
        non_ties = [row for row in group if not row["tie"]]
        summaries.append(
            {
                "design": design,
                "k": k,
                "caliper": caliper,
                "path_pair": "ALL_CROSS_FL",
                "pair_count": len(group),
                "unique_checkpoint_count": len(
                    {
                        checkpoint_id
                        for row in group
                        for checkpoint_id in (row["left_checkpoint_id"], row["right_checkpoint_id"])
                    }
                ),
                "non_tie_count": len(non_ties),
                "concordance": sum(bool(row["concordant"]) for row in non_ties) / len(non_ties)
                if non_ties
                else math.nan,
                "delta_spearman": spearman(
                    [float(row["delta_drift_left_minus_right"]) for row in group],
                    [float(row["delta_forgetting_left_minus_right"]) for row in group],
                ),
                "median_adaptation_gap": float(np.median([row["adaptation_gap"] for row in group])),
                "median_round_gap": float(np.median([row["round_gap"] for row in group])),
                "status": (
                    "INSUFFICIENT_NEAR_ROUND_MATCHES"
                    if design.startswith("adaptation") and len(group) < 10
                    else "DESCRIPTIVE_ONLY"
                ),
            }
        )
    existing_summary_keys = {
        (row["design"], row["k"], row["caliper"], row["path_pair"]) for row in summaries
    }
    for k in k_values:
        for caliper in calipers:
            for path_pair in ("iid|severe", "iid|extreme", "severe|extreme", "ALL_CROSS_FL"):
                key = ("adaptation_matched_round_gap_limited", k, caliper, path_pair)
                if key in existing_summary_keys:
                    continue
                summaries.append(
                    {
                        "design": key[0],
                        "k": k,
                        "caliper": caliper,
                        "path_pair": path_pair,
                        "pair_count": 0,
                        "unique_checkpoint_count": 0,
                        "non_tie_count": 0,
                        "concordance": math.nan,
                        "delta_spearman": math.nan,
                        "median_adaptation_gap": math.nan,
                        "median_round_gap": math.nan,
                        "status": "INSUFFICIENT_NEAR_ROUND_MATCHES",
                    }
                )
    summaries.sort(
        key=lambda row: (
            row["design"],
            int(row["k"]),
            -1.0 if row["caliper"] is None else float(row["caliper"]),
            row["path_pair"],
        )
    )
    return pairs, summaries


def find_row(rows: Sequence[Mapping[str, Any]], **criteria: Any) -> Mapping[str, Any]:
    matches = [row for row in rows if all(row.get(key) == value for key, value in criteria.items())]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one row for {criteria}, found {len(matches)}")
    return matches[0]


def h3_same_round_diagnostic(states: Sequence[Mapping[str, Any]], k_values: Sequence[int]) -> list[dict[str, Any]]:
    results = []
    for k in k_values:
        for challenger in ("severe", "extreme"):
            comparisons = []
            for step in range(1, 13):
                iid = find_row(states, trajectory="iid", step=step)
                other = find_row(states, trajectory=challenger, step=step)
                drift_higher = float(other[f"drift_k{k}_ci_low"]) > float(
                    iid[f"drift_k{k}_ci_high"]
                )
                forgetting_higher = float(other["novel_forgetting"]) > float(iid["novel_forgetting"])
                comparisons.append((drift_higher, forgetting_higher))
            joint = sum(drift and forgetting for drift, forgetting in comparisons) / len(comparisons)
            results.append(
                {
                    "k": k,
                    "comparison": f"{challenger}_vs_iid_same_round",
                    "rounds": len(comparisons),
                    "drift_higher_rate": sum(value[0] for value in comparisons) / len(comparisons),
                    "forgetting_higher_rate": sum(value[1] for value in comparisons) / len(comparisons),
                    "joint_higher_rate": joint,
                    "descriptive_pairwise_pattern": joint >= 0.75,
                    "drift_rule": "challenger bootstrap CI entirely above IID bootstrap CI",
                    "causal_claim": False,
                }
            )
        ordered = []
        for step in range(1, 13):
            iid = find_row(states, trajectory="iid", step=step)
            severe = find_row(states, trajectory="severe", step=step)
            extreme = find_row(states, trajectory="extreme", step=step)
            drift_ordered = (
                float(extreme[f"drift_k{k}_ci_low"]) > float(severe[f"drift_k{k}_ci_high"])
                and float(severe[f"drift_k{k}_ci_low"]) > float(iid[f"drift_k{k}_ci_high"])
            )
            forgetting_ordered = (
                float(extreme["novel_forgetting"]) > float(severe["novel_forgetting"])
                > float(iid["novel_forgetting"])
            )
            ordered.append((drift_ordered, forgetting_ordered))
        results.append(
            {
                "k": k,
                "comparison": "ordered_extreme_gt_severe_gt_iid_same_round",
                "rounds": len(ordered),
                "drift_higher_rate": sum(value[0] for value in ordered) / len(ordered),
                "forgetting_higher_rate": sum(value[1] for value in ordered) / len(ordered),
                "joint_higher_rate": sum(left and right for left, right in ordered) / len(ordered),
                "descriptive_pairwise_pattern": sum(left and right for left, right in ordered) / len(ordered)
                >= 0.75,
                "drift_rule": "non-overlapping image-bootstrap CIs in ordered severity direction",
                "causal_claim": False,
            }
        )
    return results


def decide(
    correlations: Sequence[Mapping[str, Any]],
    models: Sequence[Mapping[str, Any]],
    matched: Sequence[Mapping[str, Any]],
    k_values: Sequence[int],
    primary_caliper: float,
) -> tuple[str, dict[str, Any]]:
    adjusted = [
        find_row(models, k=k, scope="fl_pooled", model="fl_pooled_F_D_A_progress_FE")
        for k in k_values
    ]
    base_only = [
        find_row(models, k=k, scope="fl_pooled", model="fl_pooled_F_D_A_FE")
        for k in k_values
    ]
    all_adjusted = [
        find_row(models, k=k, scope="all_pooled_sensitivity", model="all_pooled_F_D_A_progress_FE")
        for k in k_values
    ]
    raw = [
        find_row(
            correlations,
            k=k,
            scope="fl_pooled",
            analysis="pooled_raw_nonindependent",
            x="drift",
            y="novel_forgetting",
        )
        for k in k_values
    ]
    differences = [
        find_row(
            correlations,
            k=k,
            scope="fl_pooled",
            analysis="pooled_within_path_first_difference",
            x="delta_drift",
            y="delta_novel_forgetting",
        )
        for k in k_values
    ]
    same_round = [
        find_row(
            correlations,
            k=k,
            scope="fl_same_round",
            analysis="same_round_demeaned",
            x="within_round_drift",
            y="within_round_novel_forgetting",
        )
        for k in k_values
    ]
    path_pairs = ("iid|severe", "iid|extreme", "severe|extreme")
    matched_primary_by_path = {
        k: [
            find_row(
                matched,
                design="adaptation_matched_round_gap_limited",
                k=k,
                caliper=primary_caliper,
                path_pair=path_pair,
            )
            for path_pair in path_pairs
        ]
        for k in k_values
    }
    matched_primary = [
        find_row(
            matched,
            design="adaptation_matched_round_gap_limited",
            k=k,
            caliper=primary_caliper,
            path_pair="ALL_CROSS_FL",
        )
        for k in k_values
    ]
    central_differences = [
        find_row(
            correlations,
            k=k,
            scope="central",
            analysis="within_first_difference",
            x="delta_drift",
            y="delta_novel_forgetting",
        )
        for k in k_values
    ]
    raw_strong = all(float(row["spearman"]) >= 0.5 for row in raw)
    # Require a practical standardized effect, not a numerically positive
    # coefficient that may be floating-point noise.
    beta_floor = 0.10
    base_only_positive = all(float(row["coefficient_drift"]) >= beta_floor for row in base_only)
    adjusted_positive = all(float(row["coefficient_drift"]) >= beta_floor for row in adjusted)
    direction_stable_after_progress = all(
        float(before["coefficient_drift"]) >= beta_floor
        and float(after["coefficient_drift"]) >= beta_floor
        for before, after in zip(base_only, adjusted)
    )
    adjusted_ci_positive = all(float(row["hc3_ci_low_drift"]) > 0.0 for row in adjusted)
    collinearity_clear = all(not bool(row["severe_collinearity"]) for row in adjusted)
    # A merely positive floating-point sign is not a meaningful temporal
    # sensitivity. Require both complementary analyses to reach rho>=0.2.
    temporal_sensitivity_positive = all(
        float(diff["spearman"]) >= 0.2 and float(round_row["spearman"]) >= 0.2
        for diff, round_row in zip(differences, same_round)
    )
    # Do not gate on the aggregate pair count: a checkpoint can legitimately
    # appear in two different path-pair comparisons. Require every path pair
    # to show enough non-uncertain, directionally consistent matches.
    matched_supported = all(
        all(
            int(row["pair_count"]) >= 3
            and int(row["non_tie_count"]) >= 3
            and float(row["concordance"]) >= 0.75
            for row in matched_primary_by_path[k]
        )
        for k in k_values
    )
    central_not_contradictory = all(
        not math.isfinite(float(row["spearman"])) or float(row["spearman"]) >= -0.3
        for row in central_differences
    ) and all(float(row["coefficient_drift"]) > 0.0 for row in all_adjusted)
    supported = (
        direction_stable_after_progress
        and collinearity_clear
        and temporal_sensitivity_positive
        and matched_supported
        and central_not_contradictory
    )
    progress_sensitive_or_absent = base_only_positive and (
        not adjusted_positive or not temporal_sensitivity_positive
    )
    if supported:
        decision = "SUPPORTED"
    elif collinearity_clear and raw_strong and progress_sensitive_or_absent:
        decision = "ROUND-CONFOUNDED"
    else:
        decision = "INCONCLUSIVE"
    details = {
        "primary_population": "36 FL saved states",
        "primary_model": "F ~ D + Base adaptation + normalized progress + FL trajectory fixed effects",
        "primary_caliper": primary_caliper,
        "rules": {
            "supported": (
                "all K standardized beta_D>=0.10 before/after progress adjustment; VIF_D<=10 and condition<=30; "
                "both first-difference and same-round rho>=0.2; each FL path pair has >=3 non-uncertain "
                "matches with >=75% concordance; Central/all-pooled sensitivity is not strongly contradictory"
            ),
            "round_confounded": (
                "models are identifiable and all K raw FL Spearman>=0.5, but a positive Base-only "
                "association loses direction or temporal support after progress adjustment"
            ),
            "inconclusive": (
                "neither supported nor identifiable round-confounding; VIF/condition failure maps here, "
                "because non-identifiability is not evidence that round explains the association"
            ),
        },
        "checks": {
            "raw_strong_all_k": raw_strong,
            "standardized_beta_practical_floor": beta_floor,
            "base_only_positive_all_k": base_only_positive,
            "adjusted_positive_all_k": adjusted_positive,
            "direction_stable_after_progress_all_k": direction_stable_after_progress,
            "adjusted_hc3_ci_positive_all_k_sensitivity_only": adjusted_ci_positive,
            "collinearity_clear_all_k": collinearity_clear,
            "first_difference_and_same_round_rho_ge_0_2_all_k": temporal_sensitivity_positive,
            "each_path_pair_matched_supported_all_k": matched_supported,
            "central_and_all_pooled_not_contradictory": central_not_contradictory,
        },
        "per_k": [
            {
                "k": k,
                "raw_spearman": raw_row["spearman"],
                "base_only_beta_drift": base_model["coefficient_drift"],
                "adjusted_beta_drift": model["coefficient_drift"],
                "adjusted_hc3_ci": [model["hc3_ci_low_drift"], model["hc3_ci_high_drift"]],
                "hc3_ci_role": "descriptive sensitivity only; not a confirmatory gate",
                "vif_drift": model["vif_drift"],
                "condition_number": model["condition_number"],
                "severe_collinearity": model["severe_collinearity"],
                "first_difference_spearman": diff["spearman"],
                "same_round_demeaned_spearman": round_row["spearman"],
                "matched_pair_count": match["pair_count"],
                "matched_unique_checkpoint_count": match["unique_checkpoint_count"],
                "matched_concordance": match["concordance"],
                "matched_by_path": matched_primary_by_path[k],
                "central_first_difference_spearman": central_diff["spearman"],
                "all_pooled_adjusted_beta_drift": all_model["coefficient_drift"],
            }
            for k, raw_row, base_model, model, diff, round_row, match, central_diff, all_model in zip(
                k_values,
                raw,
                base_only,
                adjusted,
                differences,
                same_round,
                matched_primary,
                central_differences,
                all_adjusted,
            )
        ],
        "interpretation": {
            "SUPPORTED": "drift remains a plausible mechanism candidate after the registered sensitivities; not causal proof",
            "ROUND-CONFOUNDED": "an identifiable raw association loses support after explicit progress sensitivities",
            "INCONCLUSIVE": "current single-seed trajectories cannot identify the drift-forgetting link",
        }[decision],
    }
    return decision, details


def adjusted_residuals(states: Sequence[Mapping[str, Any]], k: int) -> tuple[np.ndarray, np.ndarray]:
    fl = rows_for(states, FL_TRAJECTORIES)
    d = np.asarray([float(row[f"drift_k{k}"]) for row in fl])
    f = np.asarray([float(row["novel_forgetting"]) for row in fl])
    a = np.asarray([float(row["base_adaptation"]) for row in fl])
    p = np.asarray([float(row["normalized_progress"]) for row in fl])
    trajectories = [row["trajectory"] for row in fl]
    controls = np.column_stack(
        [
            a,
            p,
            [float(value == "severe") for value in trajectories],
            [float(value == "extreme") for value in trajectories],
        ]
    )
    return residualize(d, controls), residualize(f, controls)


def plot_adjusted_association(
    output: Path,
    states: Sequence[Mapping[str, Any]],
    models: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    primary_caliper: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"central": "#7b61a8", "iid": "#4c78a8", "severe": "#f58518", "extreme": "#e45756"}
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 10.0))
    ax = axes[0, 0]
    for trajectory in TRAJECTORIES:
        group = [row for row in states if row["trajectory"] == trajectory]
        ax.scatter(
            [row["drift_k300"] for row in group],
            [row["novel_forgetting"] for row in group],
            label=trajectory,
            color=colors[trajectory],
            s=30,
            alpha=0.85,
        )
    ax.set_xlabel("Top-300 direct feature drift")
    ax.set_ylabel("Novel forgetting (Zero-shot AP50 − adapted AP50)")
    ax.set_title("Raw saved-state co-movement")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)

    ax = axes[0, 1]
    residual_d, residual_f = adjusted_residuals(states, 300)
    ax.scatter(residual_d, residual_f, color="#4c78a8", s=32, alpha=0.8)
    if np.ptp(residual_d) > 1e-15:
        slope, intercept = np.polyfit(residual_d, residual_f, 1)
        grid = np.linspace(residual_d.min(), residual_d.max(), 100)
        ax.plot(grid, intercept + slope * grid, color="black", linewidth=1.5)
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.axvline(0, color="grey", linewidth=0.8)
    ax.set_xlabel("Drift residual after adaptation/progress/FL path")
    ax.set_ylabel("Forgetting residual after adaptation/progress/FL path")
    ax.set_title("FL adjusted residual association (descriptive)")
    ax.grid(alpha=0.2)

    ax = axes[1, 0]
    x_positions = np.arange(3)
    width = 0.34
    for offset, (scope, model_name, label, color) in enumerate(
        (
            ("fl_pooled", "fl_pooled_F_D_A_progress_FE", "FL pooled", "#4c78a8"),
            ("all_pooled_sensitivity", "all_pooled_F_D_A_progress_FE", "All paths sensitivity", "#f58518"),
        )
    ):
        selected = [find_row(models, k=k, scope=scope, model=model_name) for k in DEFAULT_K]
        beta = np.asarray([row["coefficient_drift"] for row in selected])
        low = np.asarray([row["hc3_ci_low_drift"] for row in selected])
        high = np.asarray([row["hc3_ci_high_drift"] for row in selected])
        x = x_positions + (offset - 0.5) * width
        ax.errorbar(x, beta, yerr=np.vstack([beta - low, high - beta]), fmt="o", capsize=4, label=label, color=color)
    ax.axhline(0, color="black", linewidth=0.9)
    ax.set_xticks(x_positions, ["K=50", "K=100", "K=300"])
    ax.set_ylabel("Standardized adjusted drift coefficient (HC3 95% CI)")
    ax.set_title("Progress-adjusted coefficient sensitivity")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)

    ax = axes[1, 1]
    matched = [
        row
        for row in pairs
        if row["design"] == "adaptation_matched_round_gap_limited"
        and row["k"] == 300
        and row["caliper"] == primary_caliper
    ]
    same_round = [row for row in pairs if row["design"] == "same_round_cross_fl" and row["k"] == 300]
    if matched:
        ax.scatter(
            [row["delta_drift_left_minus_right"] for row in matched],
            [row["delta_forgetting_left_minus_right"] for row in matched],
            color="#54a24b",
            marker="o",
            alpha=0.8,
            label=f"Adaptation matched ±{primary_caliper:g}",
        )
    ax.scatter(
        [row["delta_drift_left_minus_right"] for row in same_round],
        [row["delta_forgetting_left_minus_right"] for row in same_round],
        color="#e45756",
        marker="x",
        alpha=0.65,
        label="Same-round cross-FL",
    )
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.axvline(0, color="grey", linewidth=0.8)
    ax.set_xlabel("Matched pair Δ drift")
    ax.set_ylabel("Matched pair Δ forgetting")
    ax.set_title("Cross-FL matched comparisons")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.suptitle("P0-4 confounder-aware association (single seed; non-causal)", fontsize=14)
    fig.tight_layout()
    fig.savefig(output / "p0_4_adjusted_association.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fmt(value: Any, digits: int = 4) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{number:.{digits}f}" if math.isfinite(number) else "—"


def markdown_report(
    decision: str,
    decision_details: Mapping[str, Any],
    states: Sequence[Mapping[str, Any]],
    models: Sequence[Mapping[str, Any]],
    matched_summaries: Sequence[Mapping[str, Any]],
    h3: Sequence[Mapping[str, Any]],
) -> str:
    lines = [
        "# P0-4 Confounder-Aware Association Report",
        "",
        f"## 判定：{decision}",
        "",
        str(decision_details["interpretation"]),
        "",
        "這是單一訓練 seed 的機制篩選。Round 是同一路徑中相依的時間點，不是獨立重複實驗；HC3 區間也不是跨 seed 的不確定性。因此本報告不聲稱 feature drift 造成 Novel forgetting。",
        "",
        "## 分析定義",
        "",
        "- D：Frozen zero-shot teacher 固定語意位置上的 prompt-aligned feature drift（1 − cosine）。",
        "- A：Base AP50 adaptation = adapted Base AP50 − zero-shot Base AP50。",
        "- F：Novel AP50 forgetting = zero-shot Novel AP50 − adapted Novel AP50。",
        "- Progress：已完成的 local epochs／FL rounds 除以 protocol 總數 12；Central epoch0/3/6/9 對應完成 1/4/7/10 epochs。",
        "- 主要母體：36 個 FL 保存狀態；Central 五點只做 within-path 與 all-pooled sensitivity。",
        "",
        "## 主要調整模型",
        "",
        "| K | β drift | HC3 95% CI | VIF drift | Condition | Identifiability |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for k in DEFAULT_K:
        row = find_row(
            models,
            k=k,
            scope="fl_pooled",
            model="fl_pooled_F_D_A_progress_FE",
        )
        lines.append(
            f"| {k} | {fmt(row['coefficient_drift'])} | [{fmt(row['hc3_ci_low_drift'])}, {fmt(row['hc3_ci_high_drift'])}] | "
            f"{fmt(row['vif_drift'], 2)} | {fmt(row['condition_number'], 2)} | {row['identifiability']} |"
        )
    lines.extend(
        [
            "",
            "模型為 standardized `F ~ D + A + normalized progress + FL trajectory fixed effects`。VIF > 10、condition number > 30 或 rank deficiency 時，β 不可作強解讀。HC3 CI 只處理異質變異，不處理 round autocorrelation 或 training-seed uncertainty，因此只作 sensitivity，不作 confirmatory gate。",
            "",
            "## Primary matched-Base sensitivity（caliper = 0.002，round gap ≤ 2）",
            "",
            "| K | Pairs | Unique checkpoints | Non-uncertain | Concordance | Δ Spearman | Status |",
            "|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for k in DEFAULT_K:
        row = find_row(
            matched_summaries,
            design="adaptation_matched_round_gap_limited",
            k=k,
            caliper=0.002,
            path_pair="ALL_CROSS_FL",
        )
        lines.append(
            f"| {k} | {row['pair_count']} | {row['unique_checkpoint_count']} | {row['non_tie_count']} | "
            f"{fmt(row['concordance'])} | {fmt(row['delta_spearman'])} | {row['status']} |"
        )
    lines.extend(
        [
            "",
            "配對只在不同 FL 條件間進行，先最小化 round gap，再最小化 Base-adaptation gap，採 deterministic greedy one-to-one matching。Drift bootstrap CI 重疊者視為不確定 tie；aggregate pairs 可跨 path-pair 重用 checkpoint，因此判定要求三個 path-pair 分別一致，不把 aggregate count 當獨立樣本數。",
            "",
            "## H3 same-round 診斷",
            "",
            "| K | Comparison | Drift higher | Forgetting higher | Joint higher | Descriptive H3 |",
            "|---:|---|---:|---:|---:|---|",
        ]
    )
    for row in h3:
        lines.append(
            f"| {row['k']} | {row['comparison']} | {fmt(row['drift_higher_rate'])} | "
            f"{fmt(row['forgetting_higher_rate'])} | {fmt(row['joint_higher_rate'])} | "
            f"{'YES' if row['descriptive_pairwise_pattern'] else 'NO'} |"
        )
    teacher_base = float(states[0]["base_ap50"] - states[0]["base_adaptation"])
    teacher_novel = float(states[0]["novel_ap50"] + states[0]["novel_forgetting"])
    lines.extend(
        [
            "",
            "## 完整性與限制",
            "",
            f"- Zero-shot reference：Base AP50={teacher_base:.4f}，Novel AP50={teacher_novel:.4f}。",
            "- 已驗證 41/41 adapted checkpoints 具有正式 Base/Novel/All AP；Central epoch0/3/6/9 為本 job 新補，其餘全部重用 canonical report。",
            "- 所有正式 AP 使用完整 4,836 張、All-65 單一 prediction set、conf=0.001、IoU=0.7、max_det=300、未 fuse、prompt guard 通過。",
            "- Raw correlation 若在加入 progress 後消失或因共線無法辨識，必須解讀為 round-confounded，而非 feature drift 的獨立效果。",
            "- `p0_4_adjusted_association.png` 將 raw、adjusted residual、HC3 coefficient 與 matched comparison 放在同一張圖。",
            "",
        ]
    )
    return "\n".join(lines)


def upload_wandb(
    args: argparse.Namespace,
    output: Path,
    summary: Mapping[str, Any],
    states: Sequence[Mapping[str, Any]],
    correlations: Sequence[Mapping[str, Any]],
    models: Sequence[Mapping[str, Any]],
) -> None:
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
            mode=args.wandb_mode,
            config={
                "stage": "P0-4",
                "seed": args.seed,
                "k_values": list(DEFAULT_K),
                "base_calipers": args.base_calipers,
                "max_round_gap": args.max_round_gap,
                "single_training_seed": True,
                "causal_claim": False,
            },
        )
        state_columns = [
            "checkpoint_id",
            "trajectory",
            "step",
            "base_ap50",
            "novel_ap50",
            "base_adaptation",
            "novel_forgetting",
            "drift_k50",
            "drift_k100",
            "drift_k300",
        ]
        state_table = wandb.Table(columns=state_columns)
        for row in states:
            state_table.add_data(*(row[column] for column in state_columns))
        model_columns = [
            "k",
            "scope",
            "model",
            "coefficient_drift",
            "hc3_se_drift",
            "hc3_ci_low_drift",
            "hc3_ci_high_drift",
            "vif_drift",
            "condition_number",
            "identifiability",
        ]
        model_table = wandb.Table(columns=model_columns)
        for row in models:
            model_table.add_data(*(row[column] for column in model_columns))
        correlation_columns = ["k", "scope", "analysis", "x", "y", "n", "pearson", "spearman", "partial_spearman"]
        correlation_table = wandb.Table(columns=correlation_columns)
        for row in correlations:
            correlation_table.add_data(*(row[column] for column in correlation_columns))
        run.log(
            {
                "p0_4/checkpoint_table": state_table,
                "p0_4/regressions": model_table,
                "p0_4/correlations": correlation_table,
                "p0_4/adjusted_association": wandb.Image(str(output / "p0_4_adjusted_association.png")),
            }
        )
        artifact = wandb.Artifact(args.wandb_run_name, type="p0-4-diagnostic")
        for path in sorted(output.iterdir()):
            if path.is_file():
                artifact.add_file(str(path), name=path.name)
        run.log_artifact(artifact)
        run.summary["decision"] = summary["decision"]
        run.summary["formal_ap_coverage"] = 41
        run.summary["single_training_seed"] = True
        run.summary["causal_claim"] = False
        for item in summary["decision_details"]["per_k"]:
            k = item["k"]
            run.summary[f"K{k}/adjusted_beta_drift"] = item["adjusted_beta_drift"]
            run.summary[f"K{k}/vif_drift"] = item["vif_drift"]
            run.summary[f"K{k}/condition_number"] = item["condition_number"]
        run.finish()
    except Exception as exc:
        atomic_json({"wandb_error": repr(exc)}, output / "wandb_upload_error.json")
        if args.wandb_required:
            raise
        print(f"WARNING: W&B upload failed after scientific outputs completed: {exc}", file=sys.stderr)


def command_report(args: argparse.Namespace) -> int:
    if args.max_round_gap < 0:
        raise ValueError("--max-round-gap cannot be negative")
    calipers = sorted({float(value) for value in args.base_calipers})
    if calipers != [0.001, 0.002, 0.005]:
        raise ValueError("Formal P0-4 requires --base-calipers 0.001 0.002 0.005")
    p0_root = Path(args.p0_3_root).expanduser().resolve()
    if not p0_root.is_dir():
        raise FileNotFoundError(f"P0-3 retained root is missing: {p0_root}")
    started = time.time()
    retained = validate_retained_inputs(p0_root)
    metrics, formal_provenance = load_all_formal_metrics(retained, args.central_report)
    states = build_checkpoint_table(retained, metrics)
    correlations, models = association_analyses(states, DEFAULT_K)
    matched_pairs, matched_summaries = matched_analyses(
        states, DEFAULT_K, calipers, args.max_round_gap
    )
    h3 = h3_same_round_diagnostic(states, DEFAULT_K)
    decision, decision_details = decide(
        correlations, models, matched_summaries, DEFAULT_K, primary_caliper=0.002
    )

    output = Path(args.output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite P0-4 output: {output}")
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "p0_4_checkpoint_table.csv", states)
    write_csv(output / "p0_4_correlations.csv", correlations)
    write_csv(output / "p0_4_regressions.csv", models)
    write_csv(output / "p0_4_matched_pairs.csv", matched_pairs)
    plot_adjusted_association(output, states, models, matched_pairs, 0.002)

    script_path = Path(__file__).resolve()
    summary = {
        "schema_version": SCHEMA_VERSION,
        "kind": "p0_4_confounder_aware_association",
        "status": "PASS",
        "decision": decision,
        "created_unix": time.time(),
        "elapsed_seconds_before_wandb": time.time() - started,
        "analysis_code": {"path": str(script_path), "sha256": sha256(script_path)},
        "inputs": {
            "p0_3_root": str(p0_root),
            "inventory": {
                "path": str(retained["inventory_path"]),
                "sha256": retained["inventory_sha256"],
            },
            "summary": {
                "path": str(retained["summary_path"]),
                "sha256": retained["summary_sha256"],
            },
            "feature_summary": {
                "path": str(retained["feature_path"]),
                "sha256": retained["feature_sha256"],
            },
            "image_bootstrap": {
                "path": str(retained["bootstrap_path"]),
                "sha256": retained["bootstrap_sha256"],
            },
            "teacher_manifest": {
                "path": str(retained["teacher_path"]),
                "sha256": retained["teacher_sha256"],
            },
            "extreme_partition_provenance": retained["extreme_partition_provenance"],
        },
        "formal_evaluation": {
            "adapted_state_count": len(formal_provenance["adapted"]),
            "expected_adapted_state_count": 41,
            "new_central_reports": sorted(NEW_CENTRAL_IDS),
            "reused_report_count": 37,
            "teacher": formal_provenance["teacher"],
            "adapted": formal_provenance["adapted"],
            "protocol": {
                "images": 4836,
                "vocabulary": "All-65",
                "single_prediction_set": True,
                "conf": 0.001,
                "iou": 0.7,
                "max_det": 300,
                "fuse": False,
                "half": False,
                "prompt_guard": True,
                "checkpoint_read_only": True,
            },
        },
        "variables": {
            "D": "teacher-fixed prompt-aligned feature drift (1-cosine), K=50/100/300",
            "A": "adapted Base AP50 - zero-shot Base AP50",
            "F": "zero-shot Novel AP50 - adapted Novel AP50",
            "normalized_progress": "completed local epochs/rounds divided by the protocol total 12",
        },
        "analysis_design": {
            "analysis_seed": args.seed,
            "training_seed_count": 1,
            "adapted_states": 41,
            "primary_population": "36 FL states",
            "central_role": "within-path and all-pooled sensitivity only",
            "k_values": list(DEFAULT_K),
            "base_calipers": calipers,
            "max_round_gap": args.max_round_gap,
            "regression": "standardized OLS with HC3 sensitivity SE/CI",
            "fixed_effects": "trajectory intercept indicators",
            "collinearity_gates": {"vif": 10.0, "condition_number": 30.0},
            "rounds_independent_replicates": False,
            "causal_claim_permitted": False,
        },
        "decision_details": decision_details,
        "matched_summaries": matched_summaries,
        "h3_same_round_diagnostic": h3,
        "limitations": [
            "One training seed cannot estimate training-seed uncertainty.",
            "Saved rounds are autocorrelated time points, not independent replicates.",
            "HC3 addresses heteroskedasticity but not trajectory autocorrelation or seed uncertainty.",
            "Progress, drift, and forgetting may be too collinear to identify separate effects.",
            "Matched pairs share training histories and provide descriptive sensitivity only.",
            "Matched drift uncertainty uses conservative non-overlap of marginal image-bootstrap CIs; paired replicate differences were not retained.",
            "Association after adjustment is not evidence that drift causes forgetting.",
        ],
        "next_stage": "P0-5 WiSE-FT interpolation control",
        "outputs": {
            "checkpoint_table": "p0_4_checkpoint_table.csv",
            "correlations": "p0_4_correlations.csv",
            "regressions": "p0_4_regressions.csv",
            "matched_pairs": "p0_4_matched_pairs.csv",
            "figure": "p0_4_adjusted_association.png",
            "report": "P0_4_CONFOUNDER_ASSOCIATION_REPORT.md",
        },
    }
    atomic_json(summary, output / "p0_4_summary.json")
    (output / "P0_4_CONFOUNDER_ASSOCIATION_REPORT.md").write_text(
        markdown_report(decision, decision_details, states, models, matched_summaries, h3),
        encoding="utf-8",
    )
    upload_wandb(args, output, summary, states, correlations, models)
    print(
        json.dumps(
            {
                "status": "PASS",
                "decision": decision,
                "formal_ap_coverage": "41/41 adapted + zero-shot reference",
                "single_training_seed": True,
                "causal_claim": False,
                "output": str(output),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    report = sub.add_parser("report")
    report.add_argument("--p0-3-root", required=True)
    report.add_argument(
        "--central-report",
        action="append",
        required=True,
        help="ID|metrics.base_novel_all.json; repeat for central_epoch0/3/6/9",
    )
    report.add_argument("--output-dir", required=True)
    report.add_argument("--seed", type=int, default=3407)
    report.add_argument("--base-calipers", type=float, nargs="+", default=[0.001, 0.002, 0.005])
    report.add_argument("--max-round-gap", type=int, default=2)
    report.add_argument("--wandb-project", default="ovod_p0_confounder_association_v1")
    report.add_argument("--wandb-entity", default="")
    report.add_argument("--wandb-run-name", required=True)
    report.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    report.add_argument("--wandb-required", action=argparse.BooleanOptionalAction, default=True)
    report.set_defaults(func=command_report)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
