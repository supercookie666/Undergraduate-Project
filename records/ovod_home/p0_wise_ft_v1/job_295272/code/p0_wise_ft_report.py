#!/usr/bin/env python3
"""Build the preregistered P0-5 WiSE-FT diagnostic report.

The report combines six newly evaluated interior interpolation points with
immutable alpha=0 and alpha=1 results from P0-3/P0-4.  It tests whether the
drift--retention pattern survives a fixed-endpoint interpolation and whether an
interior WiSE point improves on ordinary early stopping at matched Base AP50.

This remains a one-seed mechanism/intervention screen.  It is not causal proof,
and Novel AP50 is used for scientific diagnosis rather than post-hoc alpha
selection for a final method.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import p0_confounder_association as p4


SCHEMA_VERSION = 1
K_VALUES = (50, 100, 300)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
PATHS = ("central", "iid")
INTERIOR = {
    "central_a025": ("central", 0.25),
    "central_a050": ("central", 0.50),
    "central_a075": ("central", 0.75),
    "iid_a025": ("iid", 0.25),
    "iid_a050": ("iid", 0.50),
    "iid_a075": ("iid", 0.75),
}
ENDPOINT_IDS = {"central": "central_final", "iid": "iid_r12"}
CALIPERS = (0.001, 0.002, 0.005)
PRIMARY_CALIPER = 0.002
NOVEL_MARGIN = 0.005
BASE_RETENTION_TARGET = 0.80
FORGETTING_REDUCTION_TARGET = 0.30
RHO_TARGET = 0.90
EDGE_TARGET = 3
INTERPOLATION_FORMULA = "theta_alpha=(1-alpha)*theta_pretrained+alpha*theta_adapted"


def require_file(path: Path, label: str) -> Path:
    return p4.require_file(path, label)


def read_csv(path: Path) -> list[dict[str, str]]:
    return p4.read_csv(path)


def fnum(value: Any, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} is not numeric: {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} is not finite: {value!r}")
    return result


def harmonic(left: float, right: float) -> float:
    return 2.0 * left * right / (left + right) if left > 0.0 and right > 0.0 else 0.0


def alpha_tag(alpha: float) -> str:
    return f"a{int(round(alpha * 100)):03d}"


def parse_reports(values: Sequence[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for raw in values:
        checkpoint_id, path = p4.parse_labeled_path(raw)
        if checkpoint_id in result:
            raise ValueError(f"Duplicate --interior-report ID: {checkpoint_id}")
        result[checkpoint_id] = path
    if set(result) != set(INTERIOR):
        raise ValueError(
            f"Interior report IDs must be exactly {sorted(INTERIOR)}, got {sorted(result)}"
        )
    return result


def load_p0_inputs(p0_4_root: Path, p0_3_root: Path) -> dict[str, Any]:
    p4_summary_path = require_file(p0_4_root / "p0_4_summary.json", "P0-4 summary")
    p4_table_path = require_file(
        p0_4_root / "p0_4_checkpoint_table.csv", "P0-4 checkpoint table"
    )
    p3_summary_path = require_file(p0_3_root / "p0_3_summary.json", "P0-3 summary")
    p3_table_path = require_file(p0_3_root / "p0_3_checkpoints.csv", "P0-3 checkpoint table")
    p3_boot_path = require_file(
        p0_3_root / "p0_3_image_bootstrap.csv", "P0-3 image bootstrap table"
    )
    inventory_path = require_file(p0_3_root / "inventory.json", "P0-3 inventory")
    teacher_path = require_file(
        p0_3_root / "teacher_cache_manifest.json", "P0-3 teacher manifest"
    )
    p4_summary = p4.json_load(p4_summary_path)
    p3_summary = p4.json_load(p3_summary_path)
    inventory = p4.json_load(inventory_path)
    teacher = p4.json_load(teacher_path)
    if p4_summary.get("kind") != "p0_4_confounder_aware_association" or p4_summary.get("status") != "PASS":
        raise RuntimeError("P0-4 summary is not a passing formal report")
    if p3_summary.get("kind") != "p0_3_prompt_aligned_feature_drift_report" or p3_summary.get("status") != "PASS":
        raise RuntimeError("P0-3 summary is not a passing formal report")
    if inventory.get("kind") != "p0_3_checkpoint_inventory" or inventory.get("status") != "PASS":
        raise RuntimeError("P0-3 inventory is not PASS")
    if teacher.get("kind") != "p0_3_teacher_fixed_semantic_cache" or teacher.get("status") != "PASS":
        raise RuntimeError("P0-3 teacher manifest is not PASS")
    if p3_summary.get("inventory", {}).get("sha256") != p4.sha256(inventory_path):
        raise RuntimeError("P0-3 summary does not authenticate retained inventory")
    if p3_summary.get("teacher_cache", {}).get("manifest_sha256") != p4.sha256(teacher_path):
        raise RuntimeError("P0-3 summary does not authenticate retained teacher manifest")

    p4_rows = read_csv(p4_table_path)
    if len(p4_rows) != 41:
        raise RuntimeError(f"P0-4 checkpoint table must contain 41 rows, got {len(p4_rows)}")
    by_id = {row["checkpoint_id"]: row for row in p4_rows}
    if len(by_id) != 41 or not {"central_final", "iid_r12"}.issubset(by_id):
        raise RuntimeError("P0-4 checkpoint IDs are incomplete or duplicated")
    teacher_base_values = np.asarray(
        [
            fnum(row["base_ap50"], "base_ap50")
            - fnum(row["base_adaptation"], "base_adaptation")
            for row in p4_rows
        ],
        dtype=np.float64,
    )
    teacher_novel_values = np.asarray(
        [
            fnum(row["novel_ap50"], "novel_ap50")
            + fnum(row["novel_forgetting"], "novel_forgetting")
            for row in p4_rows
        ],
        dtype=np.float64,
    )
    teacher_base = float(np.median(teacher_base_values))
    teacher_novel = float(np.median(teacher_novel_values))
    if (
        float(np.max(np.abs(teacher_base_values - teacher_base))) > 5e-10
        or float(np.max(np.abs(teacher_novel_values - teacher_novel))) > 5e-10
    ):
        raise RuntimeError("P0-4 rows do not share an exact zero-shot reference")

    p3_rows = {row["checkpoint_id"]: row for row in read_csv(p3_table_path)}
    if not {"central_final", "iid_r12"}.issubset(p3_rows):
        raise RuntimeError("P0-3 endpoint drift rows are missing")
    bootstrap: dict[tuple[str, int], dict[str, float]] = {}
    for row in read_csv(p3_boot_path):
        key = (row["checkpoint_id"], int(row["k"]))
        if key in bootstrap:
            raise RuntimeError(f"Duplicate P0-3 bootstrap row: {key}")
        bootstrap[key] = {
            "point": fnum(row["point"], "bootstrap point"),
            "ci_low": fnum(row["ci_low"], "bootstrap ci_low"),
            "ci_high": fnum(row["ci_high"], "bootstrap ci_high"),
        }
    for endpoint in ENDPOINT_IDS.values():
        for k in K_VALUES:
            if (endpoint, k) not in bootstrap:
                raise RuntimeError(f"Missing P0-3 endpoint bootstrap for {endpoint}, K={k}")
    return {
        "p4_summary_path": p4_summary_path,
        "p4_table_path": p4_table_path,
        "p3_summary_path": p3_summary_path,
        "p3_table_path": p3_table_path,
        "p3_boot_path": p3_boot_path,
        "inventory_path": inventory_path,
        "teacher_path": teacher_path,
        "p4_summary": p4_summary,
        "p3_summary": p3_summary,
        "inventory": inventory,
        "teacher": teacher,
        "p4_rows": p4_rows,
        "p4_by_id": by_id,
        "p3_by_id": p3_rows,
        "p3_bootstrap": bootstrap,
        "teacher_base": teacher_base,
        "teacher_novel": teacher_novel,
    }


def validate_interpolation_provenance(
    *,
    build_manifest_path: Path,
    drift_inventory_path: Path,
    h0_root: Path,
    current_teacher_path: Path,
    inputs: Mapping[str, Any],
) -> dict[str, Any]:
    """Authenticate the six alpha models independently of their display IDs."""

    build_manifest_path = require_file(build_manifest_path, "WiSE build manifest")
    drift_inventory_path = require_file(drift_inventory_path, "WiSE derived drift inventory")
    current_teacher_path = require_file(current_teacher_path, "current P0-5 teacher manifest")
    if not h0_root.is_dir():
        raise FileNotFoundError(f"H0 root is missing: {h0_root}")
    build = p4.json_load(build_manifest_path)
    derived = p4.json_load(drift_inventory_path)
    current_teacher = p4.json_load(current_teacher_path)
    retained_teacher = inputs["teacher"]
    retained_inventory_sha = p4.sha256(inputs["inventory_path"])
    build_sha = p4.sha256(build_manifest_path)
    derived_sha = p4.sha256(drift_inventory_path)
    current_teacher_sha = p4.sha256(current_teacher_path)

    build_checks = {
        "kind": build.get("kind") == "p0_5_wise_ft_build_manifest",
        "status": build.get("status") == "PASS",
        "formula": build.get("formula") == INTERPOLATION_FORMULA,
        "alphas": tuple(map(float, build.get("formal_alphas", []))) == (0.25, 0.5, 0.75),
        "targets": tuple(build.get("formal_targets", [])) == PATHS,
        "teacher_sha": build.get("pretrained_checkpoint_sha256")
        == inputs["inventory"].get("teacher_checkpoint_sha256"),
        "parent_inventory": build.get("parent_p0_3_inventory", {}).get("sha256")
        == retained_inventory_sha,
    }
    if not all(build_checks.values()):
        raise RuntimeError(f"WiSE build manifest header failed: {build_checks}")
    target_rows = {str(row.get("target_id")): row for row in build.get("targets", [])}
    if set(target_rows) != set(PATHS):
        raise RuntimeError("WiSE build target identities are incomplete")
    for path in PATHS:
        endpoint = inputs["p4_by_id"][ENDPOINT_IDS[path]]
        target = target_rows[path]
        if (
            target.get("p0_3_checkpoint_id") != ENDPOINT_IDS[path]
            or target.get("checkpoint_sha256") != endpoint["checkpoint_sha256"]
        ):
            raise RuntimeError(f"WiSE adapted endpoint identity mismatch for {path}")

    build_records = {str(row.get("checkpoint_id")): row for row in build.get("checkpoints", [])}
    if set(build_records) != set(INTERIOR) or len(build.get("checkpoints", [])) != 6:
        raise RuntimeError("WiSE build manifest is not the exact preregistered six-model grid")
    for checkpoint_id, (path, alpha) in INTERIOR.items():
        record = build_records[checkpoint_id]
        checkpoint_path = require_file(
            Path(str(record.get("output_checkpoint", ""))).expanduser(),
            f"interpolated checkpoint {checkpoint_id}",
        ).resolve()
        numerical = record.get("numerical_qc", {})
        tolerance = fnum(
            numerical.get("distance_fraction_tolerance"), "distance fraction tolerance"
        )
        numerical_checks = {
            "target": record.get("target_id") == path,
            "alpha": math.isclose(fnum(record.get("alpha"), "build alpha"), alpha, abs_tol=1e-12),
            "formula": record.get("formula") == INTERPOLATION_FORMULA,
            "teacher_sha": record.get("pretrained_checkpoint_sha256")
            == build.get("pretrained_checkpoint_sha256"),
            "adapted_sha": record.get("adapted_checkpoint_sha256")
            == target_rows[path].get("checkpoint_sha256"),
            "serialized_exact": record.get("exact_serialized_state_match") is True,
            "distance_pass": numerical.get("distance_fraction_qc_pass") is True,
            "pre_fraction_expected": math.isclose(
                fnum(numerical.get("expected_pretrained_distance_fraction"), "expected pretrained fraction"),
                alpha,
                abs_tol=1e-12,
            ),
            "adapted_fraction_expected": math.isclose(
                fnum(numerical.get("expected_adapted_distance_fraction"), "expected adapted fraction"),
                1.0 - alpha,
                abs_tol=1e-12,
            ),
            "pre_fraction_error": fnum(
                numerical.get("pretrained_distance_fraction_abs_error"), "pretrained fraction error"
            )
            <= tolerance,
            "adapted_fraction_error": fnum(
                numerical.get("adapted_distance_fraction_abs_error"), "adapted fraction error"
            )
            <= tolerance,
            "checkpoint_sha": p4.sha256(checkpoint_path) == record.get("output_sha256"),
        }
        if not all(numerical_checks.values()):
            raise RuntimeError(f"WiSE build record failed for {checkpoint_id}: {numerical_checks}")

    derived_checks = {
        "kind": derived.get("kind") == "p0_3_checkpoint_inventory",
        "derived_kind": derived.get("derived_kind") == "p0_5_wise_ft_checkpoint_inventory",
        "status": derived.get("status") == "PASS",
        "build_sha": derived.get("build_manifest", {}).get("sha256") == build_sha,
        "parent_inventory": derived.get("parent_inventory", {}).get("sha256")
        == retained_inventory_sha,
        "teacher_sha": derived.get("teacher_checkpoint_sha256")
        == build.get("pretrained_checkpoint_sha256"),
    }
    if not all(derived_checks.values()):
        raise RuntimeError(f"Derived WiSE drift inventory header failed: {derived_checks}")
    derived_records = {
        str(row.get("checkpoint_id")): row for row in derived.get("checkpoints", [])
    }
    if set(derived_records) != set(INTERIOR) or len(derived.get("checkpoints", [])) != 6:
        raise RuntimeError("Derived WiSE inventory is not the exact six-model grid")
    for checkpoint_id, (path, alpha) in INTERIOR.items():
        build_record = build_records[checkpoint_id]
        derived_record = derived_records[checkpoint_id]
        if not (
            derived_record.get("target_id") == path
            and math.isclose(fnum(derived_record.get("alpha"), "derived alpha"), alpha, abs_tol=1e-12)
            and Path(str(derived_record.get("checkpoint_path", ""))).expanduser().resolve()
            == Path(str(build_record["output_checkpoint"])).expanduser().resolve()
            and derived_record.get("checkpoint_sha256") == build_record.get("output_sha256")
        ):
            raise RuntimeError(f"Derived inventory/build mismatch for {checkpoint_id}")

    h0_provenance: dict[str, Any] = {}
    for checkpoint_id, build_record in build_records.items():
        path = require_file(h0_root / f"{checkpoint_id}.json", f"H0 report {checkpoint_id}")
        report = p4.json_load(path)
        expected_sha = build_record["output_sha256"]
        checks = {
            "passed": report.get("passed") is True,
            "before_sha": report.get("checkpoint_sha256_before") == expected_sha,
            "after_sha": report.get("checkpoint_sha256_after") == expected_sha,
            "path": Path(str(report.get("checkpoint", ""))).expanduser().resolve()
            == Path(str(build_record["output_checkpoint"])).expanduser().resolve(),
        }
        if not all(checks.values()):
            raise RuntimeError(f"H0 provenance failed for {checkpoint_id}: {checks}")
        h0_provenance[checkpoint_id] = {
            "path": str(path),
            "sha256": p4.sha256(path),
            "checks": checks,
        }

    teacher_checks = {
        "kind": current_teacher.get("kind") == "p0_3_teacher_fixed_semantic_cache",
        "status": current_teacher.get("status") == "PASS",
        "teacher_sha": current_teacher.get("teacher_checkpoint_sha256")
        == retained_teacher.get("teacher_checkpoint_sha256"),
        "subset_hash": current_teacher.get("subset", {}).get("selected_image_ids_sha256")
        == retained_teacher.get("subset", {}).get("selected_image_ids_sha256"),
        "subset_size": current_teacher.get("subset", {}).get("size")
        == retained_teacher.get("subset", {}).get("size")
        == 2000,
        "gt_free": current_teacher.get("subset", {}).get("uses_ground_truth") is False
        and retained_teacher.get("subset", {}).get("uses_ground_truth") is False,
        "all_ann_sha": current_teacher.get("all_ann_sha256")
        == retained_teacher.get("all_ann_sha256")
        == inputs["inventory"].get("all_ann_sha256"),
        "category_ids": current_teacher.get("category_ids")
        == retained_teacher.get("category_ids")
        == inputs["inventory"].get("category_ids"),
        "top_k": current_teacher.get("selection", {}).get("top_k")
        == retained_teacher.get("selection", {}).get("top_k")
        == 300,
    }
    if not all(teacher_checks.values()):
        raise RuntimeError(f"Current/retained teacher identity failed: {teacher_checks}")
    return {
        "build_manifest": {
            "path": str(build_manifest_path),
            "sha256": build_sha,
            "checks": build_checks,
        },
        "drift_inventory": {
            "path": str(drift_inventory_path),
            "sha256": derived_sha,
            "checks": derived_checks,
        },
        "current_teacher_manifest": {
            "path": str(current_teacher_path),
            "sha256": current_teacher_sha,
            "checks": teacher_checks,
        },
        "h0": h0_provenance,
        "build_records": build_records,
        "derived_inventory_sha256": derived_sha,
        "current_teacher_sha256": current_teacher_sha,
    }


def discover_students(root: Path) -> dict[str, tuple[Path, Mapping[str, Any]]]:
    manifests: dict[str, tuple[Path, Mapping[str, Any]]] = {}
    for path in sorted(root.rglob("student.manifest.json")):
        payload = p4.json_load(path)
        checkpoint_id = str(payload.get("checkpoint_id", ""))
        if checkpoint_id in manifests:
            raise RuntimeError(f"Duplicate student manifest for {checkpoint_id}: {path}")
        manifests[checkpoint_id] = (path.resolve(), payload)
    if set(manifests) != set(INTERIOR):
        raise RuntimeError(
            f"Student IDs must be exactly {sorted(INTERIOR)}, got {sorted(manifests)}"
        )
    return manifests


def per_image_path(manifest_path: Path, manifest: Mapping[str, Any]) -> Path:
    raw = Path(str(manifest.get("outputs", {}).get("per_image", ""))).expanduser()
    candidates = [raw, manifest_path.parent / raw.name]
    for candidate in candidates:
        if candidate.is_file():
            expected = manifest.get("outputs", {}).get("per_image_sha256")
            if p4.sha256(candidate) != expected:
                raise RuntimeError(f"Per-image drift SHA mismatch: {candidate}")
            return candidate
    raise FileNotFoundError(f"Per-image drift file is missing for {manifest_path}")


def bootstrap_plan(image_count: int, replicates: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, image_count, size=(replicates, image_count), dtype=np.int32)


def bootstrap_ci(values: np.ndarray, plan: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) != plan.shape[1] or not np.isfinite(values).all():
        raise ValueError("Invalid per-image vector for paired bootstrap")
    means = np.empty(plan.shape[0], dtype=np.float64)
    for start in range(0, len(means), 128):
        stop = min(start + 128, len(means))
        means[start:stop] = values[plan[start:stop]].mean(axis=1)
    return {
        "point": float(values.mean()),
        "ci_low": float(np.quantile(means, 0.025)),
        "ci_high": float(np.quantile(means, 0.975)),
    }


def load_student_drift(
    manifest_path: Path,
    manifest: Mapping[str, Any],
    *,
    expected_id: str,
    inputs: Mapping[str, Any],
    plan: np.ndarray,
) -> tuple[dict[int, dict[str, float]], dict[str, Any]]:
    teacher = inputs["teacher"]
    wise = inputs["wise_provenance"]
    build_record = wise["build_records"][expected_id]
    expected_path, _alpha = INTERIOR[expected_id]
    checks = {
        "kind": manifest.get("kind") == "p0_3_student_prompt_feature_drift",
        "status": manifest.get("status") == "PASS",
        "checkpoint_id": manifest.get("checkpoint_id") == expected_id,
        "image_count": int(manifest.get("image_count", 0)) == 2000,
        "image_ids": manifest.get("image_ids_sha256")
        == teacher.get("subset", {}).get("selected_image_ids_sha256"),
        "teacher_checkpoint": manifest.get("teacher_checkpoint_sha256")
        == teacher.get("teacher_checkpoint_sha256"),
        "derived_inventory": manifest.get("inventory_sha256")
        == wise.get("derived_inventory_sha256"),
        "current_teacher_manifest": manifest.get("teacher_manifest_sha256")
        == wise.get("current_teacher_sha256"),
        "build_checkpoint_sha": manifest.get("checkpoint_sha256")
        == build_record.get("output_sha256"),
        "build_checkpoint_path": Path(str(manifest.get("checkpoint_path", ""))).expanduser().resolve()
        == Path(str(build_record.get("output_checkpoint", ""))).expanduser().resolve(),
        "k_values": tuple(map(int, manifest.get("k_values", []))) == K_VALUES,
        "scale_layout": bool(
            manifest.get("feature_qc", {}).get("student_scale_layout_matches_teacher")
        ),
        "learned_read_only": manifest.get("read_only_qc", {}).get("learned_state_sha256_before")
        == manifest.get("read_only_qc", {}).get("learned_state_sha256_after"),
        "checkpoint_read_only": manifest.get("read_only_qc", {}).get("checkpoint_sha256_before")
        == manifest.get("read_only_qc", {}).get("checkpoint_sha256_after"),
        "checkpoint_sha_consistent": manifest.get("checkpoint_sha256")
        == manifest.get("read_only_qc", {}).get("checkpoint_sha256_before"),
        "path_prefix": expected_id.startswith(f"{expected_path}_"),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Student provenance failed for {expected_id}: {checks}")
    summary_by_k = {
        int(row["k"]): row
        for row in manifest.get("summaries", [])
        if row.get("scope") == "overall"
    }
    if set(summary_by_k) != set(K_VALUES):
        raise RuntimeError(f"Student overall K rows are incomplete for {expected_id}")

    expected_ids = [int(item["id"]) for item in teacher["subset"]["selected_images"]]
    values: dict[int, dict[int, float]] = {k: {} for k in K_VALUES}
    drift_path = per_image_path(manifest_path, manifest)
    with gzip.open(drift_path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            k = int(row["k"])
            image_id = int(row["image_id"])
            if k not in values or image_id in values[k]:
                raise RuntimeError(f"Unexpected/duplicate per-image row: {expected_id}, K={k}, image={image_id}")
            values[k][image_id] = fnum(row["overall_mean"], "overall_mean")
    result: dict[int, dict[str, float]] = {}
    expected_set = set(expected_ids)
    for k in K_VALUES:
        if set(values[k]) != expected_set:
            raise RuntimeError(f"Per-image cohort mismatch for {expected_id}, K={k}")
        ordered = np.asarray([values[k][image_id] for image_id in expected_ids], dtype=np.float64)
        result[k] = bootstrap_ci(ordered, plan)
        summary_point = fnum(summary_by_k[k]["drift_mean"], "summary drift_mean")
        if not math.isclose(result[k]["point"], summary_point, rel_tol=0.0, abs_tol=5e-10):
            raise RuntimeError(
                f"Per-image/summary drift mismatch for {expected_id}, K={k}: "
                f"{result[k]['point']} vs {summary_point}"
            )
    provenance = {
        "manifest": str(manifest_path),
        "manifest_sha256": p4.sha256(manifest_path),
        "checkpoint_sha256": manifest.get("checkpoint_sha256"),
        "per_image": str(drift_path),
        "per_image_sha256": p4.sha256(drift_path),
        "checks": checks,
    }
    return result, provenance


def point_row(
    *,
    path: str,
    alpha: float,
    point_id: str,
    source: str,
    checkpoint_sha: str,
    base: float,
    novel: float,
    all_ap: float,
    drift: Mapping[int, Mapping[str, float]],
    teacher_base: float,
    teacher_novel: float,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "path": path,
        "alpha": alpha,
        "point_id": point_id,
        "source": source,
        "checkpoint_sha256": checkpoint_sha,
        "base_ap50": base,
        "novel_ap50": novel,
        "all_ap50": all_ap,
        "h_ap50": harmonic(base, novel),
        "base_adaptation": base - teacher_base,
        "novel_forgetting": teacher_novel - novel,
    }
    for k in K_VALUES:
        row[f"drift_k{k}"] = drift[k]["point"]
        row[f"drift_k{k}_ci_low"] = drift[k]["ci_low"]
        row[f"drift_k{k}_ci_high"] = drift[k]["ci_high"]
    return row


def build_points(
    inputs: Mapping[str, Any],
    reports: Mapping[str, Path],
    students: Mapping[str, tuple[Path, Mapping[str, Any]]],
    *,
    seed: int,
    bootstrap_replicates: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    teacher = inputs["teacher"]
    inventory = inputs["inventory"]
    teacher_base = float(inputs["teacher_base"])
    teacher_novel = float(inputs["teacher_novel"])
    plan = bootstrap_plan(2000, bootstrap_replicates, seed)
    points: list[dict[str, Any]] = []
    provenance: dict[str, Any] = {"interior": {}, "endpoints_reused": {}}

    for path in PATHS:
        zero_drift = {k: {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0} for k in K_VALUES}
        points.append(
            point_row(
                path=path,
                alpha=0.0,
                point_id=f"{path}_a000",
                source="REUSED_ZERO_SHOT",
                checkpoint_sha=inventory["teacher_checkpoint_sha256"],
                base=teacher_base,
                novel=teacher_novel,
                all_ap=fnum(
                    inputs["p3_summary"]["zero_shot_formal_reference"]["report"]["metrics"]["All"].get("AP50")
                    if isinstance(inputs["p3_summary"]["zero_shot_formal_reference"]["report"]["metrics"]["All"], dict)
                    else p4.ap50(inputs["p3_summary"]["zero_shot_formal_reference"]["report"]["metrics"]["All"]),
                    "zero-shot All AP50",
                ),
                drift=zero_drift,
                teacher_base=teacher_base,
                teacher_novel=teacher_novel,
            )
        )

        endpoint_id = ENDPOINT_IDS[path]
        p4_row = inputs["p4_by_id"][endpoint_id]
        p3_row = inputs["p3_by_id"][endpoint_id]
        endpoint_drift = {
            k: dict(inputs["p3_bootstrap"][(endpoint_id, k)]) for k in K_VALUES
        }
        for k in K_VALUES:
            reported = fnum(p3_row[f"drift_top{k}"], f"{endpoint_id} drift_top{k}")
            if not math.isclose(reported, endpoint_drift[k]["point"], rel_tol=0.0, abs_tol=5e-10):
                raise RuntimeError(f"P0-3 endpoint drift mismatch for {endpoint_id}, K={k}")
        points.append(
            point_row(
                path=path,
                alpha=1.0,
                point_id=f"{path}_a100",
                source=f"REUSED_{endpoint_id}",
                checkpoint_sha=p4_row["checkpoint_sha256"],
                base=fnum(p4_row["base_ap50"], "endpoint Base AP50"),
                novel=fnum(p4_row["novel_ap50"], "endpoint Novel AP50"),
                all_ap=fnum(p4_row["all_ap50"], "endpoint All AP50"),
                drift=endpoint_drift,
                teacher_base=teacher_base,
                teacher_novel=teacher_novel,
            )
        )
        provenance["endpoints_reused"][path] = {
            "zero_shot_checkpoint_sha256": inventory["teacher_checkpoint_sha256"],
            "endpoint_id": endpoint_id,
            "endpoint_checkpoint_sha256": p4_row["checkpoint_sha256"],
        }

    for checkpoint_id, (path, alpha) in INTERIOR.items():
        manifest_path, manifest = students[checkpoint_id]
        drift, student_provenance = load_student_drift(
            manifest_path,
            manifest,
            expected_id=checkpoint_id,
            inputs=inputs,
            plan=plan,
        )
        checkpoint_sha = str(manifest.get("checkpoint_sha256", ""))
        if checkpoint_sha != inputs["wise_provenance"]["build_records"][checkpoint_id].get(
            "output_sha256"
        ):
            raise RuntimeError(f"Student/build checkpoint SHA mismatch for {checkpoint_id}")
        formal_provenance, metrics = p4.validate_formal_report(
            reports[checkpoint_id],
            expected_checkpoint_sha=checkpoint_sha,
            expected_all_ann_sha=inventory["all_ann_sha256"],
            expected_category_ids=inventory["category_ids"],
            require_predictions=True,
        )
        points.append(
            point_row(
                path=path,
                alpha=alpha,
                point_id=checkpoint_id,
                source="NEW_INTERPOLATION",
                checkpoint_sha=checkpoint_sha,
                base=p4.ap50(metrics["Base"]),
                novel=p4.ap50(metrics["Novel"]),
                all_ap=p4.ap50(metrics["All"]),
                drift=drift,
                teacher_base=teacher_base,
                teacher_novel=teacher_novel,
            )
        )
        provenance["interior"][checkpoint_id] = {
            "path": path,
            "alpha": alpha,
            "student": student_provenance,
            "formal_report": formal_provenance,
        }
    points.sort(key=lambda row: (PATHS.index(str(row["path"])), float(row["alpha"])))
    for path in PATHS:
        observed = [float(row["alpha"]) for row in points if row["path"] == path]
        if tuple(observed) != ALPHAS:
            raise RuntimeError(f"WiSE alpha grid mismatch for {path}: {observed}")
    return points, provenance


def add_adjacent_and_retention(points: list[dict[str, Any]]) -> None:
    for path in PATHS:
        path_points = sorted(
            (row for row in points if row["path"] == path), key=lambda row: row["alpha"]
        )
        endpoint = path_points[-1]
        endpoint_a = float(endpoint["base_adaptation"])
        endpoint_f = float(endpoint["novel_forgetting"])
        previous: Mapping[str, Any] | None = None
        for row in path_points:
            row["base_adaptation_retained_fraction"] = (
                float(row["base_adaptation"]) / endpoint_a if endpoint_a > 0 else math.nan
            )
            row["endpoint_forgetting_reduction_fraction"] = (
                (endpoint_f - float(row["novel_forgetting"])) / endpoint_f
                if endpoint_f > 0
                else math.nan
            )
            if previous is None:
                row["delta_base_from_previous_alpha"] = math.nan
                row["delta_novel_forgetting_from_previous_alpha"] = math.nan
                for k in K_VALUES:
                    row[f"delta_drift_k{k}_from_previous_alpha"] = math.nan
            else:
                row["delta_base_from_previous_alpha"] = float(row["base_adaptation"]) - float(previous["base_adaptation"])
                row["delta_novel_forgetting_from_previous_alpha"] = float(row["novel_forgetting"]) - float(previous["novel_forgetting"])
                for k in K_VALUES:
                    row[f"delta_drift_k{k}_from_previous_alpha"] = float(row[f"drift_k{k}"]) - float(previous[f"drift_k{k}"])
            previous = row


def early_stop_candidates(inputs: Mapping[str, Any], path: str) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = [
        {
            "checkpoint_id": "zero_shot",
            "path": path,
            "step": -1,
            "base_ap50": float(inputs["teacher_base"]),
            "novel_ap50": float(inputs["teacher_novel"]),
            "base_adaptation": 0.0,
            **{f"drift_k{k}": 0.0 for k in K_VALUES},
        }
    ]
    trajectory = "central" if path == "central" else "iid"
    p3_by_id = inputs["p3_by_id"]
    for source in inputs["p4_rows"]:
        if source["trajectory"] != trajectory:
            continue
        checkpoint_id = source["checkpoint_id"]
        drift_source = p3_by_id[checkpoint_id]
        candidates.append(
            {
                "checkpoint_id": checkpoint_id,
                "path": path,
                "step": int(source["step"]),
                "base_ap50": fnum(source["base_ap50"], "early Base AP50"),
                "novel_ap50": fnum(source["novel_ap50"], "early Novel AP50"),
                "base_adaptation": fnum(source["base_adaptation"], "early Base adaptation"),
                **{
                    f"drift_k{k}": fnum(
                        drift_source[f"drift_top{k}"], f"early drift K{k}"
                    )
                    for k in K_VALUES
                },
            }
        )
    return candidates


def nondominated(candidates: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    result = []
    for row in candidates:
        dominated = any(
            other["checkpoint_id"] != row["checkpoint_id"]
            and float(other["base_ap50"]) >= float(row["base_ap50"])
            and float(other["novel_ap50"]) >= float(row["novel_ap50"])
            and (
                float(other["base_ap50"]) > float(row["base_ap50"])
                or float(other["novel_ap50"]) > float(row["novel_ap50"])
            )
            for other in candidates
        )
        if not dominated:
            result.append(row)
    return sorted(result, key=lambda row: float(row["base_ap50"]))


def pareto_analysis(
    points: list[dict[str, Any]], inputs: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    records: list[dict[str, Any]] = []
    frontiers: dict[str, list[dict[str, Any]]] = {}
    for path in PATHS:
        candidates = early_stop_candidates(inputs, path)
        frontiers[path] = [dict(row) for row in nondominated(candidates)]
        for point in [row for row in points if row["path"] == path]:
            equivalent_early_id = (
                "zero_shot"
                if math.isclose(float(point["alpha"]), 0.0, abs_tol=1e-12)
                else ENDPOINT_IDS[path]
                if math.isclose(float(point["alpha"]), 1.0, abs_tol=1e-12)
                else None
            )
            eligible_dominators = [
                row
                for row in candidates
                if row["checkpoint_id"] != equivalent_early_id
                if float(row["base_ap50"]) >= float(point["base_ap50"]) - PRIMARY_CALIPER
                and float(row["novel_ap50"]) >= float(point["novel_ap50"]) - NOVEL_MARGIN
            ]
            dominator = max(
                eligible_dominators,
                key=lambda row: (float(row["novel_ap50"]), float(row["base_ap50"])),
                default=None,
            )
            point["dominated_by_early_stop_tolerance"] = dominator is not None
            point["dominating_early_stop_id"] = (
                dominator["checkpoint_id"] if dominator is not None else ""
            )
            for caliper in CALIPERS:
                matched = [
                    row
                    for row in candidates
                    if abs(float(row["base_adaptation"]) - float(point["base_adaptation"]))
                    <= caliper + 1e-15
                ]
                match = min(
                    matched,
                    key=lambda row: (
                        -float(row["novel_ap50"]),
                        abs(float(row["base_adaptation"]) - float(point["base_adaptation"])),
                        str(row["checkpoint_id"]),
                    ),
                    default=None,
                )
                record: dict[str, Any] = {
                    "path": path,
                    "point_id": point["point_id"],
                    "alpha": point["alpha"],
                    "caliper": caliper,
                    "matched": match is not None,
                    "early_stop_id": match["checkpoint_id"] if match else "",
                    "early_stop_step": match["step"] if match else math.nan,
                    "adaptation_gap": (
                        abs(float(point["base_adaptation"]) - float(match["base_adaptation"]))
                        if match
                        else math.nan
                    ),
                    "delta_novel_wise_minus_early": (
                        float(point["novel_ap50"]) - float(match["novel_ap50"])
                        if match
                        else math.nan
                    ),
                    "dominated_by_early_stop_tolerance": point[
                        "dominated_by_early_stop_tolerance"
                    ],
                }
                for k in K_VALUES:
                    record[f"delta_drift_k{k}_early_minus_wise"] = (
                        float(match[f"drift_k{k}"]) - float(point[f"drift_k{k}"])
                        if match
                        else math.nan
                    )
                    record[f"practical_improvement_k{k}"] = bool(
                        match
                        and record["delta_novel_wise_minus_early"] >= NOVEL_MARGIN
                        and record[f"delta_drift_k{k}_early_minus_wise"] > 0.0
                        and not point["dominated_by_early_stop_tolerance"]
                    )
                records.append(record)
    return records, frontiers


def correlation_analysis(points: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in PATHS:
        subset = sorted(
            (row for row in points if row["path"] == path), key=lambda row: row["alpha"]
        )
        alpha = [float(row["alpha"]) for row in subset]
        forgetting = [float(row["novel_forgetting"]) for row in subset]
        for k in K_VALUES:
            drift = [float(row[f"drift_k{k}"]) for row in subset]
            drift_edges = np.diff(drift)
            forgetting_edges = np.diff(forgetting)
            rows.append(
                {
                    "path": path,
                    "k": k,
                    "n": len(subset),
                    "pearson_alpha_drift": p4.pearson(alpha, drift),
                    "spearman_alpha_drift": p4.spearman(alpha, drift),
                    "pearson_alpha_forgetting": p4.pearson(alpha, forgetting),
                    "spearman_alpha_forgetting": p4.spearman(alpha, forgetting),
                    "pearson_drift_forgetting": p4.pearson(drift, forgetting),
                    "spearman_drift_forgetting": p4.spearman(drift, forgetting),
                    "alpha_drift_increasing_edges": int((drift_edges > 0.0).sum()),
                    "drift_forgetting_same_direction_edges": int(
                        ((drift_edges * forgetting_edges) > 0.0).sum()
                    ),
                    "edge_count": len(drift_edges),
                    "descriptive_only": True,
                }
            )
    return rows


def decide(
    points: Sequence[Mapping[str, Any]],
    correlations: Sequence[Mapping[str, Any]],
    matches: Sequence[Mapping[str, Any]],
) -> tuple[str, dict[str, Any]]:
    per_path = []
    for path in PATHS:
        stats = [row for row in correlations if row["path"] == path]
        direction_pass = all(
            float(row["spearman_alpha_drift"]) >= RHO_TARGET
            and float(row["spearman_alpha_forgetting"]) >= RHO_TARGET
            and float(row["spearman_drift_forgetting"]) >= RHO_TARGET
            and int(row["alpha_drift_increasing_edges"]) >= EDGE_TARGET
            and int(row["drift_forgetting_same_direction_edges"]) >= EDGE_TARGET
            for row in stats
        )
        interior = [
            row
            for row in points
            if row["path"] == path and float(row["alpha"]) in {0.25, 0.5, 0.75}
        ]
        retention_candidates = [
            row
            for row in interior
            if float(row["base_adaptation_retained_fraction"]) >= BASE_RETENTION_TARGET
            and float(row["endpoint_forgetting_reduction_fraction"])
            >= FORGETTING_REDUCTION_TARGET
        ]
        matched_candidates = []
        for point in interior:
            match = next(
                row
                for row in matches
                if row["point_id"] == point["point_id"]
                and math.isclose(float(row["caliper"]), PRIMARY_CALIPER)
            )
            if all(bool(match[f"practical_improvement_k{k}"]) for k in K_VALUES):
                matched_candidates.append(point)
        per_path.append(
            {
                "path": path,
                "direction_pass": direction_pass,
                "retention_target_pass": bool(retention_candidates),
                "retention_candidate_ids": [row["point_id"] for row in retention_candidates],
                "matched_pareto_pass": bool(matched_candidates),
                "matched_pareto_candidate_ids": [row["point_id"] for row in matched_candidates],
                "all_interior_dominated": all(
                    bool(row["dominated_by_early_stop_tolerance"]) for row in interior
                ),
            }
        )
    go = all(
        row["direction_pass"]
        and row["retention_target_pass"]
        and row["matched_pareto_pass"]
        for row in per_path
    )
    direction_all = all(row["direction_pass"] for row in per_path)
    pareto_any = any(row["matched_pareto_pass"] for row in per_path)
    all_dominated = all(row["all_interior_dominated"] for row in per_path)
    if go:
        decision = "GO_SEMANTIC_RETENTION"
        interpretation = (
            "Both fixed-endpoint interpolation paths show a consistent drift-retention pattern "
            "and contain an interior point that improves the matched-Base early-stopping frontier."
        )
    elif direction_all and (all_dominated or not pareto_any):
        decision = "PIVOT_EARLY_STOP"
        interpretation = (
            "WiSE follows the expected trade-off but does not improve on ordinary early stopping "
            "at matched Base adaptation; do not launch an expensive semantic controller."
        )
    elif not any(row["direction_pass"] for row in per_path):
        decision = "STOP_SEMANTIC_DRIFT"
        interpretation = (
            "Changing interpolation strength does not produce a stable drift-forgetting ordering "
            "across K/path; semantic drift is not supported as the primary intervention target."
        )
    else:
        decision = "INCONCLUSIVE"
        interpretation = (
            "The two endpoint paths or matched-Base comparisons disagree; no expensive controller "
            "should be trained from this single-seed screen."
        )
    return decision, {
        "decision": decision,
        "interpretation": interpretation,
        "per_path": per_path,
        "thresholds": {
            "rho": RHO_TARGET,
            "required_concordant_edges_of_four": EDGE_TARGET,
            "base_adaptation_retained_fraction": BASE_RETENTION_TARGET,
            "endpoint_forgetting_reduction_fraction": FORGETTING_REDUCTION_TARGET,
            "primary_base_caliper": PRIMARY_CALIPER,
            "novel_ap50_practical_margin": NOVEL_MARGIN,
        },
        "claim_boundary": "single-seed descriptive mechanism/intervention screening; not causal proof",
    }


def make_plot(
    output: Path,
    points: Sequence[Mapping[str, Any]],
    frontiers: Mapping[str, Sequence[Mapping[str, Any]]],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"central": "#4c78a8", "iid": "#f58518"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    ax = axes[0, 0]
    for path in PATHS:
        candidates = early = frontiers[path]
        ax.plot(
            [float(row["base_ap50"]) for row in candidates],
            [float(row["novel_ap50"]) for row in candidates],
            "--",
            color=colors[path],
            alpha=0.45,
            label=f"{path} early-stop frontier",
        )
        subset = sorted((row for row in points if row["path"] == path), key=lambda row: row["alpha"])
        ax.plot(
            [row["base_ap50"] for row in subset],
            [row["novel_ap50"] for row in subset],
            "o-",
            color=colors[path],
            linewidth=2,
            label=f"{path} WiSE",
        )
        for row in subset:
            ax.annotate(f"{row['alpha']:.2g}", (row["base_ap50"], row["novel_ap50"]), fontsize=8)
    ax.set_xlabel("Base AP50")
    ax.set_ylabel("Novel AP50")
    ax.set_title("WiSE vs early-stopping Pareto frontier")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[0, 1]
    for path in PATHS:
        subset = sorted((row for row in points if row["path"] == path), key=lambda row: row["alpha"])
        ax.plot([row["alpha"] for row in subset], [row["drift_k300"] for row in subset], "o-", color=colors[path], label=path)
    ax.set_xlabel("alpha")
    ax.set_ylabel("Prompt-aligned drift (K=300)")
    ax.set_title("Fixed-endpoint interpolation drift")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)

    ax = axes[1, 0]
    for path in PATHS:
        subset = sorted((row for row in points if row["path"] == path), key=lambda row: row["alpha"])
        ax.plot([row["alpha"] for row in subset], [row["base_ap50"] for row in subset], "o-", color=colors[path], label=f"{path} Base")
        ax.plot([row["alpha"] for row in subset], [row["novel_ap50"] for row in subset], "s--", color=colors[path], alpha=0.7, label=f"{path} Novel")
    ax.set_xlabel("alpha")
    ax.set_ylabel("AP50")
    ax.set_title("Adaptation-retention trade-off")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 1]
    for path in PATHS:
        subset = sorted((row for row in points if row["path"] == path), key=lambda row: row["alpha"])
        ax.plot([row["drift_k300"] for row in subset], [row["novel_forgetting"] for row in subset], "o-", color=colors[path], label=path)
        for row in subset:
            ax.annotate(f"{row['alpha']:.2g}", (row["drift_k300"], row["novel_forgetting"]), fontsize=8)
    ax.set_xlabel("Prompt-aligned drift (K=300)")
    ax.set_ylabel("Novel forgetting (AP50)")
    ax.set_title("Drift-retention diagnostic")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.suptitle("P0-5 WiSE-FT preregistered diagnostic (single seed; non-causal)", fontsize=14)
    fig.tight_layout()
    fig.savefig(output / "p0_5_wise_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fmt(value: Any, digits: int = 4) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{number:.{digits}f}" if math.isfinite(number) else "—"


def markdown(
    decision: str,
    details: Mapping[str, Any],
    points: Sequence[Mapping[str, Any]],
    correlations: Sequence[Mapping[str, Any]],
) -> str:
    lines = [
        "# P0-5 WiSE-FT Diagnostic",
        "",
        f"## 判定：{decision}",
        "",
        str(details["interpretation"]),
        "",
        "本階段固定 Central-final 與 FL-IID-r12 endpoint，只改變權重插值 alpha；結果是單一 seed 的描述性 intervention screening，不是因果證明。",
        "",
        "## WiSE points",
        "",
        "| Path | alpha | Base AP50 | Novel AP50 | H-AP50 | Base adaptation | Novel forgetting | Drift K300 | ES dominated |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in points:
        lines.append(
            f"| {row['path']} | {row['alpha']:.2f} | {fmt(row['base_ap50'])} | {fmt(row['novel_ap50'])} | "
            f"{fmt(row['h_ap50'])} | {fmt(row['base_adaptation'])} | {fmt(row['novel_forgetting'])} | "
            f"{fmt(row['drift_k300'])} | {'YES' if row['dominated_by_early_stop_tolerance'] else 'NO'} |"
        )
    lines.extend(
        [
            "",
            "## Interpolation association",
            "",
            "| Path | K | rho(alpha, drift) | rho(alpha, forgetting) | rho(drift, forgetting) | drift edges | joint edges |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in correlations:
        lines.append(
            f"| {row['path']} | {row['k']} | {fmt(row['spearman_alpha_drift'])} | "
            f"{fmt(row['spearman_alpha_forgetting'])} | {fmt(row['spearman_drift_forgetting'])} | "
            f"{row['alpha_drift_increasing_edges']}/4 | "
            f"{row['drift_forgetting_same_direction_edges']}/4 |"
        )
    lines.extend(
        [
            "",
            "## Gate boundary",
            "",
            "- GO additionally requires an interior point on both paths that retains at least 80% endpoint Base adaptation, reduces endpoint forgetting by at least 30%, and improves Novel AP50 by at least 0.005 over early stopping at matched Base adaptation (caliper 0.002) with lower drift.",
            "- A WiSE point that merely moves toward zero-shot but is dominated by an existing early checkpoint is not a successful semantic-retention intervention.",
            "- Alpha was fixed before evaluation; Novel AP50 was not used to add or retune interpolation points.",
            "",
            "Generated figure: `p0_5_wise_curves.png`",
            "",
        ]
    )
    return "\n".join(lines)


def upload_wandb(
    args: argparse.Namespace,
    output: Path,
    summary: Mapping[str, Any],
    points: Sequence[Mapping[str, Any]],
    correlations: Sequence[Mapping[str, Any]],
    matches: Sequence[Mapping[str, Any]],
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
                "stage": "P0-5",
                "seed": args.seed,
                "alphas": list(ALPHAS),
                "paths": list(PATHS),
                "base_calipers": list(CALIPERS),
                "primary_caliper": PRIMARY_CALIPER,
                "novel_margin": NOVEL_MARGIN,
                "single_training_seed": True,
                "causal_claim": False,
            },
        )
        run.define_metric("p0_5/alpha")
        for path_name in PATHS:
            run.define_metric(f"p0_5/{path_name}/*", step_metric="p0_5/alpha")
        point_columns = [
            "path", "alpha", "point_id", "base_ap50", "novel_ap50", "all_ap50", "h_ap50",
            "base_adaptation", "novel_forgetting", "drift_k50", "drift_k100", "drift_k300",
            "dominated_by_early_stop_tolerance",
        ]
        point_table = wandb.Table(columns=point_columns)
        for row in points:
            point_table.add_data(*(row[column] for column in point_columns))
        correlation_columns = list(correlations[0].keys())
        correlation_table = wandb.Table(columns=correlation_columns)
        for row in correlations:
            correlation_table.add_data(*(row[column] for column in correlation_columns))
        match_columns = list(matches[0].keys())
        match_table = wandb.Table(columns=match_columns)
        for row in matches:
            match_table.add_data(*(row[column] for column in match_columns))
        # One shared W&B history step per preregistered alpha keeps both paths
        # aligned and produces directly comparable Central/IID curves.
        for alpha in ALPHAS:
            payload: dict[str, Any] = {"p0_5/alpha": alpha}
            for path_name in PATHS:
                row = next(
                    item
                    for item in points
                    if item["path"] == path_name
                    and math.isclose(float(item["alpha"]), alpha, abs_tol=1e-12)
                )
                prefix = f"p0_5/{path_name}"
                payload.update(
                    {
                        f"{prefix}/base_ap50": row["base_ap50"],
                        f"{prefix}/novel_ap50": row["novel_ap50"],
                        f"{prefix}/h_ap50": row["h_ap50"],
                        f"{prefix}/base_adaptation": row["base_adaptation"],
                        f"{prefix}/novel_forgetting": row["novel_forgetting"],
                        f"{prefix}/drift_k50": row["drift_k50"],
                        f"{prefix}/drift_k100": row["drift_k100"],
                        f"{prefix}/drift_k300": row["drift_k300"],
                    }
                )
            run.log(payload)
        run.log(
            {
                "p0_5/wise_points": point_table,
                "p0_5/correlations": correlation_table,
                "p0_5/pareto_matches": match_table,
                "p0_5/wise_curves": wandb.Image(str(output / "p0_5_wise_curves.png")),
            }
        )
        artifact = wandb.Artifact(args.wandb_run_name, type="p0-5-wise-diagnostic")
        for path in sorted(output.iterdir()):
            if path.is_file():
                artifact.add_file(str(path), name=path.name)
        run.log_artifact(artifact)
        run.summary["decision"] = summary["decision"]
        run.summary["single_training_seed"] = True
        run.summary["causal_claim"] = False
        run.finish()
    except Exception as exc:
        p4.atomic_json({"wandb_error": repr(exc)}, output / "wandb_upload_error.json")
        if args.wandb_required:
            raise
        print(f"WARNING: W&B upload failed: {exc}", file=sys.stderr)


def command_report(args: argparse.Namespace) -> int:
    if args.bootstrap_replicates < 100:
        raise ValueError("At least 100 image-bootstrap replicates are required")
    if tuple(sorted(set(args.base_calipers))) != CALIPERS:
        raise ValueError("Formal P0-5 requires --base-calipers 0.001 0.002 0.005")
    p0_4_root = Path(args.p0_4_root).expanduser().resolve()
    p0_3_root = Path(args.p0_3_root).expanduser().resolve()
    student_root = Path(args.student_root).expanduser().resolve()
    if not p0_4_root.is_dir() or not p0_3_root.is_dir() or not student_root.is_dir():
        raise FileNotFoundError("P0-3/P0-4/student root is missing")
    output = Path(args.output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite P0-5 output: {output}")
    started = time.time()
    inputs = load_p0_inputs(p0_4_root, p0_3_root)
    wise_provenance = validate_interpolation_provenance(
        build_manifest_path=Path(args.build_manifest).expanduser().resolve(),
        drift_inventory_path=Path(args.drift_inventory).expanduser().resolve(),
        h0_root=Path(args.h0_root).expanduser().resolve(),
        current_teacher_path=Path(args.current_teacher_manifest).expanduser().resolve(),
        inputs=inputs,
    )
    inputs["wise_provenance"] = wise_provenance
    reports = parse_reports(args.interior_report)
    students = discover_students(student_root)
    points, provenance = build_points(
        inputs,
        reports,
        students,
        seed=args.seed,
        bootstrap_replicates=args.bootstrap_replicates,
    )
    add_adjacent_and_retention(points)
    matches, frontiers = pareto_analysis(points, inputs)
    correlations = correlation_analysis(points)
    decision, details = decide(points, correlations, matches)

    output.mkdir(parents=True, exist_ok=False)
    p4.write_csv(output / "p0_5_wise_points.csv", points)
    p4.write_csv(output / "p0_5_correlations.csv", correlations)
    p4.write_csv(output / "p0_5_pareto_matches.csv", matches)
    frontier_rows = [
        {**row, "frontier_path": path}
        for path, rows in frontiers.items()
        for row in rows
    ]
    p4.write_csv(output / "p0_5_early_stop_frontiers.csv", frontier_rows)
    make_plot(output, points, frontiers)
    script_path = Path(__file__).resolve()
    summary = {
        "schema_version": SCHEMA_VERSION,
        "kind": "p0_5_wise_ft_diagnostic",
        "status": "PASS",
        "decision": decision,
        "created_unix": time.time(),
        "elapsed_seconds_before_wandb": time.time() - started,
        "analysis_code": {"path": str(script_path), "sha256": p4.sha256(script_path)},
        "design": {
            "paths": list(PATHS),
            "alphas": list(ALPHAS),
            "new_interior_evaluations": 6,
            "reused_endpoints": 4,
            "k_values": list(K_VALUES),
            "bootstrap_replicates": args.bootstrap_replicates,
            "bootstrap_seed": args.seed,
            "base_calipers": list(CALIPERS),
            "early_stop_comparator": "same-path saved checkpoints plus zero-shot",
            "alpha_selected_before_metrics": True,
            "single_training_seed": True,
            "causal_claim_permitted": False,
        },
        "p0_4_decision": inputs["p4_summary"].get("decision"),
        "decision_details": details,
        "provenance": {
            "p0_4_summary": {"path": str(inputs["p4_summary_path"]), "sha256": p4.sha256(inputs["p4_summary_path"])},
            "p0_4_checkpoint_table": {"path": str(inputs["p4_table_path"]), "sha256": p4.sha256(inputs["p4_table_path"])},
            "p0_3_summary": {"path": str(inputs["p3_summary_path"]), "sha256": p4.sha256(inputs["p3_summary_path"])},
            "p0_3_checkpoint_table": {"path": str(inputs["p3_table_path"]), "sha256": p4.sha256(inputs["p3_table_path"])},
            "p0_3_teacher_manifest": {"path": str(inputs["teacher_path"]), "sha256": p4.sha256(inputs["teacher_path"])},
            "interpolation_identity": {
                key: value
                for key, value in wise_provenance.items()
                if key != "build_records"
            },
            **provenance,
        },
        "outputs": {
            "points": "p0_5_wise_points.csv",
            "correlations": "p0_5_correlations.csv",
            "pareto_matches": "p0_5_pareto_matches.csv",
            "early_stop_frontiers": "p0_5_early_stop_frontiers.csv",
            "figure": "p0_5_wise_curves.png",
            "report": "P0_5_WISE_FT_REPORT.md",
        },
        "next_stage": "P0-6 integrated GO/PIVOT/STOP decision",
        "limitations": [
            "One training seed; alpha points are not independent training replicates.",
            "Image bootstrap intervals measure evaluation-subset uncertainty only.",
            "WiSE interpolation is a fixed-endpoint intervention diagnostic, not causal proof.",
            "Novel AP50 is used for scientific analysis and was not used to add alpha points.",
        ],
    }
    p4.atomic_json(summary, output / "p0_5_summary.json")
    (output / "P0_5_WISE_FT_REPORT.md").write_text(
        markdown(decision, details, points, correlations), encoding="utf-8"
    )
    upload_wandb(args, output, summary, points, correlations, matches)
    print(
        json.dumps(
            {
                "status": "PASS",
                "decision": decision,
                "points": len(points),
                "new_evaluations": 6,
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
    report.add_argument("--p0-4-root", required=True)
    report.add_argument("--p0-3-root", required=True)
    report.add_argument("--student-root", required=True)
    report.add_argument("--build-manifest", required=True)
    report.add_argument("--drift-inventory", required=True)
    report.add_argument("--h0-root", required=True)
    report.add_argument("--current-teacher-manifest", required=True)
    report.add_argument(
        "--interior-report",
        action="append",
        required=True,
        help="ID|metrics.base_novel_all.json; repeat exactly six times",
    )
    report.add_argument("--output-dir", required=True)
    report.add_argument("--seed", type=int, default=3407)
    report.add_argument("--bootstrap-replicates", type=int, default=2000)
    report.add_argument("--base-calipers", type=float, nargs="+", default=list(CALIPERS))
    report.add_argument("--wandb-project", default="ovod_p0_wise_ft_v1")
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
