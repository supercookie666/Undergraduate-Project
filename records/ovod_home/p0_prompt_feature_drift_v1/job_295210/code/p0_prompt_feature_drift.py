#!/usr/bin/env python3
"""Formal revised P0-3: prompt-aligned YOLOE representation drift.

This program measures a deliberately narrow quantity: at semantic locations
selected once by a frozen zero-shot teacher, it compares the student's visual
embedding immediately after ``head.cv4[level].norm`` and L2 normalization with
the teacher embedding at the same image, scale, and spatial position.

The program never trains, fuses, exports, or mutates a checkpoint.  It also
does not use Base/Novel ground-truth labels to choose images or locations.
Consequently its output is descriptive, single-seed mechanism-screening
evidence; an association between drift and AP is not evidence of causality.

Commands
--------
``audit`` (alias ``inventory``)
    Discover the pre-registered Central and FL checkpoint trajectories.
``teacher``
    Select a deterministic GT-free image subset, cache exact letterboxed input
    tensors, and cache the teacher's top semantic positions and embeddings.
``student``
    Measure 1-cosine drift at the teacher-fixed positions for one checkpoint.
``report``
    Validate and combine all checkpoint outputs, bootstrap images, plot the
    four trajectories, and optionally upload one compact W&B run.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import platform
import random
import re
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


SCHEMA_VERSION = 1
EXPECTED_CATEGORIES = 65
EXPECTED_SCALES = 3
EXPECTED_FEATURE_DIM = 512
CANONICAL_K = (50, 100, 300)

PER_IMAGE_FIELDS = (
    "checkpoint_id",
    "trajectory",
    "step",
    "image_id",
    "k",
    "overall_count",
    "overall_mean",
    "overall_median",
    "overall_p90",
    "teacher_activity_mean",
    "scale0_count",
    "scale0_mean",
    "scale0_median",
    "scale0_p90",
    "scale0_teacher_activity_mean",
    "scale1_count",
    "scale1_mean",
    "scale1_median",
    "scale1_p90",
    "scale1_teacher_activity_mean",
    "scale2_count",
    "scale2_mean",
    "scale2_median",
    "scale2_p90",
    "scale2_teacher_activity_mean",
)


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


def fnum(value: float) -> str:
    if not math.isfinite(float(value)):
        return "nan"
    return f"{float(value):.9g}"


def parse_k_values(raw: str) -> tuple[int, ...]:
    values = tuple(sorted({int(value.strip()) for value in raw.split(",") if value.strip()}))
    if not values or any(value <= 0 for value in values):
        raise ValueError("--k-values must contain positive comma-separated integers")
    return values


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def gzip_csv_writer(path: Path, fields: Sequence[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = gzip.open(path, "wt", encoding="utf-8", newline="", compresslevel=6)
    writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="raise")
    writer.writeheader()
    return handle, writer


def gzip_csv_rows(path: Path) -> Iterable[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def load_categories_and_images(all_ann: Path) -> dict[str, Any]:
    """Load categories and image records; annotations are deliberately ignored."""

    payload = json_load(all_ann)
    categories = sorted(payload.get("categories", []), key=lambda item: int(item["id"]))
    category_ids = [int(item["id"]) for item in categories]
    category_names = [str(item["name"]).strip() for item in categories]
    if (
        len(category_ids) != EXPECTED_CATEGORIES
        or len(set(category_ids)) != EXPECTED_CATEGORIES
        or len(set(category_names)) != EXPECTED_CATEGORIES
    ):
        raise ValueError("P0-3 requires exactly 65 unique ordered OV-COCO categories")
    images = sorted(payload.get("images", []), key=lambda item: int(item["id"]))
    image_ids = [int(item["id"]) for item in images]
    if not images or len(image_ids) != len(set(image_ids)):
        raise ValueError("All annotation JSON has no images or duplicate image IDs")
    return {
        "categories": categories,
        "category_ids": category_ids,
        "category_names": category_names,
        "images": images,
        "image_ids": image_ids,
        "all_ann_sha256": file_sha256(all_ann),
    }


def derive_split_ids(payload: Mapping[str, Any], all_ids: set[int]) -> list[int]:
    listed = {int(item["id"]) for item in payload.get("categories", []) if int(item["id"]) in all_ids}
    used = {
        int(item["category_id"])
        for item in payload.get("annotations", [])
        if int(item["category_id"]) in all_ids
    }
    selected = used if listed == all_ids and used and used != all_ids else listed
    return sorted(selected or used)


def validate_base_novel(all_def: Mapping[str, Any], base_ann: Path, novel_ann: Path) -> dict[str, Any]:
    all_ids = set(map(int, all_def["category_ids"]))
    base_ids = derive_split_ids(json_load(base_ann), all_ids)
    novel_ids = derive_split_ids(json_load(novel_ann), all_ids)
    if len(base_ids) != 48 or len(novel_ids) != 17:
        raise ValueError(f"Expected Base=48 and Novel=17, got {len(base_ids)} and {len(novel_ids)}")
    if set(base_ids) & set(novel_ids) or set(base_ids) | set(novel_ids) != all_ids:
        raise ValueError("Base and Novel category IDs do not partition All-65")
    return {
        "base_category_ids": base_ids,
        "novel_category_ids": novel_ids,
        "base_ann": str(base_ann),
        "base_ann_sha256": file_sha256(base_ann),
        "novel_ann": str(novel_ann),
        "novel_ann_sha256": file_sha256(novel_ann),
    }


def gt_free_hash_subset(images: Sequence[Mapping[str, Any]], size: int, seed: int) -> list[dict[str, Any]]:
    """Select images using only ``seed`` and image ID, never annotations/labels."""

    if size < 1 or size > len(images):
        raise ValueError(f"subset size {size} is outside 1..{len(images)}")

    def key(record: Mapping[str, Any]) -> tuple[bytes, int]:
        image_id = int(record["id"])
        digest = hashlib.sha256(f"p0-3:{seed}:{image_id}".encode("ascii")).digest()
        return digest, image_id

    selected = sorted(images, key=key)[:size]
    return [{"id": int(item["id"]), "file_name": str(item["file_name"])} for item in selected]


def resolve_image(images_dir: Path, file_name: str) -> Path:
    relative = Path(file_name)
    candidates = (images_dir / relative, images_dir / relative.name)
    found = list(dict.fromkeys(path.resolve() for path in candidates if path.is_file()))
    if len(found) != 1:
        raise FileNotFoundError(f"Expected exactly one image for {file_name!r}, found {found}")
    return found[0]


def path_sha_record(path: Path) -> dict[str, Any]:
    return {"path": str(path), "size_bytes": path.stat().st_size, "sha256": file_sha256(path)}


def python_source_tree_record(root: Path) -> dict[str, Any]:
    """Hash every Python source path and byte in the imported Ultralytics tree.

    A git commit alone is insufficient when the experiment checkout is dirty.
    This digest also covers modified and untracked ``.py`` files that can
    affect the runtime, without copying the full repository into the result.
    """

    root = root.resolve()
    files = sorted(path.resolve() for path in root.rglob("*.py") if path.is_file())
    if not files:
        raise FileNotFoundError(f"No Python sources found below {root}")
    digest = hashlib.sha256()
    total_bytes = 0
    for path in files:
        relative = path.relative_to(root).as_posix()
        payload = path.read_bytes()
        total_bytes += len(payload)
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(payload).digest())
    return {
        "root": str(root),
        "file_count": len(files),
        "total_bytes": total_bytes,
        "sha256": digest.hexdigest(),
        "scope": "relative path plus SHA256 of every *.py file, including dirty/untracked files",
    }


def parse_fl_run(raw: str) -> tuple[str, Path]:
    parts = raw.split("|", 1)
    if len(parts) != 2 or not parts[0].strip():
        raise ValueError("--fl-run must be LABEL|ROOT")
    return parts[0].strip(), Path(parts[1]).resolve()


def canonical_trajectory(label: str) -> str:
    normalized = label.strip().lower().replace("-", "_")
    mapping = {
        "fl_iid": "iid",
        "iid": "iid",
        "dirichlet_severe": "severe",
        "severe": "severe",
        "fl_severe": "severe",
        "owner_extreme": "extreme",
        "extreme": "extreme",
        "fl_extreme": "extreme",
    }
    if normalized not in mapping:
        raise ValueError(f"Unknown FL trajectory label {label!r}; expected IID, severe, or extreme")
    return mapping[normalized]


def unique_recursive(root: Path, names: Sequence[str], description: str) -> Path:
    candidates: list[Path] = []
    for name in names:
        candidates.extend(root.rglob(name))
    candidates = sorted({path.resolve() for path in candidates if path.is_file()})
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected one {description} below {root}, found {candidates}")
    return candidates[0]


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


def round_from_payload(payload: Any, path: Path) -> int | None:
    for key, value in nested_items(payload):
        leaf = key.rsplit(".", 1)[-1].lower()
        if leaf in {"round", "round_id", "round_idx", "round_index", "global_round"}:
            try:
                return int(value)
            except (TypeError, ValueError):
                pass
    match = re.search(r"round[_-]?(\d+)", path.name.lower())
    return int(match.group(1)) if match else None


def discover_round_manifests(root: Path) -> dict[int, tuple[Path, Mapping[str, Any]]]:
    discovered: dict[int, tuple[Path, Mapping[str, Any]]] = {}
    for path in sorted(root.rglob("*manifest*.json")):
        if not path.is_file() or path.stat().st_size > 10 * 1024 * 1024:
            continue
        try:
            payload = json_load(path)
        except Exception:
            continue
        round_id = round_from_payload(payload, path)
        if round_id is None:
            continue
        # Prefer a file explicitly named round_manifest if duplicates exist.
        old = discovered.get(round_id)
        score = int("round_manifest" in path.name.lower())
        old_score = int(old is not None and "round_manifest" in old[0].name.lower())
        if old is None or score > old_score:
            discovered[round_id] = (path.resolve(), payload)
    return discovered


def resolve_json_reference(raw: str, manifest_path: Path, root: Path) -> Path | None:
    candidate = Path(raw)
    choices = [candidate] if candidate.is_absolute() else [manifest_path.parent / candidate, root / candidate]
    for choice in choices:
        if choice.is_file() and choice.suffix.lower() == ".json":
            return choice.resolve()
    return None


def formal_report_from_round_manifest(
    payload: Mapping[str, Any], manifest_path: Path, root: Path
) -> Path | None:
    ranked: list[tuple[int, Path]] = []
    for key, value in nested_items(payload):
        if not isinstance(value, str) or not value.lower().endswith(".json"):
            continue
        candidate = resolve_json_reference(value, manifest_path, root)
        if candidate is None or candidate == manifest_path:
            continue
        lowered = key.lower()
        score = 0
        score += 4 if "formal" in lowered else 0
        score += 3 if "report" in lowered or "result" in lowered else 0
        score += 2 if "eval" in lowered else 0
        if score:
            ranked.append((score, candidate))
    if not ranked:
        return None
    ranked.sort(key=lambda item: (-item[0], str(item[1])))
    return ranked[0][1]


def formal_report_record(
    path: Path | None,
    checkpoint_sha: str,
    all_ann_sha: str,
    *,
    missing_allowed: bool = True,
    expected_report_sha: str | None = None,
) -> dict[str, Any]:
    if path is None:
        return {
            "status": "MISSING_ALLOWED" if missing_allowed else "MISSING_REQUIRED",
            "path": None,
            "metrics": None,
            "checks": {},
        }
    try:
        report = json_load(path)
        manifest = report.get("manifest", {})
        inference = manifest.get("inference", {})
        actual_report_sha = file_sha256(path)
        checks = {
            "checkpoint_sha": manifest.get("checkpoint_sha256") == checkpoint_sha,
            "annotation_sha": manifest.get("all_ann_sha256") == all_ann_sha,
            "all65": len(manifest.get("category_ids", [])) == 65,
            "validation_images_4836": len(manifest.get("image_ids", [])) == 4836,
            "all_evaluation_images_4836": report.get("evaluation", {})
            .get("All", {})
            .get("image_count")
            == 4836,
            "full_evaluation": report.get("partial_evaluation") is False,
            "single_prediction_set": bool(report.get("single_prediction_set")),
            "prompt_guard": bool(report.get("passed_prompt_guard")),
            "vocabulary_all65": inference.get("vocabulary") == "All-65",
            "imgsz_640": inference.get("imgsz") == 640,
            "conf_0001": inference.get("conf") == 0.001,
            "nms_iou_07": inference.get("iou") == 0.7,
            "max_det_300": inference.get("max_det") == 300,
            "unfused": inference.get("fuse") is False,
            "round_manifest_report_sha": expected_report_sha is None or actual_report_sha == expected_report_sha,
        }
        metrics = {
            split: report["evaluation"][split]["metrics"] for split in ("Base", "Novel", "All")
        }
        return {
            "status": "VALID" if all(checks.values()) else "INVALID",
            "path": str(path),
            "sha256": actual_report_sha,
            "metrics": metrics,
            "checks": checks,
        }
    except Exception as exc:
        return {"status": "INVALID", "path": str(path), "metrics": None, "checks": {}, "error": repr(exc)}


def resolve_manifest_path(raw: Any, manifest_path: Path, root: Path) -> Path | None:
    if not isinstance(raw, (str, os.PathLike)) or not str(raw).strip():
        return None
    candidate = Path(str(raw))
    choices = [candidate] if candidate.is_absolute() else [manifest_path.parent / candidate, root / candidate]
    for choice in choices:
        if choice.exists():
            return choice.resolve()
    return None


def validate_fl_round_manifest(
    manifest_path: Path,
    payload: Mapping[str, Any],
    root: Path,
    round_id: int,
    checkpoint: Path,
    checkpoint_sha: str,
    all_ann_sha: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    evaluation = payload.get("ovcoco_evaluation")
    if not isinstance(evaluation, Mapping):
        evaluation = {}
    resolved_checkpoint = resolve_manifest_path(payload.get("global_checkpoint"), manifest_path, root)
    report_path = resolve_manifest_path(evaluation.get("report_path"), manifest_path, root)
    condition = payload.get("condition")
    attempt = payload.get("attempt")
    checks = {
        "status_complete": str(payload.get("status", "")).lower() == "complete",
        "round_matches": int(payload.get("round", -1)) == round_id,
        "global_checkpoint_resolves": resolved_checkpoint is not None,
        "global_checkpoint_exact": resolved_checkpoint == checkpoint.resolve(),
        "global_checkpoint_sha": payload.get("global_checkpoint_sha256") == checkpoint_sha,
        "evaluation_checkpoint_sha": evaluation.get("checkpoint_sha256") == checkpoint_sha,
        "full_evaluation": evaluation.get("partial_evaluation") is False,
        "condition_recorded": condition is not None and str(condition).strip() != "",
        "attempt_recorded": attempt is not None and str(attempt).strip() != "",
        "report_path_resolves": report_path is not None and report_path.is_file(),
        "report_sha_recorded": isinstance(evaluation.get("report_sha256"), str)
        and len(str(evaluation.get("report_sha256"))) == 64,
    }
    report = formal_report_record(
        report_path if report_path and report_path.is_file() else None,
        checkpoint_sha,
        all_ann_sha,
        missing_allowed=False,
        expected_report_sha=str(evaluation.get("report_sha256")) if evaluation.get("report_sha256") else None,
    )
    status = "VALID" if all(checks.values()) and report["status"] == "VALID" else "INVALID"
    record = {
        "status": status,
        "path": str(manifest_path),
        "sha256": file_sha256(manifest_path),
        "condition": condition,
        "attempt": attempt,
        "checks": checks,
    }
    return record, report


def command_audit(args: argparse.Namespace) -> int:
    repo = Path(args.repo_root).resolve()
    teacher = Path(args.teacher_checkpoint).resolve()
    all_ann = Path(args.all_ann).resolve()
    base_ann = Path(args.base_ann).resolve()
    novel_ann = Path(args.novel_ann).resolve()
    for path, label in ((repo, "repo"), (teacher, "teacher checkpoint"), (all_ann, "All annotations")):
        if not path.exists():
            raise FileNotFoundError(f"Missing {label}: {path}")
    definition = load_categories_and_images(all_ann)
    splits = validate_base_novel(definition, base_ann, novel_ann)
    prompt_guard_path = Path(__file__).with_name("prompt_guard.py").resolve()
    repo_python_tree = python_source_tree_record(repo / "ultralytics")
    repo_git_status = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain=v1", "--untracked-files=all"],
        text=True,
    )

    central_root = Path(args.central_root).resolve()
    central_summary = central_root / "summary.json"
    if not central_summary.is_file():
        candidates = sorted(path.resolve() for path in central_root.rglob("summary.json") if path.is_file())
        central_summary = candidates[0] if len(candidates) == 1 else central_summary
    central_specs = (
        ("central_epoch0", 0, ("epoch0.pt",)),
        ("central_epoch3", 3, ("epoch3.pt",)),
        ("central_epoch6", 6, ("epoch6.pt",)),
        ("central_epoch9", 9, ("epoch9.pt",)),
        ("central_final", 12, ("last.pt",)),
    )
    checkpoints: list[dict[str, Any]] = []
    for checkpoint_id, step, names in central_specs:
        checkpoint = unique_recursive(central_root, names, checkpoint_id)
        digest = file_sha256(checkpoint)
        central_report_path = central_summary if checkpoint_id == "central_final" and central_summary.is_file() else None
        checkpoints.append(
            {
                "checkpoint_id": checkpoint_id,
                "trajectory": "central",
                "step": step,
                "checkpoint_path": str(checkpoint),
                "checkpoint_sha256": digest,
                "round_manifest": None,
                "formal_report": formal_report_record(
                    central_report_path,
                    digest,
                    definition["all_ann_sha256"],
                    missing_allowed=checkpoint_id != "central_final",
                ),
            }
        )

    seen_trajectories: set[str] = set()
    for raw in args.fl_run:
        source_label, root = parse_fl_run(raw)
        trajectory = canonical_trajectory(source_label)
        if trajectory in seen_trajectories:
            raise ValueError(f"Duplicate FL trajectory {trajectory}")
        seen_trajectories.add(trajectory)
        manifests = discover_round_manifests(root)
        for round_id in range(1, args.expected_fl_rounds + 1):
            checkpoint = unique_recursive(
                root,
                (f"global_round_{round_id:04d}.pt", f"global_round_{round_id}.pt"),
                f"{trajectory} round {round_id}",
            )
            digest = file_sha256(checkpoint)
            if round_id not in manifests:
                raise FileNotFoundError(f"Missing required canonical round manifest for {trajectory} round {round_id}")
            round_manifest_path, round_payload = manifests[round_id]
            round_manifest_record, report_record = validate_fl_round_manifest(
                round_manifest_path,
                round_payload,
                root,
                round_id,
                checkpoint,
                digest,
                definition["all_ann_sha256"],
            )
            checkpoints.append(
                {
                    "checkpoint_id": f"{trajectory}_r{round_id:02d}",
                    "trajectory": trajectory,
                    "step": round_id,
                    "checkpoint_path": str(checkpoint),
                    "checkpoint_sha256": digest,
                    "round_manifest": round_manifest_record,
                    "formal_report": report_record,
                }
            )

    if seen_trajectories != {"iid", "severe", "extreme"}:
        raise ValueError(f"Expected IID, severe, and extreme FL roots; found {sorted(seen_trajectories)}")
    ids = [item["checkpoint_id"] for item in checkpoints]
    expected_count = 5 + 3 * args.expected_fl_rounds
    if len(ids) != expected_count or len(ids) != len(set(ids)):
        raise RuntimeError(f"Checkpoint inventory is not the expected unique set of {expected_count}")
    invalid_reports = [
        item["checkpoint_id"]
        for item in checkpoints
        if item["formal_report"]["status"] in {"INVALID", "MISSING_REQUIRED"}
    ]
    invalid_round_manifests = [
        item["checkpoint_id"]
        for item in checkpoints
        if item["trajectory"] != "central" and item["round_manifest"]["status"] != "VALID"
    ]
    # A discovered canonical report that fails its own provenance checks is a
    # hard audit failure. Missing Central intermediate reports are expected.
    teacher_report_path = Path(args.teacher_report).resolve()
    teacher_report = formal_report_record(
        teacher_report_path,
        file_sha256(teacher),
        definition["all_ann_sha256"],
        missing_allowed=False,
    )
    status = "PASS" if not invalid_reports and not invalid_round_manifests and teacher_report["status"] == "VALID" else "FAIL"
    payload = {
        "schema_version": SCHEMA_VERSION,
        "kind": "p0_3_checkpoint_inventory",
        "status": status,
        "created_unix": time.time(),
        "repo_root": str(repo),
        "repo_git_commit": subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip(),
        "repo_git_dirty": bool(repo_git_status.strip()),
        "repo_git_status_porcelain": repo_git_status.splitlines(),
        "repo_python_source_tree": repo_python_tree,
        "prompt_guard_source": path_sha_record(prompt_guard_path),
        "analysis_source": path_sha_record(Path(__file__).resolve()),
        "teacher_checkpoint": str(teacher),
        "teacher_checkpoint_sha256": file_sha256(teacher),
        "teacher_formal_report": teacher_report,
        "all_ann": str(all_ann),
        "all_ann_sha256": definition["all_ann_sha256"],
        "category_ids": definition["category_ids"],
        "category_names": definition["category_names"],
        "full_image_count": len(definition["image_ids"]),
        "full_image_ids_sha256": sequence_sha256(definition["image_ids"]),
        **splits,
        "central_root": str(central_root),
        "expected_fl_rounds": args.expected_fl_rounds,
        "checkpoints": checkpoints,
        "invalid_formal_reports": invalid_reports,
        "invalid_round_manifests": invalid_round_manifests,
        "scientific_scope": {
            "stage": "P0-3 prompt-aligned semantic drift measurement",
            "single_training_seed": True,
            "causal_claim_permitted": False,
            "missing_intermediate_formal_report": "allowed; P0-3 feature extraction is independent of AP",
        },
    }
    atomic_json(payload, Path(args.output).resolve())
    print(
        json.dumps(
            {
                "status": status,
                "checkpoints": len(checkpoints),
                "invalid_reports": invalid_reports,
                "invalid_round_manifests": invalid_round_manifests,
                "teacher_report": teacher_report["status"],
            },
            indent=2,
        )
    )
    if status != "PASS":
        raise RuntimeError("P0-3 inventory audit failed")
    return 0


class PromptAlignedExtractor:
    """Read-only YOLOE wrapper exposing the exact pre-text visual embeddings."""

    def __init__(
        self,
        repo_root: str,
        checkpoint: Path,
        category_names: Sequence[str],
        device: torch.device,
    ) -> None:
        repo = bootstrap_repo(repo_root)
        if repo is None:
            raise RuntimeError("bootstrap_repo returned no repository")
        os.chdir(repo)
        from ultralytics import YOLOE

        self.repo = repo
        self.origin = assert_ultralytics_origin(repo)
        self.checkpoint = checkpoint.resolve()
        self.checkpoint_sha_before = file_sha256(self.checkpoint)
        self.device = device
        self.model = YOLOE(str(self.checkpoint), task="detect")
        self.head_before = assert_promptable_head(self.model)
        self.model.to(device)
        self.network = unwrap_network(self.model)
        self.network.eval()
        self.learned_before = state_digest(self.model)
        text_pe = set_text_vocabulary(self.model, list(category_names))
        self.head_after_vocab = assert_promptable_head(self.model)
        assert_same_head_structure(self.head_before, self.head_after_vocab)
        self.network.eval()
        self.head = get_head(self.model)
        if len(self.head.cv3) != EXPECTED_SCALES or len(self.head.cv4) != EXPECTED_SCALES:
            raise ValueError(
                f"Expected exactly {EXPECTED_SCALES} YOLOE feature scales, "
                f"got cv3={len(self.head.cv3)} cv4={len(self.head.cv4)}"
            )
        self.text = F.normalize(text_pe[0].to(device=device, dtype=torch.float32), dim=-1)
        if self.text.ndim != 2 or self.text.shape[0] != EXPECTED_CATEGORIES:
            raise ValueError(f"Unexpected text embedding shape {tuple(self.text.shape)}")
        self.captures: list[torch.Tensor | None] = [None] * len(self.head.cv3)
        self.hooks = []
        for level, branch in enumerate(self.head.cv3):
            def capture(_module, _inputs, output, index=level):
                self.captures[index] = output

            self.hooks.append(branch.register_forward_hook(capture))
        self.max_reconstruction_error = 0.0
        self.feature_shapes_first_batch: list[list[int]] | None = None
        self.scale_layout: list[dict[str, int]] | None = None
        self.closed = False

    @torch.inference_mode()
    def forward(self, tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, int]]]:
        self.captures[:] = [None] * len(self.captures)
        output = self.network(tensor)
        if not isinstance(output, tuple) or len(output) != 2:
            raise TypeError(f"Unexpected YOLOE inference output: {type(output)}")
        _decoded, raw_levels = output
        if not isinstance(raw_levels, (list, tuple)) or len(raw_levels) != len(self.head.cv3):
            raise TypeError("YOLOE raw feature-pyramid outputs are unavailable")
        if any(value is None for value in self.captures):
            raise RuntimeError("Failed to capture every prompt-aligned head.cv3 feature scale")
        feature_tensors = [value for value in self.captures if value is not None]
        raw_logits = torch.cat(
            [raw[:, self.head.reg_max * 4 :].flatten(2) for raw in raw_levels], dim=2
        ).permute(0, 2, 1).float()
        if not bool(torch.isfinite(raw_logits).all()):
            raise FloatingPointError("YOLOE raw prompt logits contain NaN or Inf")
        if raw_logits.shape[-1] != EXPECTED_CATEGORIES:
            raise ValueError(f"Expected 65 raw class logits, got shape {tuple(raw_logits.shape)}")

        normalized_levels: list[torch.Tensor] = []
        reconstructed_levels: list[torch.Tensor] = []
        layout: list[dict[str, int]] = []
        offset = 0
        for level, feature in enumerate(feature_tensors):
            # This is the pre-registered prompt-aligned representation: the
            # cv3 visual branch after the cv4 normalization immediately before
            # its similarity with the All-65 text embeddings.
            normalized_branch = self.head.cv4[level].norm(feature.float())
            if not bool(torch.isfinite(normalized_branch).all()):
                raise FloatingPointError(
                    f"Scale {level} prompt-aligned visual features contain NaN or Inf"
                )
            if normalized_branch.shape[1] != EXPECTED_FEATURE_DIM:
                raise ValueError(
                    f"Scale {level} prompt feature dimension is "
                    f"{normalized_branch.shape[1]}, expected {EXPECTED_FEATURE_DIM}"
                )
            normalized_levels.append(
                F.normalize(normalized_branch, dim=1).flatten(2).permute(0, 2, 1)
            )
            reconstructed_levels.append(
                torch.einsum("bchw,kc->bkhw", normalized_branch, self.text)
                * self.head.cv4[level].logit_scale.float().exp()
                + self.head.cv4[level].bias.float()
            )
            height, width = map(int, normalized_branch.shape[-2:])
            count = height * width
            layout.append(
                {
                    "scale": level,
                    "height": height,
                    "width": width,
                    "start": offset,
                    "end": offset + count,
                    "anchor_count": count,
                }
            )
            offset += count
        visual = torch.cat(normalized_levels, dim=1)
        reconstructed = torch.cat(
            [value.flatten(2) for value in reconstructed_levels], dim=2
        ).permute(0, 2, 1)
        if not bool(torch.isfinite(visual).all()) or not bool(torch.isfinite(reconstructed).all()):
            raise FloatingPointError("Normalized prompt features or reconstructed logits contain NaN/Inf")
        if visual.shape[:2] != raw_logits.shape[:2]:
            raise RuntimeError(
                f"Prompt features {tuple(visual.shape)} do not align with logits {tuple(raw_logits.shape)}"
            )
        error_tensor = (reconstructed - raw_logits).abs()
        if not bool(torch.isfinite(error_tensor).all()):
            raise FloatingPointError("Prompt-logit reconstruction error contains NaN or Inf")
        error = float(error_tensor.max().item())
        self.max_reconstruction_error = max(self.max_reconstruction_error, error)
        if error > 2e-4:
            raise RuntimeError(f"Prompt-aligned raw-logit reconstruction failed (max error {error})")
        if self.feature_shapes_first_batch is None:
            self.feature_shapes_first_batch = [list(value.shape) for value in feature_tensors]
            self.scale_layout = layout
        elif layout != self.scale_layout:
            raise RuntimeError("Feature scale layout changed between fixed-size batches")
        return visual, reconstructed, layout

    def qc(self) -> dict[str, Any]:
        return {
            "feature_definition": (
                "head.cv3[level] output -> head.cv4[level].norm -> L2 normalize; "
                "immediately before All-65 text similarity"
            ),
            "feature_dim": EXPECTED_FEATURE_DIM,
            "feature_shapes_first_batch": self.feature_shapes_first_batch,
            "scale_layout": self.scale_layout,
            "logit_parameters": [
                {
                    "scale": level,
                    "logit_scale": float(self.head.cv4[level].logit_scale.item()),
                    "exp_logit_scale": float(self.head.cv4[level].logit_scale.exp().item()),
                    "bias": float(self.head.cv4[level].bias.item()),
                }
                for level in range(len(self.head.cv4))
            ],
            "max_raw_logit_reconstruction_error": self.max_reconstruction_error,
        }

    def close_and_verify(self) -> dict[str, Any]:
        if self.closed:
            raise RuntimeError("Extractor was already closed")
        for hook in self.hooks:
            hook.remove()
        learned_after = state_digest(self.model)
        head_after = assert_promptable_head(self.model)
        assert_same_head_structure(self.head_before, head_after)
        if learned_after != self.learned_before:
            raise RuntimeError("Read-only P0-3 inference changed learned checkpoint tensors")
        checkpoint_sha_after = file_sha256(self.checkpoint)
        if checkpoint_sha_after != self.checkpoint_sha_before:
            raise RuntimeError("Checkpoint file SHA changed during read-only P0-3 inference")
        self.closed = True
        return {
            "head_before": self.head_before,
            "head_after": head_after,
            "learned_state_sha256_before": self.learned_before,
            "learned_state_sha256_after": learned_after,
            "checkpoint_sha256_before": self.checkpoint_sha_before,
            "checkpoint_sha256_after": checkpoint_sha_after,
            "ultralytics_origin": str(self.origin),
        }


def configure_determinism(seed: int, cpu_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(max(1, cpu_threads))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def scale_ids_for_indices(indices: torch.Tensor, layout: Sequence[Mapping[str, int]]) -> torch.Tensor:
    result = torch.full_like(indices, -1, dtype=torch.long)
    for item in layout:
        mask = (indices >= int(item["start"])) & (indices < int(item["end"]))
        result[mask] = int(item["scale"])
    if bool((result < 0).any()):
        raise RuntimeError("A selected position falls outside the feature-pyramid layout")
    return result


def create_memmap(path: Path, dtype: np.dtype | str, shape: Sequence[int]):
    path.parent.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=tuple(shape))


@torch.inference_mode()
def command_teacher(args: argparse.Namespace) -> int:
    configure_determinism(args.seed, args.cpu_threads)
    if args.subset_method != "hash":
        raise ValueError("Only the pre-registered GT-free hash subset is supported")
    checkpoint = Path(args.checkpoint).resolve()
    all_ann = Path(args.all_ann).resolve()
    images_dir = Path(args.images_dir).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Teacher cache output already exists: {output}")
    definition = load_categories_and_images(all_ann)
    selected = gt_free_hash_subset(definition["images"], args.subset_size, args.seed)
    selected_ids = [int(item["id"]) for item in selected]
    if args.top_k > 300:
        raise ValueError("P0-3 screening caps teacher locations at top-300")
    cache_np_dtype = np.float16 if args.cache_dtype == "float16" else np.float32
    estimated = (
        len(selected) * 3 * args.imgsz * args.imgsz
        + len(selected) * args.top_k * EXPECTED_FEATURE_DIM * np.dtype(cache_np_dtype).itemsize
        + 1024**3
    )
    free = shutil.disk_usage(output.parent).free
    if free < estimated:
        raise OSError(
            f"Insufficient node-local space: need at least {estimated / 1024**3:.2f} GiB, "
            f"have {free / 1024**3:.2f} GiB"
        )
    output.mkdir(parents=True, exist_ok=False)

    # OpenCV and Ultralytics are imported only after bootstrapping the audited
    # repository so that no system package can silently replace the fork.
    repo = bootstrap_repo(args.repo_root)
    if repo is None:
        raise RuntimeError("bootstrap_repo returned no repository")
    os.chdir(repo)
    import cv2
    from ultralytics.data.augment import LetterBox

    extractor = PromptAlignedExtractor(args.repo_root, checkpoint, definition["category_names"], torch.device(args.device))
    letterbox = LetterBox(new_shape=(args.imgsz, args.imgsz), auto=False, stride=32)
    input_path = output / "letterboxed_rgb_uint8.npy"
    feature_path = output / f"teacher_top{args.top_k}_features_{args.cache_dtype}.npy"
    index_path = output / f"teacher_top{args.top_k}_indices_int32.npy"
    activity_path = output / f"teacher_top{args.top_k}_activity_{args.cache_dtype}.npy"
    scale_path = output / f"teacher_top{args.top_k}_scales_uint8.npy"
    input_cache = create_memmap(input_path, np.uint8, (len(selected), 3, args.imgsz, args.imgsz))
    feature_cache = create_memmap(
        feature_path, cache_np_dtype, (len(selected), args.top_k, EXPECTED_FEATURE_DIM)
    )
    index_cache = create_memmap(index_path, np.int32, (len(selected), args.top_k))
    activity_cache = create_memmap(activity_path, cache_np_dtype, (len(selected), args.top_k))
    scale_cache = create_memmap(scale_path, np.uint8, (len(selected), args.top_k))
    scale_counts = {k: [0] * EXPECTED_SCALES for k in CANONICAL_K if k <= args.top_k}
    feature_norm_min = math.inf
    feature_norm_max = -math.inf
    activity_min = math.inf
    activity_max = -math.inf
    layout: list[dict[str, int]] | None = None
    started = time.time()
    try:
        for start in range(0, len(selected), args.batch):
            records = selected[start : start + args.batch]
            transformed = []
            for record in records:
                image_path = resolve_image(images_dir, str(record["file_name"]))
                image = cv2.imread(str(image_path))
                if image is None:
                    raise ValueError(f"OpenCV failed to read {image_path}")
                transformed.append(letterbox(image=image))
            array = np.stack(transformed)[..., ::-1].transpose(0, 3, 1, 2)
            array = np.ascontiguousarray(array, dtype=np.uint8)
            input_cache[start : start + len(records)] = array
            tensor = torch.from_numpy(array).to(args.device).float().div_(255.0)
            visual, logits, current_layout = extractor.forward(tensor)
            layout = current_layout
            if args.top_k > visual.shape[1]:
                raise ValueError(f"top-k {args.top_k} exceeds {visual.shape[1]} positions")
            # Pre-sigmoid maximum All-65 prompt logit. Sigmoid is monotone, so
            # this has exactly the same ordering as maximum prompt probability.
            activity = logits.max(dim=2).values
            order = torch.argsort(activity, dim=1, descending=True, stable=True)[:, : args.top_k]
            gathered = torch.gather(
                visual, 1, order.unsqueeze(-1).expand(-1, -1, visual.shape[-1])
            )
            selected_activity = torch.gather(activity, 1, order)
            selected_scales = scale_ids_for_indices(order, current_layout)
            norms = gathered.norm(dim=-1)
            if (
                not bool(torch.isfinite(gathered).all())
                or not bool(torch.isfinite(selected_activity).all())
                or not bool(torch.isfinite(norms).all())
            ):
                raise FloatingPointError("Teacher-selected features/activity contain NaN or Inf")
            if float((norms - 1.0).abs().max().item()) > 2e-5:
                raise RuntimeError("Teacher L2-normalized prompt features are not unit length")
            feature_norm_min = min(feature_norm_min, float(norms.min().item()))
            feature_norm_max = max(feature_norm_max, float(norms.max().item()))
            activity_min = min(activity_min, float(selected_activity.min().item()))
            activity_max = max(activity_max, float(selected_activity.max().item()))
            stop = start + len(records)
            feature_cache[start:stop] = gathered.detach().cpu().numpy().astype(cache_np_dtype, copy=False)
            index_cache[start:stop] = order.detach().cpu().numpy().astype(np.int32, copy=False)
            activity_cache[start:stop] = selected_activity.detach().cpu().numpy().astype(cache_np_dtype, copy=False)
            scale_cache[start:stop] = selected_scales.detach().cpu().numpy().astype(np.uint8, copy=False)
            selected_scales_cpu = selected_scales.detach().cpu().numpy()
            for k in scale_counts:
                for scale in range(EXPECTED_SCALES):
                    scale_counts[k][scale] += int((selected_scales_cpu[:, :k] == scale).sum())
            if stop % 250 < len(records) or stop == len(selected):
                print(f"[teacher] {stop}/{len(selected)} images", flush=True)
    finally:
        for mmap in (input_cache, feature_cache, index_cache, activity_cache, scale_cache):
            mmap.flush()
    if layout is None:
        raise RuntimeError("Teacher processed no batches")
    extractor_qc = extractor.qc()
    readonly_qc = extractor.close_and_verify()
    cache_files = {
        "input_tensor": path_sha_record(input_path),
        "teacher_features": path_sha_record(feature_path),
        "teacher_indices": path_sha_record(index_path),
        "teacher_activity": path_sha_record(activity_path),
        "teacher_scales": path_sha_record(scale_path),
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "kind": "p0_3_teacher_fixed_semantic_cache",
        "status": "PASS",
        "created_unix": time.time(),
        "elapsed_seconds": time.time() - started,
        "hostname": platform.node(),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(torch.device(args.device)) if torch.cuda.is_available() else None,
        "repo_root": str(repo),
        "repo_git_commit": subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip(),
        "repo_python_source_tree": python_source_tree_record(repo / "ultralytics"),
        "prompt_guard_source": path_sha_record(Path(__file__).with_name("prompt_guard.py").resolve()),
        "analysis_source": path_sha_record(Path(__file__).resolve()),
        "teacher_checkpoint": str(checkpoint),
        "teacher_checkpoint_sha256": readonly_qc["checkpoint_sha256_after"],
        "all_ann": str(all_ann),
        "all_ann_sha256": definition["all_ann_sha256"],
        "category_ids": definition["category_ids"],
        "category_names": definition["category_names"],
        "full_image_count": len(definition["image_ids"]),
        "full_image_ids_sha256": sequence_sha256(definition["image_ids"]),
        "subset": {
            "method": "sha256('p0-3:{seed}:{image_id}') ordering; uses image IDs only",
            "uses_ground_truth": False,
            "seed": args.seed,
            "size": len(selected),
            "selected_images": selected,
            "selected_image_ids_sha256": sequence_sha256(selected_ids),
        },
        "inference": {
            "vocabulary": "All-65",
            "imgsz": args.imgsz,
            "batch": args.batch,
            "half": False,
            "fuse": False,
            "input_tensor_shape": [len(selected), 3, args.imgsz, args.imgsz],
            "input_tensor_dtype": "uint8 RGB after deterministic LetterBox",
        },
        "selection": {
            "score": "max All-65 pre-sigmoid prompt logit",
            "ordering_equivalence": "identical to max sigmoid probability because sigmoid is monotone",
            "top_k": args.top_k,
            "scope": "global across the concatenated three feature-pyramid scales per image",
            "stable_tie_order": True,
            "teacher_fixed_for_students": True,
            "scale_counts_by_k": {str(k): value for k, value in scale_counts.items()},
        },
        "feature": {
            "definition": extractor_qc["feature_definition"],
            "dimension": EXPECTED_FEATURE_DIM,
            "cache_dtype": args.cache_dtype,
            "pre_cache_norm_min": feature_norm_min,
            "pre_cache_norm_max": feature_norm_max,
            "selected_activity_min": activity_min,
            "selected_activity_max": activity_max,
            "scale_layout": layout,
        },
        "extractor_qc": extractor_qc,
        "read_only_qc": readonly_qc,
        "cache_files": cache_files,
        "retention": "node-local transient cache; final report retains hashes and compact summaries only",
        "scientific_scope": {
            "direct_teacher_student_feature_drift": True,
            "teacher_selected_positions": True,
            "same_student_positions": True,
            "background_suppression": "teacher top semantic activity",
            "causal_claim_permitted": False,
        },
    }
    atomic_json(manifest, output / "teacher.manifest.json")
    print(
        json.dumps(
            {
                "status": "PASS",
                "images": len(selected),
                "top_k": args.top_k,
                "cache_gib": sum(item["size_bytes"] for item in cache_files.values()) / 1024**3,
                "output": str(output),
            },
            indent=2,
        )
    )
    return 0


def cache_path(cache_root: Path, record: Mapping[str, Any]) -> Path:
    path = Path(str(record["path"]))
    if path.is_file():
        return path.resolve()
    fallback = cache_root / path.name
    if fallback.is_file():
        return fallback.resolve()
    raise FileNotFoundError(f"Teacher cache file is missing: {path} (also tried {fallback})")


def finite_stats(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not values.size:
        return {"count": 0, "mean": math.nan, "median": math.nan, "p90": math.nan}
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.90)),
    }


def one_image_stats(values: np.ndarray) -> tuple[int, float, float, float]:
    result = finite_stats(values)
    return (
        int(result["count"]),
        float(result["mean"]),
        float(result["median"]),
        float(result["p90"]),
    )


@torch.inference_mode()
def command_student(args: argparse.Namespace) -> int:
    configure_determinism(args.seed, args.cpu_threads)
    inventory_path = Path(args.inventory).resolve()
    inventory = json_load(inventory_path)
    if inventory.get("kind") != "p0_3_checkpoint_inventory" or inventory.get("status") != "PASS":
        raise ValueError("--inventory is not a passing P0-3 checkpoint inventory")
    matches = [item for item in inventory["checkpoints"] if item["checkpoint_id"] == args.checkpoint_id]
    if len(matches) != 1:
        raise KeyError(f"Inventory has {len(matches)} records for {args.checkpoint_id!r}")
    checkpoint_record = matches[0]
    checkpoint = Path(checkpoint_record["checkpoint_path"]).resolve()
    if file_sha256(checkpoint) != checkpoint_record["checkpoint_sha256"]:
        raise RuntimeError(f"Checkpoint SHA no longer matches inventory: {checkpoint}")

    teacher_root = Path(args.teacher_cache).resolve()
    teacher_manifest_path = teacher_root / "teacher.manifest.json"
    teacher = json_load(teacher_manifest_path)
    if teacher.get("kind") != "p0_3_teacher_fixed_semantic_cache" or teacher.get("status") != "PASS":
        raise ValueError("--teacher-cache is not a passing P0-3 teacher cache")
    if teacher["teacher_checkpoint_sha256"] != inventory["teacher_checkpoint_sha256"]:
        raise RuntimeError("Teacher checkpoint differs between inventory and feature cache")
    if teacher["all_ann_sha256"] != inventory["all_ann_sha256"]:
        raise RuntimeError("All-65 annotations differ between inventory and feature cache")
    if teacher["category_ids"] != inventory["category_ids"]:
        raise RuntimeError("All-65 category order differs between inventory and teacher cache")
    if teacher.get("repo_python_source_tree", {}).get("sha256") != inventory.get(
        "repo_python_source_tree", {}
    ).get("sha256"):
        raise RuntimeError("Imported Ultralytics Python source tree changed after inventory")
    current_prompt_guard_sha = file_sha256(Path(__file__).with_name("prompt_guard.py").resolve())
    if current_prompt_guard_sha != inventory.get("prompt_guard_source", {}).get("sha256"):
        raise RuntimeError("prompt_guard.py changed after inventory")
    if teacher.get("prompt_guard_source", {}).get("sha256") != current_prompt_guard_sha:
        raise RuntimeError("Teacher and student used different prompt_guard.py sources")
    k_values = parse_k_values(args.k_values)
    teacher_top_k = int(teacher["selection"]["top_k"])
    if max(k_values) > teacher_top_k:
        raise ValueError(f"Requested K={max(k_values)} exceeds cached teacher top-{teacher_top_k}")
    if tuple(k_values) != CANONICAL_K:
        print(f"WARNING: non-canonical K values {k_values}; formal P0-3 uses {CANONICAL_K}", file=sys.stderr)

    files = teacher["cache_files"]
    input_path = cache_path(teacher_root, files["input_tensor"])
    feature_path = cache_path(teacher_root, files["teacher_features"])
    index_path = cache_path(teacher_root, files["teacher_indices"])
    activity_path = cache_path(teacher_root, files["teacher_activity"])
    scale_path = cache_path(teacher_root, files["teacher_scales"])
    # The teacher command hashes every completed cache exactly once. Students
    # validate NPY metadata and file sizes but intentionally do not re-hash the
    # 3+ GiB cache 41 times.
    for key, path in (
        ("input_tensor", input_path),
        ("teacher_features", feature_path),
        ("teacher_indices", index_path),
        ("teacher_activity", activity_path),
        ("teacher_scales", scale_path),
    ):
        if path.stat().st_size != int(files[key]["size_bytes"]):
            raise RuntimeError(f"Teacher cache size changed for {key}: {path}")
    input_cache = np.load(input_path, mmap_mode="r", allow_pickle=False)
    feature_cache = np.load(feature_path, mmap_mode="r", allow_pickle=False)
    index_cache = np.load(index_path, mmap_mode="r", allow_pickle=False)
    activity_cache = np.load(activity_path, mmap_mode="r", allow_pickle=False)
    scale_cache = np.load(scale_path, mmap_mode="r", allow_pickle=False)
    selected_images = teacher["subset"]["selected_images"]
    image_ids = np.asarray([int(item["id"]) for item in selected_images], dtype=np.int64)
    expected_shapes = {
        "input": (len(image_ids), 3, int(teacher["inference"]["imgsz"]), int(teacher["inference"]["imgsz"])),
        "feature": (len(image_ids), teacher_top_k, EXPECTED_FEATURE_DIM),
        "index": (len(image_ids), teacher_top_k),
        "activity": (len(image_ids), teacher_top_k),
        "scale": (len(image_ids), teacher_top_k),
    }
    observed = {
        "input": tuple(input_cache.shape),
        "feature": tuple(feature_cache.shape),
        "index": tuple(index_cache.shape),
        "activity": tuple(activity_cache.shape),
        "scale": tuple(scale_cache.shape),
    }
    if observed != expected_shapes:
        raise RuntimeError(f"Teacher cache shapes differ: expected {expected_shapes}, observed {observed}")
    if input_cache.dtype != np.uint8 or index_cache.dtype != np.int32 or scale_cache.dtype != np.uint8:
        raise TypeError("Teacher input/index/scale cache dtypes are invalid")
    expected_cache_dtype = np.dtype(teacher["feature"]["cache_dtype"])
    if feature_cache.dtype != expected_cache_dtype or activity_cache.dtype != expected_cache_dtype:
        raise TypeError(
            f"Teacher feature/activity dtypes must both be {expected_cache_dtype}; "
            f"got {feature_cache.dtype} and {activity_cache.dtype}"
        )

    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Student output already exists: {output}")
    output.mkdir(parents=True, exist_ok=False)
    extractor = PromptAlignedExtractor(
        args.repo_root,
        checkpoint,
        inventory["category_names"],
        torch.device(args.device),
    )
    if extractor.checkpoint_sha_before != checkpoint_record["checkpoint_sha256"]:
        raise RuntimeError("Loaded student checkpoint SHA differs from inventory")
    extractor_commit = subprocess.check_output(
        ["git", "-C", str(extractor.repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if extractor_commit != inventory["repo_git_commit"]:
        raise RuntimeError(
            f"YOLOE repository commit differs from inventory: {extractor_commit} "
            f"!= {inventory['repo_git_commit']}"
        )
    per_image_path = output / "per_image_drift.csv.gz"
    handle, writer = gzip_csv_writer(per_image_path, PER_IMAGE_FIELDS)
    anchor_values: dict[tuple[int, str], list[np.ndarray]] = defaultdict(list)
    image_mean_values: dict[tuple[int, str], list[float]] = defaultdict(list)
    drift_min = math.inf
    drift_max = -math.inf
    cache_feature_norm_min = math.inf
    cache_feature_norm_max = -math.inf
    started = time.time()
    try:
        for start in range(0, len(image_ids), args.batch):
            stop = min(start + args.batch, len(image_ids))
            # Copy only the current tiny batch from the shared node-local
            # memmap. All 41 students reuse the same decoded LetterBox tensor.
            input_array = np.array(input_cache[start:stop], dtype=np.uint8, copy=True)
            tensor = torch.from_numpy(input_array).to(args.device).float().div_(255.0)
            visual, _logits, layout = extractor.forward(tensor)
            indices = torch.from_numpy(np.array(index_cache[start:stop], copy=True)).to(
                args.device, dtype=torch.long
            )
            if int(indices.min().item()) < 0 or int(indices.max().item()) >= visual.shape[1]:
                raise IndexError("Teacher-fixed index is outside the student's prompt feature layout")
            student_features = torch.gather(
                visual, 1, indices.unsqueeze(-1).expand(-1, -1, visual.shape[-1])
            )
            teacher_features = torch.from_numpy(
                np.array(feature_cache[start:stop], dtype=np.float32, copy=True)
            ).to(args.device)
            # Re-normalization removes only float16 cache quantization norm
            # error; it does not alter direction or use student information.
            teacher_features = F.normalize(teacher_features, dim=-1)
            cache_norms = teacher_features.norm(dim=-1)
            cache_feature_norm_min = min(cache_feature_norm_min, float(cache_norms.min().item()))
            cache_feature_norm_max = max(cache_feature_norm_max, float(cache_norms.max().item()))
            cosine = (student_features * teacher_features).sum(dim=-1).clamp(-1.0, 1.0)
            drift = 1.0 - cosine
            if (
                not bool(torch.isfinite(student_features).all())
                or not bool(torch.isfinite(teacher_features).all())
                or not bool(torch.isfinite(cosine).all())
                or not bool(torch.isfinite(drift).all())
            ):
                raise FloatingPointError(
                    f"Non-finite prompt-feature drift for checkpoint {args.checkpoint_id}"
                )
            if float(drift.min().item()) < -1e-7 or float(drift.max().item()) > 2.0 + 1e-7:
                raise RuntimeError("Cosine drift is outside its mathematical [0, 2] range")
            drift_min = min(drift_min, float(drift.min().item()))
            drift_max = max(drift_max, float(drift.max().item()))
            drift_np = drift.detach().cpu().numpy().astype(np.float32, copy=False)
            scales_np = np.array(scale_cache[start:stop], dtype=np.uint8, copy=True)
            activity_np = np.array(activity_cache[start:stop], dtype=np.float32, copy=True)
            for local_index, image_id in enumerate(image_ids[start:stop]):
                for k in k_values:
                    prefix = drift_np[local_index, :k]
                    prefix_scale = scales_np[local_index, :k]
                    prefix_activity = activity_np[local_index, :k]
                    count, mean, median, p90 = one_image_stats(prefix)
                    row: dict[str, Any] = {
                        "checkpoint_id": args.checkpoint_id,
                        "trajectory": checkpoint_record["trajectory"],
                        "step": checkpoint_record["step"],
                        "image_id": int(image_id),
                        "k": k,
                        "overall_count": count,
                        "overall_mean": fnum(mean),
                        "overall_median": fnum(median),
                        "overall_p90": fnum(p90),
                        "teacher_activity_mean": fnum(float(prefix_activity.mean())),
                    }
                    anchor_values[(k, "overall")].append(prefix.copy())
                    image_mean_values[(k, "overall")].append(mean)
                    for scale in range(EXPECTED_SCALES):
                        mask = prefix_scale == scale
                        values = prefix[mask]
                        scale_count, scale_mean, scale_median, scale_p90 = one_image_stats(values)
                        row[f"scale{scale}_count"] = scale_count
                        row[f"scale{scale}_mean"] = fnum(scale_mean)
                        row[f"scale{scale}_median"] = fnum(scale_median)
                        row[f"scale{scale}_p90"] = fnum(scale_p90)
                        row[f"scale{scale}_teacher_activity_mean"] = fnum(
                            float(prefix_activity[mask].mean()) if scale_count else math.nan
                        )
                        if scale_count:
                            anchor_values[(k, f"scale{scale}")].append(values.copy())
                            image_mean_values[(k, f"scale{scale}")].append(scale_mean)
                    writer.writerow(row)
            if stop % 250 < (stop - start) or stop == len(image_ids):
                print(f"[{args.checkpoint_id}] {stop}/{len(image_ids)} images", flush=True)
    finally:
        handle.close()
    extractor_qc = extractor.qc()
    readonly_qc = extractor.close_and_verify()

    summaries: list[dict[str, Any]] = []
    for k in k_values:
        for scope in ("overall", "scale0", "scale1", "scale2"):
            arrays = anchor_values.get((k, scope), [])
            values = np.concatenate(arrays) if arrays else np.empty((0,), dtype=np.float32)
            anchor_stats = finite_stats(values)
            image_stats = finite_stats(np.asarray(image_mean_values.get((k, scope), [])))
            summaries.append(
                {
                    "k": k,
                    "scope": scope,
                    "scale": None if scope == "overall" else int(scope[-1]),
                    "selected_anchor_count": anchor_stats["count"],
                    "drift_mean": anchor_stats["mean"],
                    "drift_median": anchor_stats["median"],
                    "drift_p90": anchor_stats["p90"],
                    "images_with_selected_positions": image_stats["count"],
                    "per_image_mean_mean": image_stats["mean"],
                    "per_image_mean_median": image_stats["median"],
                    "per_image_mean_p90": image_stats["p90"],
                }
            )
    overall_by_k = {
        int(item["k"]): item for item in summaries if item["scope"] == "overall"
    }
    expected_images = len(image_ids)
    for k in k_values:
        item = overall_by_k.get(k)
        if item is None:
            raise RuntimeError(f"Missing overall drift summary for K={k}")
        if int(item["selected_anchor_count"]) != expected_images * k:
            raise RuntimeError(
                f"Overall finite anchor count for K={k} is {item['selected_anchor_count']}, "
                f"expected {expected_images * k}"
            )
        if int(item["images_with_selected_positions"]) != expected_images:
            raise RuntimeError(f"Overall image count for K={k} is incomplete")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "kind": "p0_3_student_prompt_feature_drift",
        "status": "PASS",
        "created_unix": time.time(),
        "elapsed_seconds": time.time() - started,
        "hostname": platform.node(),
        "checkpoint_id": args.checkpoint_id,
        "trajectory": checkpoint_record["trajectory"],
        "step": checkpoint_record["step"],
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": checkpoint_record["checkpoint_sha256"],
        "inventory": str(inventory_path),
        "inventory_sha256": file_sha256(inventory_path),
        "teacher_manifest": str(teacher_manifest_path),
        "teacher_manifest_sha256": file_sha256(teacher_manifest_path),
        "teacher_checkpoint_sha256": teacher["teacher_checkpoint_sha256"],
        "teacher_subset_image_ids_sha256": teacher["subset"]["selected_image_ids_sha256"],
        "teacher_cache_hashes": {key: value["sha256"] for key, value in files.items()},
        "teacher_cache_validation": (
            "teacher hashed each completed file once; student validated manifest, NPY shape/dtype, and file size"
        ),
        "image_count": len(image_ids),
        "image_ids_sha256": sequence_sha256(image_ids.tolist()),
        "k_values": list(k_values),
        "metric": "1 - cosine(student prompt-aligned visual feature, frozen teacher feature)",
        "position_policy": "same teacher-selected image/scale/spatial positions for every student",
        "summaries": summaries,
        "feature_qc": {
            **extractor_qc,
            "teacher_cache_renormalized_float32_norm_min": cache_feature_norm_min,
            "teacher_cache_renormalized_float32_norm_max": cache_feature_norm_max,
            "drift_min": drift_min,
            "drift_max": drift_max,
            "student_scale_layout_matches_teacher": layout == teacher["feature"]["scale_layout"],
        },
        "read_only_qc": readonly_qc,
        "outputs": {
            "per_image": str(per_image_path),
            "per_image_sha256": file_sha256(per_image_path),
        },
        "scientific_scope": {
            "stage": "P0-3 direct prompt-aligned drift",
            "descriptive_only": True,
            "single_training_seed": True,
            "image_bootstrap_interpretation": "evaluation-set uncertainty only",
            "causal_claim_permitted": False,
            "module_causality_permitted": False,
        },
    }
    if not manifest["feature_qc"]["student_scale_layout_matches_teacher"]:
        raise RuntimeError("Student feature-pyramid layout differs from teacher")
    atomic_json(manifest, output / "student.manifest.json")
    print(
        json.dumps(
            {
                "status": "PASS",
                "checkpoint_id": args.checkpoint_id,
                "images": len(image_ids),
                "drift_top300": next(
                    item["drift_mean"]
                    for item in summaries
                    if item["k"] == max(k_values) and item["scope"] == "overall"
                ),
                "output": str(output),
            },
            indent=2,
        )
    )
    return 0


def paired_bootstrap_indices(image_count: int, replicates: int, seed: int) -> np.ndarray:
    """Create one image-resampling plan shared by every checkpoint and K.

    Saved rounds are repeated measurements on the same evaluation images.  A
    common index matrix preserves that pairing; drawing a new sample for each
    round would add avoidable Monte Carlo noise to later trajectory contrasts.
    """

    if image_count < 1 or replicates < 1:
        raise ValueError("image_count and bootstrap replicates must be positive")
    rng = np.random.default_rng(seed)
    return rng.integers(0, image_count, size=(replicates, image_count), dtype=np.int32)


def bootstrap_mean_ci(values: np.ndarray, indices: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not values.size or not bool(np.isfinite(values).all()):
        raise ValueError("Bootstrap input must be a non-empty finite one-dimensional image vector")
    if indices.ndim != 2 or indices.shape[1] != values.size:
        raise ValueError(
            f"Paired bootstrap plan shape {indices.shape} does not match {values.size} images"
        )
    if int(indices.min()) < 0 or int(indices.max()) >= values.size:
        raise IndexError("Paired bootstrap plan contains an out-of-range image index")
    replicates = int(indices.shape[0])
    means = np.empty(replicates, dtype=np.float64)
    chunk = 128
    for start in range(0, replicates, chunk):
        stop = min(start + chunk, replicates)
        means[start:stop] = values[indices[start:stop]].mean(axis=1)
    return {
        "point": float(values.mean()),
        "ci_low": float(np.quantile(means, 0.025)),
        "ci_high": float(np.quantile(means, 0.975)),
        "replicates": replicates,
        "resampling_unit": "image",
        "image_count": int(values.size),
        "paired_resampling_plan": True,
    }


def ap50_value(metrics: Mapping[str, Any] | None) -> float:
    if not isinstance(metrics, Mapping):
        return math.nan
    candidates: list[tuple[str, float]] = []
    for key, value in nested_items(metrics):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        normalized = re.sub(r"[^a-z0-9]", "", key.rsplit(".", 1)[-1].lower())
        if normalized in {"ap50", "map50"}:
            candidates.append((key, float(value)))
    if not candidates:
        return math.nan
    # A split's formal metric map should expose a single AP50. Fail rather than
    # silently choose if multiple different values have the same canonical key.
    unique = {round(value, 12) for _key, value in candidates}
    if len(unique) != 1:
        raise ValueError(f"Ambiguous AP50 metrics: {candidates}")
    return candidates[0][1]


def report_metric_rows(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in manifest["summaries"]:
        rows.append(
            {
                "checkpoint_id": manifest["checkpoint_id"],
                "trajectory": manifest["trajectory"],
                "step": int(manifest["step"]),
                **item,
            }
        )
    return rows


def checkpoint_order(item: Mapping[str, Any]) -> tuple[int, int]:
    paths = {"central": 0, "iid": 1, "severe": 2, "extreme": 3}
    return paths[str(item["trajectory"])], int(item["step"])


def make_plots(output: Path, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        atomic_json({"status": "SKIPPED", "error": repr(exc)}, output / "plot_status.json")
        return []

    trajectories = ("central", "iid", "severe", "extreme")
    labels = {
        "central": "Central fine-tuning",
        "iid": "FL-IID",
        "severe": "FL Dirichlet severe",
        "extreme": "FL owner-extreme",
    }
    colors = {50: "#2f6fdf", 100: "#f28e2b", 300: "#4e9f3d"}
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0), sharey=True)
    for ax, trajectory in zip(axes.flat, trajectories):
        subset = [
            row
            for row in rows
            if row["trajectory"] == trajectory and row["scope"] == "overall"
        ]
        for k in CANONICAL_K:
            points = sorted((row for row in subset if int(row["k"]) == k), key=lambda row: int(row["step"]))
            if points:
                ax.plot(
                    [int(row["step"]) for row in points],
                    [float(row["drift_mean"]) for row in points],
                    marker="o",
                    linewidth=1.8,
                    markersize=3.8,
                    color=colors[k],
                    label=f"Top-{k}",
                )
        ax.set_title(labels[trajectory])
        ax.set_xlabel("Epoch" if trajectory == "central" else "Federated round")
        ax.grid(alpha=0.25)
    axes[0, 0].set_ylabel("Direct feature drift (1 - cosine)")
    axes[1, 0].set_ylabel("Direct feature drift (1 - cosine)")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("P0-3 teacher-fixed prompt-aligned representation drift")
    fig.tight_layout()
    drift_plot = output / "p0_3_drift_trajectories.png"
    fig.savefig(drift_plot, dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0), sharey=True)
    scale_colors = {0: "#5b8ff9", 1: "#e8684a", 2: "#61dDAa"}
    for ax, trajectory in zip(axes.flat, trajectories):
        for scale in range(EXPECTED_SCALES):
            points = sorted(
                (
                    row
                    for row in rows
                    if row["trajectory"] == trajectory
                    and int(row["k"]) == 300
                    and row["scope"] == f"scale{scale}"
                ),
                key=lambda row: int(row["step"]),
            )
            if points:
                ax.plot(
                    [int(row["step"]) for row in points],
                    [float(row["drift_mean"]) for row in points],
                    marker="o",
                    markersize=3.5,
                    linewidth=1.6,
                    color=scale_colors[scale],
                    label=f"Scale {scale}",
                )
        ax.set_title(labels[trajectory])
        ax.set_xlabel("Epoch" if trajectory == "central" else "Federated round")
        ax.grid(alpha=0.25)
    axes[0, 0].set_ylabel("Top-300 feature drift")
    axes[1, 0].set_ylabel("Top-300 feature drift")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("P0-3 drift by YOLOE feature-pyramid scale")
    fig.tight_layout()
    scale_plot = output / "p0_3_scale_trajectories.png"
    fig.savefig(scale_plot, dpi=180, bbox_inches="tight")
    plt.close(fig)
    atomic_json({"status": "PASS", "plots": [drift_plot.name, scale_plot.name]}, output / "plot_status.json")
    return [drift_plot.name, scale_plot.name]


def markdown_report(
    checkpoints: Sequence[Mapping[str, Any]],
    teacher_base: float,
    teacher_novel: float,
    plots: Sequence[str],
) -> str:
    lines = [
        "# P0-3 Prompt-Aligned Feature Drift",
        "",
        "**Evidence label:** descriptive mechanism screening, one training seed. This stage does not establish causality.",
        "",
        "## What was measured",
        "",
        "For a deterministic 2,000-image GT-free OV-COCO validation subset, the frozen zero-shot teacher selected its top-300 semantic positions by maximum All-65 pre-sigmoid prompt logit. Every student was compared at exactly the same image, feature-pyramid scale, and spatial position. The representation is `head.cv3 -> head.cv4.norm -> L2 normalize`, immediately before text similarity. Drift is `1 - cosine(student, teacher)`.",
        "",
        "Top-K sensitivity is reported for K=50, 100, and 300. Image bootstrap intervals describe evaluation-subset uncertainty only; they are not uncertainty across training seeds.",
        "",
        "## Compact checkpoint table (Top-300 overall)",
        "",
        "| Checkpoint | Trajectory | Step | Drift | 95% image-bootstrap CI | Base AP50 | Novel AP50 | Base adaptation | Novel forgetting |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(checkpoints, key=checkpoint_order):
        def fmt(value: Any) -> str:
            try:
                number = float(value)
            except (TypeError, ValueError):
                return "—"
            return f"{number:.4f}" if math.isfinite(number) else "—"

        ci = row.get("bootstrap", {})
        ci_text = (
            f"[{fmt(ci.get('ci_low'))}, {fmt(ci.get('ci_high'))}]"
            if math.isfinite(float(ci.get("ci_low", math.nan)))
            else "—"
        )
        lines.append(
            "| {checkpoint_id} | {trajectory} | {step} | {drift} | {ci} | {base} | {novel} | {adapt} | {forget} |".format(
                checkpoint_id=row["checkpoint_id"],
                trajectory=row["trajectory"],
                step=row["step"],
                drift=fmt(row["drift_top300"]),
                ci=ci_text,
                base=fmt(row.get("base_ap50")),
                novel=fmt(row.get("novel_ap50")),
                adapt=fmt(row.get("base_adaptation")),
                forget=fmt(row.get("novel_forgetting")),
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            f"The reused zero-shot reference is Base AP50={teacher_base:.4f}, Novel AP50={teacher_novel:.4f}.",
            "P0-3 answers whether prompt-aligned visual features drift along the saved trajectories. It does not test whether drift causes Novel forgetting, whether one module causes drift, or whether FL heterogeneity is causal. Confounder-aware within-path and matched-adaptation association belongs to P0-4.",
            "",
        ]
    )
    if plots:
        lines.extend(["Generated figures: " + ", ".join(f"`{name}`" for name in plots), ""])
    return "\n".join(lines)


def upload_wandb(args: argparse.Namespace, summary: Mapping[str, Any], output: Path, plots: Sequence[str]) -> None:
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
                "stage": "P0-3",
                "subset_size": summary["teacher_cache"]["subset_size"],
                "k_values": list(CANONICAL_K),
                "evidence": "descriptive single-seed",
                "causal_claim": False,
            },
        )
        columns = [
            "checkpoint_id",
            "trajectory",
            "step",
            "drift_top50",
            "drift_top100",
            "drift_top300",
            "top300_ci_low",
            "top300_ci_high",
            "base_ap50",
            "novel_ap50",
            "base_adaptation",
            "novel_forgetting",
        ]
        table = wandb.Table(columns=columns)
        for row in summary["checkpoints"]:
            table.add_data(
                row["checkpoint_id"],
                row["trajectory"],
                row["step"],
                row["drift_top50"],
                row["drift_top100"],
                row["drift_top300"],
                row["bootstrap"]["ci_low"],
                row["bootstrap"]["ci_high"],
                row["base_ap50"],
                row["novel_ap50"],
                row["base_adaptation"],
                row["novel_forgetting"],
            )
        # Log native stepped scalars as well as the compact table/PNG files so
        # each trajectory is directly explorable in W&B without creating one
        # run or project per checkpoint.
        scalar_names = (
            "drift_top50",
            "drift_top100",
            "drift_top300",
            "base_ap50",
            "novel_ap50",
            "base_adaptation",
            "novel_forgetting",
        )
        for trajectory in ("central", "iid", "severe", "extreme"):
            step_key = f"p0_3/{trajectory}/trajectory_step"
            wandb.define_metric(step_key)
            for metric_name in scalar_names:
                wandb.define_metric(
                    f"p0_3/{trajectory}/{metric_name}", step_metric=step_key
                )
            points = sorted(
                (
                    row
                    for row in summary["checkpoints"]
                    if row["trajectory"] == trajectory
                ),
                key=lambda row: int(row["step"]),
            )
            for row in points:
                scalar_payload: dict[str, Any] = {step_key: int(row["step"])}
                for metric_name in scalar_names:
                    value = float(row[metric_name])
                    scalar_payload[f"p0_3/{trajectory}/{metric_name}"] = (
                        value if math.isfinite(value) else None
                    )
                run.log(scalar_payload)
        payload: dict[str, Any] = {"p0_3/checkpoint_table": table}
        for name in plots:
            payload[f"p0_3/{Path(name).stem}"] = wandb.Image(str(output / name))
        run.log(payload)
        artifact = wandb.Artifact(args.wandb_run_name, type="p0-3-diagnostic")
        for path in output.iterdir():
            if path.is_file():
                artifact.add_file(str(path), name=path.name)
        run.log_artifact(artifact)
        run.summary["status"] = summary["status"]
        run.summary["evidence_class"] = summary["evidence_class"]
        run.summary["next_stage"] = "P0-4 confounder-aware association"
        run.finish()
    except Exception as exc:
        atomic_json({"wandb_error": repr(exc)}, output / "wandb_upload_error.json")
        if args.wandb_required:
            raise
        print(f"WARNING: W&B upload failed after local outputs completed: {exc}", file=sys.stderr)


def command_report(args: argparse.Namespace) -> int:
    if args.bootstrap_replicates < 100:
        raise ValueError("At least 100 image-bootstrap replicates are required")
    inventory_path = Path(args.inventory).resolve()
    teacher_root = Path(args.teacher_cache).resolve()
    student_root = Path(args.student_root).resolve()
    inventory = json_load(inventory_path)
    teacher = json_load(teacher_root / "teacher.manifest.json")
    if inventory.get("status") != "PASS" or teacher.get("status") != "PASS":
        raise ValueError("Inventory and teacher cache must both be PASS")
    inventory_sha = file_sha256(inventory_path)
    teacher_manifest_sha = file_sha256(teacher_root / "teacher.manifest.json")
    manifests: dict[str, tuple[Path, Mapping[str, Any]]] = {}
    for path in sorted(student_root.rglob("student.manifest.json")):
        payload = json_load(path)
        checkpoint_id = str(payload.get("checkpoint_id", ""))
        if checkpoint_id in manifests:
            raise ValueError(f"Duplicate student output for {checkpoint_id}: {path}")
        manifests[checkpoint_id] = (path.resolve(), payload)
    expected = {str(item["checkpoint_id"]): item for item in inventory["checkpoints"]}
    if set(manifests) != set(expected):
        raise ValueError(
            f"Student checkpoint set differs; missing={sorted(set(expected) - set(manifests))}, "
            f"extra={sorted(set(manifests) - set(expected))}"
        )
    teacher_base = ap50_value(inventory["teacher_formal_report"]["metrics"]["Base"])
    teacher_novel = ap50_value(inventory["teacher_formal_report"]["metrics"]["Novel"])
    if not math.isfinite(teacher_base) or not math.isfinite(teacher_novel):
        raise RuntimeError("Validated zero-shot formal report lacks Base/Novel AP50")

    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"P0-3 report output already exists: {output}")
    output.mkdir(parents=True, exist_ok=False)
    all_metric_rows: list[dict[str, Any]] = []
    checkpoint_rows: list[dict[str, Any]] = []
    bootstrap_rows: list[dict[str, Any]] = []
    expected_image_ids = [int(item["id"]) for item in teacher["subset"]["selected_images"]]
    if len(expected_image_ids) != len(set(expected_image_ids)):
        raise RuntimeError("Teacher subset contains duplicate image IDs")
    bootstrap_plan = paired_bootstrap_indices(
        len(expected_image_ids), args.bootstrap_replicates, args.seed
    )
    for checkpoint_id, inventory_record in expected.items():
        manifest_path, manifest = manifests[checkpoint_id]
        checks = {
            "status": manifest.get("status") == "PASS",
            "inventory_sha": manifest.get("inventory_sha256") == inventory_sha,
            "teacher_manifest_sha": manifest.get("teacher_manifest_sha256") == teacher_manifest_sha,
            "checkpoint_sha": manifest.get("checkpoint_sha256") == inventory_record["checkpoint_sha256"],
            "trajectory": manifest.get("trajectory") == inventory_record["trajectory"],
            "step": int(manifest.get("step", -1)) == int(inventory_record["step"]),
            "image_ids": manifest.get("image_ids_sha256") == teacher["subset"]["selected_image_ids_sha256"],
            "image_count": int(manifest.get("image_count", 0)) == int(teacher["subset"]["size"]),
            "scale_layout": bool(manifest.get("feature_qc", {}).get("student_scale_layout_matches_teacher")),
            "source_tree": teacher.get("repo_python_source_tree", {}).get("sha256")
            == inventory.get("repo_python_source_tree", {}).get("sha256"),
            "prompt_guard_source": teacher.get("prompt_guard_source", {}).get("sha256")
            == inventory.get("prompt_guard_source", {}).get("sha256"),
        }
        if not all(checks.values()):
            raise RuntimeError(f"Student manifest provenance failed for {checkpoint_id}: {checks}")
        per_image = Path(manifest["outputs"]["per_image"])
        if not per_image.is_file():
            fallback = manifest_path.parent / per_image.name
            per_image = fallback if fallback.is_file() else per_image
        if file_sha256(per_image) != manifest["outputs"]["per_image_sha256"]:
            raise RuntimeError(f"Per-image drift SHA mismatch for {checkpoint_id}")
        metric_rows = report_metric_rows(manifest)
        all_metric_rows.extend(metric_rows)
        overall = {
            int(row["k"]): row
            for row in metric_rows
            if row["scope"] == "overall"
        }
        per_image_by_k: dict[int, dict[int, float]] = defaultdict(dict)
        for row in gzip_csv_rows(per_image):
            k = int(row["k"])
            image_id = int(row["image_id"])
            if image_id in per_image_by_k[k]:
                raise RuntimeError(
                    f"Duplicate per-image drift row for {checkpoint_id}, K={k}, image={image_id}"
                )
            per_image_by_k[k][image_id] = float(row["overall_mean"])
        if set(per_image_by_k) != set(CANONICAL_K):
            raise RuntimeError(
                f"Per-image K set differs for {checkpoint_id}: {sorted(per_image_by_k)}"
            )
        bootstraps: dict[int, dict[str, Any]] = {}
        for k in CANONICAL_K:
            observed_ids = set(per_image_by_k[k])
            if observed_ids != set(expected_image_ids):
                raise RuntimeError(
                    f"Per-image cohort differs for {checkpoint_id}, K={k}: "
                    f"missing={len(set(expected_image_ids) - observed_ids)} "
                    f"extra={len(observed_ids - set(expected_image_ids))}"
                )
            ordered_values = np.asarray(
                [per_image_by_k[k][image_id] for image_id in expected_image_ids],
                dtype=np.float64,
            )
            boot = bootstrap_mean_ci(
                ordered_values,
                bootstrap_plan,
            )
            bootstraps[k] = boot
            bootstrap_rows.append({"checkpoint_id": checkpoint_id, "trajectory": manifest["trajectory"], "step": manifest["step"], "k": k, **boot})
        formal = inventory_record["formal_report"]
        base_ap50 = ap50_value(formal["metrics"]["Base"]) if formal.get("metrics") else math.nan
        novel_ap50 = ap50_value(formal["metrics"]["Novel"]) if formal.get("metrics") else math.nan
        checkpoint_rows.append(
            {
                "checkpoint_id": checkpoint_id,
                "trajectory": manifest["trajectory"],
                "step": int(manifest["step"]),
                "checkpoint_sha256": manifest["checkpoint_sha256"],
                "drift_top50": float(overall[50]["drift_mean"]),
                "drift_top100": float(overall[100]["drift_mean"]),
                "drift_top300": float(overall[300]["drift_mean"]),
                "bootstrap": bootstraps[300],
                "base_ap50": base_ap50,
                "novel_ap50": novel_ap50,
                "base_adaptation": base_ap50 - teacher_base if math.isfinite(base_ap50) else math.nan,
                "novel_forgetting": teacher_novel - novel_ap50 if math.isfinite(novel_ap50) else math.nan,
                "formal_report_status": formal["status"],
                "student_manifest": str(manifest_path),
                "student_manifest_sha256": file_sha256(manifest_path),
            }
        )

    checkpoint_rows.sort(key=checkpoint_order)
    all_metric_rows.sort(key=lambda row: (*checkpoint_order(row), int(row["k"]), str(row["scope"])))
    plots = make_plots(output, all_metric_rows)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "kind": "p0_3_prompt_aligned_feature_drift_report",
        "status": "PASS",
        "created_unix": time.time(),
        "evidence_class": "DESCRIPTIVE_SINGLE_SEED_MECHANISM_SCREENING",
        "inventory": {"path": str(inventory_path), "sha256": inventory_sha},
        "teacher_cache": {
            "manifest_path": str(teacher_root / "teacher.manifest.json"),
            "manifest_sha256": teacher_manifest_sha,
            "checkpoint_sha256": teacher["teacher_checkpoint_sha256"],
            "subset_size": teacher["subset"]["size"],
            "subset_image_ids_sha256": teacher["subset"]["selected_image_ids_sha256"],
            "selection": teacher["selection"],
            "feature": teacher["feature"],
            "transient_large_files_retained": False,
        },
        "zero_shot_formal_reference": {
            "base_ap50": teacher_base,
            "novel_ap50": teacher_novel,
            "report": inventory["teacher_formal_report"],
            "direct_feature_drift": 0.0,
        },
        "checkpoints": checkpoint_rows,
        "image_bootstrap": {
            "replicates": args.bootstrap_replicates,
            "seed": args.seed,
            "unit": "image",
            "paired_across_all_checkpoints_and_k": True,
            "image_ids_sha256": sequence_sha256(expected_image_ids),
            "interpretation": "evaluation-subset uncertainty only; not training-seed uncertainty",
        },
        "interpretation_limits": [
            "P0-3 is descriptive and single-seed.",
            "Correlation or visual co-movement between drift and forgetting is not causality.",
            "This output cannot identify a causal module.",
            "FL rounds are correlated trajectory points, not independent experimental replicates.",
            "Heterogeneity comparisons require P0-4 within-path and matched-Base-adaptation analysis.",
            "Central epoch0/3/6/9 lack formal Base/Novel AP; P0-4 must evaluate those saved checkpoints on compute nodes before a within-Central association claim.",
        ],
        "next_stage": "P0-4 confounder-aware association across and within trajectories",
        "plots": plots,
    }
    atomic_json(summary, output / "p0_3_summary.json")
    checkpoint_csv_rows = []
    for row in checkpoint_rows:
        flat = dict(row)
        flat.pop("bootstrap")
        flat.update({f"top300_{key}": value for key, value in row["bootstrap"].items()})
        checkpoint_csv_rows.append(flat)
    write_csv(output / "p0_3_checkpoints.csv", checkpoint_csv_rows, list(checkpoint_csv_rows[0]))
    write_csv(output / "p0_3_feature_summary.csv", all_metric_rows, list(all_metric_rows[0]))
    write_csv(output / "p0_3_image_bootstrap.csv", bootstrap_rows, list(bootstrap_rows[0]))
    (output / "P0_3_PROMPT_FEATURE_DRIFT_REPORT.md").write_text(
        markdown_report(checkpoint_rows, teacher_base, teacher_novel, plots), encoding="utf-8"
    )
    upload_wandb(args, summary, output, plots)
    print(
        json.dumps(
            {
                "status": "PASS",
                "checkpoints": len(checkpoint_rows),
                "evidence": summary["evidence_class"],
                "next_stage": summary["next_stage"],
                "output": str(output),
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    audit = sub.add_parser("audit", aliases=["inventory"])
    audit.add_argument("--repo-root", required=True)
    audit.add_argument(
        "--teacher-checkpoint",
        "--zero-shot-checkpoint",
        dest="teacher_checkpoint",
        required=True,
    )
    audit.add_argument("--teacher-report", required=True)
    audit.add_argument("--all-ann", required=True)
    audit.add_argument("--base-ann", required=True)
    audit.add_argument("--novel-ann", required=True)
    audit.add_argument("--central-root", required=True)
    audit.add_argument("--fl-run", action="append", required=True, help="LABEL|ROOT")
    audit.add_argument("--expected-fl-rounds", type=int, default=12)
    audit.add_argument("--output", required=True)
    audit.set_defaults(func=command_audit)

    teacher = sub.add_parser("teacher")
    teacher.add_argument("--repo-root", required=True)
    teacher.add_argument("--checkpoint", required=True)
    teacher.add_argument("--all-ann", required=True)
    teacher.add_argument("--images-dir", required=True)
    teacher.add_argument("--output-dir", required=True)
    teacher.add_argument("--subset-size", type=int, default=2000)
    teacher.add_argument("--subset-method", choices=("hash",), default="hash")
    teacher.add_argument("--seed", type=int, default=3407)
    teacher.add_argument("--imgsz", type=int, default=640)
    teacher.add_argument("--batch", type=int, default=16)
    teacher.add_argument("--top-k", type=int, default=300)
    teacher.add_argument("--cache-dtype", choices=("float16", "float32"), default="float16")
    teacher.add_argument("--device", default="cuda:0")
    teacher.add_argument("--cpu-threads", type=int, default=3)
    teacher.set_defaults(func=command_teacher)

    student = sub.add_parser("student")
    student.add_argument("--repo-root", required=True)
    student.add_argument("--inventory", required=True)
    student.add_argument("--checkpoint-id", required=True)
    student.add_argument("--teacher-cache", required=True)
    student.add_argument("--output-dir", required=True)
    student.add_argument("--k-values", default="50,100,300")
    student.add_argument("--batch", type=int, default=16)
    student.add_argument("--device", default="cuda:0")
    student.add_argument("--cpu-threads", type=int, default=3)
    student.add_argument("--seed", type=int, default=3407)
    student.set_defaults(func=command_student)

    report = sub.add_parser("report")
    report.add_argument("--inventory", required=True)
    report.add_argument("--teacher-cache", required=True)
    report.add_argument("--student-root", required=True)
    report.add_argument("--output-dir", required=True)
    report.add_argument("--bootstrap-replicates", type=int, default=2000)
    report.add_argument("--seed", type=int, default=3407)
    report.add_argument("--wandb-project", default="ovod_p0_prompt_feature_drift_v1")
    report.add_argument("--wandb-entity", default="")
    report.add_argument("--wandb-run-name", required=True)
    report.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    report.add_argument("--wandb-required", action="store_true")
    report.set_defaults(func=command_report)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    for name in ("batch", "cpu_threads", "imgsz", "subset_size", "top_k", "expected_fl_rounds"):
        if hasattr(args, name) and int(getattr(args, name)) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
