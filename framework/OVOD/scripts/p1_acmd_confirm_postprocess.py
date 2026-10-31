#!/usr/bin/env python3
"""Process-isolated, leakage-safe P1-2 ACMD-80 selection and outcome reveal.

``project-base`` is the only pre-eligibility process allowed to open formal
reports and emits a physically Base-only projection. ``prepare`` consumes only
that projection. After drift extraction, ``project-drift`` emits a physically
selector-only projection; ``select`` consumes only the two frozen projections.
Only a later, independent ``reveal`` process may open held-out outcomes.

This module deliberately uses only the Python standard library.  It neither
loads a model nor creates a teacher cache; the Slurm orchestrator supplies an
authenticated cache (rebuilding it with the registered P0-3 protocol when the
large transient cache was not retained) and invokes the existing P0-3
student/report commands between these two phases.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


SCHEMA_VERSION = 1
DEFAULT_ROUNDS = 12
LOCKED_RHO = 0.80
LOCKED_FIXED_ROUND = 2
PRACTICAL_MARGIN = 0.005
NONINFERIOR_MARGIN = -0.002
DRIFT_RECONSTRUCTION_TOLERANCE = 3e-5
EXPECTED_IMAGES = 4836
EXPECTED_SPLIT_COUNTS = {"Base": 48, "Novel": 17, "All": 65}
EXPECTED_K = (50, 100, 300)
EXPECTED_TRAINING_SEEDS = (1729, 7919)
EXPECTED_PARTITION_SEED = 3407
EXPECTED_INITIAL_CHECKPOINT_SHA256 = (
    "654db9322833dcd3b71893938edb181500fe17abb381d1b37d25c2b823fa6c4a"
)
EXPECTED_OWNER_ASSIGNMENT_SHA256 = (
    "f1c907fc0e335caf5f1c7ca624c117c6c2a772f235ecc980c380a2bf0d30e5cb"
)

CANDIDATE_NAME = "p1_acmd_candidate_manifest.base_only.json"
CANDIDATE_SHA_NAME = CANDIDATE_NAME + ".sha256"
INVENTORY_NAME = "p1_acmd_drift_inventory.json"
QUEUE_NAME = "p1_acmd_checkpoint_queue.txt"
PREPARE_SUMMARY_NAME = "p1_acmd_prepare_summary.json"
SELECTION_NAME = "p1_acmd_selection_manifest.json"
SELECTION_SHA_NAME = SELECTION_NAME + ".sha256"
RESULT_JSON_NAME = "p1_acmd_result.json"
RESULT_CSV_NAME = "p1_acmd_results.csv"
BASE_PROJECTION_NAME = "p1_acmd_base_projection.json"
BASE_PROJECTION_SHA_NAME = BASE_PROJECTION_NAME + ".sha256"
DRIFT_PROJECTION_NAME = "p1_acmd_drift_projection.json"
DRIFT_PROJECTION_SHA_NAME = DRIFT_PROJECTION_NAME + ".sha256"


class ProtocolError(RuntimeError):
    """An input violates the preregistered P1-2 protocol."""


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ProtocolError(f"cannot read JSON {path}: {exc}") from exc


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def runner_canonical_sha256(payload: Any) -> str:
    """Match run_federated_p1.py's immutable-protocol canonicalization exactly."""
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path: Path, payload: Any) -> None:
    atomic_text(
        path,
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
    )


def atomic_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    if not rows:
        raise ProtocolError(f"refusing to write empty CSV {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def finite_number(value: Any, label: str, *, low: float | None = None, high: float | None = None) -> float:
    if isinstance(value, bool):
        raise ProtocolError(f"{label} is boolean, not numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ProtocolError(f"{label} is not numeric: {value!r}") from exc
    if not math.isfinite(result):
        raise ProtocolError(f"{label} is not finite: {result}")
    if low is not None and result < low:
        raise ProtocolError(f"{label}={result} is below {low}")
    if high is not None and result > high:
        raise ProtocolError(f"{label}={result} is above {high}")
    return result


def int_exact(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise ProtocolError(f"{label} is boolean")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ProtocolError(f"{label} is not an integer: {value!r}") from exc
    if isinstance(value, float) and value != result:
        raise ProtocolError(f"{label} is not integral: {value!r}")
    return result


def resolve_existing(raw: Any, *, relative_to: Path, root: Path, label: str) -> Path:
    if not isinstance(raw, (str, os.PathLike)) or not str(raw).strip():
        raise ProtocolError(f"{label} path is missing")
    candidate = Path(str(raw)).expanduser()
    choices = [candidate] if candidate.is_absolute() else [relative_to / candidate, root / candidate]
    for choice in choices:
        resolved = choice.resolve()
        if resolved.is_file():
            return resolved
    raise FileNotFoundError(f"{label} does not resolve to a file: {raw!r}")


def require_inside(path: Path, root: Path, label: str) -> None:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise ProtocolError(f"{label} escapes run directory: {path}") from exc


def ap50(split_record: Mapping[str, Any], label: str) -> float:
    metrics = split_record.get("metrics")
    if not isinstance(metrics, Mapping):
        raise ProtocolError(f"{label}.metrics is missing")
    return finite_number(metrics.get("AP50"), f"{label}.AP50", low=0.0, high=1.0)


def structural_head(signature: Any) -> Any:
    if not isinstance(signature, Mapping):
        return signature
    return {key: value for key, value in signature.items() if key != "nc"}


def validate_formal_report(
    path: Path,
    *,
    expected_checkpoint_sha: str,
    expected_all_ann_sha: str,
    category_ids: Sequence[int],
    expected_report_sha: str | None = None,
) -> tuple[Mapping[str, Any], str]:
    """Authenticate a canonical All-65 report without returning outcome metrics."""

    path = path.resolve()
    actual_sha = sha256_file(path)
    if expected_report_sha and actual_sha != expected_report_sha:
        raise ProtocolError(
            f"formal report SHA mismatch: expected={expected_report_sha} actual={actual_sha} path={path}"
        )
    payload = load_json(path)
    if not isinstance(payload, Mapping):
        raise ProtocolError(f"formal report is not an object: {path}")
    manifest = payload.get("manifest")
    inference = manifest.get("inference") if isinstance(manifest, Mapping) else None
    evaluation = payload.get("evaluation")
    if not isinstance(manifest, Mapping) or not isinstance(inference, Mapping):
        raise ProtocolError(f"formal report lacks manifest/inference: {path}")
    if not isinstance(evaluation, Mapping):
        raise ProtocolError(f"formal report lacks evaluation: {path}")

    image_ids = manifest.get("image_ids", [])
    direct_read_only = (
        bool(manifest.get("learned_state_sha256_before"))
        and bool(manifest.get("head_before"))
        and manifest.get("learned_state_sha256_before")
        == manifest.get("learned_state_sha256_after")
        and structural_head(manifest.get("head_before"))
        == structural_head(manifest.get("head_after"))
    )
    merged_read_only = (
        manifest.get("kind") == "ovcoco_merged_predictions"
        and isinstance(manifest.get("source_shards"), list)
        and len(manifest.get("source_shards", [])) in {1, 4}
        and payload.get("passed_prompt_guard") is True
    )
    prediction_record = payload.get("predictions")
    checks = {
        "checkpoint_sha": manifest.get("checkpoint_sha256") == expected_checkpoint_sha,
        "annotation_sha": manifest.get("all_ann_sha256") == expected_all_ann_sha,
        "category_order": list(manifest.get("category_ids", [])) == list(category_ids),
        "validation_image_count": len(image_ids) == EXPECTED_IMAGES
        and len({int(item) for item in image_ids}) == EXPECTED_IMAGES,
        "full_evaluation": payload.get("partial_evaluation") is False,
        "single_prediction_set": payload.get("single_prediction_set") is True,
        "prompt_guard": payload.get("passed_prompt_guard") is True,
        "vocabulary": inference.get("vocabulary") == "All-65",
        "imgsz": int_exact(inference.get("imgsz", -1), "inference.imgsz") == 640,
        "conf": finite_number(inference.get("conf"), "inference.conf") == 0.001,
        "iou": finite_number(inference.get("iou"), "inference.iou") == 0.7,
        "max_det": int_exact(inference.get("max_det", -1), "inference.max_det") == 300,
        "unfused": inference.get("fuse") is False,
        "float32_inference": inference.get("half") is False,
        "class_aware_nms": inference.get("agnostic_nms") is False,
        "no_augmentation": inference.get("augment") is False,
        "checkpoint_sha_after": manifest.get("checkpoint_sha256_after", expected_checkpoint_sha)
        == expected_checkpoint_sha,
        "read_only_guard": bool(direct_read_only or merged_read_only),
        "prediction_sha_recorded": isinstance(prediction_record, Mapping)
        and bool(re.fullmatch(r"[0-9a-f]{64}", str(prediction_record.get("sha256", "")))),
    }
    for split, count in EXPECTED_SPLIT_COUNTS.items():
        record = evaluation.get(split)
        if not isinstance(record, Mapping):
            raise ProtocolError(f"formal report lacks evaluation.{split}: {path}")
        checks[f"{split.lower()}_category_count"] = int_exact(
            record.get("category_count", -1), f"evaluation.{split}.category_count"
        ) == count
        checks[f"{split.lower()}_image_count"] = int_exact(
            record.get("image_count", -1), f"evaluation.{split}.image_count"
        ) == EXPECTED_IMAGES
        # Validate AP50 existence/range for every split, but callers decide
        # which split may be consumed by a selector.
        ap50(record, f"evaluation.{split}")
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise ProtocolError(f"formal report protocol checks failed for {path}: {failed}")
    return payload, actual_sha


def template_definition(template: Mapping[str, Any]) -> tuple[str, list[int]]:
    if template.get("kind") != "p0_3_checkpoint_inventory" or template.get("status") != "PASS":
        raise ProtocolError("P0-3 inventory template is not a passing checkpoint inventory")
    all_sha = str(template.get("all_ann_sha256", ""))
    categories = template.get("category_ids")
    if not re.fullmatch(r"[0-9a-f]{64}", all_sha) or not isinstance(categories, list):
        raise ProtocolError("P0-3 inventory template lacks All-65 provenance")
    if len(categories) != 65 or len(set(int(item) for item in categories)) != 65:
        raise ProtocolError("P0-3 inventory template category order is not exactly All-65")
    for key in ("teacher_checkpoint_sha256", "repo_python_source_tree", "prompt_guard_source"):
        if key not in template:
            raise ProtocolError(f"P0-3 inventory template lacks {key}")
    return all_sha, [int(item) for item in categories]


def validate_locked_training_protocol(
    run_manifest: Mapping[str, Any], *, trajectory: str
) -> dict[str, Any]:
    """Fail closed unless the run is exactly one preregistered P1-2 block."""

    protocol = run_manifest.get("protocol")
    if not isinstance(protocol, Mapping):
        raise ProtocolError("run manifest lacks immutable protocol")
    seed = int_exact(protocol.get("seed"), "protocol.seed")
    if seed not in EXPECTED_TRAINING_SEEDS:
        raise ProtocolError(
            f"training seed {seed} is not preregistered {list(EXPECTED_TRAINING_SEEDS)}"
        )
    expected_condition = "iid" if trajectory == "iid" else "severe"
    locked = {
        "name": "ovod_strict_fedavg",
        "version": 1,
        "condition": expected_condition,
        "client_count": 4,
        "local_epochs": 1,
        "participation_rate": 1.0,
        "total_rounds": 12,
        "aggregation": "sample_size_weighted_fedavg",
        "non_floating_policy": "require-equal",
        "initial_checkpoint_sha256": EXPECTED_INITIAL_CHECKPOINT_SHA256,
        "prompt_guard_required": True,
        "batch_per_client": 16,
        "imgsz": 640,
        "workers_per_client": 8,
        "cpus_per_client": 12,
        "artifact_retention": "compact",
        "client_wandb": False,
    }
    mismatches = {
        key: {"expected": expected, "actual": protocol.get(key)}
        for key, expected in locked.items()
        if protocol.get(key) != expected
    }
    if mismatches:
        raise ProtocolError(f"locked training protocol mismatch: {mismatches}")
    initial_path = Path(str(protocol.get("initial_checkpoint", ""))).expanduser().resolve()
    if not initial_path.is_file() or sha256_file(initial_path) != EXPECTED_INITIAL_CHECKPOINT_SHA256:
        raise ProtocolError("initial checkpoint path/SHA is not the locked pretrained anchor")

    extras = protocol.get("train_extra_args")
    if not isinstance(extras, list):
        raise ProtocolError("protocol.train_extra_args is not a list")
    required_extra_tokens = {
        "--optimizer", "AdamW", "--lr0", "0.0002", "--lrf", "1.0",
        "--weight-decay", "0.025", "--patience", "0", "--close-mosaic",
        "--save-period", "-1", "--val-interval", "1", "--no-plots",
        "--deterministic", "--amp", "--embedding-cache-policy", "check",
    }
    if not required_extra_tokens.issubset({str(item) for item in extras}):
        raise ProtocolError("training extras differ from the locked P1-2 optimizer/configuration")

    partition_path = Path(str(protocol.get("partition_manifest", ""))).expanduser().resolve()
    if not partition_path.is_file():
        raise ProtocolError("locked partition manifest is missing")
    partition_sha = sha256_file(partition_path)
    if partition_sha != protocol.get("partition_manifest_sha256"):
        raise ProtocolError("partition manifest SHA mismatch")
    partition_meta = load_json(partition_path)
    if not isinstance(partition_meta, Mapping) or partition_meta.get("audit_pass") is not True:
        raise ProtocolError("partition meta is not audit PASS")
    partition = partition_meta.get("partition")
    if not isinstance(partition, Mapping):
        raise ProtocolError("partition meta lacks partition definition")
    if int_exact(partition.get("seed"), "partition.seed") != EXPECTED_PARTITION_SEED:
        raise ProtocolError("partition seed is not the fixed seed 3407")
    if int_exact(partition.get("num_clients"), "partition.num_clients") != 4:
        raise ProtocolError("partition does not contain four clients")
    qa = protocol.get("partition_qa_evidence")
    if not isinstance(qa, Mapping):
        raise ProtocolError("protocol lacks partition QA evidence")
    if qa.get("meta_sha256") != partition_sha or int_exact(qa.get("seed"), "partition QA seed") != EXPECTED_PARTITION_SEED:
        raise ProtocolError("partition QA evidence does not authenticate fixed partition")
    for key in ("audit", "index"):
        evidence_path = Path(str(qa.get(key, ""))).expanduser().resolve()
        if not evidence_path.is_file() or sha256_file(evidence_path) != qa.get(f"{key}_sha256"):
            raise ProtocolError(f"partition QA {key} provenance mismatch")

    assignment_path = partition_path.parent / "assignment.csv"
    if not assignment_path.is_file():
        raise ProtocolError("partition assignment.csv is missing")
    assignment_sha = sha256_file(assignment_path)
    if partition_meta.get("assignment_sha256") != assignment_sha:
        raise ProtocolError("partition assignment SHA is not authenticated by meta")
    method = str(partition.get("method", ""))
    if trajectory == "extreme":
        if method != "base_category_owner_shards_multilabel_whole_image_assignment":
            raise ProtocolError("Extreme trajectory is not the locked owner-shard method")
        if partition.get("atomic_unit") != "image" or assignment_sha != EXPECTED_OWNER_ASSIGNMENT_SHA256:
            raise ProtocolError("Extreme owner assignment is not the registered whole-image artifact")
    elif method == "base_category_owner_shards_multilabel_whole_image_assignment":
        raise ProtocolError("IID trajectory points to the owner-extreme partition")

    clients = protocol.get("clients")
    if not isinstance(clients, list) or len(clients) != 4:
        raise ProtocolError("protocol does not authenticate four clients")
    data_view = protocol.get("client_data_view")
    if isinstance(data_view, Mapping):
        if data_view.get("kind") != "p1_node_local_client_data_view":
            raise ProtocolError("client data-view kind is invalid")
        stable = data_view.get("protocol_payload")
        if not isinstance(stable, Mapping):
            raise ProtocolError("client data-view lacks stable protocol payload")
        stable_sha = str(data_view.get("protocol_sha256", ""))
        if runner_canonical_sha256(stable) != stable_sha:
            raise ProtocolError("client data-view canonical protocol SHA mismatch")
        if data_view.get("runtime_paths_excluded_from_protocol_fingerprint") is not True:
            raise ProtocolError("node-local runtime paths were not excluded from protocol")
        stable_clients = stable.get("clients")
        if not isinstance(stable_clients, list) or stable_clients != clients:
            raise ProtocolError("run protocol clients differ from stable data-view clients")
        by_id = {
            int_exact(item.get("client_id"), "client_id"): item
            for item in stable_clients if isinstance(item, Mapping)
        }
        if set(by_id) != {1, 2, 3, 4}:
            raise ProtocolError("stable data-view client IDs are not exactly 1..4")
        source_ids: list[int] = []
        for client_id, item in by_id.items():
            source_ids.append(int_exact(item.get("source_client_id"), f"client {client_id} source ID"))
            if int_exact(item.get("sample_count"), f"client {client_id} sample count") <= 0:
                raise ProtocolError(f"client {client_id} sample count is not positive")
            relative = str(item.get("data_yaml_relative", ""))
            if not relative or Path(relative).is_absolute() or ".." in Path(relative).parts:
                raise ProtocolError(f"client {client_id} stable YAML path is unsafe")
            if not re.fullmatch(r"[0-9a-f]{64}", str(item.get("normalized_data_yaml_sha256", ""))):
                raise ProtocolError(f"client {client_id} normalized YAML SHA is missing")
            train = item.get("train")
            if not isinstance(train, Mapping) or int_exact(train.get("image_count"), "train image count") != int(item["sample_count"]):
                raise ProtocolError(f"client {client_id} stable train count mismatch")
        if len(set(source_ids)) != 4 or sorted(source_ids) not in ([0, 1, 2, 3], [1, 2, 3, 4]):
            raise ProtocolError("stable data-view source client IDs are invalid")
        if stable.get("partition_seed") != EXPECTED_PARTITION_SEED:
            raise ProtocolError("client data-view partition seed mismatch")
        expected_dir = "iid" if trajectory == "iid" else "noniid_severe"
        if stable.get("condition_dir") != expected_dir:
            raise ProtocolError("client data-view condition does not match trajectory")
        if stable.get("writes_to_canonical_partition") is not False:
            raise ProtocolError("client data-view permits writes to canonical partition")
        if stable.get("label_cache_policy") != "unique node-local client/source/split parent":
            raise ProtocolError("client data-view cache policy is not the locked node-local policy")
        canonical_inputs = stable.get("canonical_inputs")
        expected_canonical = {
            "meta_sha256": partition_sha,
            "index_sha256": qa.get("index_sha256"),
            "audit_sha256": qa.get("audit_sha256"),
            "assignment_sha256": assignment_sha,
        }
        if not isinstance(canonical_inputs, Mapping) or any(
            canonical_inputs.get(key) != value for key, value in expected_canonical.items()
        ) or not re.fullmatch(r"[0-9a-f]{64}", str(canonical_inputs.get("validation_list_sha256", ""))):
            raise ProtocolError("client data-view canonical input provenance mismatch")
    else:
        # Backward-compatible retained runs without the node-local stable view.
        for index, client in enumerate(clients):
            if not isinstance(client, Mapping):
                raise ProtocolError(f"client {index} provenance is malformed")
            yaml_path = Path(str(client.get("data_yaml", ""))).expanduser().resolve()
            if not yaml_path.is_file() or sha256_file(yaml_path) != client.get("data_yaml_sha256"):
                raise ProtocolError(f"client {index} YAML provenance mismatch")

    fingerprint = str(run_manifest.get("protocol_fingerprint", ""))
    if not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        raise ProtocolError("run protocol fingerprint is missing/invalid")
    if runner_canonical_sha256(protocol) != fingerprint:
        raise ProtocolError("run protocol fingerprint does not match canonical payload")
    return {
        "training_seed": seed,
        "trajectory": trajectory,
        "condition": expected_condition,
        "protocol_fingerprint": fingerprint,
        "initial_checkpoint_sha256": EXPECTED_INITIAL_CHECKPOINT_SHA256,
        "partition_seed": EXPECTED_PARTITION_SEED,
        "partition_manifest_sha256": partition_sha,
        "partition_assignment_sha256": assignment_sha,
        "partition_method": method,
    }


def read_run_rounds(
    run_dir: Path,
    template: Mapping[str, Any],
    *,
    expected_rounds: int,
    trajectory: str,
) -> tuple[Mapping[str, Any], list[dict[str, Any]], dict[str, Any]]:
    run_dir = run_dir.resolve()
    run_manifest_path = run_dir / "run_manifest.json"
    run_manifest = load_json(run_manifest_path)
    if not isinstance(run_manifest, Mapping) or run_manifest.get("status") != "complete":
        raise ProtocolError("run_manifest.json is not complete")
    protocol = run_manifest.get("protocol")
    if not isinstance(protocol, Mapping):
        raise ProtocolError("run manifest lacks immutable protocol")
    if int_exact(protocol.get("total_rounds", -1), "protocol.total_rounds") != expected_rounds:
        raise ProtocolError("run does not contain the locked total of 12 rounds")
    if int_exact(protocol.get("local_epochs", -1), "protocol.local_epochs") != 1:
        raise ProtocolError("run does not use one local epoch")
    if int_exact(protocol.get("client_count", -1), "protocol.client_count") != 4:
        raise ProtocolError("run does not use four clients")
    if finite_number(protocol.get("participation_rate"), "protocol.participation_rate") != 1.0:
        raise ProtocolError("run does not use full participation")
    protocol_summary = validate_locked_training_protocol(run_manifest, trajectory=trajectory)

    all_sha, categories = template_definition(template)
    records: list[dict[str, Any]] = []
    for round_id in range(1, expected_rounds + 1):
        round_manifest_path = run_dir / "rounds" / f"round_{round_id:04d}" / "round_manifest.json"
        round_manifest = load_json(round_manifest_path)
        if not isinstance(round_manifest, Mapping):
            raise ProtocolError(f"round {round_id} manifest is not an object")
        if round_manifest.get("status") != "complete":
            raise ProtocolError(f"round {round_id} is not complete")
        if int_exact(round_manifest.get("round", -1), f"round {round_id}") != round_id:
            raise ProtocolError(f"round manifest index mismatch at {round_id}")
        checkpoint = resolve_existing(
            round_manifest.get("global_checkpoint"),
            relative_to=round_manifest_path.parent,
            root=run_dir,
            label=f"round {round_id} global checkpoint",
        )
        require_inside(checkpoint, run_dir, f"round {round_id} checkpoint")
        canonical_checkpoint = (run_dir / "global_checkpoints" / f"global_round_{round_id:04d}.pt").resolve()
        if checkpoint != canonical_checkpoint:
            raise ProtocolError(f"round {round_id} does not reference its canonical global checkpoint")
        expected_checkpoint_sha = str(round_manifest.get("global_checkpoint_sha256", ""))
        checkpoint_sha = sha256_file(checkpoint)
        if checkpoint_sha != expected_checkpoint_sha:
            raise ProtocolError(f"round {round_id} checkpoint SHA mismatch")

        evaluation = round_manifest.get("ovcoco_evaluation")
        if not isinstance(evaluation, Mapping):
            raise ProtocolError(f"round {round_id} lacks formal evaluation provenance")
        if evaluation.get("partial_evaluation") is not False:
            raise ProtocolError(f"round {round_id} evaluation is partial")
        if evaluation.get("checkpoint_sha256") != checkpoint_sha:
            raise ProtocolError(f"round {round_id} evaluation/checkpoint SHA mismatch")
        report = resolve_existing(
            evaluation.get("report_path"),
            relative_to=round_manifest_path.parent,
            root=run_dir,
            label=f"round {round_id} formal report",
        )
        require_inside(report, run_dir, f"round {round_id} formal report")
        expected_report_sha = str(evaluation.get("report_sha256", ""))
        if not re.fullmatch(r"[0-9a-f]{64}", expected_report_sha):
            raise ProtocolError(f"round {round_id} lacks a canonical formal report SHA256")
        formal, report_sha = validate_formal_report(
            report,
            expected_checkpoint_sha=checkpoint_sha,
            expected_all_ann_sha=all_sha,
            category_ids=categories,
            expected_report_sha=expected_report_sha,
        )
        base_value = ap50(formal["evaluation"]["Base"], f"round {round_id} Base")
        records.append(
            {
                "checkpoint_id": f"{trajectory}_r{round_id:02d}",
                "trajectory": trajectory,
                "round": round_id,
                "checkpoint_path": str(checkpoint),
                "checkpoint_sha256": checkpoint_sha,
                "formal_report_path": str(report),
                "formal_report_sha256": report_sha,
                "round_manifest_path": str(round_manifest_path.resolve()),
                "round_manifest_sha256": sha256_file(round_manifest_path),
                "base_ap50": base_value,
            }
        )

    final_checkpoint = records[-1]["checkpoint_path"]
    if Path(str(run_manifest.get("final_checkpoint", ""))).resolve() != Path(final_checkpoint).resolve():
        raise ProtocolError("run manifest final checkpoint is not canonical round 12")
    if run_manifest.get("final_checkpoint_sha256") != records[-1]["checkpoint_sha256"]:
        raise ProtocolError("run manifest final checkpoint SHA mismatch")
    return run_manifest, records, protocol_summary


def forbidden_key_paths(value: Any, prefix: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            key_text = str(key)
            path = f"{prefix}.{key_text}" if prefix else key_text
            if "novel" in key_text.lower():
                found.append(path)
            found.extend(forbidden_key_paths(child, path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(forbidden_key_paths(child, f"{prefix}[{index}]"))
    return found


def assert_physically_blinded(value: Any, label: str) -> None:
    forbidden = forbidden_key_paths(value)
    if forbidden:
        raise ProtocolError(f"{label} contains forbidden keys: {forbidden}")
    # This intentionally also rejects paths/free text containing the split
    # name. A selector input therefore cannot even point at a full outcome file.
    if "novel" in json.dumps(value, ensure_ascii=True, sort_keys=True).lower():
        raise ProtocolError(f"{label} physically contains forbidden split text")


def output_dir(path: str) -> Path:
    result = Path(path).expanduser().resolve()
    result.mkdir(parents=True, exist_ok=True)
    if not result.is_dir():
        raise NotADirectoryError(result)
    return result


def prepare(args: argparse.Namespace) -> int:
    raise ProtocolError("retired monolithic prepare; use project-base then prepare")
    if not math.isclose(args.rho, LOCKED_RHO, rel_tol=0.0, abs_tol=1e-15):
        raise ProtocolError(f"P1-2 locks rho={LOCKED_RHO}; got {args.rho}")
    if args.rounds != DEFAULT_ROUNDS:
        raise ProtocolError(f"P1-2 locks {DEFAULT_ROUNDS} rounds; got {args.rounds}")
    run_dir = Path(args.run_dir).expanduser().resolve()
    zero_path = Path(args.zero_shot_report).expanduser().resolve()
    template_path = Path(args.p0_3_inventory_template).expanduser().resolve()
    out = output_dir(args.output_dir)
    template = load_json(template_path)
    if not isinstance(template, Mapping):
        raise ProtocolError("P0-3 inventory template must be an object")
    all_sha, categories = template_definition(template)
    teacher_record = template.get("teacher_formal_report")
    if not isinstance(teacher_record, Mapping) or teacher_record.get("status") != "VALID":
        raise ProtocolError("P0-3 template lacks a validated zero-shot formal report")
    if not re.fullmatch(r"[0-9a-f]{64}", str(teacher_record.get("sha256", ""))):
        raise ProtocolError("P0-3 template lacks the zero-shot formal report SHA256")
    zero_payload, zero_sha = validate_formal_report(
        zero_path,
        expected_checkpoint_sha=str(template["teacher_checkpoint_sha256"]),
        expected_all_ann_sha=all_sha,
        category_ids=categories,
        expected_report_sha=str(teacher_record.get("sha256", "")),
    )
    zero_base = ap50(zero_payload["evaluation"]["Base"], "zero-shot Base")
    run_manifest, rounds = read_run_rounds(
        run_dir, template, expected_rounds=args.rounds, trajectory=args.trajectory
    )

    peak_adaptation = max(row["base_ap50"] - zero_base for row in rounds)
    if peak_adaptation <= 0.0:
        raise ProtocolError("trajectory has no positive Base adaptation")
    threshold = args.rho * peak_adaptation
    base_rows: list[dict[str, Any]] = []
    for row in rounds:
        adaptation = row["base_ap50"] - zero_base
        eligible = adaptation + 1e-15 >= threshold
        base_rows.append(
            {
                "checkpoint_id": row["checkpoint_id"],
                "trajectory": row["trajectory"],
                "round": row["round"],
                "checkpoint_sha256": row["checkpoint_sha256"],
                "formal_report_sha256": row["formal_report_sha256"],
                "base_ap50": row["base_ap50"],
                "base_adaptation": adaptation,
                "eligible_acmd80": eligible,
            }
        )
    eligible_rows = [row for row in base_rows if row["eligible_acmd80"]]
    if not eligible_rows:
        raise ProtocolError("ACMD-80 has no eligible round")
    earliest = min(eligible_rows, key=lambda row: (int(row["round"]), str(row["checkpoint_id"])))
    fixed = next((row for row in base_rows if row["round"] == LOCKED_FIXED_ROUND), None)
    if fixed is None:
        raise ProtocolError("locked fixed round 2 is missing")

    eligible_ids = {str(row["checkpoint_id"]) for row in eligible_rows}
    source_by_id = {str(row["checkpoint_id"]): row for row in rounds}
    derived = copy.deepcopy(dict(template))
    derived["schema_version"] = SCHEMA_VERSION
    derived["kind"] = "p0_3_checkpoint_inventory"
    derived["status"] = "PASS"
    derived["created_unix"] = time.time()
    derived["analysis_source"] = {
        "path": str(Path(__file__).resolve()),
        "sha256": sha256_file(Path(__file__).resolve()),
        "size_bytes": Path(__file__).stat().st_size,
    }
    derived["source_inventory_template"] = {
        "path": str(template_path),
        "sha256": sha256_file(template_path),
    }
    derived.pop("central_root", None)
    derived["trajectory_root"] = str(run_dir)
    derived["expected_fl_rounds"] = args.rounds
    derived["checkpoints"] = []
    for candidate in eligible_rows:
        source = source_by_id[str(candidate["checkpoint_id"])]
        derived["checkpoints"].append(
            {
                "checkpoint_id": candidate["checkpoint_id"],
                "trajectory": candidate["trajectory"],
                "step": candidate["round"],
                "checkpoint_path": source["checkpoint_path"],
                "checkpoint_sha256": source["checkpoint_sha256"],
                # P0 report must not carry held-out checkpoint outcomes into
                # the selector. Formal outcomes are joined only by finalize.
                "formal_report": {
                    "status": "MISSING_ALLOWED",
                    "path": None,
                    "metrics": None,
                    "checks": {},
                },
                "round_manifest": {
                    "status": "VALID",
                    "path": source["round_manifest_path"],
                    "sha256": source["round_manifest_sha256"],
                    "checks": {"authenticated_before_selection": True},
                },
            }
        )
    if {str(item["checkpoint_id"]) for item in derived["checkpoints"]} != eligible_ids:
        raise ProtocolError("derived inventory checkpoint set differs from ACMD-80 eligibility")
    derived["invalid_formal_reports"] = []
    derived["invalid_round_manifests"] = []
    derived["scientific_scope"] = {
        "stage": "P1-2 confirmatory ACMD-80 drift measurement",
        "selector_outcome_blinding": "checkpoint formal metrics omitted from derived inventory",
        "training_seed": int_exact(run_manifest["protocol"].get("seed"), "training seed"),
        "single_trajectory": True,
        "causal_claim_permitted": False,
    }
    inventory_path = out / INVENTORY_NAME
    atomic_json(inventory_path, derived)
    inventory_sha = sha256_file(inventory_path)

    candidate_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "p1_2_acmd80_base_only_candidate_manifest",
        "status": "LOCKED_BASE_ONLY_BEFORE_DRIFT_SELECTION",
        "created_unix": time.time(),
        "trajectory": args.trajectory,
        "training_seed": int_exact(run_manifest["protocol"].get("seed"), "training seed"),
        "round_count": args.rounds,
        "retention_fraction": args.rho,
        "zero_shot_base_ap50": zero_base,
        "peak_base_adaptation": peak_adaptation,
        "adaptation_threshold": threshold,
        "eligible_checkpoint_ids": [row["checkpoint_id"] for row in eligible_rows],
        "base80_earliest_checkpoint_id": earliest["checkpoint_id"],
        "fixed_round_checkpoint_id": fixed["checkpoint_id"],
        "selector_field_whitelist": [
            "checkpoint_id",
            "trajectory",
            "round",
            "checkpoint_sha256",
            "base_ap50",
            "base_adaptation",
            "eligible_acmd80",
        ],
        "candidates": base_rows,
        "source_sha256": {
            "run_manifest": sha256_file(run_dir / "run_manifest.json"),
            "zero_shot_formal_report": zero_sha,
            "p0_3_inventory_template": sha256_file(template_path),
            "derived_drift_inventory": inventory_sha,
            "analysis_code": sha256_file(Path(__file__).resolve()),
        },
    }
    forbidden = forbidden_key_paths(candidate_payload)
    if forbidden:
        raise ProtocolError(f"Base-only candidate manifest contains forbidden keys: {forbidden}")
    candidate_payload["frozen_payload_sha256"] = canonical_sha256(candidate_payload)
    candidate_path = out / CANDIDATE_NAME
    atomic_json(candidate_path, candidate_payload)
    candidate_sha = sha256_file(candidate_path)
    atomic_text(out / CANDIDATE_SHA_NAME, f"{candidate_sha}  {CANDIDATE_NAME}\n")
    atomic_text(out / QUEUE_NAME, "".join(f"{row['checkpoint_id']}\n" for row in eligible_rows))
    prepare_summary = {
        "schema_version": SCHEMA_VERSION,
        "kind": "p1_2_acmd80_prepare_summary",
        "status": "PASS",
        "trajectory": args.trajectory,
        "rounds_validated": len(rounds),
        "formal_reports_validated": len(rounds),
        "eligible_count": len(eligible_rows),
        "candidate_manifest": {"path": str(candidate_path), "sha256": candidate_sha},
        "drift_inventory": {"path": str(inventory_path), "sha256": inventory_sha},
        "checkpoint_queue": {
            "path": str(out / QUEUE_NAME),
            "sha256": sha256_file(out / QUEUE_NAME),
            "count": len(eligible_rows),
        },
    }
    atomic_json(out / PREPARE_SUMMARY_NAME, prepare_summary)
    print(json.dumps(prepare_summary, indent=2, sort_keys=True))
    return 0


def project_base(args: argparse.Namespace) -> int:
    """Privileged full-report reader that emits a physically Base-only file."""
    if args.rounds != DEFAULT_ROUNDS:
        raise ProtocolError(f"P1-2 locks {DEFAULT_ROUNDS} rounds")
    run_dir = Path(args.run_dir).expanduser().resolve()
    zero_path = Path(args.zero_shot_report).expanduser().resolve()
    template_path = Path(args.p0_3_inventory_template).expanduser().resolve()
    template = load_json(template_path)
    if not isinstance(template, Mapping):
        raise ProtocolError("P0 template is invalid")
    all_sha, categories = template_definition(template)
    teacher = template.get("teacher_formal_report")
    if not isinstance(teacher, Mapping) or teacher.get("status") != "VALID":
        raise ProtocolError("P0 template teacher report is not VALID")
    zero, zero_sha = validate_formal_report(
        zero_path, expected_checkpoint_sha=str(template["teacher_checkpoint_sha256"]),
        expected_all_ann_sha=all_sha, category_ids=categories,
        expected_report_sha=str(teacher.get("sha256", "")),
    )
    run_manifest, rounds, protocol = read_run_rounds(
        run_dir, template, expected_rounds=args.rounds, trajectory=args.trajectory
    )
    projected_rounds = [
        {
            key: row[key]
            for key in (
                "checkpoint_id", "trajectory", "round", "checkpoint_path",
                "checkpoint_sha256", "formal_report_sha256",
                "round_manifest_path", "round_manifest_sha256", "base_ap50",
            )
        }
        for row in rounds
    ]
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "kind": "p1_2_base_only_projection",
        "status": "FROZEN_PROJECTION", "created_unix": time.time(),
        "trajectory": args.trajectory, "training_seed": protocol["training_seed"],
        "round_count": args.rounds,
        "zero_shot_base_ap50": ap50(zero["evaluation"]["Base"], "zero-shot Base"),
        "protocol": protocol, "rounds": projected_rounds,
        "source_sha256": {
            "run_manifest": sha256_file(run_dir / "run_manifest.json"),
            "zero_shot_formal_report": zero_sha,
            "p0_3_inventory_template": sha256_file(template_path),
            "analysis_code": sha256_file(Path(__file__).resolve()),
        },
    }
    assert_physically_blinded(payload, "Base projection")
    payload["frozen_payload_sha256"] = canonical_sha256(payload)
    out = output_dir(args.output_dir)
    path = out / BASE_PROJECTION_NAME
    atomic_json(path, payload)
    digest = sha256_file(path)
    atomic_text(out / BASE_PROJECTION_SHA_NAME, f"{digest}  {BASE_PROJECTION_NAME}\n")
    print(json.dumps({"status": "PASS", "projection": str(path), "sha256": digest}, indent=2))
    return 0


def load_frozen_projection(path: Path, kind: str) -> Mapping[str, Any]:
    payload = load_json(path)
    if not isinstance(payload, Mapping) or payload.get("kind") != kind or payload.get("status") != "FROZEN_PROJECTION":
        raise ProtocolError(f"invalid frozen projection: {path}")
    assert_physically_blinded(payload, "projection")
    frozen = dict(payload)
    expected = str(frozen.pop("frozen_payload_sha256", ""))
    if canonical_sha256(frozen) != expected:
        raise ProtocolError("projection frozen payload SHA mismatch")
    return payload


def prepare_projected(args: argparse.Namespace) -> int:
    """Selector preparation. Its sole scientific input is a Base-only projection."""
    if not math.isclose(args.rho, LOCKED_RHO, rel_tol=0.0, abs_tol=1e-15):
        raise ProtocolError(f"P1-2 locks rho={LOCKED_RHO}")
    projection_path = Path(args.base_projection).expanduser().resolve()
    projection = load_frozen_projection(projection_path, "p1_2_base_only_projection")
    rounds = projection.get("rounds")
    if not isinstance(rounds, list) or len(rounds) != DEFAULT_ROUNDS:
        raise ProtocolError("Base projection must contain exactly 12 rounds")
    zero_base = finite_number(projection.get("zero_shot_base_ap50"), "zero-shot Base", low=0, high=1)
    peak = max(finite_number(row.get("base_ap50"), "Base", low=0, high=1) - zero_base for row in rounds)
    if peak <= 0:
        raise ProtocolError("trajectory has no positive Base adaptation")
    threshold = LOCKED_RHO * peak
    base_rows: list[dict[str, Any]] = []
    for source in rounds:
        base = finite_number(source.get("base_ap50"), "Base", low=0, high=1)
        adaptation = base - zero_base
        base_rows.append({
            "checkpoint_id": source["checkpoint_id"], "trajectory": source["trajectory"],
            "round": int_exact(source["round"], "round"),
            "checkpoint_sha256": source["checkpoint_sha256"],
            "formal_report_sha256": source["formal_report_sha256"],
            "base_ap50": base, "base_adaptation": adaptation,
            "eligible_acmd80": adaptation + 1e-15 >= threshold,
        })
    eligible = [row for row in base_rows if row["eligible_acmd80"]]
    if not eligible:
        raise ProtocolError("ACMD-80 has no eligible checkpoint")
    earliest = min(eligible, key=lambda row: (int(row["round"]), str(row["checkpoint_id"])))
    fixed = next((row for row in base_rows if row["round"] == LOCKED_FIXED_ROUND), None)
    if fixed is None:
        raise ProtocolError("fixed round 2 is absent")
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "kind": "p1_2_acmd80_base_only_candidate_manifest",
        "status": "LOCKED_BASE_ONLY_BEFORE_DRIFT_SELECTION", "created_unix": time.time(),
        "trajectory": projection["trajectory"], "training_seed": projection["training_seed"],
        "round_count": DEFAULT_ROUNDS, "retention_fraction": LOCKED_RHO,
        "zero_shot_base_ap50": zero_base, "peak_base_adaptation": peak,
        "adaptation_threshold": threshold,
        "eligible_checkpoint_ids": [row["checkpoint_id"] for row in eligible],
        "base80_earliest_checkpoint_id": earliest["checkpoint_id"],
        "fixed_round_checkpoint_id": fixed["checkpoint_id"],
        "selector_field_whitelist": ["checkpoint_id", "trajectory", "round", "checkpoint_sha256", "base_ap50", "base_adaptation", "eligible_acmd80"],
        "candidates": base_rows,
        "source_sha256": {"base_projection": sha256_file(projection_path), **dict(projection["source_sha256"])},
    }
    assert_physically_blinded(payload, "candidate")
    payload["frozen_payload_sha256"] = canonical_sha256(payload)
    out = output_dir(args.output_dir)
    candidate_path = out / CANDIDATE_NAME
    atomic_json(candidate_path, payload)
    candidate_sha = sha256_file(candidate_path)
    atomic_text(out / CANDIDATE_SHA_NAME, f"{candidate_sha}  {CANDIDATE_NAME}\n")
    atomic_text(out / QUEUE_NAME, "".join(f"{row['checkpoint_id']}\n" for row in eligible))
    summary = {"schema_version": SCHEMA_VERSION, "kind": "p1_2_acmd80_prepare_summary", "status": "PASS",
               "trajectory": projection["trajectory"], "eligible_count": len(eligible),
               "base_projection_sha256": sha256_file(projection_path),
               "candidate_manifest": {"path": str(candidate_path), "sha256": candidate_sha},
               "checkpoint_queue": {"path": str(out / QUEUE_NAME), "sha256": sha256_file(out / QUEUE_NAME), "count": len(eligible)}}
    atomic_json(out / PREPARE_SUMMARY_NAME, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def build_inventory(args: argparse.Namespace) -> int:
    """Bridge frozen eligibility to the legacy P0 drift inventory (no selection)."""
    projection_path = Path(args.base_projection).expanduser().resolve()
    candidate_path = Path(args.candidate_manifest).expanduser().resolve()
    template_path = Path(args.p0_3_inventory_template).expanduser().resolve()
    projection = load_frozen_projection(projection_path, "p1_2_base_only_projection")
    candidate = load_frozen_candidate(candidate_path)
    if candidate.get("source_sha256", {}).get("base_projection") != sha256_file(projection_path):
        raise ProtocolError("candidate does not authenticate Base projection")
    template = load_json(template_path)
    if not isinstance(template, Mapping):
        raise ProtocolError("P0 template is invalid")
    template_definition(template)
    if sha256_file(template_path) != candidate["source_sha256"]["p0_3_inventory_template"]:
        raise ProtocolError("P0 template changed after projection")
    by_id = {str(row["checkpoint_id"]): row for row in projection["rounds"]}
    eligible = [row for row in candidate["candidates"] if row["eligible_acmd80"] is True]
    derived = copy.deepcopy(dict(template))
    derived.update({"schema_version": SCHEMA_VERSION, "kind": "p0_3_checkpoint_inventory", "status": "PASS", "created_unix": time.time(),
                    "analysis_source": {"path": str(Path(__file__).resolve()), "sha256": sha256_file(Path(__file__).resolve()), "size_bytes": Path(__file__).stat().st_size},
                    "source_inventory_template": {"path": str(template_path), "sha256": sha256_file(template_path)},
                    "expected_fl_rounds": DEFAULT_ROUNDS})
    derived["checkpoints"] = []
    for row in eligible:
        source = by_id[str(row["checkpoint_id"])]
        derived["checkpoints"].append({
            "checkpoint_id": row["checkpoint_id"], "trajectory": row["trajectory"], "step": row["round"],
            "checkpoint_path": source["checkpoint_path"], "checkpoint_sha256": source["checkpoint_sha256"],
            "formal_report": {"status": "MISSING_ALLOWED", "path": None, "metrics": None, "checks": {}},
            "round_manifest": {"status": "VALID", "path": source["round_manifest_path"], "sha256": source["round_manifest_sha256"], "checks": {"authenticated_before_selection": True}},
        })
    derived["invalid_formal_reports"] = []
    derived["invalid_round_manifests"] = []
    derived["scientific_scope"] = {"stage": "P1-2 drift after frozen Base eligibility", "candidate_manifest_sha256": sha256_file(candidate_path), "training_seed": candidate["training_seed"], "causal_claim_permitted": False}
    out = output_dir(args.output_dir)
    path = out / INVENTORY_NAME
    atomic_json(path, derived)
    print(json.dumps({"status": "PASS", "inventory": str(path), "sha256": sha256_file(path)}, indent=2))
    return 0


def read_csv_unique(path: Path, key: str) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or key not in reader.fieldnames:
            raise ProtocolError(f"CSV {path} lacks key column {key}")
        rows: dict[str, dict[str, str]] = {}
        for raw in reader:
            item = str(raw.get(key, ""))
            if not item or item in rows:
                raise ProtocolError(f"CSV {path} has missing/duplicate {key}={item!r}")
            rows[item] = dict(raw)
    return rows


def harmonic(base: float, outcome: float) -> float:
    denominator = base + outcome
    return 0.0 if denominator == 0.0 else 2.0 * base * outcome / denominator


def select_locked(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    if not rows:
        raise ProtocolError("ACMD-80 selection has no eligible drift rows")
    return min(
        rows,
        key=lambda row: (
            float(row["drift_k300_ci_high"]),
            float(row["drift_k300_point"]),
            -float(row["base_ap50"]),
            int(row["round"]),
            str(row["checkpoint_id"]),
        ),
    )


def load_frozen_candidate(path: Path) -> Mapping[str, Any]:
    payload = load_json(path)
    if not isinstance(payload, Mapping) or payload.get("kind") != "p1_2_acmd80_base_only_candidate_manifest" or payload.get("status") != "LOCKED_BASE_ONLY_BEFORE_DRIFT_SELECTION":
        raise ProtocolError("candidate manifest is invalid")
    assert_physically_blinded(payload, "candidate")
    frozen = dict(payload)
    digest = str(frozen.pop("frozen_payload_sha256", ""))
    if canonical_sha256(frozen) != digest:
        raise ProtocolError("candidate frozen payload SHA mismatch")
    return payload


def project_drift(args: argparse.Namespace) -> int:
    """Privileged legacy-P0 reader that emits a physically selector-only table."""
    candidate_path = Path(args.candidate_manifest).expanduser().resolve()
    inventory_path = Path(args.drift_inventory).expanduser().resolve()
    report_path = Path(args.drift_report).expanduser().resolve()
    csv_path = Path(args.drift_checkpoint_csv).expanduser().resolve()
    candidate = load_frozen_candidate(candidate_path)
    report = load_json(report_path)
    if not isinstance(report, Mapping) or report.get("kind") != "p0_3_prompt_aligned_feature_drift_report" or report.get("status") != "PASS":
        raise ProtocolError("P0 drift report is not PASS")
    record = report.get("inventory")
    if not isinstance(record, Mapping) or record.get("sha256") != sha256_file(inventory_path):
        raise ProtocolError("P0 drift report does not authenticate derived inventory")
    eligible_ids = [str(item) for item in candidate.get("eligible_checkpoint_ids", [])]
    csv_rows = read_csv_unique(csv_path, "checkpoint_id")
    report_raw = report.get("checkpoints")
    if not isinstance(report_raw, list):
        raise ProtocolError("P0 drift report lacks checkpoint rows")
    report_rows = {str(row.get("checkpoint_id", "")): row for row in report_raw if isinstance(row, Mapping)}
    if set(csv_rows) != set(eligible_ids) or set(report_rows) != set(eligible_ids):
        raise ProtocolError("drift checkpoint set differs from frozen Base eligibility")
    base_by_id = {str(row["checkpoint_id"]): row for row in candidate["candidates"]}
    rows: list[dict[str, Any]] = []
    for checkpoint_id in eligible_ids:
        base = base_by_id[checkpoint_id]
        csv_row = csv_rows[checkpoint_id]
        summary = report_rows[checkpoint_id]
        if base.get("eligible_acmd80") is not True:
            raise ProtocolError(f"{checkpoint_id} is not Base eligible")
        if str(csv_row.get("checkpoint_sha256")) != str(base["checkpoint_sha256"]) or str(summary.get("checkpoint_sha256")) != str(base["checkpoint_sha256"]):
            raise ProtocolError(f"{checkpoint_id} checkpoint SHA mismatch")
        point = finite_number(csv_row.get("top300_point"), f"{checkpoint_id}.K300 point", low=0, high=2)
        low = finite_number(csv_row.get("top300_ci_low"), f"{checkpoint_id}.K300 CI low", low=0, high=2)
        high = finite_number(csv_row.get("top300_ci_high"), f"{checkpoint_id}.K300 CI high", low=0, high=2)
        direct = finite_number(csv_row.get("drift_top300"), f"{checkpoint_id}.K300 direct", low=0, high=2)
        if not low <= point <= high or abs(point - direct) > DRIFT_RECONSTRUCTION_TOLERANCE:
            raise ProtocolError(f"{checkpoint_id} K300 reconstruction/CI failed")
        bootstrap = summary.get("bootstrap")
        if not isinstance(bootstrap, Mapping):
            raise ProtocolError(f"{checkpoint_id} lacks bootstrap")
        for key, expected in (("point", point), ("ci_low", low), ("ci_high", high)):
            if not math.isclose(finite_number(bootstrap.get(key), f"bootstrap.{key}"), expected, rel_tol=0, abs_tol=5e-12):
                raise ProtocolError(f"{checkpoint_id} CSV/report bootstrap mismatch")
        if int_exact(csv_row.get("top300_replicates"), "replicates") < 100 or csv_row.get("top300_resampling_unit") != "image":
            raise ProtocolError(f"{checkpoint_id} invalid image bootstrap")
        rows.append({
            "checkpoint_id": checkpoint_id, "checkpoint_sha256": base["checkpoint_sha256"],
            "trajectory": candidate["trajectory"], "round": int_exact(base["round"], "round"),
            "base_ap50": finite_number(base["base_ap50"], "Base", low=0, high=1),
            "base_adaptation": finite_number(base["base_adaptation"], "adaptation"),
            "drift_k300_point": point, "drift_k300_ci_low": low, "drift_k300_ci_high": high,
        })
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "kind": "p1_2_drift_only_projection",
        "status": "FROZEN_PROJECTION", "created_unix": time.time(),
        "trajectory": candidate["trajectory"], "training_seed": candidate["training_seed"],
        "candidate_manifest_sha256": sha256_file(candidate_path),
        "drift_inventory_sha256": sha256_file(inventory_path),
        "source_drift_report_sha256": sha256_file(report_path),
        "source_drift_checkpoint_csv_sha256": sha256_file(csv_path),
        "selector_field_whitelist": ["checkpoint_id", "checkpoint_sha256", "trajectory", "round", "base_ap50", "base_adaptation", "drift_k300_point", "drift_k300_ci_low", "drift_k300_ci_high"],
        "rows": rows,
    }
    assert_physically_blinded(payload, "drift projection")
    payload["frozen_payload_sha256"] = canonical_sha256(payload)
    out = output_dir(args.output_dir)
    path = out / DRIFT_PROJECTION_NAME
    atomic_json(path, payload)
    digest = sha256_file(path)
    atomic_text(out / DRIFT_PROJECTION_SHA_NAME, f"{digest}  {DRIFT_PROJECTION_NAME}\n")
    print(json.dumps({"status": "PASS", "projection": str(path), "sha256": digest}, indent=2))
    return 0


def select_projected(args: argparse.Namespace) -> int:
    """Blinded selector: it opens only two files that physically contain no held-out fields."""
    candidate_path = Path(args.candidate_manifest).expanduser().resolve()
    projection_path = Path(args.drift_projection).expanduser().resolve()
    candidate = load_frozen_candidate(candidate_path)
    projection = load_frozen_projection(projection_path, "p1_2_drift_only_projection")
    if projection.get("candidate_manifest_sha256") != sha256_file(candidate_path):
        raise ProtocolError("drift projection does not authenticate candidate manifest")
    rows = projection.get("rows")
    if not isinstance(rows, list) or {str(row.get("checkpoint_id")) for row in rows} != set(candidate["eligible_checkpoint_ids"]):
        raise ProtocolError("drift projection set differs from frozen eligibility")
    selected = dict(select_locked(rows))
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "kind": "p1_2_acmd80_selection_manifest",
        "status": "LOCKED_BEFORE_OUTCOME_JOIN", "created_unix": time.time(),
        "trajectory": candidate["trajectory"], "training_seed": candidate["training_seed"],
        "rule": "min K300 bootstrap CI high among ACMD-80 Base-eligible rounds",
        "retention_fraction": candidate["retention_fraction"],
        "tie_break_order": ["drift_k300_ci_high ascending", "drift_k300_point ascending", "base_ap50 descending", "round ascending", "checkpoint_id ascending"],
        "candidate_manifest_sha256": sha256_file(candidate_path),
        "drift_projection_sha256": sha256_file(projection_path),
        "eligible_count": len(rows), "selected": selected,
    }
    assert_physically_blinded(payload, "selection")
    payload["frozen_payload_sha256"] = canonical_sha256(payload)
    out = output_dir(args.output_dir)
    path = out / SELECTION_NAME
    atomic_json(path, payload)
    digest = sha256_file(path)
    atomic_text(out / SELECTION_SHA_NAME, f"{digest}  {SELECTION_NAME}\n")
    print(json.dumps({"status": "PASS", "selected": selected["checkpoint_id"], "selection": str(path), "sha256": digest}, indent=2))
    return 0


def reveal_round_outcome(
    run_dir: Path,
    candidate: Mapping[str, Any],
    checkpoint_id: str,
    *,
    all_sha: str,
    categories: Sequence[int],
) -> dict[str, Any]:
    by_id = {str(row["checkpoint_id"]): row for row in candidate["candidates"]}
    if checkpoint_id not in by_id:
        raise ProtocolError(f"selected checkpoint is absent from frozen candidate manifest: {checkpoint_id}")
    frozen = by_id[checkpoint_id]
    round_id = int_exact(frozen["round"], f"{checkpoint_id}.round")
    round_manifest_path = run_dir / "rounds" / f"round_{round_id:04d}" / "round_manifest.json"
    round_manifest = load_json(round_manifest_path)
    evaluation_record = round_manifest.get("ovcoco_evaluation")
    if not isinstance(evaluation_record, Mapping):
        raise ProtocolError(f"{checkpoint_id} round manifest lacks formal evaluation")
    report_path = resolve_existing(
        evaluation_record.get("report_path"),
        relative_to=round_manifest_path.parent,
        root=run_dir,
        label=f"{checkpoint_id} formal report",
    )
    report, report_sha = validate_formal_report(
        report_path,
        expected_checkpoint_sha=str(frozen["checkpoint_sha256"]),
        expected_all_ann_sha=all_sha,
        category_ids=categories,
        expected_report_sha=str(frozen["formal_report_sha256"]),
    )
    base_value = ap50(report["evaluation"]["Base"], f"{checkpoint_id} Base")
    if not math.isclose(base_value, float(frozen["base_ap50"]), rel_tol=0.0, abs_tol=5e-12):
        raise ProtocolError(f"{checkpoint_id} Base AP50 changed after selection freeze")
    heldout_value = ap50(report["evaluation"]["Novel"], f"{checkpoint_id} held-out")
    return {
        "checkpoint_id": checkpoint_id,
        "trajectory": candidate["trajectory"],
        "round": round_id,
        "checkpoint_sha256": frozen["checkpoint_sha256"],
        "formal_report_sha256": report_sha,
        "base_ap50": base_value,
        "base_adaptation": float(frozen["base_adaptation"]),
        "novel_ap50": heldout_value,
        "h_ap50": harmonic(base_value, heldout_value),
    }


def finalize(args: argparse.Namespace) -> int:
    raise ProtocolError("retired monolithic finalize; use project-drift, select, then reveal")
    if args.fixed_round != LOCKED_FIXED_ROUND:
        raise ProtocolError(f"P1-2 locks fixed round {LOCKED_FIXED_ROUND}; got {args.fixed_round}")
    out = output_dir(args.output_dir)
    candidate_path = Path(args.candidate_manifest).expanduser().resolve()
    inventory_path = Path(args.drift_inventory).expanduser().resolve()
    report_path = Path(args.drift_report).expanduser().resolve()
    csv_path = Path(args.drift_checkpoint_csv).expanduser().resolve()
    run_dir = Path(args.run_dir).expanduser().resolve()
    zero_path = Path(args.zero_shot_report).expanduser().resolve()
    candidate = load_json(candidate_path)
    if not isinstance(candidate, Mapping):
        raise ProtocolError("candidate manifest is not an object")
    if candidate.get("kind") != "p1_2_acmd80_base_only_candidate_manifest":
        raise ProtocolError("candidate manifest kind is invalid")
    if candidate.get("status") != "LOCKED_BASE_ONLY_BEFORE_DRIFT_SELECTION":
        raise ProtocolError("candidate manifest was not frozen before drift selection")
    forbidden = forbidden_key_paths(candidate)
    if forbidden:
        raise ProtocolError(f"candidate manifest contains forbidden keys: {forbidden}")
    frozen_copy = dict(candidate)
    frozen_digest = str(frozen_copy.pop("frozen_payload_sha256", ""))
    if canonical_sha256(frozen_copy) != frozen_digest:
        raise ProtocolError("candidate manifest frozen payload SHA mismatch")
    sources = candidate.get("source_sha256")
    if not isinstance(sources, Mapping):
        raise ProtocolError("candidate manifest lacks source hashes")
    if sha256_file(inventory_path) != sources.get("derived_drift_inventory"):
        raise ProtocolError("derived drift inventory SHA changed after Base-only freeze")
    if sha256_file(run_dir / "run_manifest.json") != sources.get("run_manifest"):
        raise ProtocolError("run manifest changed after Base-only freeze")
    if sha256_file(zero_path) != sources.get("zero_shot_formal_report"):
        raise ProtocolError("zero-shot report changed after Base-only freeze")

    drift_report = load_json(report_path)
    if not isinstance(drift_report, Mapping):
        raise ProtocolError("drift report is not an object")
    if drift_report.get("kind") != "p0_3_prompt_aligned_feature_drift_report" or drift_report.get("status") != "PASS":
        raise ProtocolError("P0 drift report is not PASS")
    report_inventory = drift_report.get("inventory")
    if not isinstance(report_inventory, Mapping) or report_inventory.get("sha256") != sha256_file(inventory_path):
        raise ProtocolError("P0 drift report does not authenticate the derived inventory")
    bootstrap_protocol = drift_report.get("image_bootstrap")
    if not isinstance(bootstrap_protocol, Mapping):
        raise ProtocolError("P0 drift report lacks image-bootstrap provenance")
    if int_exact(bootstrap_protocol.get("replicates"), "bootstrap.replicates") != 2000:
        raise ProtocolError("P1-2 locks 2000 image-bootstrap replicates")
    if bootstrap_protocol.get("unit") != "image":
        raise ProtocolError("P1-2 bootstrap unit is not image")
    if bootstrap_protocol.get("paired_across_all_checkpoints_and_k") is not True:
        raise ProtocolError("P1-2 requires a paired bootstrap plan across checkpoints and K")

    eligible_ids = [str(item) for item in candidate.get("eligible_checkpoint_ids", [])]
    if not eligible_ids or len(eligible_ids) != len(set(eligible_ids)):
        raise ProtocolError("candidate manifest has missing/duplicate eligible IDs")
    checkpoint_csv = read_csv_unique(csv_path, "checkpoint_id")
    report_rows_raw = drift_report.get("checkpoints")
    if not isinstance(report_rows_raw, list):
        raise ProtocolError("P0 drift report lacks checkpoint rows")
    report_rows = {str(row.get("checkpoint_id", "")): row for row in report_rows_raw if isinstance(row, Mapping)}
    if set(checkpoint_csv) != set(eligible_ids) or set(report_rows) != set(eligible_ids):
        raise ProtocolError(
            "drift checkpoint set differs from frozen eligible set: "
            f"eligible={sorted(eligible_ids)} csv={sorted(checkpoint_csv)} report={sorted(report_rows)}"
        )
    candidates_by_id = {str(row["checkpoint_id"]): row for row in candidate["candidates"]}
    selection_rows: list[dict[str, Any]] = []
    for checkpoint_id in eligible_ids:
        base_row = candidates_by_id.get(checkpoint_id)
        csv_row = checkpoint_csv[checkpoint_id]
        summary_row = report_rows[checkpoint_id]
        if not isinstance(base_row, Mapping) or base_row.get("eligible_acmd80") is not True:
            raise ProtocolError(f"{checkpoint_id} is not Base-eligible")
        if str(csv_row.get("checkpoint_sha256")) != str(base_row["checkpoint_sha256"]):
            raise ProtocolError(f"{checkpoint_id} checkpoint SHA differs in drift CSV")
        if str(summary_row.get("checkpoint_sha256")) != str(base_row["checkpoint_sha256"]):
            raise ProtocolError(f"{checkpoint_id} checkpoint SHA differs in drift report")
        if str(csv_row.get("trajectory")) != str(base_row["trajectory"]):
            raise ProtocolError(f"{checkpoint_id} trajectory differs in drift CSV")
        if str(summary_row.get("trajectory")) != str(base_row["trajectory"]):
            raise ProtocolError(f"{checkpoint_id} trajectory differs in drift report")
        if int_exact(csv_row.get("step"), f"{checkpoint_id}.CSV step") != int(base_row["round"]):
            raise ProtocolError(f"{checkpoint_id} step differs in drift CSV")
        if int_exact(summary_row.get("step"), f"{checkpoint_id}.report step") != int(base_row["round"]):
            raise ProtocolError(f"{checkpoint_id} step differs in drift report")
        point = finite_number(csv_row.get("top300_point"), f"{checkpoint_id}.K300 point", low=0.0, high=2.0)
        ci_low = finite_number(csv_row.get("top300_ci_low"), f"{checkpoint_id}.K300 CI low", low=0.0, high=2.0)
        ci_high = finite_number(csv_row.get("top300_ci_high"), f"{checkpoint_id}.K300 CI high", low=0.0, high=2.0)
        direct = finite_number(csv_row.get("drift_top300"), f"{checkpoint_id}.K300 drift", low=0.0, high=2.0)
        if not ci_low <= point <= ci_high:
            raise ProtocolError(f"{checkpoint_id} K300 point lies outside its bootstrap CI")
        if abs(point - direct) > DRIFT_RECONSTRUCTION_TOLERANCE:
            raise ProtocolError(f"{checkpoint_id} K300 point/direct reconstruction mismatch")
        bootstrap = summary_row.get("bootstrap")
        if not isinstance(bootstrap, Mapping):
            raise ProtocolError(f"{checkpoint_id} drift report lacks K300 bootstrap")
        for key, expected in (("point", point), ("ci_low", ci_low), ("ci_high", ci_high)):
            actual = finite_number(bootstrap.get(key), f"{checkpoint_id}.report bootstrap {key}")
            if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=5e-12):
                raise ProtocolError(f"{checkpoint_id} drift CSV/report disagree on {key}")
        if int_exact(csv_row.get("top300_replicates"), f"{checkpoint_id}.replicates") != 2000:
            raise ProtocolError(f"{checkpoint_id} does not have 2000 bootstrap replicates")
        if csv_row.get("top300_resampling_unit") != "image":
            raise ProtocolError(f"{checkpoint_id} bootstrap unit is not image")
        if int_exact(csv_row.get("top300_image_count"), f"{checkpoint_id}.bootstrap image count") != 2000:
            raise ProtocolError(f"{checkpoint_id} bootstrap cohort is not the locked 2000 images")
        if str(csv_row.get("top300_paired_resampling_plan", "")).strip().lower() not in {"true", "1"}:
            raise ProtocolError(f"{checkpoint_id} does not use the paired bootstrap plan")
        selection_rows.append(
            {
                "checkpoint_id": checkpoint_id,
                "trajectory": candidate["trajectory"],
                "round": int_exact(base_row["round"], f"{checkpoint_id}.round"),
                "checkpoint_sha256": base_row["checkpoint_sha256"],
                "base_ap50": finite_number(base_row["base_ap50"], f"{checkpoint_id}.Base", low=0.0, high=1.0),
                "base_adaptation": finite_number(base_row["base_adaptation"], f"{checkpoint_id}.adaptation"),
                "drift_k300_point": point,
                "drift_k300_ci_low": ci_low,
                "drift_k300_ci_high": ci_high,
            }
        )

    selected = dict(select_locked(selection_rows))
    selection_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "p1_2_acmd80_selection_manifest",
        "status": "LOCKED_BEFORE_OUTCOME_JOIN",
        "created_unix": time.time(),
        "trajectory": candidate["trajectory"],
        "training_seed": candidate["training_seed"],
        "rule": "min K300 bootstrap CI high among ACMD-80 Base-eligible rounds",
        "retention_fraction": candidate["retention_fraction"],
        "tie_break_order": [
            "drift_k300_ci_high ascending",
            "drift_k300_point ascending",
            "base_ap50 descending",
            "round ascending",
            "checkpoint_id ascending",
        ],
        "selector_field_whitelist": [
            "checkpoint_id",
            "trajectory",
            "round",
            "checkpoint_sha256",
            "base_ap50",
            "base_adaptation",
            "drift_k300_point",
            "drift_k300_ci_low",
            "drift_k300_ci_high",
        ],
        "candidate_manifest_sha256": sha256_file(candidate_path),
        "drift_inventory_sha256": sha256_file(inventory_path),
        "drift_report_sha256": sha256_file(report_path),
        "drift_checkpoint_csv_sha256": sha256_file(csv_path),
        "eligible_count": len(selection_rows),
        "selected": selected,
    }
    forbidden_selection = forbidden_key_paths(selection_payload)
    if forbidden_selection:
        raise ProtocolError(f"selection manifest contains forbidden keys: {forbidden_selection}")
    selection_payload["frozen_payload_sha256"] = canonical_sha256(selection_payload)
    selection_path = out / SELECTION_NAME
    atomic_json(selection_path, selection_payload)
    selection_sha = sha256_file(selection_path)
    atomic_text(out / SELECTION_SHA_NAME, f"{selection_sha}  {SELECTION_NAME}\n")

    # Outcome reveal begins only after the immutable selection file exists.
    inventory = load_json(inventory_path)
    if not isinstance(inventory, Mapping):
        raise ProtocolError("drift inventory is not an object")
    all_sha, categories = template_definition(inventory)
    zero_report, _zero_sha = validate_formal_report(
        zero_path,
        expected_checkpoint_sha=str(inventory["teacher_checkpoint_sha256"]),
        expected_all_ann_sha=all_sha,
        category_ids=categories,
        expected_report_sha=str(sources["zero_shot_formal_report"]),
    )
    zero_heldout = ap50(zero_report["evaluation"]["Novel"], "zero-shot held-out")
    selector_ids = {
        "acmd80": str(selected["checkpoint_id"]),
        "fixed_r2": str(candidate["fixed_round_checkpoint_id"]),
        "base80_earliest": str(candidate["base80_earliest_checkpoint_id"]),
    }
    outcome_cache: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for selector, checkpoint_id in selector_ids.items():
        if checkpoint_id not in outcome_cache:
            outcome_cache[checkpoint_id] = reveal_round_outcome(
                run_dir,
                candidate,
                checkpoint_id,
                all_sha=all_sha,
                categories=categories,
            )
        row = {"selector": selector, **outcome_cache[checkpoint_id]}
        row["novel_forgetting"] = zero_heldout - row["novel_ap50"]
        row["adaptation_retained_fraction"] = row["base_adaptation"] / float(candidate["peak_base_adaptation"])
        rows.append(row)
    acmd = next(row for row in rows if row["selector"] == "acmd80")
    comparisons: list[dict[str, Any]] = []
    for baseline_name in ("fixed_r2", "base80_earliest"):
        baseline = next(row for row in rows if row["selector"] == baseline_name)
        delta_novel = float(acmd["novel_ap50"]) - float(baseline["novel_ap50"])
        delta_h = float(acmd["h_ap50"]) - float(baseline["h_ap50"])
        comparisons.append(
            {
                "baseline": baseline_name,
                "acmd_checkpoint_id": acmd["checkpoint_id"],
                "baseline_checkpoint_id": baseline["checkpoint_id"],
                "different_checkpoint": acmd["checkpoint_id"] != baseline["checkpoint_id"],
                "delta_base_ap50": float(acmd["base_ap50"]) - float(baseline["base_ap50"]),
                "delta_novel_ap50": delta_novel,
                "delta_h_ap50": delta_h,
                "positive_both": delta_novel > 0.0 and delta_h > 0.0,
                "practical_win": delta_novel >= PRACTICAL_MARGIN and delta_h >= PRACTICAL_MARGIN,
                "noninferior_both": delta_novel >= NONINFERIOR_MARGIN and delta_h >= NONINFERIOR_MARGIN,
            }
        )
    comparison_by_name = {row["baseline"]: row for row in comparisons}
    csv_rows: list[dict[str, Any]] = []
    for row in rows:
        baseline_comparison = comparison_by_name.get(row["selector"])
        csv_rows.append(
            {
                **row,
                "delta_novel_acmd_minus_selector": 0.0 if baseline_comparison is None else baseline_comparison["delta_novel_ap50"],
                "delta_h_acmd_minus_selector": 0.0 if baseline_comparison is None else baseline_comparison["delta_h_ap50"],
                "acmd_practical_win": False if baseline_comparison is None else baseline_comparison["practical_win"],
                "acmd_noninferior": True if baseline_comparison is None else baseline_comparison["noninferior_both"],
            }
        )
    fields = list(csv_rows[0])
    atomic_csv(out / RESULT_CSV_NAME, csv_rows, fields)
    result = {
        "schema_version": SCHEMA_VERSION,
        "kind": "p1_2_acmd80_seed_condition_result",
        "status": "PASS",
        "created_unix": time.time(),
        "trajectory": candidate["trajectory"],
        "training_seed": candidate["training_seed"],
        "selection_frozen_before_outcome_join": True,
        "selection_manifest": {"path": str(selection_path), "sha256": selection_sha},
        "candidate_manifest_sha256": sha256_file(candidate_path),
        "drift_report_sha256": sha256_file(report_path),
        "zero_shot_reference": {
            "base_ap50": candidate["zero_shot_base_ap50"],
            "novel_ap50": zero_heldout,
        },
        "selectors": rows,
        "comparisons": comparisons,
        "block_gates": {
            "acmd_retains_at_least_80pct_peak_base_adaptation": acmd["adaptation_retained_fraction"] + 1e-15 >= LOCKED_RHO,
            "acmd_differs_from_fixed_r2": comparison_by_name["fixed_r2"]["different_checkpoint"],
            "acmd_differs_from_base80_earliest": comparison_by_name["base80_earliest"]["different_checkpoint"],
            "acmd_noninferior_to_fixed_r2": comparison_by_name["fixed_r2"]["noninferior_both"],
            "acmd_noninferior_to_base80_earliest": comparison_by_name["base80_earliest"]["noninferior_both"],
            "acmd_practical_win_over_fixed_r2": comparison_by_name["fixed_r2"]["practical_win"],
            "acmd_practical_win_over_base80_earliest": comparison_by_name["base80_earliest"]["practical_win"],
        },
        "locked_thresholds": {
            "retention_fraction": LOCKED_RHO,
            "practical_delta_novel_and_h": PRACTICAL_MARGIN,
            "noninferiority_delta_novel_and_h": NONINFERIOR_MARGIN,
            "fixed_round": LOCKED_FIXED_ROUND,
        },
        "outputs": {"rows": RESULT_CSV_NAME},
    }
    atomic_json(out / RESULT_JSON_NAME, result)
    print(
        json.dumps(
            {
                "status": "PASS",
                "selected": selected["checkpoint_id"],
                "selection_sha256": selection_sha,
                "result": str(out / RESULT_JSON_NAME),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def reveal_projected(args: argparse.Namespace) -> int:
    """Outcome process. It starts only from an already-frozen selection file."""
    candidate_path = Path(args.candidate_manifest).expanduser().resolve()
    selection_path = Path(args.selection_manifest).expanduser().resolve()
    inventory_path = Path(args.drift_inventory).expanduser().resolve()
    run_dir = Path(args.run_dir).expanduser().resolve()
    zero_path = Path(args.zero_shot_report).expanduser().resolve()
    candidate = load_frozen_candidate(candidate_path)
    selection = load_json(selection_path)
    if not isinstance(selection, Mapping) or selection.get("kind") != "p1_2_acmd80_selection_manifest" or selection.get("status") != "LOCKED_BEFORE_OUTCOME_JOIN":
        raise ProtocolError("selection manifest is not frozen")
    assert_physically_blinded(selection, "selection manifest")
    frozen = dict(selection)
    digest = str(frozen.pop("frozen_payload_sha256", ""))
    if canonical_sha256(frozen) != digest:
        raise ProtocolError("selection frozen payload SHA mismatch")
    if selection.get("candidate_manifest_sha256") != sha256_file(candidate_path):
        raise ProtocolError("selection does not authenticate candidate")
    sources = candidate.get("source_sha256")
    if not isinstance(sources, Mapping):
        raise ProtocolError("candidate lacks source hashes")
    if sha256_file(run_dir / "run_manifest.json") != sources.get("run_manifest") or sha256_file(zero_path) != sources.get("zero_shot_formal_report"):
        raise ProtocolError("training or zero-shot source changed after Base freeze")
    inventory = load_json(inventory_path)
    if not isinstance(inventory, Mapping) or inventory.get("kind") != "p0_3_checkpoint_inventory" or inventory.get("status") != "PASS":
        raise ProtocolError("derived drift inventory is invalid")
    scope = inventory.get("scientific_scope")
    if not isinstance(scope, Mapping) or scope.get("candidate_manifest_sha256") != sha256_file(candidate_path):
        raise ProtocolError("derived inventory does not authenticate frozen candidate")
    expected_ids = set(candidate["eligible_checkpoint_ids"])
    if {str(row.get("checkpoint_id")) for row in inventory.get("checkpoints", [])} != expected_ids:
        raise ProtocolError("derived inventory checkpoint set differs from eligibility")
    all_sha, categories = template_definition(inventory)
    zero, _ = validate_formal_report(
        zero_path, expected_checkpoint_sha=str(inventory["teacher_checkpoint_sha256"]),
        expected_all_ann_sha=all_sha, category_ids=categories,
        expected_report_sha=str(sources["zero_shot_formal_report"]),
    )
    zero_heldout = ap50(zero["evaluation"]["Novel"], "zero-shot held-out")
    selected = selection.get("selected")
    if not isinstance(selected, Mapping):
        raise ProtocolError("selection lacks selected checkpoint")
    selector_ids = {
        "acmd80": str(selected["checkpoint_id"]),
        "fixed_r2": str(candidate["fixed_round_checkpoint_id"]),
        "base80_earliest": str(candidate["base80_earliest_checkpoint_id"]),
    }
    cache: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for selector, checkpoint_id in selector_ids.items():
        if checkpoint_id not in cache:
            cache[checkpoint_id] = reveal_round_outcome(run_dir, candidate, checkpoint_id, all_sha=all_sha, categories=categories)
        row = {"selector": selector, **cache[checkpoint_id]}
        row["novel_forgetting"] = zero_heldout - row["novel_ap50"]
        row["adaptation_retained_fraction"] = row["base_adaptation"] / float(candidate["peak_base_adaptation"])
        rows.append(row)
    acmd = next(row for row in rows if row["selector"] == "acmd80")
    comparisons: list[dict[str, Any]] = []
    for baseline_name in ("fixed_r2", "base80_earliest"):
        baseline = next(row for row in rows if row["selector"] == baseline_name)
        dn = float(acmd["novel_ap50"]) - float(baseline["novel_ap50"])
        dh = float(acmd["h_ap50"]) - float(baseline["h_ap50"])
        comparisons.append({
            "baseline": baseline_name, "acmd_checkpoint_id": acmd["checkpoint_id"],
            "baseline_checkpoint_id": baseline["checkpoint_id"],
            "different_checkpoint": acmd["checkpoint_id"] != baseline["checkpoint_id"],
            "delta_base_ap50": float(acmd["base_ap50"]) - float(baseline["base_ap50"]),
            "delta_novel_ap50": dn, "delta_h_ap50": dh,
            "positive_both": dn > 0 and dh > 0,
            "practical_win": dn >= PRACTICAL_MARGIN and dh >= PRACTICAL_MARGIN,
            "noninferior_both": dn >= NONINFERIOR_MARGIN and dh >= NONINFERIOR_MARGIN,
        })
    by_name = {row["baseline"]: row for row in comparisons}
    csv_rows: list[dict[str, Any]] = []
    for row in rows:
        comparison = by_name.get(row["selector"])
        csv_rows.append({**row,
                         "delta_novel_acmd_minus_selector": 0.0 if comparison is None else comparison["delta_novel_ap50"],
                         "delta_h_acmd_minus_selector": 0.0 if comparison is None else comparison["delta_h_ap50"],
                         "acmd_practical_win": False if comparison is None else comparison["practical_win"],
                         "acmd_noninferior": True if comparison is None else comparison["noninferior_both"]})
    out = output_dir(args.output_dir)
    atomic_csv(out / RESULT_CSV_NAME, csv_rows, list(csv_rows[0]))
    result = {
        "schema_version": SCHEMA_VERSION, "kind": "p1_2_acmd80_seed_condition_result", "status": "PASS",
        "created_unix": time.time(), "trajectory": candidate["trajectory"], "training_seed": candidate["training_seed"],
        "selection_frozen_before_outcome_join": True,
        "selection_manifest": {"path": str(selection_path), "sha256": sha256_file(selection_path)},
        "candidate_manifest_sha256": sha256_file(candidate_path),
        "zero_shot_reference": {"base_ap50": candidate["zero_shot_base_ap50"], "novel_ap50": zero_heldout},
        "selectors": rows, "comparisons": comparisons,
        "block_gates": {
            "acmd_retains_at_least_80pct_peak_base_adaptation": acmd["adaptation_retained_fraction"] + 1e-15 >= LOCKED_RHO,
            "acmd_differs_from_fixed_r2": by_name["fixed_r2"]["different_checkpoint"],
            "acmd_differs_from_base80_earliest": by_name["base80_earliest"]["different_checkpoint"],
            "acmd_noninferior_to_fixed_r2": by_name["fixed_r2"]["noninferior_both"],
            "acmd_noninferior_to_base80_earliest": by_name["base80_earliest"]["noninferior_both"],
            "acmd_practical_win_over_fixed_r2": by_name["fixed_r2"]["practical_win"],
            "acmd_practical_win_over_base80_earliest": by_name["base80_earliest"]["practical_win"],
        },
        "locked_thresholds": {"retention_fraction": LOCKED_RHO, "practical_delta_novel_and_h": PRACTICAL_MARGIN, "noninferiority_delta_novel_and_h": NONINFERIOR_MARGIN, "fixed_round": LOCKED_FIXED_ROUND},
        "outputs": {"rows": RESULT_CSV_NAME},
    }
    atomic_json(out / RESULT_JSON_NAME, result)
    print(json.dumps({"status": "PASS", "selected": selected["checkpoint_id"], "result": str(out / RESULT_JSON_NAME)}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    project = sub.add_parser("project-base", help="privileged full-report to Base-only projection")
    project.add_argument("--run-dir", required=True)
    project.add_argument("--trajectory", choices=("iid", "extreme"), required=True)
    project.add_argument("--zero-shot-report", required=True)
    project.add_argument("--p0-3-inventory-template", required=True)
    project.add_argument("--output-dir", required=True)
    project.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    project.set_defaults(func=project_base)

    prep = sub.add_parser("prepare", help="freeze ACMD-80 eligibility from Base-only projection")
    prep.add_argument("--base-projection", required=True)
    prep.add_argument("--output-dir", required=True)
    prep.add_argument("--rho", type=float, default=LOCKED_RHO)
    prep.set_defaults(func=prepare_projected)

    inventory = sub.add_parser("build-inventory", help="build eligible legacy P0 drift inventory")
    inventory.add_argument("--base-projection", required=True)
    inventory.add_argument("--candidate-manifest", required=True)
    inventory.add_argument("--p0-3-inventory-template", required=True)
    inventory.add_argument("--output-dir", required=True)
    inventory.set_defaults(func=build_inventory)

    drift = sub.add_parser("project-drift", help="privileged P0 output to drift-only projection")
    drift.add_argument("--candidate-manifest", required=True)
    drift.add_argument("--drift-inventory", required=True)
    drift.add_argument("--drift-report", required=True)
    drift.add_argument("--drift-checkpoint-csv", required=True)
    drift.add_argument("--output-dir", required=True)
    drift.set_defaults(func=project_drift)

    select = sub.add_parser("select", help="freeze ACMD from Base/drift-only inputs")
    select.add_argument("--candidate-manifest", required=True)
    select.add_argument("--drift-projection", required=True)
    select.add_argument("--output-dir", required=True)
    select.set_defaults(func=select_projected)

    reveal = sub.add_parser("reveal", help="join held-out outcomes after frozen selection")
    reveal.add_argument("--candidate-manifest", required=True)
    reveal.add_argument("--selection-manifest", required=True)
    reveal.add_argument("--drift-inventory", required=True)
    reveal.add_argument("--run-dir", required=True)
    reveal.add_argument("--zero-shot-report", required=True)
    reveal.add_argument("--output-dir", required=True)
    reveal.set_defaults(func=reveal_projected)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
