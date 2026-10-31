#!/usr/bin/env python3
"""Build provenance-locked WiSE-FT interpolation checkpoints for P0-5.

The formal grid is intentionally small and fixed::

    theta_alpha = (1 - alpha) * theta_pretrained + alpha * theta_adapted
    adapted in {Central-final, FL-IID-round-12}
    alpha in {0.25, 0.50, 0.75}

Only tensors from the active checkpoint module (``ema`` preferred, otherwise
``model``) are changed.  This script never constructs, fuses, exports, resizes,
or replaces a YOLOE head.  It copies the guarded adapted checkpoint container,
strictly loads an interpolated state dict, and normalizes the inference module
to ``checkpoint['ema']`` with ``checkpoint['model'] = None``.

The optional derived inventory is deliberately compatible with the existing
P0-3 ``student`` command.  It is a new file with an authenticated parent; the
retained P0-3 inventory is never modified.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch

from prompt_guard import (
    PromptabilityError,
    assert_promptable_head,
)
from strict_fedavg import (
    AggregationError,
    active_model_from_checkpoint,
    atomic_torch_save,
    compare_specs,
    ensure_finite,
    promptable_head_signature,
    state_signature_hash,
    state_spec,
    tensor_accumulation_dtype,
    torch_load,
    validate_destination_module,
)


SCHEMA_VERSION = 1
FORMAL_ALPHAS = (0.25, 0.50, 0.75)
FORMAL_TARGETS = ("central", "iid")
P03_ENDPOINT_IDS = {"central": "central_final", "iid": "iid_r12"}
DISTANCE_FRACTION_TOLERANCE = 5e-4


class WiseFTError(RuntimeError):
    """A fail-closed P0-5 protocol violation."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def json_load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def path_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "size_bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def source_tree_record(root: Path) -> dict[str, Any]:
    root = root.resolve()
    files = sorted(path.resolve() for path in root.rglob("*.py") if path.is_file())
    if not files:
        raise WiseFTError(f"no Python files below YOLOE source tree: {root}")
    digest = hashlib.sha256()
    total = 0
    for path in files:
        relative = path.relative_to(root).as_posix()
        payload = path.read_bytes()
        total += len(payload)
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(payload).digest())
    return {
        "root": str(root),
        "file_count": len(files),
        "total_bytes": total,
        "sha256": digest.hexdigest(),
        "scope": "relative path plus SHA256 of every *.py file, including dirty/untracked files",
    }


def parse_target(raw: str) -> tuple[str, Path, str]:
    parts = raw.split("|", 2)
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("--target must be ID|CHECKPOINT|SHA256")
    target_id, raw_path, digest = (part.strip() for part in parts)
    if target_id not in FORMAL_TARGETS:
        raise argparse.ArgumentTypeError(f"target ID must be one of {FORMAL_TARGETS}")
    if len(digest) != 64 or any(char not in "0123456789abcdefABCDEF" for char in digest):
        raise argparse.ArgumentTypeError("target SHA256 must contain exactly 64 hexadecimal characters")
    return target_id, Path(raw_path).expanduser().resolve(), digest.lower()


def alpha_tag(alpha: float) -> str:
    return f"a{int(round(alpha * 100)):03d}"


def checkpoint_id(target_id: str, alpha: float) -> str:
    return f"{target_id}_{alpha_tag(alpha)}"


def cross_checkpoint_head_signature(signature: Mapping[str, Any]) -> dict[str, Any]:
    """Return only stable H0 structure for comparisons across module objects.

    ``prompt_guard.head_signature`` intentionally includes ``python_object_id``
    to prove identity while one loaded model switches vocabularies.  Separate
    checkpoint loads must have different object IDs, while ``nc`` may reflect
    the last runtime vocabulary.  Neither is learned head structure.
    """

    return {
        key: copy.deepcopy(value)
        for key, value in signature.items()
        if key not in {"nc", "python_object_id"}
    }


def tensor_l2_sq_fp64(value: torch.Tensor) -> float:
    if not (value.is_floating_point() or value.is_complex()):
        return 0.0
    if value.is_complex():
        work = value.detach().cpu().to(torch.complex128)
        return float((work.real.square() + work.imag.square()).sum().item())
    work = value.detach().cpu().to(torch.float64)
    return float(work.square().sum().item())


def interpolate_states(
    pretrained: Mapping[str, torch.Tensor],
    adapted: Mapping[str, torch.Tensor],
    alpha: float,
) -> tuple[OrderedDict[str, torch.Tensor], dict[str, Any]]:
    """Interpolate floating state tensors and explicitly handle integer BN counters."""

    result: OrderedDict[str, torch.Tensor] = OrderedDict()
    nonfloating_differences: list[dict[str, Any]] = []
    quantization_max_abs = 0.0
    pre_to_target_sq = 0.0
    pre_to_output_sq = 0.0
    output_to_target_sq = 0.0
    floating_count = 0
    nonfloating_count = 0

    for key, pre_value_raw in pretrained.items():
        adapted_value_raw = adapted[key]
        pre_value = pre_value_raw.detach().cpu()
        adapted_value = adapted_value_raw.detach().cpu()
        if pre_value.layout != torch.strided or adapted_value.layout != torch.strided:
            raise WiseFTError(f"{key}: only strided state tensors are supported")

        if pre_value.is_floating_point() or pre_value.is_complex():
            floating_count += 1
            work_dtype = tensor_accumulation_dtype(pre_value)
            pre_work = pre_value.to(dtype=work_dtype)
            adapted_work = adapted_value.to(dtype=work_dtype)
            expected = pre_work.mul(1.0 - alpha).add(adapted_work, alpha=alpha)
            output = expected.to(dtype=pre_value.dtype)
            if not bool(torch.isfinite(output).all()):
                raise WiseFTError(f"{key}: interpolation produced a non-finite tensor")
            restored = output.to(dtype=work_dtype)
            if output.numel():
                quantization_max_abs = max(
                    quantization_max_abs,
                    float((restored - expected).abs().max().item()),
                )
            pre_to_target_sq += tensor_l2_sq_fp64(adapted_work - pre_work)
            pre_to_output_sq += tensor_l2_sq_fp64(restored - pre_work)
            output_to_target_sq += tensor_l2_sq_fp64(adapted_work - restored)
            result[key] = output
            continue

        nonfloating_count += 1
        if torch.equal(pre_value, adapted_value):
            result[key] = adapted_value.clone()
            continue
        # Integer counters are not parameters and cannot be convexly averaged.
        # In eval mode BatchNorm does not use num_batches_tracked.  Take the
        # adapted counter explicitly and fail for every other non-floating key.
        if not key.endswith(".num_batches_tracked"):
            raise WiseFTError(
                f"{key}: differing non-floating tensor is not an allowed BatchNorm counter"
            )
        result[key] = adapted_value.clone()
        nonfloating_differences.append(
            {
                "key": key,
                "policy": "take_adapted_bn_num_batches_tracked",
                "pretrained": int(pre_value.item()),
                "adapted": int(adapted_value.item()),
                "output": int(adapted_value.item()),
                "evaluation_effect": "none in eval-mode BatchNorm",
            }
        )

    ensure_finite(result, "WiSE-FT interpolated state")
    pre_to_target = math.sqrt(pre_to_target_sq)
    pre_to_output = math.sqrt(pre_to_output_sq)
    output_to_target = math.sqrt(output_to_target_sq)
    if pre_to_target <= 0.0:
        raise WiseFTError("pretrained and adapted floating states have zero L2 distance")
    observed_pre_fraction = pre_to_output / pre_to_target
    observed_adapted_fraction = output_to_target / pre_to_target
    pre_fraction_error = abs(observed_pre_fraction - alpha)
    adapted_fraction_error = abs(observed_adapted_fraction - (1.0 - alpha))
    if (
        pre_fraction_error > DISTANCE_FRACTION_TOLERANCE
        or adapted_fraction_error > DISTANCE_FRACTION_TOLERANCE
    ):
        raise WiseFTError(
            "global interpolation distance fractions violate the fixed tolerance: "
            f"alpha={alpha}, pretrained_error={pre_fraction_error}, "
            f"adapted_error={adapted_fraction_error}, "
            f"tolerance={DISTANCE_FRACTION_TOLERANCE}"
        )
    return result, {
        "floating_tensor_count": floating_count,
        "nonfloating_tensor_count": nonfloating_count,
        "nonfloating_differences": nonfloating_differences,
        "nonfloating_policy": "require-equal-except-adapted-bn-num_batches_tracked",
        "fp32_or_fp64_accumulation": True,
        "cast_back_to_source_dtype": True,
        "max_abs_cast_quantization_error": quantization_max_abs,
        "pretrained_to_adapted_l2": pre_to_target,
        "pretrained_to_output_l2": pre_to_output,
        "output_to_adapted_l2": output_to_target,
        "expected_pretrained_distance_fraction": alpha,
        "observed_pretrained_distance_fraction": observed_pre_fraction,
        "pretrained_distance_fraction_abs_error": pre_fraction_error,
        "expected_adapted_distance_fraction": 1.0 - alpha,
        "observed_adapted_distance_fraction": observed_adapted_fraction,
        "adapted_distance_fraction_abs_error": adapted_fraction_error,
        "distance_fraction_tolerance": DISTANCE_FRACTION_TOLERANCE,
        "distance_fraction_qc_pass": True,
    }


def validate_template_inventory(
    path: Path,
    pretrained: Path,
    pretrained_sha: str,
    targets: Mapping[str, tuple[Path, str]],
    repo: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    inventory = json_load(path)
    if not isinstance(inventory, dict):
        raise WiseFTError("P0-3 inventory must be a JSON object")
    if inventory.get("kind") != "p0_3_checkpoint_inventory" or inventory.get("status") != "PASS":
        raise WiseFTError("--p0-3-inventory-template is not a passing P0-3 inventory")
    if inventory.get("teacher_checkpoint_sha256") != pretrained_sha:
        raise WiseFTError("pretrained checkpoint SHA differs from the P0-3 teacher")
    if sha256_file(pretrained) != pretrained_sha:
        raise WiseFTError("pretrained checkpoint changed while validating the P0-3 inventory")

    by_id = {record.get("checkpoint_id"): record for record in inventory.get("checkpoints", [])}
    for target_id, (target_path, target_sha) in targets.items():
        endpoint_id = P03_ENDPOINT_IDS[target_id]
        record = by_id.get(endpoint_id)
        if not isinstance(record, dict):
            raise WiseFTError(f"P0-3 inventory is missing endpoint {endpoint_id}")
        if record.get("checkpoint_sha256") != target_sha:
            raise WiseFTError(f"{target_id}: supplied SHA differs from retained P0-3 inventory")
        recorded_path = Path(str(record.get("checkpoint_path", ""))).expanduser().resolve()
        if recorded_path != target_path:
            raise WiseFTError(
                f"{target_id}: supplied path differs from retained P0-3 inventory: "
                f"{target_path} != {recorded_path}"
            )

    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if commit != inventory.get("repo_git_commit"):
        raise WiseFTError("YOLOE repository commit differs from retained P0-3 inventory")
    tree = source_tree_record(repo / "ultralytics")
    if tree["sha256"] != inventory.get("repo_python_source_tree", {}).get("sha256"):
        raise WiseFTError("YOLOE Python source tree differs from retained P0-3 inventory")
    prompt_guard_path = Path(__file__).with_name("prompt_guard.py").resolve()
    prompt_guard_sha = sha256_file(prompt_guard_path)
    if prompt_guard_sha != inventory.get("prompt_guard_source", {}).get("sha256"):
        raise WiseFTError("prompt_guard.py differs from retained P0-3 inventory")
    runtime = {
        "repo_git_commit": commit,
        "repo_python_source_tree": tree,
        "prompt_guard_source": path_record(prompt_guard_path),
    }
    return inventory, runtime


def make_derived_inventory(
    template: Mapping[str, Any],
    template_path: Path,
    runtime: Mapping[str, Any],
    checkpoint_records: Sequence[Mapping[str, Any]],
    build_manifest_path: Path,
) -> dict[str, Any]:
    required_copy = (
        "repo_root",
        "repo_git_commit",
        "repo_python_source_tree",
        "prompt_guard_source",
        "teacher_checkpoint",
        "teacher_checkpoint_sha256",
        "teacher_formal_report",
        "all_ann",
        "all_ann_sha256",
        "category_ids",
        "category_names",
        "full_image_count",
        "full_image_ids_sha256",
        "base_ann",
        "base_ann_sha256",
        "base_category_ids",
        "novel_ann",
        "novel_ann_sha256",
        "novel_category_ids",
    )
    derived: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        # Existing P0-3 student validates this exact compatibility tag.
        "kind": "p0_3_checkpoint_inventory",
        "derived_kind": "p0_5_wise_ft_checkpoint_inventory",
        "status": "PASS",
        "created_unix": time.time(),
        "created_utc": utc_now(),
        "parent_inventory": path_record(template_path),
        "build_manifest": path_record(build_manifest_path),
        "analysis_source": path_record(Path(__file__).resolve()),
        "checkpoints": [],
        "scientific_scope": {
            "stage": "P0-5 WiSE-FT interpolation intervention",
            "single_training_seed": True,
            "causal_claim_permitted": False,
            "compatibility_note": "kind remains p0_3_checkpoint_inventory only for the unchanged P0-3 student validator",
        },
    }
    for key in required_copy:
        if key in template:
            derived[key] = copy.deepcopy(template[key])
    for key in ("repo_git_commit", "repo_python_source_tree", "prompt_guard_source"):
        derived[key] = copy.deepcopy(runtime[key])
    for record in checkpoint_records:
        derived["checkpoints"].append(
            {
                "checkpoint_id": record["checkpoint_id"],
                "trajectory": f"wise_{record['target_id']}",
                "step": record["alpha"],
                "alpha": record["alpha"],
                "checkpoint_path": record["output_checkpoint"],
                "checkpoint_sha256": record["output_sha256"],
                "target_id": record["target_id"],
                "adapted_checkpoint_sha256": record["adapted_checkpoint_sha256"],
                "round_manifest": None,
                "formal_report": None,
            }
        )
    return derived


def command_build(args: argparse.Namespace) -> int:
    started = time.monotonic()
    repo = Path(args.repo_root).expanduser().resolve()
    pretrained_path = Path(args.pretrained).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    manifest_path = Path(args.manifest_out).expanduser().resolve()
    template_inventory_path = Path(args.p0_3_inventory_template).expanduser().resolve()
    drift_inventory_path = Path(args.drift_inventory_out).expanduser().resolve()
    pretrained_sha = args.pretrained_sha.lower()

    if not repo.is_dir():
        raise WiseFTError(f"YOLOE repo root not found: {repo}")
    if not pretrained_path.is_file():
        raise WiseFTError(f"pretrained checkpoint not found: {pretrained_path}")
    if not template_inventory_path.is_file():
        raise WiseFTError(f"P0-3 inventory not found: {template_inventory_path}")
    if manifest_path.exists() or drift_inventory_path.exists():
        raise WiseFTError("refusing to overwrite a build or drift inventory manifest")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise WiseFTError(f"output directory must be absent or empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    alphas = tuple(sorted(float(value) for value in args.alpha))
    if len(alphas) != len(set(alphas)) or alphas != FORMAL_ALPHAS:
        raise WiseFTError(f"formal P0-5 requires exactly --alpha {FORMAL_ALPHAS}")
    parsed_targets = [parse_target(raw) for raw in args.target]
    if len(parsed_targets) != 2 or {item[0] for item in parsed_targets} != set(FORMAL_TARGETS):
        raise WiseFTError(f"formal P0-5 requires exactly targets {FORMAL_TARGETS}")
    targets = {target_id: (path, digest) for target_id, path, digest in parsed_targets}

    if sha256_file(pretrained_path) != pretrained_sha:
        raise WiseFTError("pretrained checkpoint SHA does not match --pretrained-sha")
    for target_id, (path, digest) in targets.items():
        if not path.is_file():
            raise WiseFTError(f"{target_id} checkpoint not found: {path}")
        if sha256_file(path) != digest:
            raise WiseFTError(f"{target_id} checkpoint SHA does not match --target")

    template_inventory, runtime = validate_template_inventory(
        template_inventory_path,
        pretrained_path,
        pretrained_sha,
        targets,
        repo,
    )
    source_sha_before = {
        "pretrained": pretrained_sha,
        **{target_id: digest for target_id, (_path, digest) in targets.items()},
    }

    pretrained_checkpoint = torch_load(pretrained_path)
    pretrained_model, pretrained_active_key = active_model_from_checkpoint(
        pretrained_checkpoint, pretrained_path
    )
    pretrained_head = promptable_head_signature(pretrained_model, pretrained_path)
    pretrained_guard = assert_promptable_head(pretrained_model, expected_embed=512)
    pretrained_guard_structural = cross_checkpoint_head_signature(pretrained_guard)
    pretrained_state = pretrained_model.state_dict()
    pretrained_spec = state_spec(pretrained_state)
    ensure_finite(pretrained_state, "pretrained state")
    state_signature = state_signature_hash(pretrained_spec)

    records: list[dict[str, Any]] = []
    for target_id in FORMAL_TARGETS:
        adapted_path, adapted_sha = targets[target_id]
        adapted_checkpoint = torch_load(adapted_path)
        adapted_model, adapted_active_key = active_model_from_checkpoint(adapted_checkpoint, adapted_path)
        adapted_head = promptable_head_signature(adapted_model, adapted_path)
        adapted_guard = assert_promptable_head(adapted_model, expected_embed=512)
        if adapted_head != pretrained_head:
            raise WiseFTError(f"{target_id}: promptable YOLOE head signature differs from pretrained")
        if cross_checkpoint_head_signature(adapted_guard) != pretrained_guard_structural:
            raise WiseFTError(f"{target_id}: strict H0 prompt-head structure differs from pretrained")
        adapted_state = adapted_model.state_dict()
        compare_specs(pretrained_spec, state_spec(adapted_state), f"{target_id} adapted checkpoint")
        ensure_finite(adapted_state, f"{target_id} adapted state")

        for alpha in alphas:
            interpolation_id = checkpoint_id(target_id, alpha)
            output_path = output_dir / f"wise_{interpolation_id}.pt"
            if output_path.exists():
                raise WiseFTError(f"refusing to overwrite output checkpoint: {output_path}")
            interpolated, numerical = interpolate_states(pretrained_state, adapted_state, alpha)

            output_checkpoint = copy.deepcopy(adapted_checkpoint)
            output_model = copy.deepcopy(adapted_model)
            validate_destination_module(output_model, pretrained_spec, "output module before strict load")
            incompatible = output_model.load_state_dict(interpolated, strict=True)
            if incompatible.missing_keys or incompatible.unexpected_keys:
                raise WiseFTError(
                    f"{interpolation_id}: strict load returned missing={incompatible.missing_keys}, "
                    f"unexpected={incompatible.unexpected_keys}"
                )
            output_model.eval()
            output_checkpoint["ema"] = output_model
            output_checkpoint["model"] = None
            output_checkpoint["optimizer"] = None
            output_checkpoint["epoch"] = -1
            output_checkpoint["wise_ft_metadata"] = {
                "schema_version": SCHEMA_VERSION,
                "protocol": "full_active_state_linear_interpolation",
                "checkpoint_id": interpolation_id,
                "formula": "theta_alpha=(1-alpha)*theta_pretrained+alpha*theta_adapted",
                "alpha": alpha,
                "pretrained_checkpoint": str(pretrained_path),
                "pretrained_checkpoint_sha256": pretrained_sha,
                "pretrained_active_key": pretrained_active_key,
                "adapted_id": target_id,
                "adapted_checkpoint": str(adapted_path),
                "adapted_checkpoint_sha256": adapted_sha,
                "adapted_active_key": adapted_active_key,
                "output_active_key": "ema",
                "state_signature_sha256": state_signature,
                "head_signature": pretrained_head,
                "h0_promptable_head_preserved": True,
                "no_constructor_fuse_export_or_head_replacement": True,
                "nonfloating_policy": numerical["nonfloating_policy"],
                "created_utc": utc_now(),
            }
            atomic_torch_save(output_path, output_checkpoint)

            # Reload the exact serialized artifact and require tensor identity
            # with the already-quantized expected interpolation state.
            reloaded_checkpoint = torch_load(output_path)
            reloaded_model, reloaded_active_key = active_model_from_checkpoint(
                reloaded_checkpoint, output_path
            )
            if reloaded_active_key != "ema" or reloaded_checkpoint.get("model") is not None:
                raise WiseFTError(f"{interpolation_id}: output active checkpoint layout is not normalized")
            reloaded_head = promptable_head_signature(reloaded_model, output_path)
            reloaded_guard = assert_promptable_head(reloaded_model, expected_embed=512)
            if (
                reloaded_head != pretrained_head
                or cross_checkpoint_head_signature(reloaded_guard) != pretrained_guard_structural
            ):
                raise WiseFTError(f"{interpolation_id}: serialized output changed the H0 promptable head")
            reloaded_state = reloaded_model.state_dict()
            compare_specs(pretrained_spec, state_spec(reloaded_state), f"{interpolation_id} reloaded")
            ensure_finite(reloaded_state, f"{interpolation_id} reloaded state")
            unequal = [key for key in interpolated if not torch.equal(interpolated[key], reloaded_state[key].cpu())]
            if unequal:
                raise WiseFTError(f"{interpolation_id}: serialized tensors differ at {unequal[:8]}")

            output_sha = sha256_file(output_path)
            record = {
                "checkpoint_id": interpolation_id,
                "target_id": target_id,
                "alpha": alpha,
                "formula": "theta_alpha=(1-alpha)*theta_pretrained+alpha*theta_adapted",
                "output_checkpoint": str(output_path),
                "output_sha256": output_sha,
                "output_size_bytes": int(output_path.stat().st_size),
                "output_active_key": "ema",
                "pretrained_checkpoint_sha256": pretrained_sha,
                "adapted_checkpoint_sha256": adapted_sha,
                "state_signature_sha256": state_signature,
                "head_signature": reloaded_head,
                "h0_structural_guard": reloaded_guard,
                "exact_serialized_state_match": True,
                "numerical_qc": numerical,
            }
            records.append(record)
            del reloaded_state, reloaded_model, reloaded_checkpoint
            del output_model, output_checkpoint, interpolated
            gc.collect()

        del adapted_state, adapted_model, adapted_checkpoint
        gc.collect()

    expected_ids = [
        checkpoint_id(target_id, alpha)
        for target_id in FORMAL_TARGETS
        for alpha in FORMAL_ALPHAS
    ]
    if [record["checkpoint_id"] for record in records] != expected_ids:
        raise WiseFTError("internal output order differs from the formal six-checkpoint grid")

    source_sha_after = {
        "pretrained": sha256_file(pretrained_path),
        **{target_id: sha256_file(path) for target_id, (path, _digest) in targets.items()},
    }
    if source_sha_after != source_sha_before:
        raise WiseFTError("an input checkpoint changed during read-only interpolation")

    build_manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "p0_5_wise_ft_build_manifest",
        "status": "PASS",
        "created_utc": utc_now(),
        "elapsed_seconds": time.monotonic() - started,
        "formula": "theta_alpha=(1-alpha)*theta_pretrained+alpha*theta_adapted",
        "formal_alphas": list(FORMAL_ALPHAS),
        "formal_targets": list(FORMAL_TARGETS),
        "pretrained_checkpoint": str(pretrained_path),
        "pretrained_checkpoint_sha256": pretrained_sha,
        "pretrained_active_key": pretrained_active_key,
        "state_signature_sha256": state_signature,
        "head_signature": pretrained_head,
        "h0_structural_guard": pretrained_guard,
        "targets": [
            {
                "target_id": target_id,
                "checkpoint": str(targets[target_id][0]),
                "checkpoint_sha256": targets[target_id][1],
                "p0_3_checkpoint_id": P03_ENDPOINT_IDS[target_id],
            }
            for target_id in FORMAL_TARGETS
        ],
        "checkpoints": records,
        "source_sha256_before": source_sha_before,
        "source_sha256_after": source_sha_after,
        "repo_root": str(repo),
        **runtime,
        "source": path_record(Path(__file__).resolve()),
        "parent_p0_3_inventory": path_record(template_inventory_path),
        "scientific_scope": {
            "single_training_seed": True,
            "intervention": "parameter-space interpolation only",
            "causal_claim_permitted": False,
            "bn_recalibration_performed": False,
            "alpha_selection": "pre-registered grid; report all points",
        },
    }
    atomic_json(manifest_path, build_manifest)
    derived = make_derived_inventory(
        template_inventory,
        template_inventory_path,
        runtime,
        records,
        manifest_path,
    )
    atomic_json(drift_inventory_path, derived)
    print(
        json.dumps(
            {
                "status": "PASS",
                "checkpoints": expected_ids,
                "build_manifest": str(manifest_path),
                "drift_inventory": str(drift_inventory_path),
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="build the exact six formal P0-5 interpolation checkpoints")
    build.add_argument("--repo-root", required=True)
    build.add_argument("--pretrained", required=True)
    build.add_argument("--pretrained-sha", required=True)
    build.add_argument("--target", action="append", required=True, help="central|PATH|SHA256 or iid|PATH|SHA256")
    build.add_argument("--alpha", action="append", type=float, required=True)
    build.add_argument("--output-dir", required=True)
    build.add_argument("--manifest-out", required=True)
    build.add_argument("--p0-3-inventory-template", required=True)
    build.add_argument("--drift-inventory-out", required=True)
    build.set_defaults(func=command_build)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (WiseFTError, AggregationError, PromptabilityError) as exc:
        print(f"P0_WISE_FT_FAIL: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
