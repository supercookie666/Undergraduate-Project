#!/usr/bin/env python3
"""Prepare OV-COCO Base data and reproducible four-client FL partitions.

This program deliberately partitions *images*, not individual bounding boxes and
not a synthetic "primary class" assigned to an image.  Each eligible image and
all of its eligible Base annotations belong to exactly one client.

The default run produces four conditions:

* iid: exact-capacity, second-order iterative multilabel stratification;
* noniid_mild: constrained multilabel Dirichlet, alpha=10;
* noniid_medium: constrained multilabel Dirichlet, alpha=1;
* noniid_severe: constrained multilabel Dirichlet, alpha=0.1.

Only the Base training COCO JSON is accepted.  The partitioning code never reads
Novel/All/validation annotations or image pixels.  It requires NumPy.  PyYAML is
optional: JSON syntax (which is valid YAML) is used for .yaml files if PyYAML is
not installed.  SciPy and OR-Tools are not required.

Run this on a compute node.  COCO JSON parsing, assignment optimization, and the
creation of many YOLO label files are inappropriate for a cluster login node.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import itertools
import json
import logging
import math
import os
import platform
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover - fallback is exercised only without PyYAML
    yaml = None


SCHEMA_VERSION = "ovcoco-fl-partition/v1"
DEFAULT_SEED = 3407
DEFAULT_NUM_CLIENTS = 4
DEFAULT_EXPECTED_CATEGORIES = 48

CONDITIONS: Mapping[str, Optional[float]] = {
    "iid": None,
    "noniid_mild": 10.0,
    "noniid_medium": 1.0,
    "noniid_severe": 0.1,
}
CONDITION_CODES: Mapping[str, int] = {
    "iid": 0,
    "noniid_mild": 1,
    "noniid_medium": 2,
    "noniid_severe": 3,
}

LOGGER = logging.getLogger("prepare_ovcoco")


class PreparationError(RuntimeError):
    """Raised when data integrity or an output contract would be violated."""


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_write_json(path: Path, value: Any, *, indent: int = 2) -> None:
    text = json.dumps(
        value,
        ensure_ascii=False,
        indent=indent,
        sort_keys=False,
        default=_json_default,
    )
    atomic_write_text(path, text + "\n")


def atomic_write_yaml(path: Path, value: Any) -> None:
    if yaml is None:
        # JSON 1.x is a valid subset of YAML 1.2 and is accepted by PyYAML.
        atomic_write_json(path, value, indent=2)
        return
    text = yaml.safe_dump(
        value,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
    )
    atomic_write_text(path, text)


def atomic_write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def relative_sha256_manifest(root: Path, paths: Iterable[Path]) -> List[Tuple[str, str]]:
    entries: List[Tuple[str, str]] = []
    for path in sorted(paths, key=lambda item: item.as_posix()):
        if path.is_symlink() or not path.is_file():
            continue
        entries.append((sha256_file(path), path.relative_to(root).as_posix()))
    return entries


def write_sha256sums(root: Path, paths: Iterable[Path]) -> None:
    entries = relative_sha256_manifest(root, paths)
    atomic_write_text(
        root / "sha256sums.txt",
        "".join(f"{digest}  {relative}\n" for digest, relative in entries),
    )


def parse_conditions(text: str) -> List[str]:
    names = [item.strip() for item in text.split(",") if item.strip()]
    if not names:
        raise argparse.ArgumentTypeError("at least one condition is required")
    unknown = sorted(set(names) - set(CONDITIONS))
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown condition(s): {', '.join(unknown)}; choices: {', '.join(CONDITIONS)}"
        )
    if len(names) != len(set(names)):
        raise argparse.ArgumentTypeError("condition names must not be repeated")
    return names


def capacities_for(num_images: int, num_clients: int, seed: int) -> np.ndarray:
    base, remainder = divmod(num_images, num_clients)
    capacities = np.full(num_clients, base, dtype=np.int64)
    if remainder:
        rng = np.random.default_rng(np.random.SeedSequence([seed, 0xCA9]))
        recipients = rng.permutation(num_clients)[:remainder]
        capacities[recipients] += 1
    return capacities


def safe_relative_image_path(raw_file_name: str, images_dir: Path, check: bool) -> PurePosixPath:
    if not raw_file_name or "\x00" in raw_file_name:
        raise PreparationError(f"invalid COCO file_name: {raw_file_name!r}")

    normalized = raw_file_name.replace("\\", "/")
    raw = PurePosixPath(normalized)
    if ".." in raw.parts:
        raise PreparationError(f"file_name escapes image root: {raw_file_name!r}")

    images_root = images_dir.resolve()
    candidates: List[Path] = []
    if raw.is_absolute():
        candidates.append(Path(normalized))
    else:
        candidates.append(images_root.joinpath(*raw.parts))
        if raw.parts and raw.parts[0] == images_root.name:
            candidates.append(images_root.parent.joinpath(*raw.parts))

    selected: Optional[Path] = None
    if check:
        for candidate in candidates:
            if candidate.is_file():
                selected = candidate.resolve()
                break
        if selected is None:
            rendered = ", ".join(str(candidate) for candidate in candidates)
            raise PreparationError(f"image file not found for {raw_file_name!r}; tried: {rendered}")
    else:
        selected = candidates[-1] if raw.parts and raw.parts[0] == images_root.name else candidates[0]
        selected = selected.resolve(strict=False)

    try:
        relative = selected.relative_to(images_root)
    except ValueError as exc:
        raise PreparationError(
            f"image {selected} is outside --images-dir {images_root}"
        ) from exc

    posix = PurePosixPath(relative.as_posix())
    if posix.is_absolute() or ".." in posix.parts:
        raise PreparationError(f"unsafe normalized image path: {posix}")
    return posix


@dataclass
class PreparedDataset:
    source: Dict[str, Any]
    source_json: Path
    source_json_sha256: str
    images_dir: Path
    categories: List[Dict[str, Any]]
    category_ids: List[int]
    category_names: List[str]
    category_to_index: Dict[int, int]
    images: List[Dict[str, Any]]
    image_ids: np.ndarray
    image_id_to_index: Dict[int, int]
    relative_image_paths: List[PurePosixPath]
    annotations_by_image: List[List[Dict[str, Any]]]
    yolo_lines_by_image: List[List[str]]
    presence: np.ndarray
    instance_counts: np.ndarray
    excluded_image_ids: List[int]
    filtering: Dict[str, Any]

    @property
    def num_images(self) -> int:
        return len(self.images)

    @property
    def num_categories(self) -> int:
        return len(self.categories)

    @property
    def num_annotations(self) -> int:
        return int(self.instance_counts.sum())

    @property
    def labels_per_image(self) -> List[Tuple[int, ...]]:
        return [tuple(np.flatnonzero(row).tolist()) for row in self.presence]


def load_base_dataset(args: argparse.Namespace) -> PreparedDataset:
    source_json = args.base_json.resolve()
    images_dir = args.images_dir.resolve()
    if not source_json.is_file():
        raise PreparationError(f"Base annotation JSON not found: {source_json}")
    if not images_dir.is_dir():
        raise PreparationError(f"image directory not found: {images_dir}")

    LOGGER.info("Hashing Base annotation JSON")
    source_digest = sha256_file(source_json)
    LOGGER.info("Loading Base annotation JSON: %s", source_json)
    with source_json.open("r", encoding="utf-8") as handle:
        source = json.load(handle)
    if not isinstance(source, dict):
        raise PreparationError("COCO JSON root must be an object")
    for required in ("images", "annotations", "categories"):
        if not isinstance(source.get(required), list):
            raise PreparationError(f"COCO JSON field {required!r} must be a list")

    categories = source["categories"]
    if len(categories) != args.expected_num_categories:
        raise PreparationError(
            f"expected exactly {args.expected_num_categories} Base categories, found {len(categories)}. "
            "Refusing to continue because this may be a Novel/All annotation file."
        )
    category_ids: List[int] = []
    category_names: List[str] = []
    for position, category in enumerate(categories):
        if not isinstance(category, dict) or "id" not in category or "name" not in category:
            raise PreparationError(f"category at position {position} lacks id or name")
        category_ids.append(int(category["id"]))
        category_names.append(str(category["name"]))
    if len(set(category_ids)) != len(category_ids):
        raise PreparationError("Base category IDs are not unique")
    if len(set(category_names)) != len(category_names):
        raise PreparationError("Base category names are not unique")
    category_to_index = {category_id: index for index, category_id in enumerate(category_ids)}

    source_images: Dict[int, Dict[str, Any]] = {}
    relative_paths: Dict[int, PurePosixPath] = {}
    seen_relative_paths: Dict[PurePosixPath, int] = {}
    LOGGER.info("Validating %d image records", len(source["images"]))
    for raw_image in source["images"]:
        if not isinstance(raw_image, dict):
            raise PreparationError("each COCO image entry must be an object")
        try:
            image_id = int(raw_image["id"])
            width = int(raw_image["width"])
            height = int(raw_image["height"])
            file_name = str(raw_image["file_name"])
        except (KeyError, TypeError, ValueError) as exc:
            raise PreparationError(f"malformed COCO image entry: {raw_image!r}") from exc
        if image_id in source_images:
            raise PreparationError(f"duplicate COCO image id: {image_id}")
        if width <= 0 or height <= 0:
            raise PreparationError(f"image {image_id} has non-positive dimensions {width}x{height}")
        relative = safe_relative_image_path(file_name, images_dir, not args.skip_image_check)
        if relative in seen_relative_paths:
            raise PreparationError(
                f"images {seen_relative_paths[relative]} and {image_id} resolve to the same file {relative}"
            )
        seen_relative_paths[relative] = image_id
        source_images[image_id] = raw_image
        relative_paths[image_id] = relative

    eligible_annotations: Dict[int, List[Dict[str, Any]]] = {
        image_id: [] for image_id in source_images
    }
    yolo_lines: Dict[int, List[Tuple[int, str]]] = {image_id: [] for image_id in source_images}
    seen_annotation_ids: set[int] = set()
    dropped_crowd = 0
    dropped_invalid = 0
    clipped_boxes = 0

    LOGGER.info("Validating %d annotation records", len(source["annotations"]))
    for ordinal, raw_annotation in enumerate(source["annotations"]):
        if not isinstance(raw_annotation, dict):
            raise PreparationError("each COCO annotation entry must be an object")
        try:
            annotation_id = int(raw_annotation["id"])
            image_id = int(raw_annotation["image_id"])
            category_id = int(raw_annotation["category_id"])
            bbox = raw_annotation["bbox"]
        except (KeyError, TypeError, ValueError) as exc:
            raise PreparationError(f"malformed annotation at ordinal {ordinal}") from exc
        if annotation_id in seen_annotation_ids:
            raise PreparationError(f"duplicate annotation id: {annotation_id}")
        seen_annotation_ids.add(annotation_id)
        if image_id not in source_images:
            raise PreparationError(f"annotation {annotation_id} references missing image {image_id}")
        if category_id not in category_to_index:
            raise PreparationError(
                f"annotation {annotation_id} uses category {category_id}, which is not in the 48 Base "
                "category table. Refusing possible Novel/All leakage."
            )
        if int(raw_annotation.get("iscrowd", 0)) != 0 and not args.include_crowd:
            dropped_crowd += 1
            continue

        valid = isinstance(bbox, (list, tuple)) and len(bbox) == 4
        if valid:
            try:
                x, y, width, height = (float(value) for value in bbox)
                valid = all(math.isfinite(value) for value in (x, y, width, height))
                valid = valid and width > 0.0 and height > 0.0
            except (TypeError, ValueError):
                valid = False
        if not valid:
            if args.invalid_annotation_policy == "error":
                raise PreparationError(f"annotation {annotation_id} has invalid bbox {bbox!r}")
            dropped_invalid += 1
            continue

        image = source_images[image_id]
        image_width = float(image["width"])
        image_height = float(image["height"])
        left = max(0.0, min(image_width, x))
        top = max(0.0, min(image_height, y))
        right = max(0.0, min(image_width, x + width))
        bottom = max(0.0, min(image_height, y + height))
        if right <= left or bottom <= top:
            if args.invalid_annotation_policy == "error":
                raise PreparationError(
                    f"annotation {annotation_id} has no area inside image bounds: bbox={bbox!r}"
                )
            dropped_invalid += 1
            continue
        if any(abs(a - b) > 1e-9 for a, b in zip((left, top, right - left, bottom - top), (x, y, width, height))):
            if args.bbox_outside_policy == "error":
                raise PreparationError(
                    f"annotation {annotation_id} extends outside image bounds: bbox={bbox!r}"
                )
            clipped_boxes += 1

        class_index = category_to_index[category_id]
        x_center = ((left + right) * 0.5) / image_width
        y_center = ((top + bottom) * 0.5) / image_height
        normalized_width = (right - left) / image_width
        normalized_height = (bottom - top) / image_height
        line = (
            f"{class_index} {x_center:.10f} {y_center:.10f} "
            f"{normalized_width:.10f} {normalized_height:.10f}"
        )
        eligible_annotations[image_id].append(raw_annotation)
        yolo_lines[image_id].append((annotation_id, line))

    eligible_ids = sorted(
        image_id for image_id, annotations in eligible_annotations.items() if annotations
    )
    excluded_ids = sorted(set(source_images) - set(eligible_ids))
    if not eligible_ids:
        raise PreparationError("no images have an eligible Base annotation")

    images = [source_images[image_id] for image_id in eligible_ids]
    annotations_by_image: List[List[Dict[str, Any]]] = []
    yolo_lines_by_image: List[List[str]] = []
    relative_image_paths_final: List[PurePosixPath] = []
    presence = np.zeros((len(eligible_ids), len(categories)), dtype=np.uint8)
    instance_counts = np.zeros((len(eligible_ids), len(categories)), dtype=np.int32)
    for index, image_id in enumerate(eligible_ids):
        annotations = sorted(
            eligible_annotations[image_id], key=lambda item: int(item.get("id", 0))
        )
        annotations_by_image.append(annotations)
        yolo_lines_by_image.append([line for _, line in sorted(yolo_lines[image_id])])
        relative_image_paths_final.append(relative_paths[image_id])
        for annotation in annotations:
            class_index = category_to_index[int(annotation["category_id"])]
            presence[index, class_index] = 1
            instance_counts[index, class_index] += 1

    if np.any(presence.sum(axis=1) == 0):
        raise PreparationError("internal error: an eligible image has no Base class presence")

    filtering = {
        "source_num_images": len(source_images),
        "source_num_annotations": len(source["annotations"]),
        "eligible_num_images": len(eligible_ids),
        "eligible_num_annotations": int(instance_counts.sum()),
        "excluded_empty_image_count": len(excluded_ids),
        "excluded_crowd_annotation_count": dropped_crowd,
        "excluded_invalid_annotation_count": dropped_invalid,
        "clipped_for_yolo_bbox_count": clipped_boxes,
        "include_crowd": bool(args.include_crowd),
        "invalid_annotation_policy": args.invalid_annotation_policy,
        "bbox_outside_policy": args.bbox_outside_policy,
        "image_existence_checked": not args.skip_image_check,
    }
    LOGGER.info(
        "Eligible Base universe: %d images, %d annotations, %d categories",
        len(eligible_ids),
        int(instance_counts.sum()),
        len(categories),
    )
    return PreparedDataset(
        source=source,
        source_json=source_json,
        source_json_sha256=source_digest,
        images_dir=images_dir,
        categories=categories,
        category_ids=category_ids,
        category_names=category_names,
        category_to_index=category_to_index,
        images=images,
        image_ids=np.asarray(eligible_ids, dtype=np.int64),
        image_id_to_index={image_id: index for index, image_id in enumerate(eligible_ids)},
        relative_image_paths=relative_image_paths_final,
        annotations_by_image=annotations_by_image,
        yolo_lines_by_image=yolo_lines_by_image,
        presence=presence,
        instance_counts=instance_counts,
        excluded_image_ids=excluded_ids,
        filtering=filtering,
    )


@dataclass
class FeatureSpace:
    features_by_image: List[Tuple[int, ...]]
    totals: np.ndarray
    weights: np.ndarray
    label_feature_count: int
    pairs: List[Tuple[int, int]]


def build_feature_space(dataset: PreparedDataset, include_pairs: bool, pair_weight: float) -> FeatureSpace:
    labels_by_image = dataset.labels_per_image
    category_count = dataset.num_categories
    pair_counts: Dict[Tuple[int, int], int] = {}
    if include_pairs:
        for labels in labels_by_image:
            for pair in itertools.combinations(labels, 2):
                pair_counts[pair] = pair_counts.get(pair, 0) + 1
    pairs = sorted(pair for pair, count in pair_counts.items() if count >= DEFAULT_NUM_CLIENTS)
    pair_to_feature = {pair: category_count + index for index, pair in enumerate(pairs)}

    features_by_image: List[Tuple[int, ...]] = []
    for labels in labels_by_image:
        features = list(labels)
        if include_pairs:
            features.extend(
                pair_to_feature[pair]
                for pair in itertools.combinations(labels, 2)
                if pair in pair_to_feature
            )
        features_by_image.append(tuple(features))

    num_features = category_count + len(pairs)
    totals = np.zeros(num_features, dtype=np.int64)
    for features in features_by_image:
        totals[list(features)] += 1
    if np.any(totals <= 0):
        raise PreparationError("internal error: feature space contains an empty feature")

    weights = np.zeros(num_features, dtype=np.float64)
    weights[:category_count] = 1.0 / category_count
    if pairs:
        weights[category_count:] = pair_weight / len(pairs)
    return FeatureSpace(
        features_by_image=features_by_image,
        totals=totals,
        weights=weights,
        label_feature_count=category_count,
        pairs=pairs,
    )


def objective_value(
    counts: np.ndarray,
    targets: np.ndarray,
    totals: np.ndarray,
    weights: np.ndarray,
) -> float:
    normalized = np.abs(counts - targets) / totals[:, None]
    return float(np.sum(normalized * weights[:, None]))


def calculate_feature_counts(
    assignment: np.ndarray,
    features_by_image: Sequence[Sequence[int]],
    num_features: int,
    num_clients: int,
) -> np.ndarray:
    counts = np.zeros((num_features, num_clients), dtype=np.int64)
    for image_index, features in enumerate(features_by_image):
        counts[list(features), int(assignment[image_index])] += 1
    return counts


def iterative_exact_capacity_assignment(
    feature_space: FeatureSpace,
    targets: np.ndarray,
    capacities: np.ndarray,
    seed_sequence: np.random.SeedSequence,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rare-feature-first iterative multilabel assignment with hard capacities."""
    num_images = len(feature_space.features_by_image)
    num_features = len(feature_space.totals)
    num_clients = len(capacities)
    rng = np.random.default_rng(seed_sequence)

    feature_to_images: List[List[int]] = [[] for _ in range(num_features)]
    for image_index, features in enumerate(feature_space.features_by_image):
        for feature in features:
            feature_to_images[feature].append(image_index)

    random_keys = rng.random(num_images)
    for indices in feature_to_images:
        indices.sort(
            key=lambda image_index: (
                -len(feature_space.features_by_image[image_index]),
                random_keys[image_index],
                image_index,
            )
        )

    assignment = np.full(num_images, -1, dtype=np.int16)
    remaining_capacity = capacities.astype(np.int64, copy=True)
    counts = np.zeros((num_features, num_clients), dtype=np.int64)
    remaining_feature = feature_space.totals.astype(np.int64, copy=True)
    heap: List[Tuple[int, int]] = [
        (int(total), feature) for feature, total in enumerate(remaining_feature)
    ]
    heapq.heapify(heap)

    while heap:
        heap_count, selected_feature = heapq.heappop(heap)
        current = int(remaining_feature[selected_feature])
        if current <= 0 or heap_count != current:
            continue
        candidate_images = [
            image_index
            for image_index in feature_to_images[selected_feature]
            if assignment[image_index] < 0
        ]
        if not candidate_images:
            remaining_feature[selected_feature] = 0
            continue

        for image_index in candidate_images:
            available = np.flatnonzero(remaining_capacity > 0)
            if available.size == 0:
                raise PreparationError("internal error: capacity exhausted before all images assigned")
            selected_need = (
                targets[selected_feature, available] - counts[selected_feature, available]
            ) / feature_space.totals[selected_feature]
            best_need = float(np.max(selected_need))
            finalists = available[np.isclose(selected_need, best_need, rtol=0.0, atol=1e-12)]

            if finalists.size > 1:
                image_features = np.asarray(
                    feature_space.features_by_image[image_index], dtype=np.int64
                )
                deltas: List[float] = []
                for client in finalists:
                    before = np.abs(
                        counts[image_features, client] - targets[image_features, client]
                    )
                    after = np.abs(
                        counts[image_features, client] + 1 - targets[image_features, client]
                    )
                    delta = np.sum(
                        (after - before)
                        / feature_space.totals[image_features]
                        * feature_space.weights[image_features]
                    )
                    deltas.append(float(delta))
                deltas_array = np.asarray(deltas)
                best_delta = float(np.min(deltas_array))
                finalists = finalists[
                    np.isclose(deltas_array, best_delta, rtol=0.0, atol=1e-12)
                ]

            if finalists.size > 1:
                remaining = remaining_capacity[finalists]
                finalists = finalists[remaining == np.max(remaining)]
            client = int(rng.choice(finalists))
            assignment[image_index] = client
            remaining_capacity[client] -= 1
            image_features = feature_space.features_by_image[image_index]
            counts[list(image_features), client] += 1
            for feature in image_features:
                remaining_feature[feature] -= 1
                if remaining_feature[feature] > 0:
                    heapq.heappush(heap, (int(remaining_feature[feature]), int(feature)))

    unassigned = np.flatnonzero(assignment < 0)
    if unassigned.size:
        order = rng.permutation(unassigned)
        for image_index in order:
            available = np.flatnonzero(remaining_capacity > 0)
            max_capacity = np.max(remaining_capacity[available])
            finalists = available[remaining_capacity[available] == max_capacity]
            client = int(rng.choice(finalists))
            assignment[image_index] = client
            remaining_capacity[client] -= 1
            counts[list(feature_space.features_by_image[image_index]), client] += 1

    if np.any(assignment < 0) or np.any(remaining_capacity != 0):
        raise PreparationError("internal error: exact-capacity assignment did not terminate correctly")
    actual_sizes = np.bincount(assignment, minlength=num_clients)
    if not np.array_equal(actual_sizes, capacities):
        raise PreparationError(
            f"internal error: expected capacities {capacities.tolist()}, got {actual_sizes.tolist()}"
        )
    return assignment, counts


def improve_with_atomic_swaps(
    assignment: np.ndarray,
    counts: np.ndarray,
    feature_space: FeatureSpace,
    targets: np.ndarray,
    seed_sequence: np.random.SeedSequence,
    attempts: int,
) -> Tuple[np.ndarray, np.ndarray, int]:
    if attempts <= 0:
        return assignment, counts, 0
    rng = np.random.default_rng(seed_sequence)
    assignment = assignment.copy()
    counts = counts.copy()
    num_images = len(assignment)
    accepted = 0
    tolerance = 1e-15

    for _ in range(attempts):
        first = int(rng.integers(0, num_images))
        second = int(rng.integers(0, num_images - 1))
        if second >= first:
            second += 1
        client_a = int(assignment[first])
        client_b = int(assignment[second])
        if client_a == client_b:
            continue

        features_a = set(feature_space.features_by_image[first])
        features_b = set(feature_space.features_by_image[second])
        only_a = features_a - features_b
        only_b = features_b - features_a
        if not only_a and not only_b:
            continue

        delta = 0.0
        for feature in only_a:
            total = feature_space.totals[feature]
            weight = feature_space.weights[feature]
            old = abs(counts[feature, client_a] - targets[feature, client_a])
            old += abs(counts[feature, client_b] - targets[feature, client_b])
            new = abs(counts[feature, client_a] - 1 - targets[feature, client_a])
            new += abs(counts[feature, client_b] + 1 - targets[feature, client_b])
            delta += (new - old) / total * weight
        for feature in only_b:
            total = feature_space.totals[feature]
            weight = feature_space.weights[feature]
            old = abs(counts[feature, client_a] - targets[feature, client_a])
            old += abs(counts[feature, client_b] - targets[feature, client_b])
            new = abs(counts[feature, client_a] + 1 - targets[feature, client_a])
            new += abs(counts[feature, client_b] - 1 - targets[feature, client_b])
            delta += (new - old) / total * weight

        if delta < -tolerance:
            assignment[first], assignment[second] = client_b, client_a
            for feature in only_a:
                counts[feature, client_a] -= 1
                counts[feature, client_b] += 1
            for feature in only_b:
                counts[feature, client_a] += 1
                counts[feature, client_b] -= 1
            accepted += 1
    return assignment, counts, accepted


@dataclass
class PartitionResult:
    condition: str
    alpha: Optional[float]
    assignment: np.ndarray
    target_proportions: np.ndarray
    solver: Dict[str, Any]
    audit: Dict[str, Any]
    presence_counts: np.ndarray
    instance_counts: np.ndarray
    pair_counts: np.ndarray
    pairs: List[Tuple[int, int]]
    metadata: Dict[str, Any]


def dirichlet_targets(
    dataset: PreparedDataset,
    alpha: float,
    num_clients: int,
    seed: int,
    condition_code: int,
) -> np.ndarray:
    proportions = np.zeros((dataset.num_categories, num_clients), dtype=np.float64)
    for category_index, category_id in enumerate(dataset.category_ids):
        seed_sequence = np.random.SeedSequence(
            [seed, condition_code, int(category_id) & 0xFFFFFFFF]
        )
        rng = np.random.default_rng(seed_sequence)
        proportions[category_index] = rng.dirichlet(np.full(num_clients, alpha))
    return proportions


def make_partition(
    dataset: PreparedDataset,
    condition: str,
    capacities: np.ndarray,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    alpha = CONDITIONS[condition]
    include_pairs = condition == "iid"
    feature_space = build_feature_space(dataset, include_pairs, args.iid_pair_weight)
    num_clients = args.num_clients
    capacity_proportions = capacities / capacities.sum()

    if alpha is None:
        label_target_proportions = np.tile(
            capacity_proportions[None, :], (dataset.num_categories, 1)
        )
        feature_target_proportions = np.tile(
            capacity_proportions[None, :], (len(feature_space.totals), 1)
        )
    else:
        label_target_proportions = dirichlet_targets(
            dataset,
            alpha,
            num_clients,
            args.seed,
            CONDITION_CODES[condition],
        )
        feature_target_proportions = label_target_proportions
    targets = feature_space.totals[:, None] * feature_target_proportions

    best_assignment: Optional[np.ndarray] = None
    best_counts: Optional[np.ndarray] = None
    best_objective = math.inf
    restart_objectives: List[float] = []
    for restart in range(args.greedy_restarts):
        seed_sequence = np.random.SeedSequence(
            [args.seed, CONDITION_CODES[condition], 0xA551, restart]
        )
        assignment, counts = iterative_exact_capacity_assignment(
            feature_space, targets, capacities, seed_sequence
        )
        objective = objective_value(counts, targets, feature_space.totals, feature_space.weights)
        restart_objectives.append(objective)
        if objective < best_objective:
            best_assignment = assignment
            best_counts = counts
            best_objective = objective

    if best_assignment is None or best_counts is None:
        raise PreparationError("internal error: assignment restart did not produce a result")
    swap_attempts = min(
        args.max_swap_attempts,
        int(math.ceil(dataset.num_images * args.swap_attempts_per_image)),
    )
    improved_assignment, improved_counts, accepted_swaps = improve_with_atomic_swaps(
        best_assignment,
        best_counts,
        feature_space,
        targets,
        np.random.SeedSequence([args.seed, CONDITION_CODES[condition], 0x5A9]),
        swap_attempts,
    )
    final_objective = objective_value(
        improved_counts, targets, feature_space.totals, feature_space.weights
    )
    if final_objective > best_objective + 1e-12:
        raise PreparationError("internal error: swap improvement increased the objective")

    solver = {
        "algorithm": (
            "exact_capacity_second_order_iterative_stratification"
            if condition == "iid"
            else "exact_capacity_constrained_multilabel_dirichlet_iterative_assignment"
        ),
        "primary_unit": "whole_image",
        "uses_primary_class": False,
        "label_signal": "per-image class presence",
        "pair_balance_enabled": include_pairs,
        "pair_feature_count": len(feature_space.pairs),
        "iid_pair_weight": args.iid_pair_weight if include_pairs else 0.0,
        "greedy_restarts": args.greedy_restarts,
        "restart_objectives": restart_objectives,
        "objective_before_swaps": best_objective,
        "swap_attempts": swap_attempts,
        "accepted_swaps": accepted_swaps,
        "objective_after_swaps": final_objective,
    }
    return improved_assignment, label_target_proportions, solver


def entropy_normalized_class_shares(class_by_client: np.ndarray) -> float:
    totals = class_by_client.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise PreparationError("cannot compute class-share entropy with an empty class")
    shares = class_by_client / totals
    # np.where evaluates both branches and would emit log(0) warnings.  The
    # explicit mask keeps expected zero-probability cells silent and exact.
    terms = np.zeros_like(shares, dtype=np.float64)
    positive = shares > 0
    terms[positive] = shares[positive] * np.log(shares[positive])
    entropy = -np.sum(terms, axis=1) / math.log(class_by_client.shape[1])
    return float(1.0 - np.mean(entropy))


def probability_distribution(counts: np.ndarray) -> np.ndarray:
    values = counts.astype(np.float64)
    total = float(values.sum())
    if total <= 0:
        return np.zeros_like(values)
    return values / total


def js_divergence(first: np.ndarray, second: np.ndarray) -> float:
    p = probability_distribution(first)
    q = probability_distribution(second)
    midpoint = 0.5 * (p + q)

    def kl(left: np.ndarray, right: np.ndarray) -> float:
        mask = left > 0
        return float(np.sum(left[mask] * np.log2(left[mask] / right[mask])))

    if midpoint.sum() <= 0:
        return 0.0
    return 0.5 * kl(p, midpoint) + 0.5 * kl(q, midpoint)


def cooccurrence_counts(
    labels_per_image: Sequence[Sequence[int]], assignment: np.ndarray, num_clients: int
) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    all_pairs = sorted(
        {
            pair
            for labels in labels_per_image
            for pair in itertools.combinations(labels, 2)
        }
    )
    pair_to_index = {pair: index for index, pair in enumerate(all_pairs)}
    counts = np.zeros((len(all_pairs), num_clients), dtype=np.int64)
    for image_index, labels in enumerate(labels_per_image):
        client = int(assignment[image_index])
        for pair in itertools.combinations(labels, 2):
            counts[pair_to_index[pair], client] += 1
    return all_pairs, counts


def audit_partition(
    dataset: PreparedDataset,
    condition: str,
    assignment: np.ndarray,
    target_proportions: np.ndarray,
    capacities: np.ndarray,
    args: argparse.Namespace,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, List[Tuple[int, int]], np.ndarray]:
    num_clients = args.num_clients
    sample_counts = np.bincount(assignment, minlength=num_clients).astype(np.int64)
    presence_counts = np.stack(
        [dataset.presence[assignment == client].sum(axis=0) for client in range(num_clients)],
        axis=1,
    ).astype(np.int64)
    instance_counts = np.stack(
        [
            dataset.instance_counts[assignment == client].sum(axis=0)
            for client in range(num_clients)
        ],
        axis=1,
    ).astype(np.int64)
    pairs, pair_counts = cooccurrence_counts(
        dataset.labels_per_image, assignment, num_clients
    )

    presence_global = presence_counts.sum(axis=1)
    instance_global = instance_counts.sum(axis=1)
    presence_severity = entropy_normalized_class_shares(presence_counts)
    instance_severity = entropy_normalized_class_shares(instance_counts)
    achieved_shares = presence_counts / presence_global[:, None]
    target_tv = float(0.5 * np.abs(achieved_shares - target_proportions).sum(axis=1).mean())

    client_global_presence_jsd = [
        js_divergence(presence_counts[:, client], presence_global)
        for client in range(num_clients)
    ]
    client_global_instance_jsd = [
        js_divergence(instance_counts[:, client], instance_global)
        for client in range(num_clients)
    ]
    pair_global = pair_counts.sum(axis=1) if len(pairs) else np.zeros(0, dtype=np.int64)
    client_global_pair_jsd = [
        js_divergence(pair_counts[:, client], pair_global) if len(pairs) else 0.0
        for client in range(num_clients)
    ]
    pairwise_presence_jsd: List[Dict[str, Any]] = []
    for first, second in itertools.combinations(range(num_clients), 2):
        pairwise_presence_jsd.append(
            {
                "clients": [first, second],
                "jsd_bits": js_divergence(
                    presence_counts[:, first], presence_counts[:, second]
                ),
            }
        )

    assigned_ids = dataset.image_ids.tolist()
    unique_assigned = len(set(assigned_ids))
    image_count_exact = np.array_equal(sample_counts, capacities)
    size_spread = int(sample_counts.max() - sample_counts.min())
    category_coverage = (presence_counts > 0).sum(axis=0).astype(int).tolist()
    bbox_totals = instance_counts.sum(axis=0).astype(np.int64)
    bbox_mean = float(bbox_totals.mean())
    bbox_cv = float(bbox_totals.std(ddof=0) / bbox_mean) if bbox_mean > 0 else math.inf

    integrity_checks = {
        "assignment_length_matches_universe": len(assignment) == dataset.num_images,
        "all_client_ids_in_range": bool(
            np.all((assignment >= 0) & (assignment < num_clients))
        ),
        "exact_capacities": bool(image_count_exact),
        "capacity_spread_at_most_one": size_spread <= 1,
        "source_image_ids_unique": unique_assigned == dataset.num_images,
        "presence_union_matches_global": bool(
            np.array_equal(presence_global, dataset.presence.sum(axis=0))
        ),
        "instance_union_matches_global": bool(
            np.array_equal(instance_global, dataset.instance_counts.sum(axis=0))
        ),
        "exactly_expected_base_categories": dataset.num_categories
        == args.expected_num_categories,
        "each_eligible_image_has_base_target": bool(
            np.all(dataset.presence.sum(axis=1) > 0)
        ),
    }

    condition_checks: Dict[str, bool] = {}
    if condition == "iid":
        condition_checks = {
            "iid_presence_severity_at_most_0p01": presence_severity <= 0.01,
            "iid_mean_client_global_jsd_at_most_0p01": float(
                np.mean(client_global_presence_jsd)
            )
            <= 0.01,
            "iid_all_clients_cover_all_base_categories": all(
                coverage == dataset.num_categories for coverage in category_coverage
            ),
        }
    elif condition == "noniid_mild":
        condition_checks = {
            "mild_presence_severity_band": 0.01 < presence_severity <= 0.08,
            "mild_target_tv_at_most_0p08": target_tv <= 0.08,
        }
    elif condition == "noniid_medium":
        condition_checks = {
            "medium_presence_severity_band": 0.10 <= presence_severity <= 0.30,
            "medium_target_tv_at_most_0p15": target_tv <= 0.15,
        }
    elif condition == "noniid_severe":
        condition_checks = {
            "severe_presence_severity_at_least_0p30": presence_severity >= 0.30,
            "severe_target_tv_at_most_0p25": target_tv <= 0.25,
        }

    warnings: List[str] = []
    if bbox_cv > 0.15:
        warnings.append(
            f"Base bbox-count CV across clients is {bbox_cv:.4f} (>0.15); image quantities are "
            "equal, but annotation-density skew is a possible secondary factor."
        )
    if any(coverage < dataset.num_categories for coverage in category_coverage) and condition == "iid":
        warnings.append("At least one IID client lacks a Base category.")

    integrity_pass = all(integrity_checks.values())
    distribution_pass = all(condition_checks.values()) if condition_checks else True
    strict_pass = integrity_pass and distribution_pass
    audit = {
        "schema_version": SCHEMA_VERSION,
        "condition": condition,
        "pass": strict_pass if args.qa_profile == "strict" else integrity_pass,
        "qa_profile": args.qa_profile,
        "integrity_pass": integrity_pass,
        "distribution_pass": distribution_pass,
        "checks": {**integrity_checks, **condition_checks},
        "warnings": warnings,
        "sample_counts": sample_counts.tolist(),
        "capacities": capacities.tolist(),
        "image_count_spread": size_spread,
        "bbox_counts": bbox_totals.tolist(),
        "bbox_count_cv": bbox_cv,
        "category_coverage_per_client": category_coverage,
        "zero_client_category_pairs": int(np.sum(presence_counts == 0)),
        "presence_severity_normalized_entropy_complement": presence_severity,
        "instance_severity_normalized_entropy_complement": instance_severity,
        "target_total_variation_mean": target_tv,
        "mean_max_client_share_per_class": float(np.max(achieved_shares, axis=1).mean()),
        "client_global_presence_jsd_bits": client_global_presence_jsd,
        "mean_client_global_presence_jsd_bits": float(np.mean(client_global_presence_jsd)),
        "client_global_instance_jsd_bits": client_global_instance_jsd,
        "mean_client_global_instance_jsd_bits": float(np.mean(client_global_instance_jsd)),
        "client_global_cooccurrence_jsd_bits": client_global_pair_jsd,
        "mean_client_global_cooccurrence_jsd_bits": float(
            np.mean(client_global_pair_jsd)
        ),
        "pairwise_presence_jsd_bits": pairwise_presence_jsd,
        "cooccurrence_pair_count": len(pairs),
        "zero_client_cooccurrence_pairs": int(np.sum(pair_counts == 0)),
    }
    return audit, presence_counts, instance_counts, pairs, pair_counts


def guarded_symlink(target: Path, link: Path) -> None:
    target = target.resolve()
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.exists() or link.is_symlink():
        if link.is_symlink() and link.resolve() == target:
            return
        raise PreparationError(f"refusing to replace existing path: {link}")
    os.symlink(str(target), str(link), target_is_directory=True)


def prepare_shared_yolo_labels(
    dataset: PreparedDataset, output_root: Path, args: argparse.Namespace
) -> Tuple[Path, str]:
    final_root = output_root / "yolo_shared"
    if final_root.exists() or final_root.is_symlink():
        raise PreparationError(f"reserved output path already exists: {final_root}")
    temporary = Path(tempfile.mkdtemp(prefix=".yolo_shared.tmp-", dir=output_root))
    aggregate = hashlib.sha256()
    try:
        labels_root = temporary / "labels" / "train2017"
        labels_root.mkdir(parents=True, exist_ok=True)
        seen_labels: set[PurePosixPath] = set()
        for image_index, relative_image in enumerate(dataset.relative_image_paths):
            relative_label = relative_image.with_suffix(".txt")
            if relative_label in seen_labels:
                raise PreparationError(f"duplicate YOLO label relative path: {relative_label}")
            seen_labels.add(relative_label)
            label_path = labels_root.joinpath(*relative_label.parts)
            label_text = "\n".join(dataset.yolo_lines_by_image[image_index]) + "\n"
            label_path.parent.mkdir(parents=True, exist_ok=True)
            with label_path.open("w", encoding="utf-8", newline="") as handle:
                handle.write(label_text)
            aggregate.update(relative_label.as_posix().encode("utf-8"))
            aggregate.update(b"\x00")
            aggregate.update(label_text.encode("utf-8"))
            aggregate.update(b"\x00")
        atomic_write_json(
            temporary / "category_map.json",
            {
                "schema_version": SCHEMA_VERSION,
                "source_json_sha256": dataset.source_json_sha256,
                "num_categories": dataset.num_categories,
                "categories": [
                    {
                        "yolo_index": index,
                        "coco_category_id": category_id,
                        "name": dataset.category_names[index],
                    }
                    for index, category_id in enumerate(dataset.category_ids)
                ],
            },
        )
        atomic_write_json(
            temporary / "labels_meta.json",
            {
                "schema_version": SCHEMA_VERSION,
                "num_label_files": dataset.num_images,
                "num_annotations": dataset.num_annotations,
                "labels_tree_sha256": aggregate.hexdigest(),
                "note": "All conditions and clients share these immutable labels; image lists enforce ownership.",
            },
        )
        os.replace(temporary, final_root)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    write_sha256sums(
        final_root,
        [final_root / "category_map.json", final_root / "labels_meta.json"],
    )
    return final_root, aggregate.hexdigest()


def client_coco_document(dataset: PreparedDataset, image_indices: np.ndarray) -> Dict[str, Any]:
    document = {
        key: value
        for key, value in dataset.source.items()
        if key not in {"images", "annotations", "categories"}
    }
    sorted_indices = sorted(image_indices.tolist(), key=lambda index: int(dataset.image_ids[index]))
    document["images"] = [dataset.images[index] for index in sorted_indices]
    document["annotations"] = [
        annotation
        for index in sorted_indices
        for annotation in dataset.annotations_by_image[index]
    ]
    document["categories"] = dataset.categories
    return document


def write_condition_outputs(
    dataset: PreparedDataset,
    result: PartitionResult,
    capacities: np.ndarray,
    output_root: Path,
    shared_yolo_root: Path,
    shared_labels_sha256: str,
    args: argparse.Namespace,
) -> None:
    final_dir = output_root / result.condition
    if final_dir.exists() or final_dir.is_symlink():
        raise PreparationError(f"reserved condition directory already exists: {final_dir}")
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{result.condition}.tmp-", dir=output_root)
    )
    try:
        assignment_rows = [
            (
                int(dataset.image_ids[index]),
                int(result.assignment[index]),
                dataset.relative_image_paths[index].as_posix(),
            )
            for index in np.argsort(dataset.image_ids)
        ]
        atomic_write_csv(
            temporary / "assignment.csv",
            ["image_id", "client_id", "relative_image_path"],
            assignment_rows,
        )

        presence_rows = []
        instance_rows = []
        for category_index, category_id in enumerate(dataset.category_ids):
            common = [
                category_index,
                category_id,
                dataset.category_names[category_index],
            ]
            presence_rows.append(
                common
                + [int(result.presence_counts[category_index].sum())]
                + result.presence_counts[category_index].astype(int).tolist()
            )
            instance_rows.append(
                common
                + [int(result.instance_counts[category_index].sum())]
                + result.instance_counts[category_index].astype(int).tolist()
            )
        count_header = [
            "yolo_index",
            "coco_category_id",
            "category_name",
            "global",
        ] + [f"client_{client}" for client in range(args.num_clients)]
        atomic_write_csv(temporary / "presence_counts.csv", count_header, presence_rows)
        atomic_write_csv(temporary / "instance_counts.csv", count_header, instance_rows)

        pair_rows = []
        for pair_index, (first, second) in enumerate(result.pairs):
            pair_rows.append(
                [
                    first,
                    dataset.category_ids[first],
                    dataset.category_names[first],
                    second,
                    dataset.category_ids[second],
                    dataset.category_names[second],
                    int(result.pair_counts[pair_index].sum()),
                ]
                + result.pair_counts[pair_index].astype(int).tolist()
            )
        atomic_write_csv(
            temporary / "cooccurrence_counts.csv",
            [
                "first_yolo_index",
                "first_coco_category_id",
                "first_name",
                "second_yolo_index",
                "second_coco_category_id",
                "second_name",
                "global",
            ]
            + [f"client_{client}" for client in range(args.num_clients)],
            pair_rows,
        )
        target_rows = [
            [
                index,
                dataset.category_ids[index],
                dataset.category_names[index],
            ]
            + result.target_proportions[index].tolist()
            for index in range(dataset.num_categories)
        ]
        atomic_write_csv(
            temporary / "target_proportions.csv",
            ["yolo_index", "coco_category_id", "category_name"]
            + [f"client_{client}" for client in range(args.num_clients)],
            target_rows,
        )

        clients_meta: Dict[str, Dict[str, Any]] = {}
        for client in range(args.num_clients):
            client_indices = np.flatnonzero(result.assignment == client)
            client_indices = client_indices[np.argsort(dataset.image_ids[client_indices])]
            atomic_write_json(
                temporary / f"client_{client}.json",
                client_coco_document(dataset, client_indices),
                indent=None if args.compact_client_json else 2,
            )

            yolo_root_temporary = temporary / "yolo" / f"client_{client}"
            yolo_root_final = final_dir / "yolo" / f"client_{client}"
            if args.image_link_mode == "symlink":
                guarded_symlink(
                    dataset.images_dir,
                    yolo_root_temporary / "images" / "train2017",
                )
                guarded_symlink(
                    shared_yolo_root / "labels" / "train2017",
                    yolo_root_temporary / "labels" / "train2017",
                )
            else:
                (yolo_root_temporary / "images").mkdir(parents=True, exist_ok=True)
                (yolo_root_temporary / "labels").mkdir(parents=True, exist_ok=True)

            image_list_lines = [
                str(
                    yolo_root_final
                    / "images"
                    / "train2017"
                    / Path(*dataset.relative_image_paths[index].parts)
                )
                for index in client_indices
            ]
            atomic_write_text(
                temporary / f"client_{client}.txt",
                "\n".join(image_list_lines) + "\n",
            )
            yaml_document = {
                "path": str(yolo_root_final),
                "train": str(final_dir / f"client_{client}.txt"),
                # A key with null value lets Ultralytics train with val=False.  A
                # common Base validation list may be supplied explicitly.
                "val": str(args.yaml_val) if args.yaml_val is not None else None,
                "test": str(args.yaml_test) if args.yaml_test is not None else None,
                "nc": dataset.num_categories,
                "names": dataset.category_names,
            }
            atomic_write_yaml(temporary / f"client_{client}.yaml", yaml_document)
            annotation_count = int(result.instance_counts[:, client].sum())
            clients_meta[str(client)] = {
                "sample_count": int(len(client_indices)),
                "annotation_count": annotation_count,
                "box_count": annotation_count,
                "category_coverage": int(np.sum(result.presence_counts[:, client] > 0)),
                "yaml": str(final_dir / f"client_{client}.yaml"),
                "image_list": str(final_dir / f"client_{client}.txt"),
                "coco_json": str(final_dir / f"client_{client}.json"),
                "yolo_root": str(yolo_root_final),
            }

        assignment_sha256 = sha256_file(temporary / "assignment.csv")
        result.metadata.update(
            {
                "schema_version": SCHEMA_VERSION,
                "condition": result.condition,
                "partition": {
                    "method": result.solver["algorithm"],
                    "alpha": result.alpha,
                    "num_clients": args.num_clients,
                    "seed": args.seed,
                    "capacities": capacities.tolist(),
                    "atomic_unit": "image",
                    "uses_primary_class": False,
                    "solver": result.solver,
                },
                "dataset": {
                    "name": "OV-COCO-2017-Base",
                    "source_json": str(dataset.source_json),
                    "source_json_sha256": dataset.source_json_sha256,
                    "images_dir": str(dataset.images_dir),
                    "num_images": dataset.num_images,
                    "num_annotations": dataset.num_annotations,
                    "num_categories": dataset.num_categories,
                    "filtering": dataset.filtering,
                    "categories": [
                        {
                            "yolo_index": index,
                            "coco_category_id": dataset.category_ids[index],
                            "name": dataset.category_names[index],
                        }
                        for index in range(dataset.num_categories)
                    ],
                },
                "clients": clients_meta,
                "assignment_sha256": assignment_sha256,
                "shared_yolo_labels_root": str(shared_yolo_root),
                "shared_yolo_labels_tree_sha256": shared_labels_sha256,
                "audit_pass": bool(result.audit["pass"]),
            }
        )
        atomic_write_json(temporary / "audit.json", result.audit)
        atomic_write_json(temporary / "meta.json", result.metadata)
        os.replace(temporary, final_dir)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    core_files = [
        final_dir / "assignment.csv",
        final_dir / "audit.json",
        final_dir / "meta.json",
        final_dir / "presence_counts.csv",
        final_dir / "instance_counts.csv",
        final_dir / "cooccurrence_counts.csv",
        final_dir / "target_proportions.csv",
    ]
    for client in range(args.num_clients):
        core_files.extend(
            [
                final_dir / f"client_{client}.json",
                final_dir / f"client_{client}.txt",
                final_dir / f"client_{client}.yaml",
            ]
        )
    write_sha256sums(final_dir, core_files)


def add_cross_condition_checks(results: Dict[str, PartitionResult], args: argparse.Namespace) -> Dict[str, Any]:
    required = list(CONDITIONS)
    if not all(condition in results for condition in required):
        return {
            "performed": False,
            "pass": True,
            "reason": "not all four canonical conditions were requested",
        }
    severity = {
        condition: float(
            results[condition].audit["presence_severity_normalized_entropy_complement"]
        )
        for condition in required
    }
    checks = {
        "strict_severity_order": severity["iid"]
        < severity["noniid_mild"]
        < severity["noniid_medium"]
        < severity["noniid_severe"],
        "mild_minus_iid_at_least_0p01": severity["noniid_mild"] - severity["iid"]
        >= 0.01,
        "medium_minus_mild_at_least_0p05": severity["noniid_medium"]
        - severity["noniid_mild"]
        >= 0.05,
        "severe_minus_medium_at_least_0p10": severity["noniid_severe"]
        - severity["noniid_medium"]
        >= 0.10,
    }
    passed = all(checks.values())
    for result in results.values():
        result.audit["checks"]["cross_condition_severity"] = passed
        result.audit["cross_condition_severity"] = {
            "severity": severity,
            "checks": checks,
        }
        if args.qa_profile == "strict":
            result.audit["pass"] = bool(result.audit["pass"] and passed)
    return {"performed": True, "pass": passed, "severity": severity, "checks": checks}


def reserve_output_paths(output_root: Path, conditions: Sequence[str]) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    reserved = [
        output_root / "index.json",
        output_root / "source_meta.json",
        output_root / "excluded_images.csv",
        output_root / "yolo_shared",
    ] + [output_root / condition for condition in conditions]
    conflicts = [path for path in reserved if path.exists() or path.is_symlink()]
    if conflicts:
        rendered = "\n  ".join(str(path) for path in conflicts)
        raise PreparationError(
            "refusing to overwrite an existing prepared dataset. Use a new --output-root or move "
            f"the old artifacts first:\n  {rendered}"
        )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare OV-COCO Base YOLO data and exact-capacity four-client partitions.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--base-json", type=Path, required=True, help="48-Base COCO train JSON")
    parser.add_argument("--images-dir", type=Path, required=True, help="COCO train2017 directory")
    parser.add_argument("--output-root", type=Path, required=True, help="new output directory")
    parser.add_argument("--num-clients", type=int, default=DEFAULT_NUM_CLIENTS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--conditions",
        type=parse_conditions,
        default=list(CONDITIONS),
        help="comma-separated subset of iid,noniid_mild,noniid_medium,noniid_severe",
    )
    parser.add_argument(
        "--expected-num-categories", type=int, default=DEFAULT_EXPECTED_CATEGORIES
    )
    parser.add_argument("--greedy-restarts", type=int, default=3)
    parser.add_argument("--swap-attempts-per-image", type=float, default=1.0)
    parser.add_argument("--max-swap-attempts", type=int, default=300_000)
    parser.add_argument("--iid-pair-weight", type=float, default=0.25)
    parser.add_argument(
        "--qa-profile",
        choices=("strict", "integrity-only"),
        default="strict",
        help="strict also enforces predeclared distribution-severity bands",
    )
    parser.add_argument(
        "--invalid-annotation-policy", choices=("error", "drop"), default="error"
    )
    parser.add_argument(
        "--bbox-outside-policy", choices=("clip", "error"), default="clip"
    )
    parser.add_argument(
        "--include-crowd",
        action="store_true",
        help="include iscrowd boxes as ordinary YOLO targets (normally undesirable)",
    )
    parser.add_argument(
        "--skip-image-check",
        action="store_true",
        help="skip stat() for source images; paths are still normalized and constrained to images-dir",
    )
    parser.add_argument(
        "--image-link-mode",
        choices=("symlink", "none"),
        default="symlink",
        help="symlink creates a directly usable YOLO layout; none is manifest-only",
    )
    parser.add_argument(
        "--yaml-val",
        type=Path,
        default=None,
        help="optional common Base validation image list inserted in all client YAMLs",
    )
    parser.add_argument(
        "--yaml-test", type=Path, default=None, help="optional common test image list"
    )
    parser.add_argument(
        "--compact-client-json",
        action="store_true",
        help="write large client COCO JSONs without indentation",
    )
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING"), default="INFO")
    return parser


def validate_arguments(args: argparse.Namespace) -> None:
    if args.num_clients != DEFAULT_NUM_CLIENTS:
        raise PreparationError(
            f"this registered experiment requires exactly {DEFAULT_NUM_CLIENTS} clients"
        )
    if args.expected_num_categories != DEFAULT_EXPECTED_CATEGORIES:
        raise PreparationError(
            f"this registered OV-COCO split requires exactly {DEFAULT_EXPECTED_CATEGORIES} Base classes"
        )
    if args.greedy_restarts < 1:
        raise PreparationError("--greedy-restarts must be at least 1")
    if args.swap_attempts_per_image < 0 or args.max_swap_attempts < 0:
        raise PreparationError("swap attempt values must be non-negative")
    if args.iid_pair_weight < 0:
        raise PreparationError("--iid-pair-weight must be non-negative")
    if args.seed < 0:
        raise PreparationError("--seed must be non-negative")


def run(args: argparse.Namespace) -> int:
    validate_arguments(args)
    started = time.time()
    output_root = args.output_root.resolve()
    reserve_output_paths(output_root, args.conditions)
    dataset = load_base_dataset(args)
    capacities = capacities_for(dataset.num_images, args.num_clients, args.seed)

    LOGGER.info("Writing shared YOLO labels (one copy for all conditions)")
    shared_yolo_root, shared_labels_sha256 = prepare_shared_yolo_labels(
        dataset, output_root, args
    )

    results: Dict[str, PartitionResult] = {}
    for condition in args.conditions:
        LOGGER.info("Generating partition: %s", condition)
        assignment, target_proportions, solver = make_partition(
            dataset, condition, capacities, args
        )
        audit, presence, instances, pairs, pair_counts = audit_partition(
            dataset,
            condition,
            assignment,
            target_proportions,
            capacities,
            args,
        )
        results[condition] = PartitionResult(
            condition=condition,
            alpha=CONDITIONS[condition],
            assignment=assignment,
            target_proportions=target_proportions,
            solver=solver,
            audit=audit,
            presence_counts=presence,
            instance_counts=instances,
            pairs=pairs,
            pair_counts=pair_counts,
            metadata={},
        )

    cross_audit = add_cross_condition_checks(results, args)

    source_meta = {
        "schema_version": SCHEMA_VERSION,
        "created_utc_epoch_seconds": int(time.time()),
        "command": sys.argv,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pyyaml_version": getattr(yaml, "__version__", None) if yaml is not None else None,
        "source_json": str(dataset.source_json),
        "source_json_sha256": dataset.source_json_sha256,
        "images_dir": str(dataset.images_dir),
        "filtering": dataset.filtering,
        "novel_leakage_guard": {
            "partition_inputs": ["Base train COCO JSON"],
            "reads_novel_annotations": False,
            "reads_all_class_annotations": False,
            "reads_validation_annotations": False,
            "reads_image_pixels_for_partitioning": False,
            "expected_category_count": DEFAULT_EXPECTED_CATEGORIES,
        },
        "shared_yolo_labels_tree_sha256": shared_labels_sha256,
    }
    atomic_write_json(output_root / "source_meta.json", source_meta)
    atomic_write_csv(
        output_root / "excluded_images.csv",
        ["image_id", "reason"],
        ((image_id, "no_eligible_base_annotation") for image_id in dataset.excluded_image_ids),
    )

    for condition in args.conditions:
        result = results[condition]
        result.metadata["cross_condition_audit"] = cross_audit
        write_condition_outputs(
            dataset,
            result,
            capacities,
            output_root,
            shared_yolo_root,
            shared_labels_sha256,
            args,
        )

    all_pass = all(result.audit["pass"] for result in results.values())
    index = {
        "schema_version": SCHEMA_VERSION,
        "seed": args.seed,
        "num_clients": args.num_clients,
        "qa_profile": args.qa_profile,
        "pass": all_pass,
        "cross_condition_audit": cross_audit,
        "source_meta": str(output_root / "source_meta.json"),
        "shared_yolo_labels": str(shared_yolo_root),
        "conditions": {
            condition: {
                "directory": str(output_root / condition),
                "meta": str(output_root / condition / "meta.json"),
                "audit": str(output_root / condition / "audit.json"),
                "pass": bool(results[condition].audit["pass"]),
                "alpha": CONDITIONS[condition],
                "clients": {
                    str(client): {
                        "yaml": str(output_root / condition / f"client_{client}.yaml"),
                        "sample_count": int(capacities[client]),
                    }
                    for client in range(args.num_clients)
                },
            }
            for condition in args.conditions
        },
        "elapsed_seconds": time.time() - started,
    }
    atomic_write_json(output_root / "index.json", index)
    write_sha256sums(
        output_root,
        [
            output_root / "index.json",
            output_root / "source_meta.json",
            output_root / "excluded_images.csv",
            shared_yolo_root / "category_map.json",
            shared_yolo_root / "labels_meta.json",
        ],
    )

    LOGGER.info("Preparation finished in %.1f seconds", time.time() - started)
    for condition, result in results.items():
        LOGGER.info(
            "%s: pass=%s severity=%.6f target_tv=%.6f",
            condition,
            result.audit["pass"],
            result.audit["presence_severity_normalized_entropy_complement"],
            result.audit["target_total_variation_mean"],
        )
    if not all_pass:
        LOGGER.error(
            "One or more QA checks failed. Artifacts were retained for audit, but they must not be "
            "used for training while index.json pass=false."
        )
        return 2
    return 0


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    try:
        return run(args)
    except (PreparationError, OSError, ValueError, json.JSONDecodeError) as exc:
        LOGGER.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
