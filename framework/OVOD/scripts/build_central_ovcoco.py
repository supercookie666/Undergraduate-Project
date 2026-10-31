#!/usr/bin/env python3
"""Build the centralized Base-train/Base-val YOLO layout from audited splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--partitions-root", required=True, type=Path)
    parser.add_argument("--val-base-json", required=True, type=Path)
    parser.add_argument("--train-images", required=True, type=Path)
    parser.add_argument("--val-images", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def safe_link(target: Path, link: Path) -> None:
    target = target.resolve()
    if not target.exists():
        raise FileNotFoundError(target)
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.exists() or link.is_symlink():
        raise FileExistsError(link)
    os.symlink(str(target), str(link), target_is_directory=True)


def normalized_box(annotation: dict[str, Any], image: dict[str, Any]) -> tuple[float, float, float, float] | None:
    if int(annotation.get("iscrowd", 0)) != 0:
        return None
    bbox = annotation.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"Malformed bbox in annotation {annotation.get('id')}: {bbox!r}")
    x, y, width, height = (float(value) for value in bbox)
    if not all(math.isfinite(value) for value in (x, y, width, height)) or width <= 0 or height <= 0:
        raise ValueError(f"Invalid bbox in annotation {annotation.get('id')}: {bbox!r}")
    image_width, image_height = float(image["width"]), float(image["height"])
    left = max(0.0, min(image_width, x))
    top = max(0.0, min(image_height, y))
    right = max(0.0, min(image_width, x + width))
    bottom = max(0.0, min(image_height, y + height))
    if right <= left or bottom <= top:
        raise ValueError(f"BBox has no area in image: annotation {annotation.get('id')}")
    return (
        ((left + right) * 0.5) / image_width,
        ((top + bottom) * 0.5) / image_height,
        (right - left) / image_width,
        (bottom - top) / image_height,
    )


def main() -> int:
    args = parse_args()
    partitions = args.partitions_root.resolve()
    val_base_json = args.val_base_json.resolve()
    train_images = args.train_images.resolve()
    val_images = args.val_images.resolve()
    final_root = args.output_root.resolve()
    report_path = args.report.resolve()
    for required in (partitions / "index.json", partitions / "yolo_shared" / "category_map.json", val_base_json):
        if not required.is_file():
            raise FileNotFoundError(required)
    for required_dir in (train_images, val_images):
        if not required_dir.is_dir():
            raise FileNotFoundError(required_dir)
    if final_root.exists() or final_root.is_symlink():
        raise FileExistsError(f"Refusing to overwrite central layout: {final_root}")

    index = read_json(partitions / "index.json")
    if not index.get("pass"):
        raise RuntimeError("Partition index pass=false; central training is blocked")
    category_map = read_json(partitions / "yolo_shared" / "category_map.json")
    categories = sorted(category_map["categories"], key=lambda item: int(item["yolo_index"]))
    if len(categories) != 48 or [int(item["yolo_index"]) for item in categories] != list(range(48)):
        raise ValueError("Audited category map is not a contiguous 48-class Base vocabulary")
    category_ids = [int(item["coco_category_id"]) for item in categories]
    names = [str(item["name"]) for item in categories]
    category_to_yolo = {category_id: index for index, category_id in enumerate(category_ids)}

    assignment_path = partitions / "iid" / "assignment.csv"
    if not assignment_path.is_file():
        raise FileNotFoundError(assignment_path)
    with assignment_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    image_ids = [int(row["image_id"]) for row in rows]
    relative_paths = [str(row["relative_image_path"]).replace("\\", "/") for row in rows]
    if len(image_ids) != len(set(image_ids)) or len(relative_paths) != len(set(relative_paths)):
        raise ValueError("IID assignment does not contain a unique Base training universe")
    client_union = sum(
        int(record["sample_count"])
        for record in index["conditions"]["iid"]["clients"].values()
    )
    if client_union != len(rows):
        raise ValueError(f"Client sample sum {client_union} != assignment rows {len(rows)}")
    order = sorted(range(len(rows)), key=lambda position: image_ids[position])

    val_payload = read_json(val_base_json)
    val_categories = sorted(val_payload["categories"], key=lambda item: int(item["id"]))
    if [int(item["id"]) for item in val_categories] != category_ids:
        raise ValueError("Base val category IDs/order differ from audited Base train map")
    if [str(item["name"]) for item in val_categories] != names:
        raise ValueError("Base val category names differ from audited Base train map")
    val_image_by_id = {int(image["id"]): image for image in val_payload["images"]}
    val_annotations: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in val_payload["annotations"]:
        image_id = int(annotation["image_id"])
        if image_id not in val_image_by_id:
            raise ValueError(f"Val annotation references missing image {image_id}")
        if int(annotation["category_id"]) not in category_to_yolo:
            raise ValueError("Novel/non-protocol annotation leaked into Base val JSON")
        val_annotations[image_id].append(annotation)

    final_root.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{final_root.name}.tmp-", dir=final_root.parent))
    try:
        safe_link(train_images, temporary / "images" / "train2017")
        safe_link(val_images, temporary / "images" / "val2017")
        safe_link(
            partitions / "yolo_shared" / "labels" / "train2017",
            temporary / "labels" / "train2017",
        )
        val_labels = temporary / "labels" / "val2017"
        val_labels.mkdir(parents=True, exist_ok=True)

        train_lines = [
            str(final_root / "images" / "train2017" / relative_paths[position])
            for position in order
        ]
        (temporary / "train_base.txt").write_text("\n".join(train_lines) + "\n", encoding="utf-8")

        val_lines: list[str] = []
        val_box_count = 0
        skipped_crowd = 0
        for image_id in sorted(val_image_by_id):
            image = val_image_by_id[image_id]
            label_lines = []
            for annotation in sorted(val_annotations[image_id], key=lambda item: int(item.get("id", 0))):
                normalized = normalized_box(annotation, image)
                if normalized is None:
                    skipped_crowd += 1
                    continue
                class_index = category_to_yolo[int(annotation["category_id"])]
                x, y, width, height = normalized
                label_lines.append(f"{class_index} {x:.10f} {y:.10f} {width:.10f} {height:.10f}")
            if not label_lines:
                continue
            relative = Path(str(image["file_name"]).replace("\\", "/"))
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe val file_name: {image['file_name']!r}")
            source_image = val_images / relative
            if not source_image.is_file() and relative.parts and relative.parts[0] == val_images.name:
                relative = Path(*relative.parts[1:])
                source_image = val_images / relative
            if not source_image.is_file():
                raise FileNotFoundError(source_image)
            label_path = val_labels / relative.with_suffix(".txt")
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_text("\n".join(label_lines) + "\n", encoding="utf-8")
            val_lines.append(str(final_root / "images" / "val2017" / relative))
            val_box_count += len(label_lines)
        if not val_lines:
            raise RuntimeError("No eligible Base validation images were produced")
        (temporary / "val_base.txt").write_text("\n".join(val_lines) + "\n", encoding="utf-8")

        data_yaml = {
            "path": str(final_root),
            "train": str(final_root / "train_base.txt"),
            "val": str(final_root / "val_base.txt"),
            "nc": 48,
            "names": {index: name for index, name in enumerate(names)},
        }
        (temporary / "ovcoco_base.yaml").write_text(
            yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        layout_report = {
            "schema_version": 1,
            "status": "PASS",
            "partitions_index": str(partitions / "index.json"),
            "partitions_index_sha256": sha256_file(partitions / "index.json"),
            "base_train_images": len(train_lines),
            "base_val_images": len(val_lines),
            "base_val_boxes": val_box_count,
            "base_val_crowd_boxes_skipped": skipped_crowd,
            "category_count": len(names),
            "names": names,
            "data_yaml": str(final_root / "ovcoco_base.yaml"),
            "train_list": str(final_root / "train_base.txt"),
            "val_list": str(final_root / "val_base.txt"),
        }
        (temporary / "layout_report.json").write_text(
            json.dumps(layout_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(temporary, final_root)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    report_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(report_path, read_json(final_root / "layout_report.json"))
    print(json.dumps(read_json(report_path), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
