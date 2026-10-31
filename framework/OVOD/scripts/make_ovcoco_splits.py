#!/usr/bin/env python3
"""Derive the standard 48-Base/17-Novel OV-COCO JSONs from COCO 2017.

The class lists are the OVR-CNN split distributed by the official Microsoft
RegionCLIP repository.  Fifteen COCO categories outside this 65-class protocol
are intentionally excluded.  Split construction uses annotation metadata only;
it never reads image pixels.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable


BASE_NAMES = (
    "person", "bicycle", "car", "motorcycle", "train", "truck", "boat",
    "bench", "bird", "horse", "sheep", "bear", "zebra", "giraffe",
    "backpack", "handbag", "suitcase", "frisbee", "skis", "kite",
    "surfboard", "bottle", "fork", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "pizza", "donut", "chair",
    "bed", "toilet", "tv", "laptop", "mouse", "remote", "microwave", "oven",
    "toaster", "refrigerator", "book", "clock", "vase", "toothbrush",
)
NOVEL_NAMES = (
    "airplane", "bus", "cat", "dog", "cow", "elephant", "umbrella", "tie",
    "snowboard", "skateboard", "cup", "knife", "cake", "couch", "keyboard",
    "sink", "scissors",
)
PROVENANCE = "https://github.com/microsoft/RegionCLIP/blob/main/detectron2/data/datasets/coco_zeroshot_categories.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instances-train", required=True, type=Path)
    parser.add_argument("--instances-val", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--compact", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--reuse-valid",
        action="store_true",
        help="reuse existing outputs only after report, input, and output SHA256 validation",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_coco(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"COCO root must be an object: {path}")
    for key in ("images", "annotations", "categories"):
        if not isinstance(payload.get(key), list):
            raise TypeError(f"COCO field {key!r} must be a list: {path}")
    return payload


def category_definition(payload: dict[str, Any]) -> tuple[dict[str, int], dict[int, str]]:
    name_to_id: dict[str, int] = {}
    id_to_name: dict[int, str] = {}
    for category in payload["categories"]:
        category_id = int(category["id"])
        name = str(category["name"])
        if name in name_to_id or category_id in id_to_name:
            raise ValueError("COCO categories contain duplicate ID/name")
        name_to_id[name] = category_id
        id_to_name[category_id] = name
    expected = set(BASE_NAMES) | set(NOVEL_NAMES)
    missing = sorted(expected - set(name_to_id))
    if missing:
        raise ValueError(f"COCO category table lacks OV-COCO names: {missing}")
    if len(BASE_NAMES) != 48 or len(NOVEL_NAMES) != 17 or len(expected) != 65:
        raise AssertionError("registered OV-COCO class lists are malformed")
    return name_to_id, id_to_name


def filtered_document(
    payload: dict[str, Any], selected_names: Iterable[str], split_by_name: dict[str, str]
) -> dict[str, Any]:
    selected = set(selected_names)
    categories = []
    selected_ids: set[int] = set()
    for source_category in payload["categories"]:
        name = str(source_category["name"])
        if name not in selected:
            continue
        category = copy.deepcopy(source_category)
        category["split"] = split_by_name[name]
        categories.append(category)
        selected_ids.add(int(category["id"]))
    if len(categories) != len(selected):
        raise ValueError("failed to resolve every requested category")

    annotations = [
        annotation
        for annotation in payload["annotations"]
        if int(annotation["category_id"]) in selected_ids
    ]
    useful_image_ids = {int(annotation["image_id"]) for annotation in annotations}
    images = [image for image in payload["images"] if int(image["id"]) in useful_image_ids]
    document = {
        key: copy.deepcopy(value)
        for key, value in payload.items()
        if key not in {"images", "annotations", "categories"}
    }
    document["images"] = images
    document["annotations"] = annotations
    document["categories"] = categories
    return document


def atomic_json(path: Path, payload: Any, compact: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite: {path}")
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(
                payload,
                handle,
                ensure_ascii=False,
                separators=(",", ":") if compact else None,
                indent=None if compact else 2,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def verify_existing(
    report_path: Path,
    train_path: Path,
    val_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if not report_path.is_file():
        raise FileNotFoundError(report_path)
    with report_path.open("r", encoding="utf-8") as handle:
        report = json.load(handle)
    if not isinstance(report, dict) or report.get("status") != "PASS":
        raise ValueError(f"existing split report is not PASS: {report_path}")
    if report.get("schema_version") != 1:
        raise ValueError(f"unsupported existing split report schema: {report.get('schema_version')!r}")
    if tuple(report.get("base_names", ())) != BASE_NAMES:
        raise ValueError("existing split report Base vocabulary differs from this protocol")
    if tuple(report.get("novel_names", ())) != NOVEL_NAMES:
        raise ValueError("existing split report Novel vocabulary differs from this protocol")

    expected_inputs = (
        ("instances_train", "instances_train_sha256", train_path),
        ("instances_val", "instances_val_sha256", val_path),
    )
    for path_key, digest_key, expected_path in expected_inputs:
        recorded_path = Path(str(report.get(path_key, ""))).resolve()
        if recorded_path != expected_path:
            raise ValueError(
                f"existing split report {path_key} mismatch: {recorded_path} != {expected_path}"
            )
        actual_digest = sha256_file(expected_path)
        if str(report.get(digest_key, "")).lower() != actual_digest:
            raise ValueError(f"existing split report {digest_key} mismatch for {expected_path}")

    expected_names = {
        f"ovd_ins_{source}_{suffix}.json"
        for source in ("train2017", "val2017")
        for suffix in ("b", "t", "all")
    }
    outputs = report.get("outputs")
    if not isinstance(outputs, dict) or set(outputs) != expected_names:
        raise ValueError("existing split report does not contain exactly the six protocol outputs")
    expected_categories = {"b": 48, "t": 17, "all": 65}
    for name in sorted(expected_names):
        record = outputs[name]
        if not isinstance(record, dict):
            raise TypeError(f"invalid output record in existing split report: {name}")
        expected_path = (output_dir / name).resolve()
        recorded_path = Path(str(record.get("path", ""))).resolve()
        if recorded_path != expected_path or not expected_path.is_file():
            raise ValueError(f"existing split output path mismatch or missing: {name}")
        actual_digest = sha256_file(expected_path)
        if str(record.get("sha256", "")).lower() != actual_digest:
            raise ValueError(f"existing split output SHA256 mismatch: {name}")
        suffix = name.removesuffix(".json").rsplit("_", 1)[-1]
        if int(record.get("categories", -1)) != expected_categories[suffix]:
            raise ValueError(f"existing split category count mismatch: {name}")
    if int(outputs["ovd_ins_train2017_b.json"].get("images", -1)) != 107_761:
        raise ValueError("existing Base-train image count differs from 107761")
    if int(outputs["ovd_ins_val2017_all.json"].get("images", -1)) != 4_836:
        raise ValueError("existing All-val image count differs from 4836")
    return report


def main() -> int:
    args = parse_args()
    train_path = args.instances_train.resolve()
    val_path = args.instances_val.resolve()
    output_dir = args.output_dir.resolve()
    report_path = args.report.resolve()
    if args.reuse_valid and report_path.exists():
        report = verify_existing(report_path, train_path, val_path, output_dir)
        reused = dict(report)
        reused["execution_status"] = "REUSED_AFTER_SHA256_VALIDATION"
        print(json.dumps(reused, ensure_ascii=False, indent=2))
        return 0
    train = load_coco(train_path)
    val = load_coco(val_path)
    train_names, _ = category_definition(train)
    val_names, _ = category_definition(val)
    if train_names != val_names:
        raise ValueError("COCO train/val category ID tables differ")

    split_by_name = {name: "seen" for name in BASE_NAMES}
    split_by_name.update({name: "unseen" for name in NOVEL_NAMES})
    definitions = {
        "b": BASE_NAMES,
        "t": NOVEL_NAMES,
        "all": BASE_NAMES + NOVEL_NAMES,
    }
    written: dict[str, Any] = {}
    for source_name, payload in (("train2017", train), ("val2017", val)):
        for suffix, names in definitions.items():
            destination = output_dir / f"ovd_ins_{source_name}_{suffix}.json"
            document = filtered_document(payload, names, split_by_name)
            atomic_json(destination, document, args.compact)
            written[destination.name] = {
                "path": str(destination),
                "sha256": sha256_file(destination),
                "images": len(document["images"]),
                "annotations": len(document["annotations"]),
                "categories": len(document["categories"]),
            }

    # These are the widely reported OVR-CNN/RegionCLIP image universes.  Hard
    # failure catches accidental COCO versions or a wrong split immediately.
    if written["ovd_ins_train2017_b.json"]["images"] != 107_761:
        raise ValueError(
            "Unexpected Base-train image count: "
            f"{written['ovd_ins_train2017_b.json']['images']} (expected 107761)"
        )
    if written["ovd_ins_val2017_all.json"]["images"] != 4_836:
        raise ValueError(
            "Unexpected All-val image count: "
            f"{written['ovd_ins_val2017_all.json']['images']} (expected 4836)"
        )

    report = {
        "schema_version": 1,
        "status": "PASS",
        "protocol": "OVR-CNN OV-COCO 48 Base / 17 Novel",
        "class_split_provenance": PROVENANCE,
        "instances_train": str(train_path),
        "instances_train_sha256": sha256_file(train_path),
        "instances_val": str(val_path),
        "instances_val_sha256": sha256_file(val_path),
        "base_names": list(BASE_NAMES),
        "novel_names": list(NOVEL_NAMES),
        "excluded_coco_names": sorted(set(train_names) - set(BASE_NAMES) - set(NOVEL_NAMES)),
        "outputs": written,
    }
    atomic_json(report_path, report, compact=False)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
