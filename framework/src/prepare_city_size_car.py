#!/usr/bin/env python3
"""Build Cityscapes size-skew 3-client car-only datasets for YOLOE FL."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BUCKETS = ("small", "medium", "large")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--city-voc", type=Path, required=True)
    parser.add_argument("--bdd-yolo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=114160)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    return parser.parse_args()


def read_ids(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return [line.strip().split()[0] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def image_index(directory: Path):
    result = {}
    for path in directory.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            result[path.stem] = path
    return result


def voc_car_boxes(xml_path: Path):
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"Missing image size in {xml_path}")
    width = int(float(size.findtext("width", "0")))
    height = int(float(size.findtext("height", "0")))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size in {xml_path}: {width}x{height}")
    boxes = []
    counts = Counter()
    for obj in root.findall("object"):
        if (obj.findtext("name") or "").strip().lower() != "car":
            continue
        box = obj.find("bndbox")
        if box is None:
            continue
        xmin = max(0.0, min(float(box.findtext("xmin", "0")), width - 1.0))
        ymin = max(0.0, min(float(box.findtext("ymin", "0")), height - 1.0))
        xmax = max(0.0, min(float(box.findtext("xmax", "0")), float(width)))
        ymax = max(0.0, min(float(box.findtext("ymax", "0")), float(height)))
        if xmax <= xmin or ymax <= ymin:
            continue
        bw = xmax - xmin
        bh = ymax - ymin
        area = bw * bh
        if area < 32**2:
            bucket = "small"
        elif area < 96**2:
            bucket = "medium"
        else:
            bucket = "large"
        counts[bucket] += 1
        boxes.append(((xmin + xmax) / 2 / width, (ymin + ymax) / 2 / height, bw / width, bh / height, bucket))
    return width, height, boxes, counts


def dominant_bucket(counts: Counter):
    total = sum(counts.values())
    if total <= 0:
        return "no_object"
    if counts["small"] / total >= 0.30:
        return "small"
    return "medium" if counts["medium"] >= counts["large"] else "large"


def write_label(path: Path, boxes):
    text = "".join(f"0 {xc:.8f} {yc:.8f} {w:.8f} {h:.8f}\n" for xc, yc, w, h, _bucket in boxes)
    path.write_text(text, encoding="utf-8")


def link_image(source: Path, destination: Path):
    destination.symlink_to(source.resolve())


def write_yaml(root: Path, domain: str, data_root: Path | None = None, include_train=True):
    dataset_root = data_root or root
    lines = [f"path: {dataset_root / domain}"]
    lines.append("train: images/train" if include_train else "train: images/val")
    lines.append("val: images/val")
    lines.extend(["", "names:", "  0: car", ""])
    (root / f"{domain}.yaml").write_text("\n".join(lines), encoding="utf-8")


def copy_split(domain: str, split: str, items, images, annotations, build_root: Path, manifest):
    out_images = build_root / domain / "images" / split
    out_labels = build_root / domain / "labels" / split
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)
    object_counts = Counter()
    background = 0
    for item in items:
        image_id = item["image_id"]
        source = images[Path(image_id).stem]
        _w, _h, boxes, _counts = voc_car_boxes(annotations / f"{Path(image_id).stem}.xml")
        link_image(source, out_images / f"{source.stem}{source.suffix.lower()}")
        write_label(out_labels / f"{source.stem}.txt", boxes)
        for _xc, _yc, _bw, _bh, bucket in boxes:
            object_counts[bucket] += 1
        background += int(not boxes)
        manifest.append(
            {
                "domain": domain,
                "split": split,
                "image_id": source.stem,
                "source_image": str(source.resolve()),
                "dominant": item["dominant"],
                "small_count": item["counts"]["small"],
                "medium_count": item["counts"]["medium"],
                "large_count": item["counts"]["large"],
                "car_boxes": len(boxes),
            }
        )
    total_objects = sum(object_counts.values())
    return {
        "images": len(items),
        "car_boxes": int(total_objects),
        "background_images": int(background),
        "object_size_counts": {bucket: int(object_counts[bucket]) for bucket in BUCKETS},
        "object_size_ratio": {
            bucket: (float(object_counts[bucket]) / total_objects if total_objects else 0.0)
            for bucket in BUCKETS
        },
    }


def build_bdd_val(bdd_root: Path, build_root: Path, manifest):
    source_images = bdd_root / "images" / "val"
    source_labels = bdd_root / "labels" / "val"
    out_images = build_root / "bdd" / "images" / "val"
    out_labels = build_root / "bdd" / "labels" / "val"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)
    images = sorted(path for path in source_images.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    box_count = 0
    background = 0
    for source in images:
        old_label = source_labels / f"{source.stem}.txt"
        boxes = []
        if old_label.is_file():
            for line in old_label.read_text(encoding="utf-8").splitlines():
                fields = line.split()
                if len(fields) >= 5 and fields[0] == "1":
                    boxes.append(tuple(float(value) for value in fields[1:5]))
        link_image(source, out_images / source.name)
        text = "".join(f"0 {xc:.8f} {yc:.8f} {w:.8f} {h:.8f}\n" for xc, yc, w, h in boxes)
        (out_labels / f"{source.stem}.txt").write_text(text, encoding="utf-8")
        box_count += len(boxes)
        background += int(not boxes)
        manifest.append(
            {
                "domain": "bdd",
                "split": "val",
                "image_id": source.stem,
                "source_image": str(source.resolve()),
                "dominant": "",
                "small_count": "",
                "medium_count": "",
                "large_count": "",
                "car_boxes": len(boxes),
            }
        )
    return {"images": len(images), "car_boxes": box_count, "background_images": background}


def main():
    args = parse_args()
    args.output = args.output.resolve()
    if (args.output / "summary.json").is_file():
        for domain in ("city_small", "city_medium", "city_large"):
            write_yaml(args.output, domain, include_train=True)
        write_yaml(args.output, "bdd", include_train=False)
        print(f"Prepared dataset already exists: {args.output}")
        return
    if args.output.exists():
        raise FileExistsError(f"Output exists but is incomplete; inspect before retrying: {args.output}")
    build_root = args.output.with_name(args.output.name + ".building")
    if build_root.exists():
        raise FileExistsError(f"Stale build directory exists: {build_root}")
    build_root.mkdir(parents=True)

    image_dir = args.city_voc / "JPEGImages"
    annotation_dir = args.city_voc / "Annotations"
    images = image_index(image_dir)
    ids = read_ids(args.city_voc / "ImageSets" / "Main" / "trainval.txt")

    items_by_bucket = {bucket: [] for bucket in BUCKETS}
    items_by_bucket["no_object"] = []
    for image_id in sorted(set(ids)):
        stem = Path(image_id).stem
        if stem not in images:
            raise FileNotFoundError(f"Image {stem} not found in {image_dir}")
        xml_path = annotation_dir / f"{stem}.xml"
        if not xml_path.is_file():
            raise FileNotFoundError(xml_path)
        _w, _h, boxes, counts = voc_car_boxes(xml_path)
        dominant = dominant_bucket(counts)
        items_by_bucket[dominant].append({"image_id": stem, "dominant": dominant, "counts": counts})

    rng = random.Random(args.seed)
    manifest = []
    summary = {
        "protocol": "cityscapes size-skew federated YOLOE car-only",
        "seed": args.seed,
        "dominant_rule": "COCO size buckets; small dominant if small_ratio >= 0.30, else argmax(medium, large)",
        "target_used_for_training": False,
        "domains": {},
    }

    bucket_to_domain = {
        "small": "city_small",
        "medium": "city_medium",
        "large": "city_large",
    }
    for bucket, domain in bucket_to_domain.items():
        items = list(items_by_bucket[bucket])
        rng.shuffle(items)
        val_count = max(1, int(round(len(items) * float(args.val_ratio)))) if len(items) > 1 else 0
        val_items = items[:val_count]
        train_items = items[val_count:]
        summary["domains"][domain] = {
            "bucket": bucket,
            "train": copy_split(domain, "train", train_items, images, annotation_dir, build_root, manifest),
            "val": copy_split(domain, "val", val_items, images, annotation_dir, build_root, manifest),
        }

    summary["domains"]["bdd"] = {"val": build_bdd_val(args.bdd_yolo, build_root, manifest)}

    for domain in bucket_to_domain.values():
        write_yaml(build_root, domain, include_train=True, data_root=args.output)
    write_yaml(build_root, "bdd", include_train=False, data_root=args.output)

    fieldnames = [
        "domain",
        "split",
        "image_id",
        "source_image",
        "dominant",
        "small_count",
        "medium_count",
        "large_count",
        "car_boxes",
    ]
    with (build_root / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest)
    (build_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (build_root / ".generated_by_prepare_city_size_car").write_text("1\n", encoding="utf-8")
    os.replace(build_root, args.output)
    print(json.dumps(summary, indent=2))
    print(f"Prepared dataset: {args.output}")


if __name__ == "__main__":
    main()
