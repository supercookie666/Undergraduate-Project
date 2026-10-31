#!/usr/bin/env python3
"""Prepare Cityscapes-to-BDD YOLOv9 federated splits.

The generated dataset uses symlinks for images and plain YOLO txt labels, so the
large image files stay in /work and are not duplicated.
"""
from __future__ import annotations
import os as _research_os  # Publication: configurable private paths.

import argparse
import csv
import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

CLASSES = ["person", "car", "truck", "rider", "motorcycle", "bicycle", "bus", "train"]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--city-root", default=_research_os.path.expandvars('${WORK_ROOT}/Cityscapes_dataset/Cityscapes_dataset/VOC2007'))
    p.add_argument("--city-images", default=_research_os.path.expandvars('${WORK_ROOT}/Cityscapes_dataset/Cityscapes_dataset/images'))
    p.add_argument("--city-split", default="trainval")
    p.add_argument("--bdd-root", default=_research_os.path.expandvars('${WORK_ROOT}/bdd100k/bdd100k'))
    p.add_argument("--bdd-split", default="val")
    p.add_argument("--out-root", default=_research_os.path.expandvars('${WORK_ROOT}/c2b_yolov9_feddata'))
    p.add_argument("--repo-root", default=_research_os.path.expandvars('${YOLOV9_REPO}'))
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def bbox_to_yolo(box: tuple[float, float, float, float], width: float, height: float) -> tuple[float, float, float, float]:
    xmin, ymin, xmax, ymax = box
    xmin = max(0.0, min(xmin, width))
    xmax = max(0.0, min(xmax, width))
    ymin = max(0.0, min(ymin, height))
    ymax = max(0.0, min(ymax, height))
    bw = max(0.0, xmax - xmin)
    bh = max(0.0, ymax - ymin)
    cx = xmin + bw / 2.0
    cy = ymin + bh / 2.0
    return cx / width, cy / height, bw / width, bh / height


def parse_voc(xml_path: Path) -> tuple[int, int, list[tuple[str, tuple[float, float, float, float]]]]:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    width = int(float(size.findtext("width")))
    height = int(float(size.findtext("height")))
    objects = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        if name not in CLASS_TO_ID:
            continue
        box = obj.find("bndbox")
        xmin = float(box.findtext("xmin"))
        ymin = float(box.findtext("ymin"))
        xmax = float(box.findtext("xmax"))
        ymax = float(box.findtext("ymax"))
        if xmax <= xmin or ymax <= ymin:
            continue
        objects.append((name, (xmin, ymin, xmax, ymax)))
    return width, height, objects


def dominant_from_objects(objects: list[tuple[str, tuple[float, float, float, float]]]) -> tuple[str, Counter]:
    counts = Counter()
    for _, (xmin, ymin, xmax, ymax) in objects:
        area = max(0.0, xmax - xmin) * max(0.0, ymax - ymin)
        if area < 32 * 32:
            counts["small"] += 1
        elif area < 96 * 96:
            counts["medium"] += 1
        else:
            counts["large"] += 1

    total = counts["small"] + counts["medium"] + counts["large"]
    if total == 0:
        return "no_object", counts
    if counts["small"] / total >= 0.30:
        return "small", counts
    if counts["medium"] / total >= counts["large"] / total:
        return "medium", counts
    return "large", counts


def yolo_lines(width: int, height: int, objects: list[tuple[str, tuple[float, float, float, float]]]) -> list[str]:
    lines = []
    for name, box in objects:
        x, y, w, h = bbox_to_yolo(box, width, height)
        if w <= 0 or h <= 0:
            continue
        lines.append(f"{CLASS_TO_ID[name]} {x:.8f} {y:.8f} {w:.8f} {h:.8f}")
    return lines


def safe_link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src)


def write_label(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def build_city_records(city_root: Path, city_images: Path, split: str) -> list[dict]:
    ids = read_ids(city_root / "ImageSets" / "Main" / f"{split}.txt")
    records = []
    for image_id in ids:
        xml_path = city_root / "Annotations" / f"{image_id}.xml"
        img_path = city_images / f"{image_id}.png"
        if not img_path.exists():
            img_path = city_root / "JPEGImages" / f"{image_id}.png"
        width, height, objects = parse_voc(xml_path)
        dominant, size_counts = dominant_from_objects(objects)
        records.append(
            {
                "image_id": image_id,
                "image_path": img_path,
                "width": width,
                "height": height,
                "objects": objects,
                "dominant": dominant,
                "small_count": size_counts["small"],
                "medium_count": size_counts["medium"],
                "large_count": size_counts["large"],
            }
        )
    return records


def build_bdd_records(bdd_root: Path, split: str) -> list[dict]:
    ids = read_ids(bdd_root / "ImageSets" / "Main" / f"{split}.txt")
    records = []
    for image_id in ids:
        xml_path = bdd_root / "Annotations" / f"{image_id}.xml"
        img_path = bdd_root / "JPEGImages" / f"{image_id}.jpg"
        if not xml_path.exists() or not img_path.exists():
            continue
        width, height, objects = parse_voc(xml_path)
        dominant, size_counts = dominant_from_objects(objects)
        records.append(
            {
                "image_id": image_id,
                "image_path": img_path,
                "width": width,
                "height": height,
                "objects": objects,
                "dominant": dominant,
                "small_count": size_counts["small"],
                "medium_count": size_counts["medium"],
                "large_count": size_counts["large"],
            }
        )
    return records


def split_random(records: list[dict], seed: int) -> list[list[dict]]:
    rng = random.Random(seed)
    items = list(records)
    rng.shuffle(items)
    return [items[i::3] for i in range(3)]


def split_size(records: list[dict], seed: int) -> list[list[dict]]:
    rng = random.Random(seed)
    buckets = {key: [] for key in ["small", "medium", "large"]}
    overflow = []
    for rec in records:
        if rec["dominant"] in buckets:
            buckets[rec["dominant"]].append(rec)
        else:
            overflow.append(rec)
    for vals in buckets.values():
        rng.shuffle(vals)
    rng.shuffle(overflow)
    clients = [buckets["small"], buckets["medium"], buckets["large"]]
    for i, rec in enumerate(overflow):
        clients[i % 3].append(rec)
    return clients


def split_balanced(records: list[dict], seed: int) -> list[list[dict]]:
    rng = random.Random(seed)
    grouped = defaultdict(list)
    for rec in records:
        grouped[rec["dominant"]].append(rec)
    clients = [[], [], []]
    for key in sorted(grouped):
        vals = grouped[key]
        rng.shuffle(vals)
        for i, rec in enumerate(vals):
            clients[i % 3].append(rec)
    for vals in clients:
        rng.shuffle(vals)
    return clients


def materialize_subset(records: list[dict], img_dir: Path, label_dir: Path, suffix: str) -> None:
    for rec in records:
        safe_link(rec["image_path"], img_dir / f"{rec['image_id']}{suffix}")
        write_label(label_dir / f"{rec['image_id']}.txt", yolo_lines(rec["width"], rec["height"], rec["objects"]))


def write_yaml(path: Path, train_path: Path, val_path: Path) -> None:
    names = "[" + ", ".join(repr(c) for c in CLASSES) + "]"
    path.write_text(
        f"train: {train_path}\n"
        f"val: {val_path}\n"
        f"nc: {len(CLASSES)}\n"
        f"names: {names}\n"
    )


def summarize(clients: list[list[dict]]) -> dict:
    out = {}
    for i, records in enumerate(clients):
        dom = Counter(r["dominant"] for r in records)
        objs = Counter()
        for rec in records:
            objs.update(name for name, _ in rec["objects"])
        out[f"client{i}"] = {
            "images": len(records),
            "dominant": dict(sorted(dom.items())),
            "objects": dict(sorted(objs.items())),
        }
    return out


def write_manifest(path: Path, experiment: str, clients: list[list[dict]]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "client", "image_id", "dominant", "small_count", "medium_count", "large_count", "num_objects", "image_path"])
        for client_idx, records in enumerate(clients):
            for rec in records:
                w.writerow(
                    [
                        experiment,
                        client_idx,
                        rec["image_id"],
                        rec["dominant"],
                        rec["small_count"],
                        rec["medium_count"],
                        rec["large_count"],
                        len(rec["objects"]),
                        rec["image_path"],
                    ]
                )


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_root)
    repo_root = Path(args.repo_root)
    data_dir = repo_root / "data"
    if out_root.exists() and args.overwrite:
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    city_records = build_city_records(Path(args.city_root), Path(args.city_images), args.city_split)
    bdd_records = build_bdd_records(Path(args.bdd_root), args.bdd_split)

    bdd_img = out_root / "bdd_target" / args.bdd_split / "images"
    bdd_lab = out_root / "bdd_target" / args.bdd_split / "labels"
    materialize_subset(bdd_records, bdd_img, bdd_lab, ".jpg")

    experiments = {
        "random": split_random(city_records, args.seed),
        "size": split_size(city_records, args.seed),
        "balanced": split_balanced(city_records, args.seed),
    }
    full_summary = {
        "classes": CLASSES,
        "city_split": args.city_split,
        "bdd_split": args.bdd_split,
        "city_images": len(city_records),
        "bdd_val_images": len(bdd_records),
        "dominant_rule": "small if small_ratio>=0.30, else argmax(medium,large); bbox area thresholds 32^2 and 96^2 pixels",
        "experiments": {},
    }

    for exp, clients in experiments.items():
        exp_root = out_root / exp
        for client_idx, records in enumerate(clients):
            img_dir = exp_root / f"client{client_idx}" / "images"
            lab_dir = exp_root / f"client{client_idx}" / "labels"
            materialize_subset(records, img_dir, lab_dir, ".png")
            write_yaml(data_dir / f"c2b_{exp}_client{client_idx}.yaml", img_dir, bdd_img)
        write_yaml(data_dir / f"c2b_{exp}_val.yaml", bdd_img, bdd_img)
        write_manifest(out_root / f"{exp}_manifest.csv", exp, clients)
        full_summary["experiments"][exp] = summarize(clients)

    (out_root / "summary.json").write_text(json.dumps(full_summary, indent=2, ensure_ascii=False))
    print(json.dumps(full_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
