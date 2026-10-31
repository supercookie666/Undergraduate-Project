#!/usr/bin/env python3
"""Build equal-size, car-only YOLO datasets for Cityscapes, KITTI, Sim10K and BDD."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--city-voc", type=Path, required=True)
    parser.add_argument("--kitti-voc", type=Path, required=True)
    parser.add_argument("--sim-root", type=Path, required=True)
    parser.add_argument("--bdd-yolo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=114160)
    parser.add_argument("--train-count", type=int, default=2372)
    parser.add_argument("--val-count", type=int, default=500)
    return parser.parse_args()


def read_ids(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return [line.strip().split()[0] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def find_named_dir(root: Path, name: str) -> Path:
    candidates = [path for path in root.rglob(name) if path.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No {name} directory found below {root}")
    candidates.sort(key=lambda path: (len(path.parts), str(path)))
    return candidates[0]


def image_index(directory: Path) -> dict[str, Path]:
    result = {}
    for path in directory.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            result[path.stem] = path
    return result


def choose(ids: list[str], count: int, seed: int) -> list[str]:
    unique = sorted(set(ids))
    if len(unique) < count:
        raise ValueError(f"Requested {count} images but only {len(unique)} are available")
    rng = random.Random(seed)
    rng.shuffle(unique)
    return unique[:count]


def voc_car_boxes(xml_path: Path) -> tuple[int, int, list[tuple[float, float, float, float]]]:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"Missing image size in {xml_path}")
    width = int(float(size.findtext("width", "0")))
    height = int(float(size.findtext("height", "0")))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size in {xml_path}: {width}x{height}")
    boxes = []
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
        boxes.append(((xmin + xmax) / 2 / width, (ymin + ymax) / 2 / height, (xmax - xmin) / width, (ymax - ymin) / height))
    return width, height, boxes


def write_label(path: Path, boxes: list[tuple[float, float, float, float]]):
    text = "".join(f"0 {xc:.8f} {yc:.8f} {w:.8f} {h:.8f}\n" for xc, yc, w, h in boxes)
    path.write_text(text, encoding="utf-8")


def link_image(source: Path, destination: Path):
    destination.symlink_to(source.resolve())


def build_voc_split(domain: str, split: str, ids: list[str], image_dir: Path, annotation_dir: Path, build_root: Path, manifest):
    images = image_index(image_dir)
    out_images = build_root / domain / "images" / split
    out_labels = build_root / domain / "labels" / split
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)
    box_count = 0
    background_count = 0
    for image_id in ids:
        source = images.get(Path(image_id).stem)
        xml_path = annotation_dir / f"{Path(image_id).stem}.xml"
        if source is None:
            raise FileNotFoundError(f"Image {image_id} not found in {image_dir}")
        if not xml_path.is_file():
            raise FileNotFoundError(xml_path)
        _width, _height, boxes = voc_car_boxes(xml_path)
        link_image(source, out_images / f"{source.stem}{source.suffix.lower()}")
        write_label(out_labels / f"{source.stem}.txt", boxes)
        box_count += len(boxes)
        background_count += int(not boxes)
        manifest.append([domain, split, source.stem, str(source.resolve()), len(boxes)])
    return {"images": len(ids), "car_boxes": box_count, "background_images": background_count}


def build_bdd_val(bdd_root: Path, build_root: Path, manifest):
    source_images = bdd_root / "images" / "val"
    source_labels = bdd_root / "labels" / "val"
    out_images = build_root / "bdd" / "images" / "val"
    out_labels = build_root / "bdd" / "labels" / "val"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)
    images = sorted(path for path in source_images.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    box_count = 0
    background_count = 0
    for source in images:
        old_label = source_labels / f"{source.stem}.txt"
        boxes = []
        if old_label.is_file():
            for line in old_label.read_text(encoding="utf-8").splitlines():
                fields = line.split()
                if len(fields) >= 5 and fields[0] == "1":  # car is class 1 in the existing 8-class C2B mapping
                    boxes.append(tuple(float(value) for value in fields[1:5]))
        link_image(source, out_images / source.name)
        write_label(out_labels / f"{source.stem}.txt", boxes)
        box_count += len(boxes)
        background_count += int(not boxes)
        manifest.append(["bdd", "val", source.stem, str(source.resolve()), len(boxes)])
    return {"images": len(images), "car_boxes": box_count, "background_images": background_count}


def write_yaml(root: Path, domain: str, include_train: bool = True, data_root: Path | None = None):
    # `root` is where the YAML is written. During an atomic build it is the
    # temporary `.building` directory, while `data_root` is the final path
    # that remains valid after os.replace().
    dataset_root = data_root or root
    lines = [f"path: {dataset_root / domain}"]
    if include_train:
        lines.append("train: images/train")
    else:
        # Ultralytics requires both keys while parsing an evaluation YAML.
        # This compatibility entry is never consumed by the experiment.
        lines.append("train: images/val")
    lines.append("val: images/val")
    lines.extend(["", "names:", "  0: car", ""])
    (root / f"{domain}.yaml").write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    args.output = args.output.resolve()
    if (args.output / "summary.json").is_file():
        for domain in ("city", "kitti", "sim10k"):
            write_yaml(args.output, domain, include_train=True)
        write_yaml(args.output, "bdd", include_train=False)
        print(f"Prepared dataset already exists: {args.output}")
        return
    if args.output.exists():
        raise FileExistsError(f"Output exists but is incomplete; inspect it before retrying: {args.output}")
    build_root = args.output.with_name(args.output.name + ".building")
    if build_root.exists():
        raise FileExistsError(f"Stale build directory exists: {build_root}")
    build_root.mkdir(parents=True)

    city_images = args.city_voc / "JPEGImages"
    city_annotations = args.city_voc / "Annotations"
    city_all = read_ids(args.city_voc / "ImageSets" / "Main" / "trainval.txt")
    city_order = choose(city_all, args.train_count + args.val_count, args.seed + 1)

    kitti_images = args.kitti_voc / "JPEGImages"
    kitti_annotations = args.kitti_voc / "Annotations"
    kitti_train = choose(read_ids(args.kitti_voc / "ImageSets" / "Main" / "train.txt"), args.train_count, args.seed + 2)
    kitti_val = choose(read_ids(args.kitti_voc / "ImageSets" / "Main" / "val.txt"), args.val_count, args.seed + 3)

    sim_images = find_named_dir(args.sim_root, "JPEGImages")
    sim_annotations = find_named_dir(args.sim_root, "Annotations")
    sim_ids = sorted(set(image_index(sim_images)) & {path.stem for path in sim_annotations.glob("*.xml")})
    sim_order = choose(sim_ids, args.train_count + args.val_count, args.seed + 4)

    manifest = []
    summary = {
        "protocol": "multi-source federated domain generalization, car-only",
        "seed": args.seed,
        "train_images_per_client": args.train_count,
        "val_images_per_client": args.val_count,
        "target_used_for_training": False,
        "domains": {},
    }
    summary["domains"]["city"] = {
        "train": build_voc_split("city", "train", city_order[: args.train_count], city_images, city_annotations, build_root, manifest),
        "val": build_voc_split("city", "val", city_order[args.train_count :], city_images, city_annotations, build_root, manifest),
    }
    summary["domains"]["kitti"] = {
        "train": build_voc_split("kitti", "train", kitti_train, kitti_images, kitti_annotations, build_root, manifest),
        "val": build_voc_split("kitti", "val", kitti_val, kitti_images, kitti_annotations, build_root, manifest),
    }
    summary["domains"]["sim10k"] = {
        "train": build_voc_split("sim10k", "train", sim_order[: args.train_count], sim_images, sim_annotations, build_root, manifest),
        "val": build_voc_split("sim10k", "val", sim_order[args.train_count :], sim_images, sim_annotations, build_root, manifest),
    }
    summary["domains"]["bdd"] = {"val": build_bdd_val(args.bdd_yolo, build_root, manifest)}

    for domain in ("city", "kitti", "sim10k"):
        write_yaml(build_root, domain, include_train=True, data_root=args.output)
    write_yaml(build_root, "bdd", include_train=False, data_root=args.output)

    with (build_root / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["domain", "split", "image_id", "source_image", "car_boxes"])
        writer.writerows(manifest)
    (build_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (build_root / ".generated_by_prepare_multisource_car").write_text("1\n", encoding="utf-8")
    os.replace(build_root, args.output)
    print(json.dumps(summary, indent=2))
    print(f"Prepared dataset: {args.output}")


if __name__ == "__main__":
    main()
