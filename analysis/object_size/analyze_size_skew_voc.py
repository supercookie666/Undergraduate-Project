#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import json
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Analyze size skew for VOC-style object detection datasets.")
    p.add_argument("--dataset-name", required=True, type=str)
    p.add_argument("--dataset-root", required=True, type=str)
    p.add_argument("--split", default="train", type=str)
    p.add_argument("--output-dir", required=True, type=str)
    p.add_argument("--size-mode", default="relative", choices=["relative", "absolute"])
    p.add_argument("--small-thr", default=0.01, type=float)
    p.add_argument("--medium-thr", default=0.05, type=float)
    p.add_argument("--dominant-min-ratio", default=0.5, type=float)
    p.add_argument("--ignore-difficult", action="store_true")
    p.add_argument("--class-map-json", default=None, type=str)
    return p.parse_args()


def read_split_ids(dataset_root: Path, split: str):
    split_file = dataset_root / "ImageSets" / "Main" / f"{split}.txt"
    if not split_file.exists():
        raise FileNotFoundError(f"Split file not found: {split_file}")
    ids = []
    with open(split_file, "r", encoding="utf-8") as f:
        for line in f:
            items = line.strip().split()
            if items:
                ids.append(items[0])
    return ids, split_file


def load_class_map(path):
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_text(node, tag, default=None):
    child = node.find(tag)
    if child is None or child.text is None:
        return default
    return child.text.strip()


def safe_int(x, default=None):
    try:
        return int(float(x))
    except Exception:
        return default


def norm_class_name(name, class_map):
    if name is None:
        return None
    name = name.strip()
    if class_map is None:
        return name
    return class_map.get(name, name)


def get_size_bucket(area_value, small_thr, medium_thr):
    if area_value < small_thr:
        return "small"
    if area_value < medium_thr:
        return "medium"
    return "large"


def parse_voc_xml(xml_path: Path, size_mode: str, small_thr: float, medium_thr: float, ignore_difficult: bool, class_map):
    root = ET.parse(xml_path).getroot()
    filename = get_text(root, "filename", xml_path.stem)
    size_node = root.find("size")
    if size_node is None:
        raise ValueError(f"Missing <size> in {xml_path}")
    width = safe_int(get_text(size_node, "width"))
    height = safe_int(get_text(size_node, "height"))
    if width is None or height is None or width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size in {xml_path}")
    image_area = width * height
    objects = []
    for obj in root.findall("object"):
        difficult = safe_int(get_text(obj, "difficult", "0"), 0)
        if ignore_difficult and difficult == 1:
            continue
        class_name = norm_class_name(get_text(obj, "name"), class_map)
        bbox = obj.find("bndbox")
        if bbox is None:
            continue
        xmin = safe_int(get_text(bbox, "xmin"))
        ymin = safe_int(get_text(bbox, "ymin"))
        xmax = safe_int(get_text(bbox, "xmax"))
        ymax = safe_int(get_text(bbox, "ymax"))
        if None in [xmin, ymin, xmax, ymax]:
            continue
        bw = max(0, xmax - xmin)
        bh = max(0, ymax - ymin)
        bbox_area = bw * bh
        if bbox_area <= 0:
            continue
        area_value = bbox_area / image_area if size_mode == "relative" else bbox_area
        size_bucket = get_size_bucket(area_value, small_thr, medium_thr)
        objects.append({
            "class_name": class_name,
            "xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax,
            "bbox_width": bw, "bbox_height": bh, "bbox_area": bbox_area,
            "image_width": width, "image_height": height, "image_area": image_area,
            "area_value": area_value, "size_bucket": size_bucket,
            "difficult": difficult, "filename": filename
        })
    return {"filename": filename, "width": width, "height": height, "image_area": image_area, "objects": objects}


def compute_dominant_size(counts, dominant_min_ratio):
    total = sum(counts.values())
    if total == 0:
        return "no_object"
    ranked = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    top_name, top_count = ranked[0]
    if top_count / total < dominant_min_ratio:
        return "mixed"
    if len(ranked) > 1 and ranked[1][1] == top_count:
        return "mixed"
    return top_name


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def plot_hist(series, title, xlabel, out_path, bins=30, logy=False):
    plt.figure(figsize=(8, 5))
    plt.hist(series, bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("count")
    if logy:
        plt.yscale("log")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_bar(labels, values, title, xlabel, ylabel, out_path, rotation=0):
    plt.figure(figsize=(8, 5))
    plt.bar(labels, values)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=rotation, ha="right" if rotation else "center")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_stacked_bar(df, title, out_path):
    if df.empty:
        return
    plot_df = df.sort_values("total_objects", ascending=False).copy()
    classes = plot_df["class_name"].tolist()
    svals = plot_df["small_ratio"].tolist()
    mvals = plot_df["medium_ratio"].tolist()
    lvals = plot_df["large_ratio"].tolist()
    plt.figure(figsize=(max(10, len(classes) * 0.6), 6))
    plt.bar(classes, svals, label="small")
    plt.bar(classes, mvals, bottom=svals, label="medium")
    bottoms = [a + b for a, b in zip(svals, mvals)]
    plt.bar(classes, lvals, bottom=bottoms, label="large")
    plt.title(title)
    plt.xlabel("class")
    plt.ylabel("ratio")
    plt.xticks(rotation=45, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def main():
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)
    class_map = load_class_map(args.class_map_json)

    ids, split_file = read_split_ids(dataset_root, args.split)
    ann_dir = dataset_root / "Annotations"
    if not ann_dir.exists():
        raise FileNotFoundError(f"Annotations dir not found: {ann_dir}")

    image_rows = []
    object_rows = []
    missing_xml = []
    parse_errors = []

    for idx, image_id in enumerate(ids, start=1):
        xml_path = ann_dir / f"{image_id}.xml"
        if not xml_path.exists():
            missing_xml.append(image_id)
            continue
        try:
            parsed = parse_voc_xml(
                xml_path, args.size_mode, args.small_thr, args.medium_thr,
                args.ignore_difficult, class_map
            )
        except Exception as e:
            parse_errors.append({"image_id": image_id, "error": str(e)})
            continue

        size_counts = Counter(o["size_bucket"] for o in parsed["objects"])
        class_counts = Counter(o["class_name"] for o in parsed["objects"])
        num_objects = len(parsed["objects"])
        small_count = size_counts.get("small", 0)
        medium_count = size_counts.get("medium", 0)
        large_count = size_counts.get("large", 0)

        image_rows.append({
            "dataset_name": args.dataset_name,
            "split": args.split,
            "image_id": image_id,
            "filename": parsed["filename"],
            "image_width": parsed["width"],
            "image_height": parsed["height"],
            "image_area": parsed["image_area"],
            "num_objects": num_objects,
            "small_count": small_count,
            "medium_count": medium_count,
            "large_count": large_count,
            "small_ratio": small_count / num_objects if num_objects else 0.0,
            "medium_ratio": medium_count / num_objects if num_objects else 0.0,
            "large_ratio": large_count / num_objects if num_objects else 0.0,
            "dominant_size": compute_dominant_size(
                {"small": small_count, "medium": medium_count, "large": large_count},
                args.dominant_min_ratio,
            ),
            "num_classes_in_image": len(class_counts),
            "class_count_json": json.dumps(class_counts, ensure_ascii=False),
        })

        for obj_idx, obj in enumerate(parsed["objects"]):
            row = {
                "dataset_name": args.dataset_name,
                "split": args.split,
                "image_id": image_id,
                "filename": parsed["filename"],
                "object_index": obj_idx,
            }
            row.update(obj)
            object_rows.append(row)

        if idx % 1000 == 0:
            print(f"[{args.dataset_name}] processed {idx}/{len(ids)} images ...")

    image_df = pd.DataFrame(image_rows)
    object_df = pd.DataFrame(object_rows)

    if image_df.empty:
        raise RuntimeError("No valid images parsed. Check dataset root / split / XML files.")

    image_df.to_csv(output_dir / "image_summary.csv", index=False, encoding="utf-8-sig")
    object_df.to_csv(output_dir / "object_summary.csv", index=False, encoding="utf-8-sig")

    total_objects = int(len(object_df))
    size_counts = object_df["size_bucket"].value_counts().to_dict() if total_objects else {}
    dominant_counts = image_df["dominant_size"].value_counts().to_dict()

    dataset_summary = {
        "dataset_name": args.dataset_name,
        "dataset_root": str(dataset_root),
        "split": args.split,
        "split_file": str(split_file),
        "size_mode": args.size_mode,
        "small_threshold": args.small_thr,
        "medium_threshold": args.medium_thr,
        "dominant_min_ratio": args.dominant_min_ratio,
        "num_requested_images": len(ids),
        "num_valid_images": int(len(image_df)),
        "num_missing_xml": int(len(missing_xml)),
        "num_parse_errors": int(len(parse_errors)),
        "num_total_objects": total_objects,
        "avg_objects_per_image": float(image_df["num_objects"].mean()),
        "median_objects_per_image": float(image_df["num_objects"].median()),
        "small_object_ratio": float(size_counts.get("small", 0) / total_objects) if total_objects else 0.0,
        "medium_object_ratio": float(size_counts.get("medium", 0) / total_objects) if total_objects else 0.0,
        "large_object_ratio": float(size_counts.get("large", 0) / total_objects) if total_objects else 0.0,
        "dominant_size_distribution": dominant_counts,
        "missing_xml_examples": missing_xml[:20],
        "parse_error_examples": parse_errors[:20],
    }
    with open(output_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(dataset_summary, f, indent=2, ensure_ascii=False)

    class_rows = []
    if not object_df.empty:
        for class_name, cdf in object_df.groupby("class_name"):
            total = len(cdf)
            counts = cdf["size_bucket"].value_counts().to_dict()
            class_rows.append({
                "class_name": class_name,
                "total_objects": total,
                "small_count": counts.get("small", 0),
                "medium_count": counts.get("medium", 0),
                "large_count": counts.get("large", 0),
                "small_ratio": counts.get("small", 0) / total if total else 0.0,
                "medium_ratio": counts.get("medium", 0) / total if total else 0.0,
                "large_ratio": counts.get("large", 0) / total if total else 0.0,
                "mean_bbox_area": cdf["bbox_area"].mean(),
                "mean_relative_area": (cdf["bbox_area"] / cdf["image_area"]).mean(),
            })
    class_df = pd.DataFrame(class_rows)
    if not class_df.empty:
        class_df = class_df.sort_values("total_objects", ascending=False)
    class_df.to_csv(output_dir / "class_summary.csv", index=False, encoding="utf-8-sig")

    plot_hist(image_df["num_objects"], f"{args.dataset_name} - object count per image ({args.split})",
              "object count per image", output_dir / "plot_object_count_per_image_hist.png", bins=30)
    plot_bar(["small","medium","large"],
             [dataset_summary["small_object_ratio"], dataset_summary["medium_object_ratio"], dataset_summary["large_object_ratio"]],
             f"{args.dataset_name} - object size ratio ({args.split})",
             "size bucket", "ratio", output_dir / "plot_size_ratio_bar.png")
    plot_bar(["small","medium","large","mixed","no_object"],
             [dominant_counts.get(k, 0) for k in ["small","medium","large","mixed","no_object"]],
             f"{args.dataset_name} - image-level dominant size ({args.split})",
             "dominant size", "image count", output_dir / "plot_image_level_dominant_size_bar.png")
    plot_stacked_bar(class_df, f"{args.dataset_name} - per-class object size distribution ({args.split})",
                     output_dir / "plot_per_class_size_distribution_stacked.png")
    if not object_df.empty:
        plot_hist(object_df["bbox_area"], f"{args.dataset_name} - bbox area histogram ({args.split})",
                  "bbox area (pixels)", output_dir / "plot_bbox_area_hist_log.png", bins=50, logy=True)

    print("\n=== DONE ===")
    print(f"dataset_name: {args.dataset_name}")
    print(f"dataset_root: {dataset_root}")
    print(f"split: {args.split}")
    print(f"valid_images: {len(image_df)}")
    print(f"total_objects: {total_objects}")
    print(f"output_dir: {output_dir}")


if __name__ == "__main__":
    main()
