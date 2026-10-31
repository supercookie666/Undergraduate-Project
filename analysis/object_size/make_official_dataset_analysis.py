#!/usr/bin/env python3
"""
make_official_dataset_analysis.py

Purpose:
- BDD100K / Cityscapes: use COCO official S/M/L by bbox pixel area.
  Small: area < 32^2
  Medium: 32^2 <= area < 96^2
  Large: area >= 96^2

- KITTI: use official Easy/Moderate/Hard difficulty from original label_2 txt:
  Easy: height >= 40, occlusion == 0, truncation <= 0.15
  Moderate: height >= 25, occlusion <= 1, truncation <= 0.30
  Hard: height >= 25, occlusion <= 2, truncation <= 0.50
  Else: ignored

Run on TWCC after you have:
1) BDD/City object_summary.csv and image_summary.csv
2) KITTI raw label_2 txt extracted from data_object_label_2.zip
"""
import argparse
from pathlib import Path
from collections import Counter, defaultdict
import pandas as pd

def coco_bucket(area):
    if area < 32**2:
        return "small"
    if area < 96**2:
        return "medium"
    return "large"

def kitti_difficulty(bbox_height, occlusion, truncation):
    if bbox_height >= 40 and occlusion == 0 and truncation <= 0.15:
        return "easy"
    if bbox_height >= 25 and occlusion <= 1 and truncation <= 0.30:
        return "moderate"
    if bbox_height >= 25 and occlusion <= 2 and truncation <= 0.50:
        return "hard"
    return "ignored"

def analyze_coco_style(name, object_csv, image_csv, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    obj = pd.read_csv(object_csv)
    img = pd.read_csv(image_csv)

    if "bbox_area" not in obj.columns:
        obj["bbox_area"] = obj["bbox_width"] * obj["bbox_height"]

    obj["official_size"] = obj["bbox_area"].apply(coco_bucket)
    obj.to_csv(out_dir / f"{name}_official_coco_object_summary.csv", index=False)

    class_sum = obj.groupby("class_name").agg(
        total_objects=("official_size","count"),
        small_count=("official_size", lambda x: (x=="small").sum()),
        medium_count=("official_size", lambda x: (x=="medium").sum()),
        large_count=("official_size", lambda x: (x=="large").sum()),
    ).reset_index()
    for c in ["small","medium","large"]:
        class_sum[f"{c}_ratio"] = class_sum[f"{c}_count"] / class_sum["total_objects"]
    class_sum.to_csv(out_dir / f"{name}_official_coco_class_summary.csv", index=False)

    per_img = obj.pivot_table(index="image_id", columns="official_size", values="bbox_area", aggfunc="count", fill_value=0)
    for c in ["small","medium","large"]:
        if c not in per_img.columns:
            per_img[c] = 0
    per_img = per_img[["small","medium","large"]]

    if "image_id" in img.columns:
        all_ids = img["image_id"]
    else:
        all_ids = img.iloc[:,0]
    per_img = per_img.reindex(all_ids, fill_value=0)

    def dominant(row):
        total = row[["small","medium","large"]].sum()
        if total == 0:
            return "no_object"
        ratios = row[["small","medium","large"]] / total
        mx = ratios.max()
        if mx >= 0.5 and (ratios == mx).sum() == 1:
            return ratios.idxmax()
        return "mixed"

    per_img["dominant_size"] = per_img.apply(dominant, axis=1)
    per_img["num_objects"] = per_img[["small","medium","large"]].sum(axis=1)
    per_img.reset_index(names="image_id").to_csv(out_dir / f"{name}_official_coco_image_summary.csv", index=False)

def analyze_kitti(label_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    label_dir = Path(label_dir)

    rows = []
    image_rows = []
    mapping = {
        "Car": "car",
        "Van": "car",
        "Pedestrian": "person",
        "Person_sitting": "person",
        "Cyclist": "rider",
        "Truck": "truck",
        "Tram": "train",
    }

    for txt in sorted(label_dir.glob("*.txt")):
        image_id = txt.stem
        counts = Counter()
        for line in txt.read_text().splitlines():
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) < 8:
                continue
            raw_cls = parts[0]
            if raw_cls == "DontCare" or raw_cls not in mapping:
                continue
            trunc = float(parts[1])
            occ = int(float(parts[2]))
            left, top, right, bottom = map(float, parts[4:8])
            bbox_h = max(0.0, bottom - top)
            diff = kitti_difficulty(bbox_h, occ, trunc)
            mapped = mapping[raw_cls]
            rows.append({
                "image_id": image_id,
                "raw_class": raw_cls,
                "mapped_class": mapped,
                "truncation": trunc,
                "occlusion": occ,
                "bbox_height": bbox_h,
                "difficulty": diff,
            })
            counts[diff] += 1
        total = sum(counts.values())
        if total == 0:
            dom = "no_object"
        else:
            ratios = {k: counts[k] / total for k in ["easy","moderate","hard","ignored"]}
            mx = max(ratios.values())
            dom = max(ratios, key=ratios.get) if mx >= 0.5 and list(ratios.values()).count(mx) == 1 else "mixed"
        image_rows.append({
            "image_id": image_id,
            "num_objects": total,
            "easy_count": counts["easy"],
            "moderate_count": counts["moderate"],
            "hard_count": counts["hard"],
            "ignored_count": counts["ignored"],
            "dominant_difficulty": dom,
        })

    obj = pd.DataFrame(rows)
    img = pd.DataFrame(image_rows)
    obj.to_csv(out_dir / "kitti_official_object_difficulty_summary.csv", index=False)
    img.to_csv(out_dir / "kitti_official_image_difficulty_summary.csv", index=False)

    cls = obj.groupby("mapped_class").agg(
        total_objects=("difficulty","count"),
        easy_count=("difficulty", lambda x: (x=="easy").sum()),
        moderate_count=("difficulty", lambda x: (x=="moderate").sum()),
        hard_count=("difficulty", lambda x: (x=="hard").sum()),
        ignored_count=("difficulty", lambda x: (x=="ignored").sum()),
    ).reset_index()
    for c in ["easy","moderate","hard","ignored"]:
        cls[f"{c}_ratio"] = cls[f"{c}_count"] / cls["total_objects"]
    cls.to_csv(out_dir / "kitti_official_5class_difficulty_summary.csv", index=False)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bdd-object-csv", required=True)
    p.add_argument("--bdd-image-csv", required=True)
    p.add_argument("--city-object-csv", required=True)
    p.add_argument("--city-image-csv", required=True)
    p.add_argument("--kitti-label-dir", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    out = Path(args.out_dir)
    analyze_coco_style("bdd100k", args.bdd_object_csv, args.bdd_image_csv, out / "bdd100k_official_coco")
    analyze_coco_style("cityscapes", args.city_object_csv, args.city_image_csv, out / "cityscapes_official_coco")
    analyze_kitti(args.kitti_label_dir, out / "kitti_official_difficulty")
    print("Done:", out)
