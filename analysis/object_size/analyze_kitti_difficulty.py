#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path
from collections import Counter, defaultdict

def get_difficulty(bbox_height, occlusion, truncation):
    """
    KITTI official-ish difficulty rule:
    Easy:     height >= 40, occlusion == 0, truncation <= 0.15
    Moderate: height >= 25, occlusion <= 1, truncation <= 0.30
    Hard:     height >= 25, occlusion <= 2, truncation <= 0.50
    Otherwise: ignored / dontcare-level for difficulty eval
    """
    if bbox_height >= 40 and occlusion == 0 and truncation <= 0.15:
        return "easy"
    if bbox_height >= 25 and occlusion <= 1 and truncation <= 0.30:
        return "moderate"
    if bbox_height >= 25 and occlusion <= 2 and truncation <= 0.50:
        return "hard"
    return "ignored"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label-dir", required=True, help="KITTI training/label_2 directory")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--keep-classes", nargs="*", default=None,
                        help="Optional class filter, e.g. Car Pedestrian Cyclist")
    args = parser.parse_args()

    label_dir = Path(args.label_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    keep_classes = set(args.keep_classes) if args.keep_classes else None

    rows = []
    image_rows = []

    total_files = 0
    total_objects = 0
    parse_errors = 0

    for txt_path in sorted(label_dir.glob("*.txt")):
        total_files += 1
        image_id = txt_path.stem
        image_counts = Counter()

        try:
            lines = txt_path.read_text().strip().splitlines()
        except Exception:
            parse_errors += 1
            continue

        for line in lines:
            if not line.strip():
                continue

            parts = line.split()
            if len(parts) < 15:
                parse_errors += 1
                continue

            cls = parts[0]

            # KITTI may include DontCare regions. Usually not evaluated as objects.
            if cls == "DontCare":
                continue

            if keep_classes is not None and cls not in keep_classes:
                continue

            truncation = float(parts[1])
            occlusion = int(float(parts[2]))

            left = float(parts[4])
            top = float(parts[5])
            right = float(parts[6])
            bottom = float(parts[7])

            bbox_width = max(0.0, right - left)
            bbox_height = max(0.0, bottom - top)

            difficulty = get_difficulty(bbox_height, occlusion, truncation)

            rows.append({
                "image_id": image_id,
                "class_name": cls,
                "truncation": truncation,
                "occlusion": occlusion,
                "bbox_left": left,
                "bbox_top": top,
                "bbox_right": right,
                "bbox_bottom": bottom,
                "bbox_width": bbox_width,
                "bbox_height": bbox_height,
                "difficulty": difficulty,
            })

            image_counts[difficulty] += 1
            total_objects += 1

        total_in_image = sum(image_counts.values())
        image_rows.append({
            "image_id": image_id,
            "num_objects": total_in_image,
            "easy_count": image_counts["easy"],
            "moderate_count": image_counts["moderate"],
            "hard_count": image_counts["hard"],
            "ignored_count": image_counts["ignored"],
        })

    object_csv = output_dir / "kitti_object_difficulty_summary.csv"
    image_csv = output_dir / "kitti_image_difficulty_summary.csv"
    class_csv = output_dir / "kitti_class_difficulty_summary.csv"
    dataset_csv = output_dir / "kitti_dataset_difficulty_summary.csv"

    with object_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "image_id", "class_name",
            "truncation", "occlusion",
            "bbox_left", "bbox_top", "bbox_right", "bbox_bottom",
            "bbox_width", "bbox_height",
            "difficulty",
        ])
        writer.writeheader()
        writer.writerows(rows)

    with image_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "image_id", "num_objects",
            "easy_count", "moderate_count", "hard_count", "ignored_count",
        ])
        writer.writeheader()
        writer.writerows(image_rows)

    total_by_diff = Counter(r["difficulty"] for r in rows)
    total_by_class = defaultdict(Counter)

    for r in rows:
        total_by_class[r["class_name"]][r["difficulty"]] += 1

    with class_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "class_name", "total_objects",
            "easy_count", "moderate_count", "hard_count", "ignored_count",
            "easy_ratio", "moderate_ratio", "hard_ratio", "ignored_ratio",
        ])
        writer.writeheader()

        for cls in sorted(total_by_class.keys()):
            c = total_by_class[cls]
            total = sum(c.values())
            writer.writerow({
                "class_name": cls,
                "total_objects": total,
                "easy_count": c["easy"],
                "moderate_count": c["moderate"],
                "hard_count": c["hard"],
                "ignored_count": c["ignored"],
                "easy_ratio": c["easy"] / total if total else 0,
                "moderate_ratio": c["moderate"] / total if total else 0,
                "hard_ratio": c["hard"] / total if total else 0,
                "ignored_ratio": c["ignored"] / total if total else 0,
            })

    with dataset_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "num_label_files",
            "num_objects",
            "easy_count", "moderate_count", "hard_count", "ignored_count",
            "easy_ratio", "moderate_ratio", "hard_ratio", "ignored_ratio",
            "parse_errors",
        ])
        writer.writeheader()

        total = sum(total_by_diff.values())
        writer.writerow({
            "num_label_files": total_files,
            "num_objects": total,
            "easy_count": total_by_diff["easy"],
            "moderate_count": total_by_diff["moderate"],
            "hard_count": total_by_diff["hard"],
            "ignored_count": total_by_diff["ignored"],
            "easy_ratio": total_by_diff["easy"] / total if total else 0,
            "moderate_ratio": total_by_diff["moderate"] / total if total else 0,
            "hard_ratio": total_by_diff["hard"] / total if total else 0,
            "ignored_ratio": total_by_diff["ignored"] / total if total else 0,
            "parse_errors": parse_errors,
        })

    print("Done.")
    print(f"label files: {total_files}")
    print(f"objects: {total_objects}")
    print(f"outputs: {output_dir}")

if __name__ == "__main__":
    main()


