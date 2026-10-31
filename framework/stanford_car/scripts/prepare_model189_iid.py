#!/usr/bin/env python3
"""Prepare the Stanford Cars Model-189 split and deterministic IID FL views.

The archive is read once and only the outer ``cars_train``/``cars_test`` image
trees are extracted.  Client datasets are text manifests, so no image is
copied four times.  Annotation widths are replaced with the real JPEG sizes
before YOLO labels and corrected COCO files are written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


TRAIN_JSON = "Vehicle_dataset/StanfordCar_Model_COCO_format_JSON_File/train189Modellabel.json"
VAL_JSON = "Vehicle_dataset/StanfordCar_Model_COCO_format_JSON_File/val189Modellabel_coco_corrected.json"
TEST_JSON = "Vehicle_dataset/StanfordCar_Model_COCO_format_JSON_File/test189Modelabel.json"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--archive", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--clients", type=int, default=4)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(value, encoding="utf-8")
    os.replace(tmp, path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_from_tar(tf: tarfile.TarFile, name: str) -> dict[str, Any]:
    member = tf.getmember(name)
    stream = tf.extractfile(member)
    if stream is None:
        raise FileNotFoundError(name)
    return json.load(stream)


def extract_images(tf: tarfile.TarFile, prefix: str, destination: Path) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    count = 0
    for member in tf:
        name = member.name.replace("\\", "/")
        if not member.isfile() or not name.startswith(prefix + "/"):
            continue
        if Path(name).suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        target = destination / Path(name).name
        if target.is_file() and target.stat().st_size == member.size:
            count += 1
            continue
        source = tf.extractfile(member)
        if source is None:
            raise IOError(f"Cannot read archive member {name}")
        tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        with tmp.open("wb") as out:
            shutil.copyfileobj(source, out, length=1024 * 1024)
        os.replace(tmp, target)
        count += 1
    return count


def image_size(path: Path) -> tuple[int, int]:
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Pillow is required in the yoloe environment") from exc
    with Image.open(path) as im:
        return int(im.width), int(im.height)


def make_split(
    payload: dict[str, Any],
    split: str,
    images_dir: Path,
    labels_dir: Path,
    ann_dir: Path,
    names: list[str],
) -> tuple[list[dict[str, Any]], dict[int, list[int]]]:
    categories = {int(c["id"]): c for c in payload.get("categories", [])}
    if len(categories) != len(names):
        raise ValueError(f"{split}: category metadata is incomplete")
    image_rows: list[dict[str, Any]] = []
    image_by_id: dict[int, dict[str, Any]] = {}
    for raw in payload.get("images", []):
        image_id = int(raw["id"])
        filename = Path(str(raw["file_name"])).name
        path = images_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"{split}: image not extracted: {filename}")
        width, height = image_size(path)
        row = {**raw, "id": image_id, "file_name": filename, "width": width, "height": height}
        image_rows.append(row)
        image_by_id[image_id] = row

    anns_by_image: dict[int, list[int]] = defaultdict(list)
    labels_by_image: dict[int, list[str]] = defaultdict(list)
    for ann in payload.get("annotations", []):
        image_id = int(ann["image_id"])
        if image_id not in image_by_id:
            continue
        cid = int(ann["category_id"])
        if cid not in categories:
            raise ValueError(f"{split}: unknown category id {cid}")
        anns_by_image[image_id].append(cid)
        x, y, bw, bh = (float(v) for v in ann["bbox"][:4])
        w, h = image_by_id[image_id]["width"], image_by_id[image_id]["height"]
        x1, y1 = max(0.0, min(float(w), x)), max(0.0, min(float(h), y))
        x2, y2 = max(x1, min(float(w), x + max(0.0, bw))), max(y1, min(float(h), y + max(0.0, bh)))
        if x2 <= x1 or y2 <= y1:
            continue
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        nw, nh = (x2 - x1) / w, (y2 - y1) / h
        labels_by_image[image_id].append(f"{cid - 1} {cx:.8f} {cy:.8f} {nw:.8f} {nh:.8f}")

    for row in image_rows:
        stem = Path(row["file_name"]).stem
        atomic_text(labels_dir / f"{stem}.txt", "\n".join(labels_by_image.get(int(row["id"]), [])) + "\n")
    corrected = {k: v for k, v in payload.items() if k not in {"images", "annotations"}}
    corrected["images"] = image_rows
    corrected["annotations"] = payload.get("annotations", [])
    atomic_json(ann_dir / f"{split}.json", corrected)
    return image_rows, anns_by_image


def write_yaml(path: Path, root: Path, train_manifest: str, names: list[str]) -> None:
    # JSON is a valid YAML 1.2 document and avoids an extra dependency.
    value = {"path": str(root), "train": train_manifest, "val": "manifests/val.txt", "names": names}
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main() -> int:
    args = parse_args()
    archive = Path(args.archive).expanduser().resolve()
    root = Path(args.out).expanduser().resolve()
    if not archive.is_file():
        raise FileNotFoundError(archive)
    if args.clients != 4:
        raise ValueError("This experiment protocol expects exactly four clients")
    ready = root / "READY.json"
    if ready.is_file() and not args.force:
        print(ready.read_text(encoding="utf-8"))
        return 0

    for rel in ("images/train", "images/test", "labels/train", "labels/val", "labels/test", "annotations", "manifests", "config"):
        (root / rel).mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:*") as tf:
        train_payload = load_from_tar(tf, TRAIN_JSON)
        val_payload = load_from_tar(tf, VAL_JSON)
        test_payload = load_from_tar(tf, TEST_JSON)
        train_n = extract_images(tf, "Vehicle_dataset/stanfordcar/cars_train", root / "images/train")
        # A second pass is required because extract_images iterates its TarFile.
    with tarfile.open(archive, "r:*") as tf:
        test_n = extract_images(tf, "Vehicle_dataset/stanfordcar/cars_test", root / "images/test")

    categories = sorted(train_payload["categories"], key=lambda c: int(c["id"]))
    names = [str(c["name"]) for c in categories]
    if len(names) != 189 or [int(c["id"]) for c in categories] != list(range(1, 190)):
        raise ValueError("Expected contiguous Stanford Cars Model-189 category IDs")

    train_rows, train_anns = make_split(train_payload, "train", root / "images/train", root / "labels/train", root / "annotations", names)
    # The lab's 6,515/1,629 train/val split partitions the original 8,144
    # cars_train images.  cars_test is reserved for the independent test JSON.
    val_rows, _ = make_split(val_payload, "val", root / "images/train", root / "labels/train", root / "annotations", names)
    test_rows, _ = make_split(test_payload, "test", root / "images/test", root / "labels/test", root / "annotations", names)

    def image_path(row: dict[str, Any], split: str) -> str:
        return str((root / "images" / split / Path(row["file_name"]).name).resolve())

    atomic_text(root / "manifests/central_train.txt", "\n".join(image_path(r, "train") for r in train_rows) + "\n")
    atomic_text(root / "manifests/val.txt", "\n".join(image_path(r, "train") for r in val_rows) + "\n")
    atomic_text(root / "manifests/test.txt", "\n".join(image_path(r, "test") for r in test_rows) + "\n")

    # Stratified assignment: images are assigned greedily to the client whose
    # current class histogram is furthest below the global four-way target.
    global_counts = Counter(cid for ids in train_anns.values() for cid in set(ids))
    client_rows: list[list[dict[str, Any]]] = [[] for _ in range(args.clients)]
    client_counts: list[Counter[int]] = [Counter() for _ in range(args.clients)]
    ordered = sorted(train_rows, key=lambda r: (-len(set(train_anns.get(int(r["id"]), []))), int(r["id"])))
    for row in ordered:
        classes = set(train_anns.get(int(row["id"]), []))
        def score(i: int) -> tuple[float, int, int]:
            deficit = sum(client_counts[i][c] / max(1.0, global_counts[c] / args.clients) for c in classes)
            return (deficit, len(client_rows[i]), i)
        chosen = min(range(args.clients), key=score)
        client_rows[chosen].append(row)
        client_counts[chosen].update(classes)
    for i, rows in enumerate(client_rows):
        rows.sort(key=lambda r: int(r["id"]))
        atomic_text(root / f"manifests/client_{i}_train.txt", "\n".join(image_path(r, "train") for r in rows) + "\n")

    write_yaml(root / "config/model189_central.yaml", root, "manifests/central_train.txt", names)
    for i in range(args.clients):
        write_yaml(root / f"config/model189_client_{i}.yaml", root, f"manifests/client_{i}_train.txt", names)

    summary = {
        "schema_version": 1,
        "dataset": "Stanford Cars Model-189",
        "archive": str(archive),
        "archive_sha256": sha256(archive),
        "root": str(root),
        "classes": len(names),
        "images_extracted": {"train": train_n, "test": test_n},
        "images": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)},
        "clients": [{"client_id": i, "images": len(client_rows[i]), "class_presence": len(client_counts[i]), "class_counts": dict(sorted(client_counts[i].items()))} for i in range(args.clients)],
        "annotation_files": {"train": str(root / "annotations/train.json"), "val": str(root / "annotations/val.json"), "test": str(root / "annotations/test.json")},
        "manifests_are_shared_views": True,
    }
    atomic_json(ready, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
