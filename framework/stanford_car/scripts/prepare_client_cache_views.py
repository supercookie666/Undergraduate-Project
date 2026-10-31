#!/usr/bin/env python3
"""Create per-client train/val paths so Ultralytics label caches never collide."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def ensure_link(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        if link.resolve() != target.resolve():
            raise RuntimeError(f"Wrong symlink target: {link} -> {link.resolve()}")
        return
    if link.exists():
        raise RuntimeError(f"Refusing to replace existing path: {link}")
    link.symlink_to(target, target_is_directory=True)


def rewrite_manifest(source: Path, destination: Path, image_view: Path) -> None:
    names = [Path(line).name for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not names:
        raise RuntimeError(f"Empty manifest: {source}")
    atomic_text(destination, "\n".join(str(image_view / name) for name in names) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--clients", type=int, default=4)
    args = parser.parse_args()
    root = Path(args.data_root).expanduser().resolve()
    image_target = root / "images/train"
    label_target = root / "labels/train"
    val_source = root / "manifests/val.txt"
    if not image_target.is_dir() or not label_target.is_dir() or not val_source.is_file():
        raise FileNotFoundError(f"Incomplete Stanford Cars dataset under {root}")

    for client in range(args.clients):
        original_config = root / f"config/model189_client_{client}.yaml"
        train_source = root / f"manifests/client_{client}_train.txt"
        config = json.loads(original_config.read_text(encoding="utf-8"))
        for split, source in (("train", train_source), ("val", val_source)):
            view = root / f"client_views/client_{client}/{split}"
            image_link = view / "images/data"
            label_link = view / "labels/data"
            ensure_link(image_link, image_target)
            ensure_link(label_link, label_target)
            manifest = root / f"manifests/client_{client}_{split}_isolated.txt"
            rewrite_manifest(source, manifest, image_link)
            config[split] = str(manifest)
        isolated = root / f"config/model189_client_{client}_isolated.yaml"
        atomic_text(isolated, json.dumps(config, ensure_ascii=False, indent=2) + "\n")
        print(f"client={client} config={isolated}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
