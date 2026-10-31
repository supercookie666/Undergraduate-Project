#!/usr/bin/env python3
"""Prepare YOLOE Text-Prompt training embeddings without fusing the head.

This is intended to run once in the data-preparation Slurm allocation.  The
official YOLOE ``RandomLoadText`` transform loads all three files below at
construction time, even when a 48-class dataset never needs global padding:

* tools/<text_model>/train_label_embeddings.pt
* tools/<text_model>/global_grounding_neg_embeddings.pt
* tools/global_grounding_neg_cat.json

The script only creates/extends embedding caches.  It never loads, exports, or
mutates a YOLOE detector checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--yoloe-repo", required=True, type=Path)
    parser.add_argument("--data-yaml", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", default=512, type=int)
    parser.add_argument("--report", required=True, type=Path)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def chunks(values: list[str], size: int) -> Iterable[list[str]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def atomic_torch_save(torch, value, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f".tmp.{os.getpid()}")
    torch.save(value, temporary)
    os.replace(temporary, destination)


def main() -> None:
    args = parse_args()
    repo = args.yoloe_repo.resolve()
    data_yaml = args.data_yaml.resolve()
    report_path = args.report.resolve()
    if not (repo / "ultralytics").is_dir():
        raise FileNotFoundError(f"YOLOE source tree not found: {repo}")
    if not data_yaml.is_file():
        raise FileNotFoundError(data_yaml)

    sys.path.insert(0, str(repo))
    os.chdir(repo)

    import torch
    import ultralytics
    from ultralytics.nn.text_model import build_text_model
    from ultralytics.utils import yaml_load

    imported = Path(ultralytics.__file__).resolve()
    if repo not in imported.parents:
        raise RuntimeError(f"Imported the wrong ultralytics: {imported}")
    if not torch.cuda.is_available() and str(args.device).startswith("cuda"):
        raise RuntimeError("CUDA was requested but is unavailable")

    config = yaml_load(data_yaml)
    raw_names = config.get("names")
    if isinstance(raw_names, dict):
        keys = sorted(raw_names, key=lambda item: int(item))
        names = [str(raw_names[key]) for key in keys]
    elif isinstance(raw_names, list):
        names = [str(item) for item in raw_names]
    else:
        raise TypeError("data YAML must contain list/dict names")
    if len(names) != 48:
        raise ValueError(f"Expected exactly 48 Base names, got {len(names)}")

    # RandomLoadText treats slash-separated aliases as interchangeable prompts.
    prompts = sorted(
        {
            alias.strip()
            for name in names
            for alias in name.split("/")
            if alias.strip()
        }
    )
    if not prompts:
        raise ValueError("No prompts found in data YAML")

    default_config = yaml_load(repo / "ultralytics" / "cfg" / "default.yaml")
    text_model_id = str(default_config["text_model"])
    checkpoint = repo / "mobileclip_blt.pt"
    if text_model_id != "mobileclip:blt":
        raise RuntimeError(f"Unreviewed YOLOE text model: {text_model_id}")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    cache_dir = repo / "tools" / text_model_id
    train_cache_path = cache_dir / "train_label_embeddings.pt"
    global_categories_path = repo / "tools" / "global_grounding_neg_cat.json"
    global_cache_path = cache_dir / "global_grounding_neg_embeddings.pt"
    if not global_categories_path.is_file():
        raise FileNotFoundError(global_categories_path)

    try:
        train_cache = torch.load(train_cache_path, map_location="cpu", weights_only=False)
    except TypeError:
        train_cache = torch.load(train_cache_path, map_location="cpu") if train_cache_path.exists() else {}
    except FileNotFoundError:
        train_cache = {}
    if not isinstance(train_cache, dict):
        raise TypeError(f"Unexpected label cache type: {type(train_cache)}")

    with global_categories_path.open("r", encoding="utf-8") as handle:
        global_categories = json.load(handle)
    if not isinstance(global_categories, list) or not all(isinstance(x, str) and x for x in global_categories):
        raise TypeError("global_grounding_neg_cat.json must be a non-empty string list")

    missing_prompts = [prompt for prompt in prompts if prompt not in train_cache]
    need_global = not global_cache_path.is_file()
    encoder = None

    @torch.inference_mode()
    def encode(texts: list[str]):
        nonlocal encoder
        if encoder is None:
            encoder = build_text_model(text_model_id, device=args.device).eval()
        encoded = []
        for batch in chunks(texts, args.batch):
            tokens = encoder.tokenize(batch)
            encoded.append(encoder.encode_text(tokens).detach().cpu())
        return torch.cat(encoded, dim=0)

    if missing_prompts:
        features = encode(missing_prompts)
        if features.shape[0] != len(missing_prompts):
            raise RuntimeError("Text encoder returned an unexpected row count")
        train_cache.update(dict(zip(missing_prompts, features)))
        atomic_torch_save(torch, train_cache, train_cache_path)

    # Rebuild if a stale cache exists with the wrong number of categories.
    if global_cache_path.is_file():
        try:
            existing_global = torch.load(global_cache_path, map_location="cpu", weights_only=False)
        except TypeError:
            existing_global = torch.load(global_cache_path, map_location="cpu")
        need_global = not hasattr(existing_global, "shape") or existing_global.shape[0] != len(global_categories)
    if need_global:
        global_features = encode(global_categories)
        atomic_torch_save(torch, global_features, global_cache_path)

    # Final strict load validates that all official transform inputs are usable.
    try:
        final_train = torch.load(train_cache_path, map_location="cpu", weights_only=False)
        final_global = torch.load(global_cache_path, map_location="cpu", weights_only=False)
    except TypeError:
        final_train = torch.load(train_cache_path, map_location="cpu")
        final_global = torch.load(global_cache_path, map_location="cpu")
    absent = [prompt for prompt in prompts if prompt not in final_train]
    if absent:
        raise RuntimeError(f"Label cache is still missing prompts: {absent}")
    if final_global.shape[0] != len(global_categories):
        raise RuntimeError("Global negative category/embedding row mismatch")

    report = {
        "status": "PASS",
        "yoloe_repo": str(repo),
        "ultralytics_file": str(imported),
        "text_model": text_model_id,
        "data_yaml": str(data_yaml),
        "base_class_count": len(names),
        "prompt_count": len(prompts),
        "new_prompt_count": len(missing_prompts),
        "global_negative_count": len(global_categories),
        "rebuilt_global_embeddings": bool(need_global),
        "train_cache": str(train_cache_path),
        "train_cache_sha256": sha256_file(train_cache_path),
        "global_cache": str(global_cache_path),
        "global_cache_sha256": sha256_file(global_cache_path),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
