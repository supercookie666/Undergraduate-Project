#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch.nn as nn
from ultralytics import YOLOE


DEFAULT_KEYWORDS = (
    "text",
    "prompt",
    "pe",
    "proj",
    "projection",
    "embed",
    "embedding",
    "align",
    "rta",
    "reprta",
    "cls",
    "class",
)


def parse_args():
    parser = argparse.ArgumentParser(description="List YOLOE LoRA target candidates.")
    parser.add_argument("--checkpoint", required=True, help="YOLOE checkpoint or yaml.")
    parser.add_argument("--module-types", default="linear", choices=["linear", "conv2d", "all"])
    parser.add_argument(
        "--keywords",
        default=",".join(DEFAULT_KEYWORDS),
        help="Comma-separated substrings used to select text/projection candidates.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLOE(args.checkpoint)
    keywords = [part.strip().lower() for part in args.keywords.split(",") if part.strip()]
    include_linear = args.module_types in {"linear", "all"}
    include_conv2d = args.module_types in {"conv2d", "all"}

    rows = []
    selected = []
    for name, module in model.model.named_modules():
        kind = None
        shape = ""
        if include_linear and isinstance(module, nn.Linear):
            kind = "linear"
            shape = f"{module.in_features}->{module.out_features}"
        elif include_conv2d and isinstance(module, nn.Conv2d):
            kind = "conv2d"
            shape = "x".join(map(str, module.weight.shape))
        if kind is None:
            continue
        hit = any(keyword in name.lower() for keyword in keywords)
        rows.append((hit, kind, name, shape))
        if hit:
            selected.append(name)

    print(f"checkpoint: {Path(args.checkpoint).name}")
    print(f"module_types: {args.module_types}")
    print(f"keywords: {','.join(keywords)}")
    print(f"num_candidates: {len(rows)}")
    print(f"num_selected: {len(selected)}")
    print("")
    print("Selected target module names:")
    for name in selected:
        print(name)
    print("")
    print("All candidates:")
    for hit, kind, name, shape in rows:
        mark = "*" if hit else " "
        print(f"{mark} {kind:7s} {name:80s} {shape}")


if __name__ == "__main__":
    main()
