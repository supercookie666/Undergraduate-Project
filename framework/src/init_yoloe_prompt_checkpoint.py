#!/usr/bin/env python3
"""Create a YOLOE prompt-initialized checkpoint with the target class list.

This is used before car-only FL so every client and server checkpoint shares
the same prompt/class-head shape.  It prevents the 512 text-embedding head from
being used as the aggregation template for 1-class client checkpoints.
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import torch
from ultralytics import YOLOE

from eval_yoloe_zero_shot_bdd import load_names, torch_device_name


def torch_load(path: Path):
    kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = False
    return torch.load(path, **kwargs)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--model-cfg", default="yoloe-v8l.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.is_file():
        print(f"Prompt checkpoint already exists: {args.output}")
        return

    names = load_names(args.data)
    model = YOLOE(str(args.model_cfg))
    model.load(str(args.checkpoint))
    model.to(torch_device_name(args.device))
    model.set_classes(names, model.get_text_pe(names))

    try:
        checkpoint = torch_load(args.checkpoint)
    except Exception:
        checkpoint = {}
    if not isinstance(checkpoint, dict):
        checkpoint = {}
    checkpoint["model"] = model.model
    checkpoint["fl_prompt_initialized"] = True
    checkpoint["fl_prompt_class_names"] = names
    checkpoint["fl_prompt_source_checkpoint"] = str(args.checkpoint.resolve())
    checkpoint["fl_prompt_data"] = str(args.data.resolve())
    checkpoint["fl_prompt_model_cfg"] = args.model_cfg
    torch.save(checkpoint, args.output)

    sidecar = args.output.with_suffix(args.output.suffix + ".json")
    sidecar.write_text(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "source_checkpoint": str(args.checkpoint.resolve()),
                "data": str(args.data.resolve()),
                "class_names": names,
                "purpose": "YOLOE prompt/class-head shape initialization before FL aggregation",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved prompt checkpoint: {args.output}")
    print(f"Classes: {names}")


if __name__ == "__main__":
    main()
