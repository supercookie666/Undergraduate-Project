#!/usr/bin/env python3
"""Run Fed-PAR on an arbitrary, including mixed, text vocabulary.

Target prompts use the federated full-delta specialist; all other prompts use
the immutable original YOLOE.  The two disjoint class sets are inferred
sequentially to fit one GPU, and their already class-aware-NMS-filtered outputs
are returned in the original prompt index space.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

from fedpar_core import atomic_json, ordered_yaml_names, route_prompts
from prompt_guard import (
    assert_promptable_head,
    bootstrap_repo,
    predict_no_fuse,
    set_text_vocabulary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--specialist-checkpoint", required=True)
    parser.add_argument("--target-yaml", required=True)
    parser.add_argument("--prompts-json", required=True, help="JSON list of arbitrary strings")
    parser.add_argument("--source", nargs="+", required=True, help="one or more image paths")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    return parser.parse_args()


def infer_route(
    *, checkpoint: Path, prompts: list[str], global_indices: list[int],
    all_prompts: list[str], sources: list[str], args: argparse.Namespace
) -> list[list[dict[str, Any]]]:
    from ultralytics import YOLOE

    if not prompts:
        return [[] for _ in sources]
    model = YOLOE(str(checkpoint), task="detect")
    assert_promptable_head(model, expected_embed=512)
    set_text_vocabulary(model, prompts)
    results = predict_no_fuse(
        model, sources, device=args.device, batch=args.batch, imgsz=args.imgsz,
        conf=args.conf, iou=args.iou, max_det=args.max_det, agnostic_nms=False,
        augment=False, half=False, save=False, verbose=False, workers=0,
    )
    output: list[list[dict[str, Any]]] = []
    for result in results:
        detections: list[dict[str, Any]] = []
        if result.boxes is not None:
            for box, score, raw_class in zip(result.boxes.xyxy, result.boxes.conf, result.boxes.cls):
                local_index = int(raw_class.item())
                global_index = global_indices[local_index]
                detections.append({
                    "xyxy": [float(value) for value in box.detach().cpu().tolist()],
                    "score": float(score.item()),
                    "class_index": global_index,
                    "class_name": all_prompts[global_index],
                })
        output.append(detections)
    del model
    torch.cuda.empty_cache()
    return output


if __name__ == "__main__":
    args = parse_args()
    repo = bootstrap_repo(args.repo_root)
    assert repo is not None
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    raw_prompts = json.loads(Path(args.prompts_json).read_text(encoding="utf-8"))
    if not isinstance(raw_prompts, list) or not raw_prompts or not all(isinstance(x, str) and x.strip() for x in raw_prompts):
        raise ValueError("--prompts-json must contain a non-empty JSON string list")
    routing_prompts = [value.strip() for value in raw_prompts]
    target_names = ordered_yaml_names(Path(args.target_yaml).expanduser().resolve())
    routing = route_prompts(routing_prompts, target_names)
    sources = [str(Path(value).expanduser().resolve()) for value in args.source]
    target = infer_route(
        checkpoint=Path(args.specialist_checkpoint).expanduser().resolve(),
        prompts=routing["target_prompts"], global_indices=routing["target_indices"],
        all_prompts=routing_prompts, sources=sources, args=args,
    )
    general = infer_route(
        checkpoint=Path(args.base_checkpoint).expanduser().resolve(),
        prompts=routing["general_prompts"], global_indices=routing["general_indices"],
        all_prompts=routing_prompts, sources=sources, args=args,
    )
    records = []
    for source, target_rows, general_rows in zip(sources, target, general):
        for row in target_rows:
            row["route"] = "target_full_delta"
        for row in general_rows:
            row["route"] = "frozen_general_base"
        records.append({"image": source, "detections": sorted(target_rows + general_rows, key=lambda row: row["score"], reverse=True)})
    atomic_json(Path(args.output).expanduser().resolve(), {
        "method": "Fed-PAR-FullDelta", "routing": routing, "images": records,
        "retrain_for_new_vocabulary": False, "head_rebuild": False, "export": False,
    })
