#!/usr/bin/env python3
"""Evaluate one dataset through the deterministic Fed-PAR prompt router.

The annotation vocabulary is routed as a unit only when every class is a
target class or every class is a general class.  Mixed vocabularies are handled
by ``predict_fedpar.py``; failing closed here prevents an evaluator from
silently choosing a benchmark-specific route.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from fedpar_core import atomic_json, file_sha256, ordered_yaml_names, route_prompts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--specialist-checkpoint", required=True)
    parser.add_argument("--target-yaml", required=True)
    parser.add_argument("--ann", required=True)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--evaluator", choices=("coco", "lvis"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--expected-classes", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    here = Path(__file__).resolve().parent
    annotation = Path(args.ann).expanduser().resolve()
    payload = json.loads(annotation.read_text(encoding="utf-8"))
    categories = sorted(payload.get("categories", []), key=lambda row: int(row["id"]))
    prompts = [str(row["name"]).strip() for row in categories]
    target_names = ordered_yaml_names(Path(args.target_yaml).expanduser().resolve())
    routing = route_prompts(prompts, target_names)
    if routing["target_indices"] and routing["general_indices"]:
        raise RuntimeError(
            "Mixed target/general annotation vocabulary requires class-wise prediction; "
            "use predict_fedpar.py instead of silently selecting one checkpoint"
        )
    route = "target_full_delta" if routing["target_indices"] else "frozen_general_base"
    checkpoint = Path(
        args.specialist_checkpoint if routing["target_indices"] else args.base_checkpoint
    ).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    raw_output = output.with_name(f".{output.stem}.ordinary.json")
    command = [
        sys.executable,
        str(here / "evaluate_open_vocab.py"),
        "--repo-root", args.repo_root,
        "--checkpoint", str(checkpoint),
        "--ann", str(annotation),
        "--images-dir", args.images_dir,
        "--dataset-name", args.dataset_name,
        "--evaluator", args.evaluator,
        "--output", str(raw_output),
        "--device", args.device,
        "--batch", str(args.batch),
        "--imgsz", str(args.imgsz),
        "--workers", str(args.workers),
    ]
    if args.expected_classes:
        command += ["--expected-classes", str(args.expected_classes)]
    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, check=True)
    report = json.loads(raw_output.read_text(encoding="utf-8"))
    raw_output.unlink(missing_ok=True)
    report["method"] = "Fed-PAR-FullDelta"
    report["routing"] = {
        "selected_route": route,
        "policy": routing["policy"],
        "target_classes": len(routing["target_indices"]),
        "general_classes": len(routing["general_indices"]),
        "base_checkpoint": str(Path(args.base_checkpoint).expanduser().resolve()),
        "base_sha256": file_sha256(Path(args.base_checkpoint).expanduser().resolve()),
        "specialist_checkpoint": str(Path(args.specialist_checkpoint).expanduser().resolve()),
        "specialist_sha256": file_sha256(Path(args.specialist_checkpoint).expanduser().resolve()),
        "uses_coco_or_lvis_for_routing": False,
    }
    atomic_json(output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

