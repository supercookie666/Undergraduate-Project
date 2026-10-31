#!/usr/bin/env python3
import argparse
import json

import numpy as np
from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe.predict_vp import YOLOEVPSegPredictor


def parse_args():
    parser = argparse.ArgumentParser(description="Run YOLOE visual-prompt inference.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source-image", required=True)
    parser.add_argument("--target-image", required=True)
    parser.add_argument("--prompts-json", required=True, help="JSON with keys: bboxes, cls")
    parser.add_argument("--class-names", nargs="+", default=["object0"])
    return parser.parse_args()


def load_prompts(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    visuals = {
        "bboxes": [np.array(x) for x in raw["bboxes"]],
        "cls": [np.array(x) for x in raw["cls"]],
    }
    return visuals


def main():
    args = parse_args()
    visuals = load_prompts(args.prompts_json)
    model = YOLOE(args.checkpoint)
    model.predict([args.source_image, args.target_image], save=True, prompts=visuals, predictor=YOLOEVPSegPredictor)
    model.predict(args.source_image, prompts=visuals, predictor=YOLOEVPSegPredictor, return_vpe=True)
    model.set_classes(args.class_names, model.predictor.vpe)
    model.predictor = None
    model.predict(args.target_image, save=True)


if __name__ == "__main__":
    main()
