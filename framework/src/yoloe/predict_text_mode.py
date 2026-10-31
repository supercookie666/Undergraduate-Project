#!/usr/bin/env python3
import argparse
import os

from PIL import Image
import supervision as sv
from ultralytics import YOLOE


def parse_args():
    parser = argparse.ArgumentParser(description="Run YOLOE text-prompt inference.")
    parser.add_argument("--source", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    output = args.output
    if not output:
        base, ext = os.path.splitext(args.source)
        output = f"{base}-output{ext}"

    image = Image.open(args.source).convert("RGB")
    model = YOLOE(args.checkpoint)
    model.to(args.device)
    model.set_classes(args.names, model.get_text_pe(args.names))
    results = model.predict(image, verbose=False)

    detections = sv.Detections.from_ultralytics(results[0])
    resolution_wh = image.size
    thickness = sv.calculate_optimal_line_thickness(resolution_wh=resolution_wh)
    text_scale = sv.calculate_optimal_text_scale(resolution_wh=resolution_wh)
    labels = [
        f"{class_name} {confidence:.2f}"
        for class_name, confidence in zip(detections["class_name"], detections.confidence)
    ]

    annotated_image = image.copy()
    annotated_image = sv.MaskAnnotator(color_lookup=sv.ColorLookup.INDEX, opacity=0.4).annotate(
        scene=annotated_image,
        detections=detections,
    )
    annotated_image = sv.BoxAnnotator(color_lookup=sv.ColorLookup.INDEX, thickness=thickness).annotate(
        scene=annotated_image,
        detections=detections,
    )
    annotated_image = sv.LabelAnnotator(
        color_lookup=sv.ColorLookup.INDEX,
        text_scale=text_scale,
        smart_position=True,
    ).annotate(scene=annotated_image, detections=detections, labels=labels)
    annotated_image.save(output)
    print(f"Annotated image saved to: {output}")


if __name__ == "__main__":
    main()
