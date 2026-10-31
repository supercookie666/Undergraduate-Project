"""Collect fixed-epoch Central Full-FT metrics and append them to W&B.

The script reads already-produced evaluator logs.  It never runs inference and
does not alter model checkpoints.  Local CSV/JSON summaries are always written
before W&B synchronization is attempted.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path
from typing import Dict


AP_LINE = re.compile(
    r"Average Precision\s+\(AP\)\s+@\[\s*IoU=(0\.50:0\.95|0\.50\s+|0\.75\s+)"
    r"\s*\|\s*area=\s*all\s*\|.*?\]\s*=\s*(-?\d+(?:\.\d+)?)"
)


def parse_ap_block(text: str) -> Dict[str, float]:
    """Return AP/AP50/AP75 from the final evaluator block in a log."""
    values: Dict[str, float] = {}
    key_map = {"0.50:0.95": "AP", "0.50": "AP50", "0.75": "AP75"}
    for match in AP_LINE.finditer(text):
        iou = match.group(1).strip()
        # LVIS prints the all-category result first, then rare/common/frequent
        # results with the same IoU and area.  Keep the first occurrence.
        values.setdefault(key_map[iou], float(match.group(2)))
    missing = {"AP", "AP50", "AP75"} - values.keys()
    if missing:
        raise ValueError(f"Missing metrics {sorted(missing)}")
    return values


def parse_log(path: Path) -> Dict[str, float]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return parse_ap_block(path.read_text(encoding="utf-8", errors="replace"))


def parse_epoch_zero(summary: Path) -> Dict[str, Dict[str, float]]:
    if not summary.is_file():
        raise FileNotFoundError(summary)
    text = summary.read_text(encoding="utf-8", errors="replace")
    section_names = {
        "cars_model189": "cars",
        "coco_val2017": "coco",
        "minilvis": "minilvis",
    }
    output: Dict[str, Dict[str, float]] = {}
    for source_name, output_name in section_names.items():
        marker = f"===== {source_name} ====="
        if marker not in text:
            raise ValueError(f"Missing section {marker} in {summary}")
        section = text.split(marker, 1)[1].split("=====", 1)[0]
        output[output_name] = parse_ap_block(section)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--zero-summary", type=Path, required=True)
    parser.add_argument("--epochs", nargs="+", type=int, default=[5, 10, 15, 20])
    parser.add_argument("--wandb-project", default="slground_stanford_central")
    parser.add_argument("--wandb-run-id", required=True)
    parser.add_argument("--wandb-run-name", required=True)
    args = parser.parse_args()

    epoch_zero = parse_epoch_zero(args.zero_summary)
    rows = [
        {
            "epoch": 0,
            **{f"cars_{key.lower()}": value for key, value in epoch_zero["cars"].items()},
            **{f"coco_{key.lower()}": value for key, value in epoch_zero["coco"].items()},
            **{
                f"minilvis_{key.lower()}": value
                for key, value in epoch_zero["minilvis"].items()
            },
        }
    ]

    for epoch in args.epochs:
        eval_root = args.result_root / "fixed_epoch_eval" / f"epoch_{epoch}"
        cars = parse_log(eval_root / "cars_model189" / "console.log")
        coco = parse_log(eval_root / "coco_val2017" / "console.log")
        minilvis = parse_log(eval_root / "minilvis" / "console.log")
        rows.append(
            {
                "epoch": epoch,
                **{f"cars_{key.lower()}": value for key, value in cars.items()},
                **{f"coco_{key.lower()}": value for key, value in coco.items()},
                **{
                    f"minilvis_{key.lower()}": value
                    for key, value in minilvis.items()
                },
            }
        )

    args.result_root.mkdir(parents=True, exist_ok=True)
    csv_path = args.result_root / "fixed_epoch_metrics.csv"
    json_path = args.result_root / "fixed_epoch_metrics.json"
    fields = [
        "epoch",
        "cars_ap",
        "cars_ap50",
        "cars_ap75",
        "coco_ap",
        "coco_ap50",
        "coco_ap75",
        "minilvis_ap",
        "minilvis_ap50",
        "minilvis_ap75",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    final = rows[-1]
    zero = rows[0]
    summary = {
        "final_epoch": int(final["epoch"]),
        "cars_ap50": final["cars_ap50"],
        "coco_ap50": final["coco_ap50"],
        "minilvis_ap50": final["minilvis_ap50"],
        "cars_ap50_gain_from_zero_shot": final["cars_ap50"] - zero["cars_ap50"],
        "coco_ap50_change_from_zero_shot": final["coco_ap50"] - zero["coco_ap50"],
        "minilvis_ap50_change_from_zero_shot": (
            final["minilvis_ap50"] - zero["minilvis_ap50"]
        ),
    }
    (args.result_root / "final_metrics_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # Local summaries are authoritative even if network synchronization fails.
    try:
        import wandb

        run = wandb.init(
            project=args.wandb_project,
            id=args.wandb_run_id,
            name=args.wandb_run_name,
            group="central_fullft_model189",
            job_type="fixed-checkpoint-evaluation",
            resume="allow",
            dir=os.environ.get("WANDB_DIR"),
        )
        wandb.define_metric("central/epoch")
        wandb.define_metric("central/*", step_metric="central/epoch")
        for row in rows:
            wandb.log(
                {
                    "central/epoch": row["epoch"],
                    "central/model189/AP": row["cars_ap"],
                    "central/model189/AP50": row["cars_ap50"],
                    "central/model189/AP75": row["cars_ap75"],
                    "central/coco/AP": row["coco_ap"],
                    "central/coco/AP50": row["coco_ap50"],
                    "central/coco/AP75": row["coco_ap75"],
                    "central/minilvis/AP": row["minilvis_ap"],
                    "central/minilvis/AP50": row["minilvis_ap50"],
                    "central/minilvis/AP75": row["minilvis_ap75"],
                }
            )
        for key, value in summary.items():
            run.summary[f"final/{key}"] = value
        run.finish()
    except Exception as exc:  # preserve expensive local results for later sync
        (args.result_root / "wandb_sync_error.txt").write_text(
            f"{type(exc).__name__}: {exc}\n", encoding="utf-8"
        )
        print(f"WARNING: W&B synchronization failed: {exc}")

    print(f"METRICS_CSV={csv_path}")
    print(f"METRICS_JSON={json_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
