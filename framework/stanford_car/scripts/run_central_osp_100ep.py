#!/usr/bin/env python3
"""Run 100-epoch Central-OSP on Stanford Cars Model-189.

OSP is a training objective, not an aggregation rule.  This entry point uses
the complete central Cars training set and performs no client split or model
aggregation.  COCO and miniLVIS are used only once, after training, to measure
open-vocabulary retention.
"""

from __future__ import annotations
import os as _research_os  # Publication: configurable private paths.

import argparse
import copy
import csv
import gc
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

import torch

from prompt_guard import (
    assert_promptable_head,
    assert_ultralytics_origin,
    bootstrap_repo,
    file_sha256,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--nbs", type=int, default=64)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr0", type=float, default=1e-4)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--semantic-batch", type=int, default=2)
    parser.add_argument("--max-points-per-level", type=int, default=1024)
    parser.add_argument("--balance-ratio", type=float, default=0.5)
    parser.add_argument("--lambda-min", type=float, default=0.01)
    parser.add_argument("--lambda-max", type=float, default=100.0)
    parser.add_argument(
        "--balance-mode", choices=("legacy_capped", "ema_ratio"), default="legacy_capped"
    )
    parser.add_argument("--balance-ema", type=float, default=0.95)
    parser.add_argument("--ratio-ceiling", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--wandb-project", default="fgovd_stanford_central_osp_100epoch")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-run-id", required=True)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def scalar(value: Any) -> float | None:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return None
        value = value.detach().cpu().item()
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def find_metric(values: Mapping[str, Any], *names: str) -> float | None:
    normalized = {str(key).strip(): value for key, value in values.items()}
    for name in names:
        if name in normalized:
            return scalar(normalized[name])
    return None


def harmonic(values: list[float]) -> float:
    return 0.0 if any(value <= 0 for value in values) else len(values) / sum(1.0 / value for value in values)


def evaluate(
    *, script: Path, repo: Path, checkpoint: Path, ann: Path, images: Path,
    dataset: str, evaluator: str, output: Path, batch: int,
    expected_classes: int = 0,
) -> dict[str, Any]:
    command = [
        sys.executable, str(script), "--repo-root", str(repo),
        "--checkpoint", str(checkpoint), "--ann", str(ann),
        "--images-dir", str(images), "--dataset-name", dataset,
        "--evaluator", evaluator, "--output", str(output),
        "--device", "0", "--batch", str(batch), "--imgsz", "640",
        "--workers", "0",
    ]
    if expected_classes:
        command += ["--expected-classes", str(expected_classes)]
    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, check=True)
    return read_json(output)


def export_ordinary_checkpoint(initial: Path, trained: Path, output: Path) -> dict[str, Any]:
    """Move trained tensors into the original ordinary YOLOE checkpoint class."""

    import strict_fedavg as core

    initial_payload = core.torch_load(initial)
    trained_payload = core.torch_load(trained)
    initial_model, _ = core.active_model_from_checkpoint(initial_payload, initial)
    trained_model, _ = core.active_model_from_checkpoint(trained_payload, trained)
    initial_state = initial_model.state_dict()
    trained_state = trained_model.state_dict()
    if list(initial_state) != list(trained_state):
        raise RuntimeError("Central-OSP changed the ordinary YOLOE state signature")
    for key in initial_state:
        if initial_state[key].shape != trained_state[key].shape:
            raise RuntimeError(f"Central-OSP tensor shape changed: {key}")

    ordinary = copy.deepcopy(initial_model).float().cpu()
    ordinary.load_state_dict(
        {key: value.detach().float().cpu() if value.is_floating_point() else value.detach().cpu()
         for key, value in trained_state.items()},
        strict=True,
    )
    ordinary.eval().half()
    payload = copy.deepcopy(initial_payload)
    payload["model"] = None
    payload["ema"] = ordinary
    payload["optimizer"] = None
    payload["updates"] = None
    payload["epoch"] = -1
    core.atomic_torch_save(output, payload)
    signature = core.promptable_head_signature(ordinary, output)
    return {"sha256": file_sha256(output), "head": signature}


def main() -> int:
    args = parse_args()
    if args.epochs != 100:
        raise ValueError("Central-OSP protocol is fixed to 100 epochs")
    if args.device.strip() != "0":
        raise ValueError("Central experiments must request exactly one GPU (device 0)")
    for name in ("batch", "nbs", "workers", "semantic_batch", "max_points_per_level"):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if not 0 < args.balance_ratio <= 2:
        raise ValueError("balance-ratio must be in (0, 2]")
    if not 0 <= args.balance_ema < 1:
        raise ValueError("balance-ema must be in [0, 1)")
    if args.ratio_ceiling < args.balance_ratio:
        raise ValueError("ratio-ceiling must be at least balance-ratio")

    repo = bootstrap_repo(args.repo_root)
    assert repo is not None
    os.chdir(repo)
    assert_ultralytics_origin(repo)

    script_dir = Path(__file__).resolve().parent
    data_root = Path(args.data_root).expanduser().resolve()
    initial = Path(args.checkpoint).expanduser().resolve()
    baseline_path = Path(args.baseline).expanduser().resolve()
    out = Path(args.out_root).expanduser().resolve()
    train_project = out / "train"
    is_v2 = args.balance_mode == "ema_ratio"
    method_label = "Central-OSP-v2" if is_v2 else "Central-OSP"
    file_tag = "central_osp_v2" if is_v2 else "central_osp"
    train_name = f"model189_{file_tag}_100ep"
    train_dir = train_project / train_name
    final_checkpoint = out / f"{file_tag}_model189_100ep.pt"
    summary_path = out / f"{file_tag}_summary.json"
    manifest_path = out / f"{file_tag}_manifest.json"

    paths = {
        "cars_yaml": data_root / "config/model189_central.yaml",
        "cars_ann": data_root / "annotations/val.json",
        "cars_images": data_root / "images/train",
        "coco_ann": Path(_research_os.path.expandvars('${DATA_ROOT}/coco/annotations/instances_val2017.json')),
        "coco_images": Path(_research_os.path.expandvars('${DATA_ROOT}/coco/val2017')),
        "lvis_ann": Path(_research_os.path.expandvars('${DATA_ROOT}/minilvis/annotations/lvis_v1_minival_inserted_image_name.json')),
        "lvis_images": Path(_research_os.path.expandvars('${DATA_ROOT}/minilvis/val2017')),
    }
    required = [repo, initial, baseline_path, *paths.values()]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required input(s): " + ", ".join(missing))
    if train_dir.exists() or final_checkpoint.exists():
        raise FileExistsError(f"Refusing to overwrite an existing Central-OSP run below {out}")
    out.mkdir(parents=True, exist_ok=True)

    from fed_osp_modules import (
        configure_fed_osp_runtime,
        get_fed_osp_model_class,
        get_fed_osp_trainer_class,
    )
    from train_prompt_preserving import (
        _all_aliases,
        _ordered_dataset_names,
        ensure_mobileclip_label_embeddings,
    )
    from ultralytics import YOLOE
    from ultralytics.utils import SETTINGS, yaml_load

    get_fed_osp_model_class()
    if "wandb" in SETTINGS:
        SETTINGS["wandb"] = False
    target_names = _ordered_dataset_names(yaml_load(paths["cars_yaml"]))
    if len(target_names) != 189:
        raise ValueError(f"Expected 189 Cars model classes, got {len(target_names)}")
    aliases = _all_aliases(target_names)
    cache_record = ensure_mobileclip_label_embeddings(
        repo_root=repo, text_model="mobileclip:blt", aliases=aliases,
        policy="ensure", device="cpu", expected_width=512,
    )
    cache = torch.load(cache_record["path"], map_location="cpu")
    target_embeddings = torch.stack([cache[name].float() for name in target_names], dim=0)
    configure_fed_osp_runtime(
        teacher_checkpoint=str(initial), target_embeddings=target_embeddings,
        semantic_batch=args.semantic_batch,
        max_points_per_level=args.max_points_per_level,
        balance_ratio=args.balance_ratio,
        lambda_min=args.lambda_min, lambda_max=args.lambda_max,
        balance_mode=args.balance_mode, balance_ema=args.balance_ema,
        ratio_ceiling=args.ratio_ceiling,
    )
    trainer_class = get_fed_osp_trainer_class()

    baseline = read_json(baseline_path)["e0"]["reports"]
    import wandb

    run = wandb.init(
        project=args.wandb_project, entity=args.wandb_entity,
        id=args.wandb_run_id, resume="allow",
        name=f"{method_label.replace('-', '_')}_Model189_100ep",
        group="stanford-car-central-osp",
        job_type="central-training",
        config={
            "method": method_label, "federated": False,
            "aggregation": "none", "clients": 0,
            "training_data": "Stanford Cars Model-189 central train only",
            "COCO_or_miniLVIS_used_for_training": False,
            "model": "YOLOE-v8l-seg-det", "prompt_mode": "text",
            "epochs": args.epochs, "physical_batch": args.batch,
            "nominal_batch": args.nbs, "gpus": 1,
            "optimizer": "AdamW", "lr0": args.lr0, "lrf": args.lrf,
            "semantic_batch": args.semantic_batch,
            "max_points_per_level": args.max_points_per_level,
            "balance_ratio": args.balance_ratio,
            "balance_mode": args.balance_mode,
            "balance_ema": args.balance_ema,
            "lambda_min": args.lambda_min,
            "lambda_max": args.lambda_max,
            "ratio_ceiling": args.ratio_ceiling,
            "seed": args.seed,
        },
    )
    run.define_metric("epoch")
    run.define_metric("central/*", step_metric="epoch")
    e0_cars = baseline["stanford_model189"]["metrics"]
    run.log({
        "epoch": 0,
        "central/model189/AP": float(e0_cars["AP"]),
        "central/model189/AP50": float(e0_cars["AP50"]),
        "central/model189/AP75": float(e0_cars["AP75"]),
        "central/model189/AR100": float(e0_cars["AR_100"]),
    })

    wrapper = YOLOE(str(initial), task="detect")
    input_head = assert_promptable_head(wrapper, expected_embed=512)

    def log_epoch(trainer: Any) -> None:
        epoch = int(trainer.epoch) + 1
        metrics = getattr(trainer, "metrics", {}) or {}
        record: dict[str, float | int] = {"epoch": epoch}
        aliases_map = {
            "central/model189/AP": (
                "tp_metrics/mAP50-95(B)", "metrics/mAP50-95(B)", "metrics/mAP50-95"
            ),
            "central/model189/AP50": (
                "tp_metrics/mAP50(B)", "metrics/mAP50(B)", "metrics/mAP50"
            ),
            "central/model189/precision": (
                "tp_metrics/precision(B)", "metrics/precision(B)", "metrics/precision"
            ),
            "central/model189/recall": (
                "tp_metrics/recall(B)", "metrics/recall(B)", "metrics/recall"
            ),
        }
        for output_key, candidates in aliases_map.items():
            value = find_metric(metrics, *candidates)
            if value is not None:
                record[output_key] = value
        losses = getattr(trainer, "tloss", None)
        names = list(getattr(trainer, "loss_names", ()))
        if isinstance(losses, torch.Tensor):
            flat = losses.detach().float().cpu().reshape(-1).tolist()
            for index, value in enumerate(flat):
                label = names[index] if index < len(names) else f"loss_{index}"
                record[f"central/train/{label}"] = float(value)
        learning_rates = getattr(trainer, "lr", {}) or {}
        for key, value in learning_rates.items():
            converted = scalar(value)
            if converted is not None:
                record[f"central/lr/{key}"] = converted
        count = int(getattr(trainer, "_aux_count", 0))
        if count > 0:
            for key, value in getattr(trainer, "_aux_sums", {}).items():
                record[f"central/osp/{key}"] = float(value) / count
        run.log(record)

    wrapper.add_callback("on_fit_epoch_end", log_epoch)
    try:
        wrapper.train(
            trainer=trainer_class,
            data=str(paths["cars_yaml"]),
            epochs=args.epochs,
            batch=args.batch,
            nbs=args.nbs,
            imgsz=args.imgsz,
            device=args.device,
            workers=args.workers,
            optimizer="AdamW",
            lr0=args.lr0,
            lrf=args.lrf,
            weight_decay=5e-4,
            warmup_epochs=1.0,
            patience=0,
            close_mosaic=5,
            save=True,
            save_period=-1,
            val=True,
            val_interval=1,
            plots=False,
            cache=False,
            seed=args.seed,
            deterministic=True,
            amp=True,
            project=str(train_project),
            name=train_name,
            exist_ok=False,
            text_model="mobileclip:blt",
            load_vp=False,
            resume=False,
        )

        save_dir = Path(wrapper.trainer.save_dir).resolve()
        last = save_dir / "weights" / "last.pt"
        results_csv = save_dir / "results.csv"
        aux_csv = save_dir / "osp_aux.csv"
        for path in (last, results_csv, aux_csv):
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"Missing Central-OSP artifact: {path}")
        with results_csv.open("r", encoding="utf-8", newline="") as handle:
            epoch_rows = list(csv.DictReader(handle))
        if len(epoch_rows) != args.epochs:
            raise RuntimeError(f"Expected {args.epochs} result rows, got {len(epoch_rows)}")

        export_record = export_ordinary_checkpoint(initial, last, final_checkpoint)
        ordinary = YOLOE(str(final_checkpoint), task="detect")
        output_head = assert_promptable_head(ordinary, expected_embed=512)
        del ordinary, wrapper
        configure_fed_osp_runtime()
        gc.collect()
        torch.cuda.empty_cache()

        eval_script = script_dir / "evaluate_open_vocab.py"
        reports = {
            "stanford_model189": evaluate(
                script=eval_script, repo=repo, checkpoint=final_checkpoint,
                ann=paths["cars_ann"], images=paths["cars_images"],
                dataset="stanford_model189", evaluator="coco",
                output=out / "final_stanford_model189.json", batch=16,
                expected_classes=189,
            ),
            "coco_val": evaluate(
                script=eval_script, repo=repo, checkpoint=final_checkpoint,
                ann=paths["coco_ann"], images=paths["coco_images"],
                dataset="coco_val", evaluator="coco",
                output=out / "final_coco_val.json", batch=16,
            ),
            "minilvis_minival": evaluate(
                script=eval_script, repo=repo, checkpoint=final_checkpoint,
                ann=paths["lvis_ann"], images=paths["lvis_images"],
                dataset="minilvis_minival", evaluator="lvis",
                output=out / "final_minilvis_minival.json", batch=4,
            ),
        }
        final_ap50 = [float(reports[name]["metrics"]["AP50"]) for name in reports]
        h_ap50 = harmonic(final_ap50)
        final_log: dict[str, float | int] = {"epoch": args.epochs, "central/tradeoff/H_AP50": h_ap50}
        for name, report in reports.items():
            final_log[f"central/final/{name}_AP"] = float(report["metrics"]["AP"])
            final_log[f"central/final/{name}_AP50"] = float(report["metrics"]["AP50"])
        run.log(final_log)

        manifest = {
            "schema_version": 1,
            "status": "complete",
            "method": method_label,
            "federated": False,
            "aggregation": None,
            "training_data": "full Stanford Cars Model-189 central train split only",
            "COCO_or_miniLVIS_used_for_training_or_selection": False,
            "epochs": args.epochs,
            "physical_batch": args.batch,
            "nominal_batch": args.nbs,
            "gpus": 1,
            "teacher": "frozen original YOLOE; training-time only",
            "final_model_count": 1,
            "final_checkpoint_class": "ordinary promptable YOLOE",
            "protected_parameters": "RepRTA, box cv2, contrastive cv4, DFL",
            "retention_objective": "preserve semantic drift orthogonal to the Cars text subspace",
            "loss_balance": {
                "mode": args.balance_mode,
                "target_preservation_to_detection_ratio": args.balance_ratio,
                "ema_decay": args.balance_ema,
                "lambda_min": args.lambda_min,
                "lambda_max": args.lambda_max,
                "effective_ratio_safety_ceiling": args.ratio_ceiling,
            },
            "input_checkpoint": str(initial),
            "input_checkpoint_sha256": file_sha256(initial),
            "final_checkpoint": str(final_checkpoint),
            "final_checkpoint_sha256": export_record["sha256"],
            "input_head": input_head,
            "output_head": output_head,
            "results_csv": str(results_csv),
            "osp_aux_csv": str(aux_csv),
        }
        summary = {
            "experiment": f"{method_label}, Stanford Cars Model-189, 100 epochs",
            "reports": reports,
            "harmonic_mean_AP50": h_ap50,
            "baseline_zero_shot_AP50": {
                name: float(baseline[name]["metrics"]["AP50"])
                for name in ("stanford_model189", "coco_val", "minilvis_minival")
            },
            "final_checkpoint": str(final_checkpoint),
            "manifest": str(manifest_path),
        }
        write_json(manifest_path, manifest)
        write_json(summary_path, summary)

        run.summary["model189_AP50"] = final_ap50[0]
        run.summary["coco_AP50"] = final_ap50[1]
        run.summary["minilvis_AP50"] = final_ap50[2]
        run.summary["H_AP50"] = h_ap50
        run.summary["summary_json"] = str(summary_path)
        artifact = wandb.Artifact(f"{file_tag}-100ep-results", type="training-results")
        for path in (results_csv, aux_csv, summary_path, manifest_path):
            artifact.add_file(str(path), name=path.name)
        run.log_artifact(artifact)

        # Keep one ordinary final model only.  The training-only custom OSP
        # checkpoints are redundant and would otherwise waste home space.
        shutil.rmtree(save_dir / "weights", ignore_errors=True)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    except BaseException:
        run.summary["status"] = "failed"
        raise
    finally:
        run.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
