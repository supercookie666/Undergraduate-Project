#!/usr/bin/env python3
"""Train one Cars-only Fed-OSP client and emit an ordinary-state checkpoint."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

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
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--teacher-checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--name", default="local")
    parser.add_argument("--client-id", type=int, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--nbs", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--lr0", type=float, default=1e-4)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--warmup-epochs", type=float, default=1.0)
    parser.add_argument("--close-mosaic", type=int, default=0)
    parser.add_argument("--semantic-batch", type=int, default=2)
    parser.add_argument("--max-points-per-level", type=int, default=1024)
    parser.add_argument("--balance-ratio", type=float, default=0.5)
    parser.add_argument("--lambda-min", type=float, default=0.01)
    parser.add_argument("--lambda-max", type=float, default=100.0)
    parser.add_argument("--seed", type=int, required=True)
    return parser.parse_args()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    if not 1 <= args.client_id <= 4:
        raise ValueError("client-id must be in [1,4]")
    for name in ("epochs", "batch", "nbs", "semantic_batch", "max_points_per_level"):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if not 0 < args.balance_ratio <= 2:
        raise ValueError("balance-ratio must be in (0,2]")
    if not 0 <= args.lambda_min <= args.lambda_max:
        raise ValueError("invalid automatic-lambda limits")

    repo = bootstrap_repo(args.repo_root)
    assert repo is not None
    os.chdir(repo)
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

    assert_ultralytics_origin(repo)
    get_fed_osp_model_class()
    if "wandb" in SETTINGS:
        SETTINGS["wandb"] = False

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    teacher_checkpoint = Path(args.teacher_checkpoint).expanduser().resolve()
    data_yaml = Path(args.data).expanduser().resolve()
    for path in (checkpoint, teacher_checkpoint, data_yaml):
        if not path.is_file():
            raise FileNotFoundError(path)
    target_names = _ordered_dataset_names(yaml_load(data_yaml))
    if len(target_names) != 189:
        raise ValueError(f"Expected 189 Stanford Cars model classes, got {len(target_names)}")
    aliases = _all_aliases(target_names)
    cache_record = ensure_mobileclip_label_embeddings(
        repo_root=repo,
        text_model="mobileclip:blt",
        aliases=aliases,
        policy="ensure",
        device="cpu",
        expected_width=512,
    )
    cache = torch.load(cache_record["path"], map_location="cpu")
    target_embeddings = torch.stack([cache[name].float() for name in target_names], dim=0)
    configure_fed_osp_runtime(
        teacher_checkpoint=str(teacher_checkpoint),
        target_embeddings=target_embeddings,
        semantic_batch=args.semantic_batch,
        max_points_per_level=args.max_points_per_level,
        balance_ratio=args.balance_ratio,
        lambda_min=args.lambda_min,
        lambda_max=args.lambda_max,
    )
    trainer_class = get_fed_osp_trainer_class()

    wrapper = YOLOE(str(checkpoint), task="detect")
    input_head = assert_promptable_head(wrapper, expected_embed=512)
    wrapper.train(
        trainer=trainer_class,
        data=str(data_yaml),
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
        warmup_epochs=args.warmup_epochs,
        patience=0,
        close_mosaic=min(args.close_mosaic, args.epochs),
        save=True,
        save_period=-1,
        val=True,
        val_interval=1,
        plots=False,
        cache=False,
        seed=args.seed,
        deterministic=True,
        amp=True,
        project=str(Path(args.project).expanduser().resolve()),
        name=args.name,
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
            raise FileNotFoundError(f"Missing client artifact: {path}")
    checked = YOLOE(str(last), task="detect")
    output_head = assert_promptable_head(checked, expected_embed=512)
    manifest = {
        "schema_version": 1,
        "status": "complete",
        "method": "Fed-OSP",
        "prompt_preserving": True,
        "client_id": args.client_id,
        "training_data": "Stanford Cars Model-189 client partition only",
        "COCO_or_LVIS_used_for_training": False,
        "teacher_saved_or_aggregated": False,
        "final_inference_router": False,
        "protected_parameters": "RepRTA, box cv2, contrastive cv4, DFL",
        "loss": {
            "target": "Stanford Cars YOLOE detection loss",
            "retention": "orthogonal complement of Cars text subspace",
            "balance": "per-batch loss-magnitude automatic balancing",
            "balance_ratio": args.balance_ratio,
            "semantic_batch": args.semantic_batch,
            "max_points_per_level": args.max_points_per_level,
        },
        "input_checkpoint": str(checkpoint),
        "input_checkpoint_sha256": file_sha256(checkpoint),
        "teacher_checkpoint": str(teacher_checkpoint),
        "teacher_checkpoint_sha256": file_sha256(teacher_checkpoint),
        "last_checkpoint": str(last),
        "last_checkpoint_sha256": file_sha256(last),
        "input_head": input_head,
        "output_head": output_head,
        "results_csv": str(results_csv),
        "auxiliary_csv": str(aux_csv),
    }
    write_json(save_dir / "fed_osp_manifest.json", manifest)
    (save_dir / "weights" / "best.pt").unlink(missing_ok=True)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
