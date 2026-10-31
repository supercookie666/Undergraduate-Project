#!/usr/bin/env python3
"""Train one prompt-preserving Fed-ZeroGuard client on one GPU."""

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
    parser.add_argument("--source-images", required=True)
    parser.add_argument("--source-ann", required=True)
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
    parser.add_argument("--source-batch", type=int, default=2)
    parser.add_argument("--source-vocab-size", type=int, default=80)
    parser.add_argument("--lambda-feature", type=float, default=1.0)
    parser.add_argument("--lambda-response", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--topk", type=int, default=128)
    parser.add_argument("--seed", type=int, required=True)
    return parser.parse_args()


def category_names(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    categories = sorted(payload.get("categories", []), key=lambda item: int(item["id"]))
    names = [str(item["name"]).strip() for item in categories]
    if not names or len(names) != len(set(names)):
        raise ValueError(f"Invalid category vocabulary in {path}")
    return names


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    if not 1 <= args.client_id <= 4:
        raise ValueError("client-id must be in [1,4]")
    for name in ("epochs", "batch", "nbs", "source_batch", "source_vocab_size", "topk"):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if min(args.lambda_feature, args.lambda_response) < 0:
        raise ValueError("distillation weights must be non-negative")

    repo = bootstrap_repo(args.repo_root)
    assert repo is not None
    os.chdir(repo)
    from fed_zeroguard_modules import (
        configure_fed_zeroguard_runtime,
        get_fed_zeroguard_model_class,
        get_fed_zeroguard_trainer_class,
    )
    from train_prompt_preserving import (
        _all_aliases,
        _ordered_dataset_names,
        ensure_mobileclip_label_embeddings,
    )
    from ultralytics import YOLOE
    from ultralytics.utils import SETTINGS, yaml_load

    assert_ultralytics_origin(repo)
    get_fed_zeroguard_model_class()
    if "wandb" in SETTINGS:
        SETTINGS["wandb"] = False

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    teacher_checkpoint = Path(args.teacher_checkpoint).expanduser().resolve()
    data_yaml = Path(args.data).expanduser().resolve()
    source_images = Path(args.source_images).expanduser().resolve()
    source_ann = Path(args.source_ann).expanduser().resolve()
    for path in (checkpoint, teacher_checkpoint, data_yaml, source_ann):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not source_images.is_dir():
        raise FileNotFoundError(source_images)

    target_names = _ordered_dataset_names(yaml_load(data_yaml))
    if len(target_names) != 189:
        raise ValueError(f"Expected 189 Stanford Cars model classes, got {len(target_names)}")
    source_names = category_names(source_ann)
    if len(source_names) != 80:
        raise ValueError(f"Expected 80 COCO classes, got {len(source_names)}")
    aliases = list(dict.fromkeys([*_all_aliases(target_names), *source_names]))
    cache_record = ensure_mobileclip_label_embeddings(
        repo_root=repo,
        text_model="mobileclip:blt",
        aliases=aliases,
        # The first client that sees a missing alias creates it under the
        # helper's file lock; the other concurrent clients then read it.
        policy="ensure",
        device="cpu",
        expected_width=512,
    )
    cache = torch.load(cache_record["path"], map_location="cpu")
    source_embeddings = torch.stack([cache[name].float() for name in source_names], dim=0)
    configure_fed_zeroguard_runtime(
        teacher_checkpoint=str(teacher_checkpoint),
        source_images=str(source_images),
        source_embeddings=source_embeddings,
        source_batch=args.source_batch,
        source_vocab_size=args.source_vocab_size,
        lambda_feature=args.lambda_feature,
        lambda_response=args.lambda_response,
        temperature=args.temperature,
        topk=args.topk,
    )
    trainer_class = get_fed_zeroguard_trainer_class()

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
    aux_csv = save_dir / "zeroguard_aux.csv"
    for path in (last, results_csv, aux_csv):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing client artifact: {path}")
    checked = YOLOE(str(last), task="detect")
    output_head = assert_promptable_head(checked, expected_embed=512)
    manifest = {
        "schema_version": 1,
        "status": "complete",
        "method": "Fed-ZeroGuard",
        "prompt_preserving": True,
        "client_id": args.client_id,
        "all_student_parameters_trainable": True,
        "teacher_saved_or_aggregated": False,
        "source_dataset": "COCO train2017 images with 80-category text vocabulary",
        "source_labels_used": False,
        "loss": {
            "target": "Stanford Cars YOLOE detection loss",
            "feature": "P3/P4/P5 normalized feature distillation",
            "response": "teacher-topK class and raw-DFL response distillation",
            "lambda_feature": args.lambda_feature,
            "lambda_response": args.lambda_response,
            "temperature": args.temperature,
            "topk_per_level": args.topk,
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
    write_json(save_dir / "fed_zeroguard_manifest.json", manifest)
    # Local best.pt is not used by FedAvg and doubles transient storage.
    (save_dir / "weights" / "best.pt").unlink(missing_ok=True)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
