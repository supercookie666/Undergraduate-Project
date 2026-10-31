#!/usr/bin/env python3
"""Train one Stanford Cars client with stable Fed-RTEP v2."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from prompt_guard import assert_promptable_head, assert_ultralytics_origin, bootstrap_repo, file_sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--teacher-checkpoint", required=True)
    parser.add_argument("--probe-bank", required=True)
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
    parser.add_argument("--max-points-per-region", type=int, default=512)
    parser.add_argument("--background-weight", type=float, default=1.0)
    parser.add_argument("--foreground-weight", type=float, default=0.25)
    parser.add_argument("--budget-rms", type=float, default=0.20)
    parser.add_argument("--trigger-ratio", type=float, default=0.8)
    parser.add_argument("--gradient-cap-ratio", type=float, default=0.25)
    parser.add_argument("--branch-protected", action="store_true")
    parser.add_argument("--adaptive-pullback", action="store_true")
    parser.add_argument("--pullback-cap-ratio", type=float, default=1.0)
    parser.add_argument("--proximal-cap-ratio", type=float, default=0.10)
    parser.add_argument("--orthogonal-guard", action="store_true")
    parser.add_argument("--orthogonal-cap-ratio", type=float, default=0.50)
    parser.add_argument("--seed", type=int, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 1 <= args.client_id <= 4:
        raise ValueError("client-id must be in [1,4]")
    if min(args.epochs, args.batch, args.nbs, args.semantic_batch, args.max_points_per_region) < 1:
        raise ValueError("epochs, batch, nbs and guard sample sizes must be positive")
    if not 0 < args.budget_rms < 2 or not 0 < args.trigger_ratio <= 1:
        raise ValueError("invalid Fed-RTEP v2 guard threshold")
    if not 0 <= args.gradient_cap_ratio <= 1:
        raise ValueError("gradient-cap-ratio must be in [0,1]")
    if not 0 <= args.pullback_cap_ratio <= 2 or not 0 <= args.proximal_cap_ratio <= 1:
        raise ValueError("invalid adaptive pullback or proximal cap")
    if not 0 <= args.orthogonal_cap_ratio <= 2:
        raise ValueError("orthogonal-cap-ratio must be in [0,2]")
    if args.adaptive_pullback and args.orthogonal_guard:
        raise ValueError("full-vector and orthogonal guards are mutually exclusive")

    repo = bootstrap_repo(args.repo_root)
    assert repo is not None
    os.chdir(repo)
    from fed_rtep_v2_modules import configure_fed_rtep_v2_runtime, get_fed_rtep_v2_trainer_class
    from train_prompt_preserving import _all_aliases, _ordered_dataset_names, ensure_mobileclip_label_embeddings
    from ultralytics import YOLOE
    from ultralytics.utils import SETTINGS, yaml_load

    assert_ultralytics_origin(repo)
    if "wandb" in SETTINGS:
        SETTINGS["wandb"] = False
    paths = {
        "checkpoint": Path(args.checkpoint).expanduser().resolve(),
        "teacher": Path(args.teacher_checkpoint).expanduser().resolve(),
        "probes": Path(args.probe_bank).expanduser().resolve(),
        "data": Path(args.data).expanduser().resolve(),
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    target_names = _ordered_dataset_names(yaml_load(paths["data"]))
    if len(target_names) != 189:
        raise ValueError(f"Expected 189 Stanford Cars model classes, got {len(target_names)}")
    ensure_mobileclip_label_embeddings(
        repo_root=repo,
        text_model="mobileclip:blt",
        aliases=_all_aliases(target_names),
        policy="ensure",
        device="cpu",
        expected_width=512,
    )

    configure_fed_rtep_v2_runtime(
        teacher_checkpoint=str(paths["teacher"]),
        anchor_checkpoint=str(paths["checkpoint"]),
        probe_bank=str(paths["probes"]),
        semantic_batch=args.semantic_batch,
        max_points_per_region=args.max_points_per_region,
        background_weight=args.background_weight,
        foreground_weight=args.foreground_weight,
        budget_rms=args.budget_rms,
        trigger_ratio=args.trigger_ratio,
        gradient_cap_ratio=args.gradient_cap_ratio,
        branch_protected=args.branch_protected,
        adaptive_pullback=args.adaptive_pullback,
        pullback_cap_ratio=args.pullback_cap_ratio,
        proximal_cap_ratio=args.proximal_cap_ratio,
        orthogonal_guard=args.orthogonal_guard,
        orthogonal_cap_ratio=args.orthogonal_cap_ratio,
    )
    trainer_class = get_fed_rtep_v2_trainer_class()
    wrapper = YOLOE(str(paths["checkpoint"]), task="detect")
    input_head = assert_promptable_head(wrapper, expected_embed=512)
    wrapper.train(
        trainer=trainer_class,
        data=str(paths["data"]),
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
    last = save_dir / "weights/last.pt"
    results_csv = save_dir / "results.csv"
    aux_csv = save_dir / "rtep_v2_aux.csv"
    alpha_report = save_dir / "rtep_v2_safe_alpha.json"
    wrapper.trainer.export_safe_alpha(alpha_report, last)
    for path in (last, results_csv, aux_csv, alpha_report):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing Fed-RTEP v2 client artifact: {path}")
    checked = YOLOE(str(last), task="detect")
    output_head = assert_promptable_head(checked, expected_embed=512)
    manifest = {
        "schema_version": 2,
        "status": "complete",
        "method": "Fed-RTEP-v2",
        "client_id": args.client_id,
        "prompt_preserving": True,
        "training_data": "Stanford Cars Model-189 client partition only",
        "COCO_or_LVIS_used_for_training_or_calibration": False,
        "old_class_names_used_for_guard": False,
        "post_step_parameter_edit": False,
        "branch_protected": args.branch_protected,
        "adaptive_pullback": args.adaptive_pullback,
        "pullback_cap_ratio": args.pullback_cap_ratio,
        "proximal_cap_ratio": args.proximal_cap_ratio,
        "orthogonal_guard": args.orthogonal_guard,
        "orthogonal_cap_ratio": args.orthogonal_cap_ratio,
        "final_inference_models": 1,
        "input_checkpoint": str(paths["checkpoint"]),
        "input_checkpoint_sha256": file_sha256(paths["checkpoint"]),
        "teacher_checkpoint": str(paths["teacher"]),
        "teacher_checkpoint_sha256": file_sha256(paths["teacher"]),
        "last_checkpoint": str(last),
        "last_checkpoint_sha256": file_sha256(last),
        "safe_alpha_report": str(alpha_report),
        "input_head": input_head,
        "output_head": output_head,
    }
    manifest_path = save_dir / "fed_rtep_v2_manifest.json"
    temporary = manifest_path.with_name(f".{manifest_path.name}.tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, manifest_path)
    (save_dir / "weights/best.pt").unlink(missing_ok=True)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
