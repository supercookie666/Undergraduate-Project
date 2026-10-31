#!/usr/bin/env python3
"""Fine-tune an unfused THU-MIG YOLOE detection checkpoint with text prompts.

The script is intentionally usable for both a central baseline and one FL
client.  It starts a fresh optimizer from the supplied round checkpoint; an FL
orchestrator remains responsible for aggregation.  Multi-GPU ``--device
0,1,2,3`` uses Ultralytics' DDP launcher.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from prompt_guard import (
    PromptabilityError,
    assert_promptable_head,
    assert_ultralytics_origin,
    bootstrap_repo,
    file_sha256,
    head_signature,
    normalize_vocabulary,
    state_digest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True, help="THU-MIG/yoloe checkout")
    parser.add_argument("--checkpoint", required=True, help="unfused *-det.pt checkpoint")
    parser.add_argument("--data", required=True, help="one ordinary YOLO detection YAML")
    parser.add_argument("--mode", choices=("central", "client"), default="central")
    parser.add_argument("--client-id", help="required when --mode client")
    parser.add_argument("--project", required=True, help="absolute output project directory")
    parser.add_argument("--name", required=True, help="unique Ultralytics run directory name")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=64, help="global batch under DDP")
    parser.add_argument("--nbs", type=int, default=64, help="nominal batch used for gradient accumulation")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0", help="e.g. 0 or 0,1,2,3")
    parser.add_argument("--workers", type=int, default=8, help="workers per DDP rank")
    parser.add_argument("--optimizer", default="AdamW")
    parser.add_argument("--lr0", type=float, default=1e-4)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--warmup-epochs", type=float, default=1.0)
    parser.add_argument(
        "--warmup-bias-lr",
        type=float,
        default=0.1,
        help="Ultralytics bias-parameter learning rate at the start of warm-up.",
    )
    parser.add_argument("--patience", type=int, default=0, help="0 disables early stop")
    parser.add_argument("--close-mosaic", type=int, default=5)
    parser.add_argument(
        "--freeze",
        type=int,
        default=0,
        help=(
            "Freeze YOLOE layers [0, freeze). For yoloe-v8l-det, 10 freezes "
            "the backbone and 22 freezes backbone+PAN so only YOLOEDetect trains."
        ),
    )
    parser.add_argument("--save-period", type=int, default=-1)
    parser.add_argument("--val-interval", type=int, default=1)
    parser.add_argument("--cache", choices=("false", "disk", "ram"), default="false")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--val", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--plots", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--exist-ok", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--expected-classes", type=int, default=48)
    parser.add_argument("--expected-embed", type=int, default=512)
    parser.add_argument("--text-model", default="mobileclip:blt")
    parser.add_argument(
        "--embedding-cache-policy",
        choices=("ensure", "check"),
        default="ensure",
        help="ensure adds missing dataset aliases; check is read-only",
    )
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument("--wandb-project", required=True)
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-group", default="prompt-preserving-yoloe")
    parser.add_argument("--wandb-job-type")
    parser.add_argument("--wandb-run-id", help="stable ID for DDP child + CSV upload")
    parser.add_argument("--wandb-run-name", help="W&B display name independent of the filesystem run name")
    parser.add_argument(
        "--trainer-wandb",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="disable for FL clients so Ultralytics does not turn the output path into a W&B project",
    )
    parser.add_argument(
        "--wandb-mode", choices=("online", "offline", "disabled"), default="online"
    )
    parser.add_argument("--wandb-required", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def _ordered_dataset_names(data: Mapping[str, Any]) -> list[str]:
    raw = data.get("names")
    if isinstance(raw, list):
        names = [str(value) for value in raw]
    elif isinstance(raw, dict):
        try:
            keys = sorted(raw, key=lambda value: int(value))
        except (TypeError, ValueError) as exc:
            raise ValueError("Dataset names dict keys must be integer-like") from exc
        names = [str(raw[key]) for key in keys]
    else:
        raise ValueError("Dataset YAML must contain a names list/dict")
    if not names:
        raise ValueError("Dataset vocabulary is empty")
    return names


def _all_aliases(class_names: Sequence[str]) -> list[str]:
    aliases: list[str] = []
    for class_name in class_names:
        aliases.extend(alias.strip() for alias in class_name.split("/") if alias.strip())
    return normalize_vocabulary(aliases)


def _atomic_torch_save(value: Any, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def ensure_mobileclip_label_embeddings(
    *,
    repo_root: Path,
    text_model: str,
    aliases: Sequence[str],
    policy: str,
    device: str,
    expected_width: int,
) -> dict[str, Any]:
    """Ensure RandomLoadText can resolve every Base-class name/alias.

    These cache values must be *raw* MobileCLIP ``encode_text`` features, just
    like official ``tools/generate_label_embedding.py``.  The YOLOE head applies
    RepRTA later in ``get_tpe`` during the training forward pass.
    """

    from filelock import FileLock

    tools_root = repo_root / "tools"
    cache_dir = tools_root / text_model
    cache_path = cache_dir / "train_label_embeddings.pt"
    required = (
        tools_root / "global_grounding_neg_cat.json",
        cache_dir / "global_grounding_neg_embeddings.pt",
        repo_root / "mobileclip_blt.pt",
    )
    missing_files = [str(path) for path in required if not path.is_file()]
    if missing_files:
        raise FileNotFoundError(
            "Official RandomLoadText/MobileCLIP prerequisites are missing: "
            + ", ".join(missing_files)
        )
    cache_dir.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(cache_path) + ".lock", timeout=600)
    with lock:
        if cache_path.is_file():
            cache = torch.load(cache_path, map_location="cpu")
            if not isinstance(cache, dict):
                raise TypeError(f"Expected dict in {cache_path}, got {type(cache).__name__}")
        else:
            cache = {}
        missing_aliases = [name for name in aliases if name not in cache]
        if missing_aliases and policy == "check":
            raise KeyError(
                f"{cache_path} lacks {len(missing_aliases)} names: {missing_aliases}"
            )
        if missing_aliases:
            from ultralytics.nn.text_model import build_text_model

            text_encoder = build_text_model(text_model, device=device)
            text_encoder.eval()
            with torch.inference_mode():
                tokens = text_encoder.tokenize(missing_aliases)
                encoded_batches = [
                    text_encoder.encode_text(token_batch)
                    for token_batch in tokens.split(512)
                ]
                embeddings = torch.cat(encoded_batches, dim=0).detach().cpu()
            if embeddings.ndim != 2:
                raise PromptabilityError(
                    f"Unexpected raw MobileCLIP tensor shape: {tuple(embeddings.shape)}"
                )
            if embeddings.shape[0] != len(missing_aliases):
                raise PromptabilityError("Text encoder returned the wrong vocabulary length")
            for index, name in enumerate(missing_aliases):
                cache[name] = embeddings[index]
            _atomic_torch_save(cache, cache_path)
    malformed = [
        name
        for name in aliases
        if not isinstance(cache[name], torch.Tensor) or cache[name].ndim != 1
    ]
    if malformed:
        raise PromptabilityError(f"Malformed cached label embeddings: {malformed}")
    widths = {int(cache[name].shape[0]) for name in aliases}
    if len(widths) != 1:
        raise PromptabilityError(f"Inconsistent cached embedding widths: {sorted(widths)}")
    if widths != {expected_width}:
        raise PromptabilityError(
            f"Expected raw text width {expected_width}, cache has {sorted(widths)}"
        )
    return {
        "path": str(cache_path),
        "sha256": file_sha256(cache_path),
        "aliases": len(aliases),
        "added": missing_aliases,
        "width": next(iter(widths)),
    }


def _atomic_json_dump(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _checkpoint_record(path: Path, yoloe_class: Any, expected_embed: int) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Trainer did not write checkpoint: {path}")
    loaded = yoloe_class(str(path), task="detect")
    signature = assert_promptable_head(loaded, expected_embed=expected_embed)
    return {
        "path": str(path.resolve()),
        "sha256": file_sha256(path),
        "state_sha256": state_digest(loaded),
        "head": signature,
    }


def configure_wandb(args: argparse.Namespace) -> str:
    if args.wandb_required and args.wandb_mode == "disabled":
        raise ValueError("--wandb-required conflicts with --wandb-mode disabled")
    if args.wandb_required and importlib.util.find_spec("wandb") is None:
        raise ModuleNotFoundError("wandb is required; install it before submitting the job")
    run_id = args.wandb_run_id or uuid.uuid4().hex[:12]
    values = {
        "WANDB_PROJECT": args.wandb_project,
        "WANDB_RUN_GROUP": args.wandb_group,
        "WANDB_JOB_TYPE": args.wandb_job_type or args.mode,
        "WANDB_NAME": args.wandb_run_name or args.name,
        "WANDB_MODE": args.wandb_mode,
        "WANDB_RUN_ID": run_id,
        "WANDB_RESUME": "allow",
    }
    if args.wandb_entity:
        values["WANDB_ENTITY"] = args.wandb_entity
    os.environ.update(values)
    return run_id


def upload_results_csv_to_wandb(
    *, args: argparse.Namespace, run_id: str, manifest_path: Path, results_csv: Path
) -> None:
    """Guarantee CSV curves/artifact even if an integration version only logs metrics."""

    if args.wandb_mode == "disabled":
        if args.wandb_required:
            raise ValueError("--wandb-required conflicts with --wandb-mode disabled")
        return
    import wandb

    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        id=run_id,
        resume="allow",
        name=args.wandb_run_name or args.name,
        group=args.wandb_group,
        job_type=args.wandb_job_type or args.mode,
        mode=args.wandb_mode,
    )
    try:
        run.define_metric("results_csv/epoch")
        run.define_metric("results_csv/*", step_metric="results_csv/epoch")
        with results_csv.open("r", encoding="utf-8", newline="") as handle:
            for fallback_epoch, row in enumerate(csv.DictReader(handle), start=1):
                values: dict[str, float] = {}
                for raw_key, raw_value in row.items():
                    if raw_key is None or raw_value is None or not raw_value.strip():
                        continue
                    try:
                        values[f"results_csv/{raw_key.strip()}"] = float(raw_value)
                    except ValueError:
                        continue
                if values:
                    values.setdefault("results_csv/epoch", float(fallback_epoch))
                    run.log(values)
        artifact_name = (args.wandb_run_name or args.name).replace("/", "-")
        artifact = wandb.Artifact(f"{artifact_name}-training-files", type="training-results")
        artifact.add_file(str(results_csv), name="results.csv")
        artifact.add_file(str(manifest_path), name="prompt_preserving_manifest.json")
        run.log_artifact(artifact)
        run.summary["promptability_manifest"] = str(manifest_path)
        run.summary["results_csv_sha256"] = file_sha256(results_csv)
    finally:
        run.finish()


def main() -> int:
    args = parse_args()
    if args.mode == "client" and not args.client_id:
        raise ValueError("--client-id is required in client mode")
    if args.epochs < 1 or args.batch < 1 or args.nbs < 1 or args.workers < 0:
        raise ValueError("epochs/batch/nbs must be positive and workers non-negative")
    if args.expected_classes < 1:
        raise ValueError("--expected-classes must be positive")
    if args.freeze < 0:
        raise ValueError("--freeze must be non-negative")

    repo_root = bootstrap_repo(args.repo_root)
    assert repo_root is not None
    # RandomLoadText uses repository-relative tools/... paths.
    os.chdir(repo_root)

    from ultralytics import YOLOE
    from ultralytics.models.yolo.yoloe.train import YOLOETrainer
    from ultralytics.utils import SETTINGS, yaml_load

    assert_ultralytics_origin(repo_root)
    if "wandb" in SETTINGS:
        # FL clients disable only the Ultralytics callback because that callback
        # treats the filesystem output path as a W&B project. Their verified
        # results.csv is uploaded manually to the explicit condition project.
        SETTINGS["wandb"] = args.trainer_wandb and args.wandb_mode != "disabled"
    run_id = configure_wandb(args)

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    data_path = Path(args.data).expanduser().resolve()
    project = Path(args.project).expanduser().resolve()
    if not checkpoint.is_file() or checkpoint.suffix != ".pt":
        raise FileNotFoundError(f"Checkpoint is not a local .pt file: {checkpoint}")
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")
    data = yaml_load(data_path)
    class_names = _ordered_dataset_names(data)
    if len(class_names) != args.expected_classes:
        raise ValueError(
            f"Expected {args.expected_classes} Base classes, YAML has {len(class_names)}"
        )
    aliases = _all_aliases(class_names)

    model = YOLOE(str(checkpoint), task="detect")
    input_head = assert_promptable_head(model, expected_embed=args.expected_embed)
    input_record = {
        "path": str(checkpoint),
        "sha256": file_sha256(checkpoint),
        "state_sha256": state_digest(model),
        "head": input_head,
    }
    embedding_cache = ensure_mobileclip_label_embeddings(
        repo_root=repo_root,
        text_model=args.text_model,
        aliases=aliases,
        policy=args.embedding_cache_policy,
        device=args.embedding_device,
        expected_width=args.expected_embed,
    )
    assert_promptable_head(model, expected_embed=args.expected_embed)

    # Ultralytics' native periodic-save condition is zero-based (epoch 0, N,
    # 2N, ...), while experiment reports use completed epochs (N, 2N, ...).
    # Copy last.pt after the requested completed epochs so downstream E1
    # evaluation receives exactly epoch N, 2N, ... without an off-by-one.
    if args.save_period > 0:
        def save_completed_epoch(trainer: Any) -> None:
            completed_epoch = int(trainer.epoch) + 1
            if completed_epoch % args.save_period:
                return
            source = Path(trainer.last)
            destination = Path(trainer.wdir) / f"epoch{trainer.epoch}.pt"
            if not source.is_file():
                raise FileNotFoundError(f"Cannot preserve periodic checkpoint: {source}")
            shutil.copy2(source, destination)

        model.add_callback("on_model_save", save_completed_epoch)

    cache_value: bool | str = False if args.cache == "false" else args.cache
    model.train(
        trainer=YOLOETrainer,
        data=str(data_path),
        epochs=args.epochs,
        batch=args.batch,
        nbs=args.nbs,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        warmup_bias_lr=args.warmup_bias_lr,
        patience=args.patience,
        close_mosaic=min(args.close_mosaic, args.epochs),
        freeze=args.freeze,
        save=True,
        # Periodic files are handled by save_completed_epoch above to use
        # completed-epoch numbering rather than Ultralytics' zero-based rule.
        save_period=-1,
        val=args.val,
        val_interval=args.val_interval,
        plots=args.plots,
        cache=cache_value,
        seed=args.seed,
        deterministic=args.deterministic,
        amp=args.amp,
        project=str(project),
        name=args.name,
        exist_ok=args.exist_ok,
        text_model=args.text_model,
        load_vp=False,
        resume=False,
    )

    rank = int(os.getenv("RANK", os.getenv("SLURM_PROCID", "-1")))
    if rank not in {-1, 0}:
        return 0
    save_dir = Path(model.trainer.save_dir).resolve()
    results_csv = save_dir / "results.csv"
    if not results_csv.is_file():
        raise FileNotFoundError(f"Missing training curve file: {results_csv}")
    last = save_dir / "weights" / "last.pt"
    best = save_dir / "weights" / "best.pt"
    last_record = _checkpoint_record(last, YOLOE, args.expected_embed)
    best_record = _checkpoint_record(best, YOLOE, args.expected_embed) if best.is_file() else None
    manifest_path = save_dir / "prompt_preserving_manifest.json"
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "artifacts_validated_wandb_pending",
        "prompt_preserving": True,
        "trainer": "ultralytics.models.yolo.yoloe.train.YOLOETrainer",
        "mode": args.mode,
        "client_id": args.client_id,
        "repo_root": str(repo_root),
        "ultralytics_origin": str(assert_ultralytics_origin(repo_root)),
        "data": str(data_path),
        "class_count": len(class_names),
        "aliases": aliases,
        "input_checkpoint": input_record,
        "last_checkpoint": last_record,
        "best_checkpoint": best_record,
        "results_csv": {
            "path": str(results_csv),
            "sha256": file_sha256(results_csv),
        },
        "embedding_cache": embedding_cache,
        "wandb": {
            "project": args.wandb_project,
            "entity": args.wandb_entity,
            "group": args.wandb_group,
            "run_id": run_id,
            "mode": args.wandb_mode,
            "run_name": args.wandb_run_name or args.name,
            "trainer_integration": args.trainer_wandb,
            "results_csv_uploaded": False,
        },
        "train_args": {
            key: value
            for key, value in vars(args).items()
            if key not in {"wandb_entity"}
        },
    }
    _atomic_json_dump(manifest, manifest_path)
    try:
        upload_results_csv_to_wandb(
            args=args,
            run_id=run_id,
            manifest_path=manifest_path,
            results_csv=results_csv,
        )
        manifest["wandb"]["results_csv_uploaded"] = args.wandb_mode != "disabled"
        manifest["status"] = "complete"
        _atomic_json_dump(manifest, manifest_path)
    except Exception as exc:  # noqa: BLE001 - required mode deliberately fails the job
        manifest["wandb"]["upload_error"] = repr(exc)
        _atomic_json_dump(manifest, manifest_path)
        if args.wandb_required:
            raise
        print("WARNING: W&B CSV upload failed", file=sys.stderr)
        manifest["status"] = "complete"
        _atomic_json_dump(manifest, manifest_path)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
