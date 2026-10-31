"""Fail-fast validation for the Nano4 Central Full-FT experiment.

This performs only metadata/configuration checks.  It does not instantiate the
model, load tensors to a GPU, run inference, or modify datasets/checkpoints.
"""

from __future__ import annotations
import os as _research_os  # Publication: configurable private paths.

import argparse
import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path

from mmengine.config import Config


def require_file(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Missing or empty required file: {path}")


def model_signature(cfg: Config) -> dict:
    model = cfg.model
    return {
        "model": model.type,
        "backbone": model.backbone.type,
        "language_model": model.language_model.type,
        "bbox_head": model.bbox_head.type,
        "num_queries": int(model.num_queries),
    }


def inspect_dataset(name: str, annotation: Path, image_root: Path) -> dict:
    require_file(annotation)
    with annotation.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    images = data.get("images", [])
    categories = data.get("categories", [])
    annotations = data.get("annotations", [])
    if not images or not categories:
        raise RuntimeError(f"Dataset {name} has no images or categories")

    # Full Cars verification is cheap and protects the only training dataset.
    # Retention datasets were already fully exercised by the zero-shot job, so
    # sample their endpoints to avoid a slow metadata walk on the login FS.
    candidates = images if name.startswith("cars_") else images[:20] + images[-20:]
    missing = [
        str(image_root / item["file_name"])
        for item in candidates
        if not (image_root / item["file_name"]).is_file()
    ]
    if missing:
        raise RuntimeError(
            f"Dataset {name} has missing images; first examples: {missing[:3]}"
        )
    return {
        "images": len(images),
        "annotations": len(annotations),
        "categories": len(categories),
        "verified_image_paths": len(candidates),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output-parent", type=Path, required=True)
    parser.add_argument("--min-free-gb", type=float, default=14.0)
    args = parser.parse_args()

    repo = args.repo.resolve()
    runtime = args.runtime.resolve()
    args.output_parent.mkdir(parents=True, exist_ok=True)

    required = [
        runtime / "checkpoints/groundingCLIP_NoTextSA_o365v1_epoch_20.pth",
        runtime / "work_dirs/o365e20_zeroshot_491231/metrics_summary_final.txt",
        repo / "tools/train.py",
        repo / "tools/test.py",
        repo / "tools/test_numpy_compat.py",
        repo / "tools/collect_central_fullft_metrics.py",
        repo / "jobs/13_run_central_fullft_model189_20e.slurm",
    ]
    for path in required:
        require_file(path)

    config_paths = {
        "train": repo / "configs/nano4/central_fullft_o365e20_model189_20e.py",
        "cars": repo / "configs/nano4/o365e20_zeroshot_cars_model189.py",
        "coco": repo / "configs/nano4/o365e20_zeroshot_coco.py",
        "minilvis": repo / "configs/nano4/o365e20_zeroshot_minilvis.py",
    }
    for path in config_paths.values():
        require_file(path)
    configs = {name: Config.fromfile(path) for name, path in config_paths.items()}

    train = configs["train"]
    expected_signature = model_signature(train)
    for name in ("cars", "coco", "minilvis"):
        signature = model_signature(configs[name])
        if signature != expected_signature:
            raise RuntimeError(
                f"Model signature mismatch for {name}: {signature} != {expected_signature}"
            )

    slurm_job_path = repo / "jobs/13_run_central_fullft_model189_20e.slurm"
    slurm_active_lines = "\n".join(
        line
        for line in slurm_job_path.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    )

    checks = {
        "max_epochs": train.train_cfg.max_epochs == 20,
        "cars_val_interval": train.train_cfg.val_interval == 2,
        "cars_only_val_loop": train.val_cfg.type == "ValLoop",
        "batch_size": train.train_dataloader.batch_size == 8,
        "learning_rate": train.optim_wrapper.optimizer.lr == 1e-4,
        "lr_milestone": train.param_scheduler[1].milestones == [15],
        "checkpoint_interval": train.default_hooks.checkpoint.interval == 5,
        "checkpoint_keep_count": train.default_hooks.checkpoint.max_keep_ckpts == 4,
        "checkpoint_without_optimizer": (
            train.default_hooks.checkpoint.save_optimizer is False
        ),
        "full_precision_optimizer": (
            train.optim_wrapper.get("type", "OptimWrapper") == "OptimWrapper"
        ),
        "invalid_loss_guard_every_iteration": any(
            hook.get("type") == "CheckInvalidLossHook"
            and hook.get("interval") == 1
            for hook in train.get("custom_hooks", [])
        ),
        "slurm_amp_flag_disabled": "--amp" not in slurm_active_lines,
    }

    # WandbVisBackend first initializes W&B with init_kwargs.config and then
    # calls run.config.update() with the complete MMEngine config.  A duplicate
    # top-level key (for example, a string-valued custom ``model`` key versus
    # MMEngine's dict-valued ``model`` key) makes W&B abort before training.
    wandb_backend = next(
        backend
        for backend in train.vis_backends
        if backend.get("type") == "WandbVisBackend"
    )
    custom_wandb_config = wandb_backend.get("init_kwargs", {}).get("config", {})
    wandb_key_overlap = sorted(set(custom_wandb_config) & set(train.keys()))
    checks["wandb_config_has_no_top_level_collision"] = not wandb_key_overlap
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        detail = (
            f"; W&B overlapping keys={wandb_key_overlap}"
            if wandb_key_overlap
            else ""
        )
        raise RuntimeError(f"Training configuration checks failed: {failed}{detail}")

    # Exercise the same two-stage W&B config merge performed by
    # WandbVisBackend, but force offline mode so this creates neither a public
    # run nor any network traffic.  This catches serialization errors as well
    # as key/value collisions before GPU training begins.
    import wandb

    with tempfile.TemporaryDirectory(prefix="slground_wandb_preflight_") as tmpdir:
        init_kwargs = dict(wandb_backend.get("init_kwargs", {}))
        init_kwargs.update(
            mode="offline",
            dir=tmpdir,
            id=f"preflight-{uuid.uuid4().hex}",
            name="preflight-config-merge",
            resume="never",
            settings=wandb.Settings(silent=True),
        )
        run = wandb.init(**init_kwargs)
        if run is None:
            raise RuntimeError("W&B offline config-merge preflight did not create a run")
        try:
            run.config.update(train.to_dict())
        except Exception as exc:
            raise RuntimeError(f"W&B full-config merge preflight failed: {exc}") from exc
        finally:
            run.finish()
    checks["wandb_offline_full_config_merge"] = True

    data_root = Path(_research_os.path.expandvars('${DATA_ROOT}'))
    datasets = {
        "cars_train": inspect_dataset(
            "cars_train",
            data_root / "stanford_car_model189/annotations/train.json",
            data_root / "stanford_car_model189/images/train",
        ),
        "cars_val": inspect_dataset(
            "cars_val",
            data_root / "stanford_car_model189/annotations/val.json",
            data_root / "stanford_car_model189/images/train",
        ),
        "coco_val": inspect_dataset(
            "coco_val",
            data_root / "coco/annotations/instances_val2017.json",
            data_root / "coco/val2017",
        ),
        "minilvis": inspect_dataset(
            "minilvis",
            data_root / "minilvis/annotations/lvis_v1_minival_inserted_image_name.json",
            data_root / "minilvis",
        ),
    }
    if datasets["cars_train"]["categories"] != 189:
        raise RuntimeError("Cars training split does not contain 189 categories")
    if datasets["cars_val"]["categories"] != 189:
        raise RuntimeError("Cars validation split does not contain 189 categories")

    usage = shutil.disk_usage(args.output_parent)
    free_gb = usage.free / (1024**3)
    if free_gb < args.min_free_gb:
        raise RuntimeError(
            f"Insufficient free space at {args.output_parent}: "
            f"{free_gb:.2f} GiB < required {args.min_free_gb:.2f} GiB"
        )

    netrc_path = Path.home() / ".netrc"
    wandb_auth_present = bool(
        os.environ.get("WANDB_API_KEY")
        or (
            netrc_path.is_file()
            and "api.wandb.ai" in netrc_path.read_text(errors="ignore")
        )
    )
    if not wandb_auth_present:
        raise RuntimeError("No W&B authentication found in WANDB_API_KEY or ~/.netrc")

    checkpoint_bytes = required[0].stat().st_size
    # Four periodic model-only snapshots, one best snapshot, and allowance for
    # a transient replacement best snapshot plus logs/configs.
    peak_estimate_gb = (checkpoint_bytes * 6) / (1024**3) + 0.5
    print(
        json.dumps(
            {
                "status": "PASS",
                "model_signature": expected_signature,
                "training_checks": checks,
                "datasets": datasets,
                "output_filesystem_free_gib": round(free_gb, 2),
                "minimum_required_free_gib": args.min_free_gb,
                "estimated_peak_output_gib": round(peak_estimate_gb, 2),
                "wandb_auth_present": wandb_auth_present,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
