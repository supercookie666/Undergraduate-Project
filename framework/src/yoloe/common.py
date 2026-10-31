from pathlib import Path

import torch
from ultralytics.utils import yaml_load


def normalize_device(device: str | int | None) -> str:
    if device is None:
        return "cpu"
    if isinstance(device, int):
        return str(device)
    return str(device)


def load_dataset_names(data_path: str):
    data = yaml_load(data_path)
    names = data.get("names", [])
    if isinstance(names, dict):
        return [names[idx] for idx in sorted(names)]
    if isinstance(names, list):
        return names
    raise ValueError(f"Unsupported names field in dataset yaml: {data_path}")


def ensure_parent(path: str | Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def save_prompt_embeddings(path: str | Path, names, pe):
    ensure_parent(path)
    torch.save({"names": names, "pe": pe}, path)


def wandb_is_enabled():
    import os

    return os.environ.get("WANDB_ENABLED", "0") == "1"


def setup_wandb(model, run_name: str, project_dir: str, config: dict):
    import os

    if not wandb_is_enabled():
        return None

    try:
        import wandb
    except Exception as exc:
        print(f"[WARN] WandB requested but not available: {exc}")
        return None

    project = os.environ.get("WANDB_PROJECT", "yoloe_fl")
    entity = os.environ.get("WANDB_ENTITY", "") or None
    mode = os.environ.get("WANDB_MODE", "online")
    api_key = os.environ.get("WANDB_API_KEY", "")

    if api_key:
        try:
            wandb.login(key=api_key, relogin=True)
        except Exception as exc:
            print(f"[WARN] WandB login failed: {exc}")

    display_name = os.environ.get("WANDB_RUN_NAME", run_name)
    group = os.environ.get("WANDB_GROUP", "") or None
    try:
        run = wandb.init(
            project=project,
            entity=entity,
            group=group,
            job_type="train",
            name=display_name,
            dir=project_dir,
            config=config,
            mode=mode,
            reinit=True,
        )
    except Exception as exc:
        print(f"[WARN] WandB initialization failed: {exc}")
        return None

    return run


def finish_wandb(run):
    if run is None:
        return
    try:
        import wandb

        wandb.finish()
    except Exception as exc:
        print(f"[WARN] WandB finish failed: {exc}")


def log_wandb_summary(run, project_dir: str, run_name: str):
    if run is None:
        return

    try:
        import wandb
        from pathlib import Path

        run_dir = Path(project_dir) / run_name
        if not run_dir.exists():
            alt_dirs = sorted(
                [p for p in Path(project_dir).glob(f"{run_name}*") if p.is_dir()],
                key=lambda p: p.stat().st_mtime,
            )
            if alt_dirs:
                run_dir = alt_dirs[-1]

        results_csv = run_dir / "results.csv"
        best_pt = run_dir / "weights" / "best.pt"
        last_pt = run_dir / "weights" / "last.pt"
        lora_adapter = run_dir / "weights" / "lora_adapter.pt"
        fl_meta = run_dir / "weights" / "fl_client_meta.pt"

        wandb.summary["run_dir"] = str(run_dir)
        wandb.summary["best_pt_exists"] = best_pt.exists()
        wandb.summary["last_pt_exists"] = last_pt.exists()
        wandb.summary["lora_adapter_exists"] = lora_adapter.exists()

        if results_csv.exists():
            try:
                import csv

                with results_csv.open("r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    rows = list(reader)
                if rows:
                    for step, row in enumerate(rows):
                        payload = {}
                        for key, value in row.items():
                            try:
                                payload[key] = float(value)
                            except Exception:
                                payload[key] = value
                        wandb.log(payload, step=step)

                    last_row = rows[-1]
                    for key, value in last_row.items():
                        try:
                            wandb.summary[key] = float(value)
                        except Exception:
                            wandb.summary[key] = value
            except Exception as exc:
                print(f"[WARN] Failed to parse results.csv for WandB summary: {exc}")

        if fl_meta.exists():
            try:
                import torch

                meta = torch.load(fl_meta, map_location="cpu", weights_only=False)
                if isinstance(meta, dict):
                    for key in [
                        "client_id",
                        "round",
                        "sample_count",
                        "local_steps",
                        "tau_eff",
                        "selected_checkpoint_bytes",
                        "upload_artifact_bytes",
                        "upload_artifact_mb",
                        "train_wall_seconds",
                    ]:
                        if key in meta:
                            wandb.summary[f"fl/{key}"] = meta[key]
                    if "upload_artifact_mb" in meta:
                        wandb.log({"fl/upload_artifact_mb": meta["upload_artifact_mb"]})
                    if "sample_count" in meta:
                        wandb.log({"fl/sample_count": meta["sample_count"]})
                    if "train_wall_seconds" in meta:
                        wandb.log({"fl/train_wall_seconds": meta["train_wall_seconds"]})
            except Exception as exc:
                print(f"[WARN] Failed to log FL metadata to WandB: {exc}")

        if results_csv.exists():
            wandb.save(str(results_csv))
        save_models = os.environ.get("WANDB_SAVE_MODEL_ARTIFACTS", "1") == "1"
        if save_models and best_pt.exists():
            wandb.save(str(best_pt))
        if save_models and last_pt.exists():
            wandb.save(str(last_pt))
        if save_models and lora_adapter.exists():
            wandb.save(str(lora_adapter))
    except Exception as exc:
        print(f"[WARN] Manual WandB logging failed: {exc}")
