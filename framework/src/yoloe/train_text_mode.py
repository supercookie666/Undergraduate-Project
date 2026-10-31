#!/usr/bin/env python3
import argparse
import json
import os
import time
from pathlib import Path

from ultralytics import YOLOE
try:
    from ultralytics.models.yolo.yoloe import YOLOEPETrainer, YOLOEPESegTrainer
except ImportError:
    from ultralytics.models.yolo.yoloe.train_pe import YOLOEPETrainer, YOLOEPESegTrainer
try:
    from ultralytics.models.yolo.yoloe import YOLOETrainer
except ImportError:
    from ultralytics.models.yolo.yoloe.train import YOLOETrainer
from ultralytics.models.yolo.yoloe.train_yoloe import YOLOETrainerFromScratch
from ultralytics.nn.tasks import guess_model_scale
from ultralytics.utils import LOGGER, yaml_load

from yoloe.common import finish_wandb, load_dataset_names, log_wandb_summary, normalize_device, save_prompt_embeddings, setup_wandb
from yoloe.fl_client import FLClientConfig, FLClientContext, restore_fedbn_state, save_fl_client_artifacts, wrap_trainer
from yoloe.lora import adapter_path_for_run, save_lora_adapter, wrap_lora_trainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOE in text-prompt mode.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--close-mosaic", type=int, default=2)
    parser.add_argument("--val-interval", type=int, default=int(os.environ.get("CLIENT_VAL_INTERVAL", "1")))
    parser.add_argument("--optimizer", default="AdamW")
    parser.add_argument("--lr0", type=float, default=1e-3)
    parser.add_argument("--lrf", type=float, default=None)
    parser.add_argument("--warmup-epochs", type=float, default=None)
    parser.add_argument("--warmup-bias-lr", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=0.025)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--recipe", choices=["pe", "pe_all", "from_scratch"], default="pe")
    parser.add_argument("--model-cfg", default="")
    parser.add_argument("--train-pe-path", default="")
    parser.add_argument("--update-mode", choices=["full", "lora"], default="full")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--lora-target-modules", default="")
    parser.add_argument("--lora-module-types", default="all")
    parser.add_argument("--lora-seed", type=int, default=0)
    parser.add_argument("--server-alg", default="fedavg")
    parser.add_argument("--client-id", type=int, default=0)
    parser.add_argument("--round", type=int, default=0)
    parser.add_argument("--client-checkpoint-policy", choices=["last", "best"], default="last")
    parser.add_argument("--fedprox-mu", type=float, default=0.0)
    parser.add_argument("--fedbn-local-state", default="")
    parser.add_argument("--scaffold-server-control", default="")
    parser.add_argument("--scaffold-client-control", default="")
    parser.add_argument("--scaffold-lr", type=float, default=0.0)
    parser.add_argument("--ddpt-records", default="")
    parser.add_argument("--ddpt-alpha", type=float, default=float(os.environ.get("DDPT_ALPHA", "0.5")))
    parser.add_argument("--ddpt-min-close-mosaic", type=int, default=int(os.environ.get("DDPT_MIN_CLOSE_MOSAIC", "1")))
    return parser.parse_args()


def resolve_client_dbn(client_id: int, records_path: str):
    if not client_id or not records_path:
        return 0.0
    path = Path(records_path)
    if not path.is_file():
        return 0.0
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return 0.0
    records = payload.get("clients", payload) if isinstance(payload, dict) else {}
    for key in (f"c{client_id}", f"client_{client_id}", str(client_id)):
        if key in records:
            try:
                return float(records[key])
            except Exception:
                return 0.0
    return 0.0


def effective_close_mosaic(args):
    close_mosaic = int(args.close_mosaic)
    if close_mosaic <= 0:
        return close_mosaic
    dbn = resolve_client_dbn(args.client_id, args.ddpt_records)
    if args.ddpt_records and dbn > 0:
        dynamic = int(close_mosaic / (1.0 + float(args.ddpt_alpha) * max(0.0, dbn)))
        dynamic = max(int(args.ddpt_min_close_mosaic), dynamic)
        dynamic = min(dynamic, max(0, int(args.epochs) - 1))
        LOGGER.info(
            "DDPT enabled: client=%s d_BN=%.6f close_mosaic base=%s -> dynamic=%s",
            args.client_id,
            dbn,
            close_mosaic,
            dynamic,
        )
        return dynamic
    LOGGER.info("DDPT fallback/static: close_mosaic=%s", close_mosaic)
    return close_mosaic


def load_extends(model_cfg_or_ckpt: str, recipe: str):
    model_ref = Path(model_cfg_or_ckpt).name
    if model_ref.endswith(".pt"):
        if "v8l" in model_ref:
            scale = "l"
        elif "v8m" in model_ref:
            scale = "m"
        elif "v8s" in model_ref:
            scale = "s"
        else:
            scale = "l"
    else:
        scale = guess_model_scale(model_ref)

    cfg_dir = "ultralytics/cfg"
    default_cfg_path = f"{cfg_dir}/default.yaml"
    if recipe in {"pe", "pe_all"}:
        extend_cfg_path = f"{cfg_dir}/coco_{scale}_train.yaml"
    else:
        extend_cfg_path = f"{cfg_dir}/{scale}_train.yaml"
    defaults = yaml_load(default_cfg_path)
    extends = yaml_load(extend_cfg_path)
    assert all(k in defaults for k in extends)
    LOGGER.info(f"Extends: {extends}")
    return extends


def infer_detection_yaml(checkpoint_or_cfg: str):
    model_ref = Path(checkpoint_or_cfg).name
    if model_ref.startswith("global_round_"):
        initial_weights = os.environ.get("INITIAL_WEIGHTS", "")
        if initial_weights:
            model_ref = Path(initial_weights).name

    if "11" in model_ref:
        family = "11"
    else:
        family = "v8"

    if "v8l" in model_ref or "11l" in model_ref:
        scale = "l"
    elif "v8m" in model_ref or "11m" in model_ref:
        scale = "m"
    elif "v8s" in model_ref or "11s" in model_ref:
        scale = "s"
    else:
        scale = "l"

    return f"yoloe-{family}{scale}.yaml"


def load_training_data_for_from_scratch(data_path: str):
    data = yaml_load(data_path)
    train = data.get("train") if isinstance(data, dict) else None
    if isinstance(train, dict) and "yolo_data" in train:
        return data, YOLOETrainerFromScratch
    return data_path, YOLOETrainer


def build_freeze_layers(model):
    head_index = len(model.model.model) - 1
    freeze = [str(f) for f in range(0, head_index)]
    for name, _child in model.model.model[-1].named_children():
        if "cv3" not in name:
            freeze.append(f"{head_index}.{name}")
    freeze.extend(
        [
            f"{head_index}.cv3.0.0",
            f"{head_index}.cv3.0.1",
            f"{head_index}.cv3.1.0",
            f"{head_index}.cv3.1.1",
            f"{head_index}.cv3.2.0",
            f"{head_index}.cv3.2.1",
        ]
    )
    return freeze


def main():
    args = parse_args()
    device = normalize_device(args.device)
    server_alg = args.server_alg.lower()
    close_mosaic = effective_close_mosaic(args)
    if args.update_mode == "lora" and args.recipe == "from_scratch":
        raise ValueError("UPDATE_MODE=lora requires a pretrained checkpoint; use recipe=pe or pe_all.")

    extends = load_extends(args.model_cfg or args.checkpoint, args.recipe)
    if args.lrf is not None:
        extends["lrf"] = args.lrf
    if args.warmup_epochs is not None:
        extends["warmup_epochs"] = args.warmup_epochs
    fl_context = FLClientContext(
        FLClientConfig(
            server_alg=server_alg,
            client_id=args.client_id,
            round_num=args.round,
            data_yaml=args.data,
            checkpoint_policy=args.client_checkpoint_policy,
            fedprox_mu=args.fedprox_mu,
            fedbn_local_state=args.fedbn_local_state,
            scaffold_server_control=args.scaffold_server_control,
            scaffold_client_control=args.scaffold_client_control,
            scaffold_lr=args.scaffold_lr or args.lr0,
        )
    )

    if args.recipe == "from_scratch":
        model_source = args.model_cfg or "yoloe-v8l.yaml"
        model = YOLOE(model_source)
        restore_fedbn_state(model.model, args.fedbn_local_state if server_alg == "fedbn" else "")
        data_for_train, trainer_cls = load_training_data_for_from_scratch(args.data)
        if args.update_mode == "lora":
            trainer_cls = wrap_lora_trainer(
                trainer_cls,
                rank=args.lora_rank,
                alpha=args.lora_alpha,
                dropout=args.lora_dropout,
                target_modules=args.lora_target_modules,
                seed=args.lora_seed,
                module_types=args.lora_module_types,
            )
        trainer_cls = wrap_trainer(trainer_cls, fl_context)
        run = setup_wandb(model, args.name, args.project, vars(args))
        try:
            train_start_time = time.time()
            model.train(
                data=data_for_train,
                batch=args.batch,
                epochs=args.epochs,
                imgsz=args.imgsz,
                project=args.project,
                name=args.name,
                exist_ok=True,
                workers=args.workers,
                close_mosaic=close_mosaic,
                optimizer=args.optimizer,
                lr0=args.lr0,
                warmup_bias_lr=args.warmup_bias_lr,
                weight_decay=args.weight_decay,
                momentum=args.momentum,
                trainer=trainer_cls,
                device=device,
                val=True,
                val_interval=args.val_interval,
                **extends,
            )
            train_wall_seconds = time.time() - train_start_time
            if args.update_mode == "lora":
                adapter_path = adapter_path_for_run(args.project, args.name)
                payload = save_lora_adapter(
                    getattr(model.trainer, "model", model.model),
                    adapter_path,
                    rank=args.lora_rank,
                    alpha=args.lora_alpha,
                    dropout=args.lora_dropout,
                    target_modules=args.lora_target_modules,
                    base_checkpoint=args.checkpoint,
                )
                LOGGER.info(
                    "Saved LoRA adapter: %s tensors=%s params=%s",
                    adapter_path,
                    payload["num_tensors"],
                    payload["num_parameters"],
                )
            save_fl_client_artifacts(
                model.model,
                fl_context,
                args.project,
                args.name,
                extra_meta={"train_wall_seconds": float(train_wall_seconds)},
            )
            log_wandb_summary(run, args.project, args.name)
        finally:
            finish_wandb(run)
        return

    detection_yaml = args.model_cfg or infer_detection_yaml(args.checkpoint)
    model = YOLOE(detection_yaml)
    model.load(args.checkpoint)
    restore_fedbn_state(model.model, args.fedbn_local_state if server_alg == "fedbn" else "")
    model.eval()
    if hasattr(model, "model"):
        model.model.eval()

    names = load_dataset_names(args.data)
    tpe = model.get_text_pe(names)
    pe_path = args.train_pe_path or str(Path(args.project) / "_pe_cache" / f"{args.name}_train_pe.pt")
    save_prompt_embeddings(pe_path, names, tpe)
    run = setup_wandb(model, args.name, args.project, vars(args))

    trainer_cls = YOLOEPETrainer
    if args.update_mode == "lora":
        trainer_cls = wrap_lora_trainer(
            trainer_cls,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
            target_modules=args.lora_target_modules,
            seed=args.lora_seed,
            module_types=args.lora_module_types,
        )
    trainer_cls = wrap_trainer(trainer_cls, fl_context)

    train_kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        project=args.project,
        name=args.name,
        exist_ok=True,
        close_mosaic=close_mosaic,
        optimizer=args.optimizer,
        lr0=args.lr0,
        warmup_bias_lr=args.warmup_bias_lr,
        weight_decay=args.weight_decay,
        momentum=args.momentum,
        workers=args.workers,
        device=device,
        trainer=trainer_cls,
        train_pe_path=pe_path,
        val=True,
        val_interval=args.val_interval,
        **extends,
    )

    if args.recipe == "pe" and args.update_mode != "lora":
        train_kwargs["freeze"] = build_freeze_layers(model)
    elif args.recipe == "pe_all":
        train_kwargs.pop("freeze", None)

    try:
        train_start_time = time.time()
        model.train(**train_kwargs)
        train_wall_seconds = time.time() - train_start_time
        if args.update_mode == "lora":
            adapter_path = adapter_path_for_run(args.project, args.name)
            payload = save_lora_adapter(
                getattr(model.trainer, "model", model.model),
                adapter_path,
                rank=args.lora_rank,
                alpha=args.lora_alpha,
                dropout=args.lora_dropout,
                target_modules=args.lora_target_modules,
                base_checkpoint=args.checkpoint,
            )
            LOGGER.info(
                "Saved LoRA adapter: %s tensors=%s params=%s",
                adapter_path,
                payload["num_tensors"],
                payload["num_parameters"],
            )
        save_fl_client_artifacts(
            model.model,
            fl_context,
            args.project,
            args.name,
            extra_meta={"train_wall_seconds": float(train_wall_seconds)},
        )
        log_wandb_summary(run, args.project, args.name)
    finally:
        finish_wandb(run)


if __name__ == "__main__":
    main()
