#!/usr/bin/env python3
import argparse
from pathlib import Path

from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe.train_pe import YOLOEPEFreeTrainer
from ultralytics.nn.tasks import guess_model_scale
from ultralytics.utils import LOGGER, yaml_load

from yoloe.common import finish_wandb, log_wandb_summary, normalize_device, save_prompt_embeddings, setup_wandb
from yoloe.fl_client import FLClientConfig, FLClientContext, restore_fedbn_state, save_fl_client_artifacts, wrap_trainer
from yoloe.lora import adapter_path_for_run, save_lora_adapter, wrap_lora_trainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOE in prompt-free mode.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--close-mosaic", type=int, default=1)
    parser.add_argument("--optimizer", default="AdamW")
    parser.add_argument("--lr0", type=float, default=2e-3)
    parser.add_argument("--lrf", type=float, default=None)
    parser.add_argument("--warmup-epochs", type=float, default=None)
    parser.add_argument("--warmup-bias-lr", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=0.025)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--train-pe-path", default="")
    parser.add_argument("--single-cls", action=argparse.BooleanOptionalAction, default=True)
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
    return parser.parse_args()


def load_extends(checkpoint: str):
    model_ref = checkpoint.split("/")[-1]
    if "v8l" in model_ref:
        scale = "l"
    elif "v8m" in model_ref:
        scale = "m"
    else:
        scale = "s"
    cfg_dir = "ultralytics/cfg"
    default_cfg_path = f"{cfg_dir}/default.yaml"
    extend_cfg_path = f"{cfg_dir}/{scale}_train.yaml"
    defaults = yaml_load(default_cfg_path)
    extends = yaml_load(extend_cfg_path)
    assert all(k in defaults for k in extends)
    LOGGER.info(f"Extends: {extends}")
    return extends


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
    server_alg = args.server_alg.lower()
    extends = load_extends(args.checkpoint)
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
    model = YOLOE(args.checkpoint)
    restore_fedbn_state(model.model, args.fedbn_local_state if server_alg == "fedbn" else "")
    trainer_cls = YOLOEPEFreeTrainer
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
    names = ["object"]
    tpe = model.get_text_pe(names)
    pe_path = args.train_pe_path or str(Path(args.project) / "_pe_cache" / f"{args.name}_free_pe.pt")
    save_prompt_embeddings(pe_path, names, tpe)
    freeze = [] if args.update_mode == "lora" else build_freeze_layers(model)
    trainer_cls = wrap_trainer(trainer_cls, fl_context)
    run = setup_wandb(model, args.name, args.project, vars(args))

    try:
        model.train(
            data=args.data,
            batch=args.batch,
            epochs=args.epochs,
            imgsz=args.imgsz,
            project=args.project,
            name=args.name,
            exist_ok=True,
            workers=args.workers,
            close_mosaic=args.close_mosaic,
            optimizer=args.optimizer,
            lr0=args.lr0,
            warmup_bias_lr=args.warmup_bias_lr,
            weight_decay=args.weight_decay,
            momentum=args.momentum,
            trainer=trainer_cls,
            device=normalize_device(args.device),
            freeze=freeze,
            single_cls=args.single_cls,
            train_pe_path=pe_path,
            **extends,
        )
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
            LOGGER.info("Saved LoRA adapter: %s tensors=%s params=%s", adapter_path, payload["num_tensors"], payload["num_parameters"])
        save_fl_client_artifacts(model.model, fl_context, args.project, args.name)
        log_wandb_summary(run, args.project, args.name)
    finally:
        finish_wandb(run)


if __name__ == "__main__":
    main()
