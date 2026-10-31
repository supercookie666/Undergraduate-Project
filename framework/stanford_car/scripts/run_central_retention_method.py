#!/usr/bin/env python3
"""Train and evaluate one central prompt-preserving residual YOLOE method.

The job is intentionally self-contained: it trains Stanford Cars Model-189,
logs a live per-epoch training/validation curve, evaluates retained checkpoints
on Cars/COCO/miniLVIS, selects by AP50 harmonic mean, audits that every original
YOLOE tensor stayed frozen, and removes temporary checkpoints.  Only compact
selected checkpoints and small CSV/JSON evidence remain in HOME.
"""

from __future__ import annotations
import os as _research_os  # Publication: configurable private paths.

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

import torch

from prompt_guard import (
    assert_promptable_head,
    assert_ultralytics_origin,
    bootstrap_repo,
    file_sha256,
    state_digest,
    unwrap_network,
)


METHODS: dict[str, dict[str, Any]] = {
    "gated": {
        "title": "Prompt-aware Gated Residual YOLOE",
        "run_name": "Central60_PromptAware_GatedResidual_Model189",
        "lr0": 1e-3,
        "lrf": 0.01,
        "low_lr_ratio": 0.0,
        "lambda_zil": 0.0,
        "lambda_kd": 0.0,
        "lambda_gate": 0.25,
        "gate_threshold": 0.5,
        "gate_vocab_size": 64,
        "kd_temperature": 2.0,
        "kd_topk": 128,
        "source_batch": 0,
        "source_vocab_size": 0,
        "description": (
            "Frozen original YOLOE plus zero-initialized P3/P4/P5 and text residuals. "
            "A learned text-embedding gate is trained from Model-189 positive anchors and "
            "COCO/miniLVIS negative anchors to route each arbitrary prompt independently."
        ),
    },
    "zira_kd": {
        "title": "YOLOE ZiRa-inspired Residual + Frozen Original-model Distillation",
        "run_name": "Central60_YOLOE_ZiRaResidual_FrozenTeacherKD_Model189",
        "lr0": 1e-3,
        "lrf": 0.01,
        "low_lr_ratio": 0.2,
        "lambda_zil": 0.1,
        "lambda_kd": 1.0,
        "lambda_gate": 0.0,
        "gate_threshold": 0.5,
        "gate_vocab_size": 0,
        "kd_temperature": 2.0,
        "kd_topk": 128,
        "source_batch": 2,
        "source_vocab_size": 80,
        "description": (
            "Frozen original YOLOE plus high/low-rate additive visual and text residuals, "
            "zero-interference regularization, and response distillation from the frozen "
            "original path on public COCO train images and rotating general vocabularies."
        ),
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=sorted(METHODS), required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--eval-period", type=int, default=5)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--source-images", default=_research_os.path.expandvars('${DATA_ROOT}/coco/train2017'))
    parser.add_argument(
        "--coco-train-ann",
        default=_research_os.path.expandvars('${DATA_ROOT}/coco/annotations/instances_train2017.json'),
    )
    parser.add_argument(
        "--coco-val-ann",
        default=_research_os.path.expandvars('${DATA_ROOT}/coco/annotations/instances_val2017.json'),
    )
    parser.add_argument("--coco-val-images", default=_research_os.path.expandvars('${DATA_ROOT}/coco/val2017'))
    parser.add_argument(
        "--minilvis-ann",
        default=(
            _research_os.path.expandvars('${DATA_ROOT}/minilvis/annotations/lvis_v1_minival_inserted_image_name.json')
        ),
    )
    parser.add_argument("--minilvis-images", default=_research_os.path.expandvars('${DATA_ROOT}/minilvis/val2017'))
    parser.add_argument("--wandb-project", required=True)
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


def run_checked(command: list[str], env: dict[str, str]) -> None:
    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, env=env, check=True)


def checkpoint_epoch(path: Path) -> int:
    match = re.fullmatch(r"epoch(\d+)\.pt", path.name)
    if not match:
        raise ValueError(f"Unexpected periodic checkpoint name: {path.name}")
    return int(match.group(1)) + 1


def load_training_rows(path: Path) -> dict[int, dict[str, float]]:
    rows: dict[int, dict[str, float]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for fallback, source in enumerate(csv.DictReader(handle), start=1):
            values: dict[str, float] = {}
            for raw_key, raw_value in source.items():
                if raw_key is None or raw_value is None or not raw_value.strip():
                    continue
                try:
                    values[raw_key.strip()] = float(raw_value)
                except ValueError:
                    continue
            epoch = int(values.get("epoch", fallback))
            rows[epoch] = values
    return rows


def load_aux_rows(path: Path) -> dict[int, dict[str, float]]:
    if not path.is_file():
        return {}
    return load_training_rows(path)


def category_names(path: Path) -> list[str]:
    values = sorted(read_json(path).get("categories", []), key=lambda row: int(row["id"]))
    names = [str(row["name"]).strip() for row in values]
    if not names or any(not name for name in names):
        raise ValueError(f"No valid category vocabulary in {path}")
    return names


def unique_strings(values: Iterable[str]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for raw in values:
        value = str(raw).strip()
        if value and value not in seen:
            seen.add(value)
            output.append(value)
    return output


def harmonic2(left: float, right: float) -> float:
    return 0.0 if left <= 0.0 or right <= 0.0 else 2.0 * left * right / (left + right)


def harmonic3(first: float, second: float, third: float) -> float:
    if min(first, second, third) <= 0.0:
        return 0.0
    return 3.0 / (1.0 / first + 1.0 / second + 1.0 / third)


def eval_one(
    *,
    script: Path,
    repo: Path,
    checkpoint: Path,
    annotation: Path,
    images: Path,
    dataset: str,
    evaluator: str,
    output: Path,
    expected_classes: int,
    batch: int,
    imgsz: int,
    env: dict[str, str],
) -> dict[str, Any]:
    command = [
        sys.executable,
        str(script),
        "--repo-root",
        str(repo),
        "--checkpoint",
        str(checkpoint),
        "--ann",
        str(annotation),
        "--images-dir",
        str(images),
        "--dataset-name",
        dataset,
        "--evaluator",
        evaluator,
        "--output",
        str(output),
        "--device",
        "0",
        "--batch",
        str(batch),
        "--imgsz",
        str(imgsz),
        "--workers",
        "0",
    ]
    if expected_classes:
        command += ["--expected-classes", str(expected_classes)]
    run_checked(command, env)
    report = read_json(output)
    if "AP50" not in report.get("metrics", {}):
        raise RuntimeError(f"Evaluator did not produce AP50: {output}")
    return report


def tensors_equal(left: torch.Tensor, right: torch.Tensor) -> tuple[bool, float]:
    left_cpu = left.detach().cpu()
    right_cpu = right.detach().cpu()
    if left_cpu.shape != right_cpu.shape:
        return False, math.inf
    if left_cpu.dtype.is_floating_point:
        difference = float((left_cpu.float() - right_cpu.float()).abs().max()) if left_cpu.numel() else 0.0
        return bool(torch.allclose(left_cpu.float(), right_cpu.float(), rtol=1e-3, atol=1e-3)), difference
    return left_cpu.equal(right_cpu), 0.0


def tensor_exact_digest(value: torch.Tensor) -> str:
    """Bit-exact digest for one parameter or persistent buffer."""

    tensor = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(str(tuple(tensor.shape)).encode("ascii"))
    digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def audit_frozen_original(initial: Path, final: Path) -> dict[str, Any]:
    from retention_modules import get_retention_model_class
    from ultralytics import YOLOE

    get_retention_model_class()
    before = YOLOE(str(initial), task="detect").model
    after = YOLOE(str(final), task="detect").model
    before_state = before.state_dict()
    after_state = after.state_dict()
    missing = sorted(name for name in before_state if name not in after_state)
    changed: list[dict[str, Any]] = []
    for name, tensor in before_state.items():
        if name not in after_state:
            continue
        same, maximum = tensors_equal(tensor, after_state[name])
        if not same:
            changed.append({"name": name, "max_abs_difference": maximum})
    adapter_names = sorted(name for name in after_state if name.startswith("retention_"))
    if missing or changed:
        raise RuntimeError(
            f"Frozen-original audit failed: missing={len(missing)}, changed={len(changed)}"
        )
    return {
        "status": "pass_with_serialization_tolerance",
        "purpose": "secondary check after checkpoint half-precision serialization",
        "rtol": 1e-3,
        "atol": 1e-3,
        "original_tensors_checked": len(before_state),
        "original_tensors_missing": 0,
        "original_tensors_changed": 0,
        "adapter_tensors": len(adapter_names),
        "adapter_state_names": adapter_names,
    }


def strip_copy(source: Path, destination: Path) -> None:
    from ultralytics.utils.torch_utils import strip_optimizer

    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    stripped = strip_optimizer(destination)
    if not stripped or not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError(f"Failed to strip and validate checkpoint: {destination}")
    del stripped
    from ultralytics import YOLOE

    reloaded = YOLOE(str(destination), task="detect")
    assert_promptable_head(reloaded, expected_embed=512)
    if getattr(unwrap_network(reloaded), "retention_method", None) not in METHODS:
        raise RuntimeError(f"Stripped checkpoint lost its retention model metadata: {destination}")
    del reloaded


def main() -> int:
    args = parse_args()
    if args.epochs != 60:
        raise ValueError("This central protocol is fixed to exactly 60 epochs")
    if args.batch != 64:
        raise ValueError("This central protocol is fixed to global batch 64")
    if args.device != "0":
        raise ValueError("Central experiments must use exactly one allocated GPU: --device 0")
    if args.eval_period < 1 or args.epochs % args.eval_period:
        raise ValueError("eval-period must be a positive divisor of epochs")

    method = METHODS[args.method]
    repo = Path(args.repo_root).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    initial = Path(args.checkpoint).expanduser().resolve()
    baseline_path = Path(args.baseline).expanduser().resolve()
    out = Path(args.out_root).expanduser().resolve()
    coco_train_ann = Path(args.coco_train_ann).expanduser().resolve()
    coco_val_ann = Path(args.coco_val_ann).expanduser().resolve()
    coco_val_images = Path(args.coco_val_images).expanduser().resolve()
    lvis_ann = Path(args.minilvis_ann).expanduser().resolve()
    lvis_images = Path(args.minilvis_images).expanduser().resolve()
    source_images = Path(args.source_images).expanduser().resolve()
    data_yaml = data_root / "config/model189_central.yaml"
    cars_ann = data_root / "annotations/val.json"
    cars_images = data_root / "images/train"
    required = [
        repo,
        initial,
        baseline_path,
        data_yaml,
        cars_ann,
        cars_images,
        coco_train_ann,
        coco_val_ann,
        coco_val_images,
        lvis_ann,
        lvis_images,
    ]
    if args.method == "zira_kd":
        required.append(source_images)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required input(s): " + ", ".join(missing))
    if out.exists():
        # A Python exception may leave only our small, incomplete skeleton.
        # Permit retrying that exact experiment, but never remove a completed
        # result or any directory containing an unfamiliar user file.
        retry_entries = {path.name for path in out.iterdir()}
        retry_allowlist = {"FAILED.json", "periodic_evaluations", "selected_checkpoints"}
        empty_skeleton = retry_entries.issubset(
            {"periodic_evaluations", "selected_checkpoints"}
        ) and all(path.is_dir() and not any(path.iterdir()) for path in out.iterdir())
        safe_retry = (
            not (out / "summary.json").exists()
            and retry_entries.issubset(retry_allowlist)
            and (not retry_entries or (out / "FAILED.json").is_file() or empty_skeleton)
        )
        if safe_retry:
            shutil.rmtree(out)
        else:
            raise FileExistsError(f"Refusing to overwrite an existing experiment: {out}")

    tmp_root = Path(os.environ.get("TMPDIR", f"/tmp/{args.wandb_run_id}"))
    train_project = tmp_root / "training"
    train_name = args.method
    train_dir = train_project / train_name
    weights_dir = train_dir / "weights"
    results_csv = train_dir / "results.csv"
    aux_csv = train_dir / "retention_aux.csv"
    evaluation_dir = out / "periodic_evaluations"
    selected_dir = out / "selected_checkpoints"
    recovery_dir = out / "recovery_after_training"
    recovery_checkpoint = recovery_dir / "last_stripped.pt"
    curve_csv = out / "central_retention_curve.csv"
    summary_path = out / "summary.json"
    out.mkdir(parents=True)
    evaluation_dir.mkdir(parents=True)
    selected_dir.mkdir(parents=True)
    tmp_root.mkdir(parents=True, exist_ok=True)

    repo = bootstrap_repo(repo)
    assert repo is not None
    os.chdir(repo)
    from retention_modules import (
        configure_retention_runtime,
        get_retention_model_class,
        get_retention_trainer_class,
    )
    from train_prompt_preserving import (
        _all_aliases,
        _ordered_dataset_names,
        ensure_mobileclip_label_embeddings,
    )
    from ultralytics import YOLOE
    from ultralytics.utils import SETTINGS, yaml_load
    from ultralytics.utils.torch_utils import de_parallel

    assert_ultralytics_origin(repo)
    get_retention_model_class()
    if "wandb" in SETTINGS:
        SETTINGS["wandb"] = False

    data = yaml_load(data_yaml)
    train_names = _ordered_dataset_names(data)
    if len(train_names) != 189:
        raise ValueError(f"Expected 189 Model classes, YAML has {len(train_names)}")
    cars_names = unique_strings([*category_names(cars_ann), *train_names, *_all_aliases(train_names)])
    general_names = unique_strings([*category_names(coco_train_ann), *category_names(lvis_ann)])
    # Every name later indexed from the cache must be requested explicitly.
    aliases = unique_strings([*cars_names, *general_names])
    cache_record = ensure_mobileclip_label_embeddings(
        repo_root=repo,
        text_model="mobileclip:blt",
        aliases=aliases,
        policy="ensure",
        device="cpu",
        expected_width=512,
    )
    cache = torch.load(cache_record["path"], map_location="cpu")
    car_embeddings = torch.stack([cache[name].float() for name in cars_names], dim=0)
    general_embeddings = torch.stack([cache[name].float() for name in general_names], dim=0)
    if car_embeddings.shape != (len(cars_names), 512):
        raise ValueError(f"Unexpected Cars vocabulary bank shape: {tuple(car_embeddings.shape)}")
    if general_embeddings.shape != (len(general_names), 512):
        raise ValueError(f"Unexpected public vocabulary bank shape: {tuple(general_embeddings.shape)}")

    configure_retention_runtime(
        method=args.method,
        car_names=cars_names,
        low_lr_ratio=method["low_lr_ratio"],
        lambda_zil=method["lambda_zil"],
        lambda_kd=method["lambda_kd"],
        lambda_gate=method["lambda_gate"],
        gate_threshold=method["gate_threshold"],
        gate_vocab_size=method["gate_vocab_size"],
        kd_temperature=method["kd_temperature"],
        kd_topk=method["kd_topk"],
        source_images=str(source_images),
        source_batch=method["source_batch"],
        source_vocab_size=method["source_vocab_size"],
        car_embeddings=car_embeddings,
        general_embeddings=general_embeddings,
    )
    trainer_class = get_retention_trainer_class()

    baseline_reports = read_json(baseline_path)["e0"]["reports"]
    input_sha256 = file_sha256(initial)
    baseline_inputs = {
        "stanford_model189": cars_ann,
        "coco_val": coco_val_ann,
        "minilvis_minival": lvis_ann,
    }
    for report_name, annotation_path in baseline_inputs.items():
        report = baseline_reports[report_name]
        if report.get("checkpoint_sha256") != input_sha256:
            raise ValueError(
                f"E0 {report_name} was not measured from the requested input checkpoint"
            )
        if report.get("annotation_sha256") != file_sha256(annotation_path):
            raise ValueError(f"E0 {report_name} used a different annotation file")
        inference = report.get("inference", {})
        expected_inference = {"imgsz": args.imgsz, "conf": 0.001, "iou": 0.7, "max_det": 300}
        for key, expected_value in expected_inference.items():
            if inference.get(key) != expected_value:
                raise ValueError(
                    f"E0 {report_name} inference {key}={inference.get(key)!r}, "
                    f"expected {expected_value!r}"
                )
    baseline_ap50 = {
        "model189": float(baseline_reports["stanford_model189"]["metrics"]["AP50"]),
        "coco": float(baseline_reports["coco_val"]["metrics"]["AP50"]),
        "minilvis": float(baseline_reports["minilvis_minival"]["metrics"]["AP50"]),
    }

    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError("wandb is required for these experiments") from exc
    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        id=args.wandb_run_id,
        resume="allow",
        name=method["run_name"],
        group="stanford-car-central-retention-methods",
        job_type=args.method,
        config={
            "method": args.method,
            "title": method["title"],
            "description": method["description"],
            "model": "YOLOE-v8l-seg-det",
            "task": "Stanford Cars Model-189",
            "prompt_mode": "text",
            "prompt_preserving": True,
            "original_yoloe_frozen": True,
            "batchnorm_buffers_frozen": True,
            "trainable": "additive_visual_P3_P4_P5_and_text_residuals",
            "epochs": args.epochs,
            "global_batch": args.batch,
            "gpus": 1,
            "optimizer": "AdamW",
            "lr0_high": method["lr0"],
            "lr0_low": method["lr0"] * method["low_lr_ratio"],
            "lrf": method["lrf"],
            "weight_decay": 5e-4,
            "warmup_epochs": 1.0,
            "warmup_bias_lr": 0.0,
            "lambda_zil": method["lambda_zil"],
            "zira_scale_initial": 0.1 if args.method == "zira_kd" else None,
            "zira_zero_interference_loss": (
                "SmoothL1(HLRB*scale,0)+SmoothL1(HLRB*scale+LLRB,0)"
                if args.method == "zira_kd"
                else None
            ),
            "lambda_kd": method["lambda_kd"],
            "lambda_gate": method["lambda_gate"],
            "gate_threshold": method["gate_threshold"] if args.method == "gated" else None,
            "gate_training_vocab_per_step": (
                method["gate_vocab_size"] if args.method == "gated" else None
            ),
            "prompt_router": (
                "learned_text_embedding_gate" if args.method == "gated" else "all_prompts_residual"
            ),
            "kd_temperature": method["kd_temperature"],
            "kd_topk": method["kd_topk"],
            "public_source": "COCO train2017" if args.method == "zira_kd" else None,
            "source_batch": method["source_batch"],
            "source_vocab_size": method["source_vocab_size"],
            "eval_period": args.eval_period,
            "seed": args.seed,
        },
    )
    run.define_metric("epoch")
    for namespace in (
        "central/train",
        "central/model189",
        "central/coco",
        "central/minilvis",
        "central/harmonic",
        "central/retention",
        "central/router",
        "central/aux",
    ):
        run.define_metric(f"{namespace}/*", step_metric="epoch")
    run.log(
        {
            "epoch": 0,
            "central/model189/AP50": baseline_ap50["model189"],
            "central/coco/AP50": baseline_ap50["coco"],
            "central/minilvis/AP50": baseline_ap50["minilvis"],
            "central/harmonic/model189_coco_AP50": harmonic2(
                baseline_ap50["model189"], baseline_ap50["coco"]
            ),
            "central/harmonic/model189_minilvis_AP50": harmonic2(
                baseline_ap50["model189"], baseline_ap50["minilvis"]
            ),
            "central/harmonic/all_AP50": harmonic3(*baseline_ap50.values()),
            "central/retention/coco_AP50_ratio": 1.0,
            "central/retention/minilvis_AP50_ratio": 1.0,
        }
    )

    model = YOLOE(str(initial), task="detect")
    input_head = assert_promptable_head(model, expected_embed=512)
    input_record = {
        "path": str(initial),
        "sha256": input_sha256,
        "state_sha256": state_digest(model),
        "head": input_head,
    }
    input_original_digests = {
        name: tensor_exact_digest(tensor)
        for name, tensor in unwrap_network(model).state_dict().items()
    }
    runtime_frozen_reference: dict[str, str] = {}
    runtime_frozen_audit: dict[str, Any] = {"status": "not_run"}
    live_logged: set[int] = set()

    def capture_frozen_runtime_reference(trainer: Any) -> None:
        nonlocal runtime_frozen_reference
        network = de_parallel(trainer.model)
        adapter_names = set(network.retention_parameter_names())
        state = network.state_dict()
        runtime_frozen_reference = {
            name: tensor_exact_digest(tensor)
            for name, tensor in state.items()
            if name not in adapter_names
        }
        if set(runtime_frozen_reference) != set(input_original_digests):
            missing = sorted(set(input_original_digests).difference(runtime_frozen_reference))
            extra = sorted(set(runtime_frozen_reference).difference(input_original_digests))
            raise RuntimeError(
                f"Custom model changed the original state schema: missing={missing}, extra={extra}"
            )
        changed_on_load = sorted(
            name
            for name, digest in input_original_digests.items()
            if runtime_frozen_reference[name] != digest
        )
        if changed_on_load:
            raise RuntimeError(
                f"Custom model did not exactly load {len(changed_on_load)} original tensors"
            )

    def audit_frozen_runtime(trainer: Any) -> None:
        network = de_parallel(trainer.model)
        adapter_names = set(network.retention_parameter_names())
        current = {
            name: tensor_exact_digest(tensor)
            for name, tensor in network.state_dict().items()
            if name not in adapter_names
        }
        missing = sorted(set(runtime_frozen_reference).difference(current))
        extra = sorted(set(current).difference(runtime_frozen_reference))
        changed = sorted(
            name
            for name, digest in runtime_frozen_reference.items()
            if name in current and current[name] != digest
        )
        if missing or extra or changed:
            raise RuntimeError(
                "Bit-exact frozen-original runtime audit failed: "
                f"missing={len(missing)}, extra={len(extra)}, changed={len(changed)}"
            )
        runtime_frozen_audit.clear()
        runtime_frozen_audit.update(
            {
                "status": "pass_bit_exact",
                "stage": "custom_model_train_start_vs_train_end",
                "original_tensors_checked": len(current),
                "original_tensors_missing": 0,
                "original_tensors_extra": 0,
                "original_tensors_changed": 0,
            }
        )

    def preserve_periodic(trainer: Any) -> None:
        completed_epoch = int(trainer.epoch) + 1
        if completed_epoch % args.eval_period:
            return
        source = Path(trainer.last)
        destination = Path(trainer.wdir) / f"epoch{trainer.epoch}.pt"
        if not source.is_file():
            raise FileNotFoundError(f"Cannot preserve periodic checkpoint: {source}")
        shutil.copy2(source, destination)

    def log_live_epoch(trainer: Any) -> None:
        epoch = int(trainer.epoch) + 1
        if epoch in live_logged:
            return
        live_logged.add(epoch)
        payload: dict[str, float] = {"epoch": float(epoch)}
        tloss = getattr(trainer, "tloss", None)
        if isinstance(tloss, torch.Tensor):
            values = tloss.detach().float().cpu().reshape(-1).tolist()
            for label, value in zip(("box", "cls", "dfl"), values):
                payload[f"central/train/{label}"] = float(value)
        for key, value in getattr(trainer, "lr", {}).items():
            normalized_key = str(key).replace("lr/", "lr_").replace("/", "_")
            payload[f"central/train/{normalized_key}"] = float(value)
        for key, value in getattr(trainer, "metrics", {}).items():
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if "mAP50(B)" in key and "mAP50-95" not in key:
                payload["central/model189/native_AP50"] = number
            elif "mAP50-95(B)" in key:
                payload["central/model189/native_AP"] = number
        network = de_parallel(trainer.model)
        for key, value in getattr(network, "retention_last_aux", {}).items():
            payload[f"central/aux/{key}_last_batch"] = float(value)
        run.log(payload)

    model.add_callback("on_model_save", preserve_periodic)
    model.add_callback("on_fit_epoch_end", log_live_epoch)
    model.add_callback("on_train_start", capture_frozen_runtime_reference)
    model.add_callback("on_train_end", audit_frozen_runtime)

    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    evaluate_script = Path(__file__).with_name("evaluate_open_vocab.py")
    curve_rows: list[dict[str, Any]] = []
    try:
        model.train(
            trainer=trainer_class,
            data=str(data_yaml),
            epochs=args.epochs,
            batch=args.batch,
            nbs=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            workers=args.workers,
            optimizer="AdamW",
            lr0=method["lr0"],
            lrf=method["lrf"],
            weight_decay=5e-4,
            warmup_epochs=1.0,
            # Our optimizer groups residual weights and biases by rate/decay,
            # not by Ultralytics' conventional group index.  A zero warm-up
            # start prevents group 0 from being mistaken for a 0.1-LR bias
            # group and blasting the zero-initialized adapters.
            warmup_bias_lr=0.0,
            patience=0,
            close_mosaic=5,
            freeze=0,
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

        training = load_training_rows(results_csv)
        aux = load_aux_rows(aux_csv)
        if len(training) != args.epochs:
            raise RuntimeError(f"Expected {args.epochs} training rows, found {len(training)}")
        last_file = weights_dir / "last.pt"
        best_file = weights_dir / "best.pt"
        if not last_file.is_file() or not best_file.is_file():
            raise FileNotFoundError("Training did not produce best.pt and last.pt")
        if runtime_frozen_audit.get("status") != "pass_bit_exact":
            raise RuntimeError(f"Frozen-original runtime audit incomplete: {runtime_frozen_audit}")
        # External evaluation is deliberately extensive.  Stage the training
        # curves and one inference-ready checkpoint first so a later evaluator
        # or W&B failure cannot erase the completed 60-epoch training result.
        shutil.copy2(results_csv, out / "ultralytics_results.csv")
        if aux_csv.is_file():
            shutil.copy2(aux_csv, out / "retention_aux.csv")
        recovery_dir.mkdir(parents=True, exist_ok=True)
        strip_copy(last_file, recovery_checkpoint)
        write_json(out / "frozen_original_runtime_audit.json", runtime_frozen_audit)
        candidates = {checkpoint_epoch(path): path for path in weights_dir.glob("epoch*.pt")}
        fitness_key = "tp_metrics/mAP50-95(B)"
        native_best_epoch = max(training, key=lambda epoch: training[epoch].get(fitness_key, -math.inf))
        candidates.setdefault(native_best_epoch, best_file)
        candidates.setdefault(args.epochs, last_file)
        expected = set(range(args.eval_period, args.epochs + 1, args.eval_period))
        absent = sorted(expected.difference(candidates))
        if absent:
            raise FileNotFoundError(f"Missing periodic checkpoints: {absent}")

        eval_specs = [
            ("model189", cars_ann, cars_images, "coco", 16, 189),
            ("coco", coco_val_ann, coco_val_images, "coco", 16, 0),
            ("minilvis", lvis_ann, lvis_images, "lvis", 4, 0),
        ]
        for epoch in sorted(candidates):
            checkpoint = candidates[epoch]
            epoch_dir = evaluation_dir / f"epoch_{epoch:03d}"
            reports: dict[str, Any] = {}
            for name, annotation, images, evaluator, eval_batch, expected_classes in eval_specs:
                reports[name] = eval_one(
                    script=evaluate_script,
                    repo=repo,
                    checkpoint=checkpoint,
                    annotation=annotation,
                    images=images,
                    dataset=name,
                    evaluator=evaluator,
                    output=epoch_dir / f"{name}.json",
                    expected_classes=expected_classes,
                    batch=eval_batch,
                    imgsz=args.imgsz,
                    env=env,
                )
            cars = float(reports["model189"]["metrics"]["AP50"])
            coco = float(reports["coco"]["metrics"]["AP50"])
            lvis = float(reports["minilvis"]["metrics"]["AP50"])
            row: dict[str, Any] = {
                "epoch": epoch,
                "checkpoint_sha256": file_sha256(checkpoint),
                "model189_AP": reports["model189"]["metrics"].get("AP"),
                "model189_AP50": cars,
                "model189_AP75": reports["model189"]["metrics"].get("AP75"),
                "coco_AP": reports["coco"]["metrics"].get("AP"),
                "coco_AP50": coco,
                "coco_AP75": reports["coco"]["metrics"].get("AP75"),
                "minilvis_AP": reports["minilvis"]["metrics"].get("AP"),
                "minilvis_AP50": lvis,
                "minilvis_AP75": reports["minilvis"]["metrics"].get("AP75"),
                "H_model189_coco_AP50": harmonic2(cars, coco),
                "H_model189_minilvis_AP50": harmonic2(cars, lvis),
                "H_all_AP50": harmonic3(cars, coco, lvis),
                "model189_adaptation_AP50": cars - baseline_ap50["model189"],
                "coco_forgetting_AP50": baseline_ap50["coco"] - coco,
                "minilvis_forgetting_AP50": baseline_ap50["minilvis"] - lvis,
                "coco_retention_ratio": coco / baseline_ap50["coco"],
                "minilvis_retention_ratio": lvis / baseline_ap50["minilvis"],
                "general_metrics_source": "measured",
            }
            if args.method == "gated":
                for dataset_name in ("model189", "coco", "minilvis"):
                    routing = reports[dataset_name].get("retention", {})
                    row[f"{dataset_name}_gate_adapted_classes"] = routing.get("adapted_classes")
                    row[f"{dataset_name}_gate_frozen_base_classes"] = routing.get(
                        "frozen_base_classes"
                    )
                    row[f"{dataset_name}_gate_probability_mean"] = routing.get(
                        "gate_probability_mean"
                    )
            for key, value in aux.get(epoch, {}).items():
                if key != "epoch":
                    row[f"aux_{key}"] = value
            curve_rows.append(row)
            wandb_payload: dict[str, Any] = {
                    "epoch": epoch,
                    "central/model189/AP": row["model189_AP"],
                    "central/model189/AP50": cars,
                    "central/model189/AP75": row["model189_AP75"],
                    "central/coco/AP": row["coco_AP"],
                    "central/coco/AP50": coco,
                    "central/coco/AP75": row["coco_AP75"],
                    "central/minilvis/AP": row["minilvis_AP"],
                    "central/minilvis/AP50": lvis,
                    "central/minilvis/AP75": row["minilvis_AP75"],
                    "central/harmonic/model189_coco_AP50": row["H_model189_coco_AP50"],
                    "central/harmonic/model189_minilvis_AP50": row[
                        "H_model189_minilvis_AP50"
                    ],
                    "central/harmonic/all_AP50": row["H_all_AP50"],
                    "central/retention/model189_adaptation_AP50": row[
                        "model189_adaptation_AP50"
                    ],
                    "central/retention/coco_forgetting_AP50": row["coco_forgetting_AP50"],
                    "central/retention/minilvis_forgetting_AP50": row[
                        "minilvis_forgetting_AP50"
                    ],
                    "central/retention/coco_AP50_ratio": row["coco_retention_ratio"],
                    "central/retention/minilvis_AP50_ratio": row[
                        "minilvis_retention_ratio"
                    ],
                }
            if args.method == "gated":
                for dataset_name in ("model189", "coco", "minilvis"):
                    adapted = row[f"{dataset_name}_gate_adapted_classes"]
                    frozen = row[f"{dataset_name}_gate_frozen_base_classes"]
                    mean_probability = row[f"{dataset_name}_gate_probability_mean"]
                    if adapted is not None:
                        wandb_payload[f"central/router/{dataset_name}_adapted_classes"] = adapted
                    if frozen is not None:
                        wandb_payload[f"central/router/{dataset_name}_frozen_base_classes"] = frozen
                    if mean_probability is not None:
                        wandb_payload[f"central/router/{dataset_name}_probability_mean"] = mean_probability
            for key, value in row.items():
                if key.startswith("aux_") and isinstance(value, (int, float)):
                    wandb_payload[f"central/aux/{key[4:]}_epoch_mean"] = value
            run.log(wandb_payload)
            print(
                f"EPOCH={epoch} Cars={cars:.6f} COCO={coco:.6f} "
                f"miniLVIS={lvis:.6f} H_all={row['H_all_AP50']:.6f}",
                flush=True,
            )

        if not curve_rows:
            raise RuntimeError("No external evaluation rows were produced")
        best_harmonic = max(curve_rows, key=lambda row: float(row["H_all_AP50"]))
        best_cars = max(curve_rows, key=lambda row: float(row["model189_AP50"]))
        constrained = [
            row
            for row in curve_rows
            if float(row["coco_retention_ratio"]) >= 0.8
            and float(row["minilvis_retention_ratio"]) >= 0.8
        ]
        best_constrained = (
            max(constrained, key=lambda row: float(row["model189_AP50"])) if constrained else None
        )

        selected_rows: list[tuple[str, dict[str, Any]]] = [
            ("best_harmonic", best_harmonic),
            ("best_model189", best_cars),
            (f"final_epoch{args.epochs}", next(row for row in curve_rows if row["epoch"] == args.epochs)),
        ]
        if best_constrained is not None:
            selected_rows.append(("best_retention80", best_constrained))
        materialized: dict[int, str] = {}
        selected_paths: dict[str, str] = {}
        for label, row in selected_rows:
            epoch = int(row["epoch"])
            if epoch not in materialized:
                destination = selected_dir / f"{label}_epoch{epoch}.pt"
                strip_copy(candidates[epoch], destination)
                materialized[epoch] = str(destination)
            selected_paths[label] = materialized[epoch]

        final_path = Path(selected_paths[f"final_epoch{args.epochs}"])
        serialized_freeze_audit = audit_frozen_original(initial, final_path)
        write_json(out / "frozen_original_serialized_audit.json", serialized_freeze_audit)
        with curve_csv.open("w", encoding="utf-8", newline="") as handle:
            fieldnames = unique_strings(key for row in curve_rows for key in row)
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(curve_rows)
        shutil.rmtree(recovery_dir)

        trained_network = unwrap_network(model)
        # Ultralytics reloads the EMA/stripped model after training and marks
        # all tensors requires_grad=False.  Use the adapter namespace rather
        # than that transient flag so the recorded trainable count is truthful.
        named_parameters = dict(trained_network.named_parameters())
        trainable_names = sorted(trained_network.retention_parameter_names())
        missing_trainable = [name for name in trainable_names if name not in named_parameters]
        if missing_trainable or not trainable_names:
            raise RuntimeError(f"Invalid retention parameter registry: {missing_trainable}")
        trainable_parameters = sum(named_parameters[name].numel() for name in trainable_names)
        total_parameters = sum(parameter.numel() for parameter in named_parameters.values())
        frozen_parameters = total_parameters - trainable_parameters
        summary = {
            "schema_version": 1,
            "status": "complete",
            "method": args.method,
            "title": method["title"],
            "description": method["description"],
            "configuration": {
                "model": "YOLOE-v8l-seg-det",
                "target_dataset": "Stanford Cars Model-189",
                "target_granularity": "model",
                "target_classes": 189,
                "prompt_mode": "text",
                "arbitrary_vocabulary_without_retraining": True,
                "epochs": args.epochs,
                "batch": args.batch,
                "gpus": 1,
                "optimizer": "AdamW",
                "lr0_high": method["lr0"],
                "lr0_low": method["lr0"] * method["low_lr_ratio"],
                "lrf": method["lrf"],
                "weight_decay": 5e-4,
                "warmup_epochs": 1.0,
                "warmup_bias_lr": 0.0,
                "evaluation_period": args.eval_period,
                "original_yoloe_frozen": True,
                "batchnorm_buffers_frozen": True,
                "trainable_parameter_count": trainable_parameters,
                "frozen_parameter_count": frozen_parameters,
                "trainable_parameter_names": trainable_names,
                "lambda_zil": method["lambda_zil"],
                "lambda_gate": method["lambda_gate"],
                "gate_threshold": method["gate_threshold"] if args.method == "gated" else None,
                "gate_training_vocab_per_step": (
                    method["gate_vocab_size"] if args.method == "gated" else None
                ),
                "zira_scale_initial": 0.1 if args.method == "zira_kd" else None,
                "zira_zero_interference_loss": (
                    "SmoothL1(HLRB*scale,0)+SmoothL1(HLRB*scale+LLRB,0)"
                    if args.method == "zira_kd"
                    else None
                ),
                "lambda_kd": method["lambda_kd"],
                "kd_temperature": method["kd_temperature"],
                "kd_topk": method["kd_topk"],
                "kd_class_anchor_selection": "top-k teacher-confidence locations per pyramid level",
                "kd_localization_response": "raw DFL distribution logits at the same top-k locations",
                "source_dataset": "COCO train2017" if args.method == "zira_kd" else None,
                "source_batch": method["source_batch"],
                "source_vocab_size": method["source_vocab_size"],
                "general_vocabulary_size": len(general_names),
                "retention_protocol_scope": "transductive_known_benchmark_vocabularies",
                "retention_vocabulary_anchors": ["COCO categories", "miniLVIS categories"],
                "unseen_vocabulary_claim": False,
                "future_fl_aggregation": (
                    "fold each learned scale into its high-rate residual before FedAvg"
                    if args.method == "zira_kd"
                    else "FedAvg additive residual and router tensors"
                ),
                "seed": args.seed,
            },
            "input_checkpoint": input_record,
            "embedding_cache": cache_record,
            "zero_shot_AP50": baseline_ap50,
            "evaluated_epochs": [int(row["epoch"]) for row in curve_rows],
            "best_harmonic": best_harmonic,
            "best_model189": best_cars,
            "best_model189_with_both_retention_at_least_80pct": best_constrained,
            "selected_checkpoints": selected_paths,
            "frozen_original_audit": runtime_frozen_audit,
            "serialized_checkpoint_audit": serialized_freeze_audit,
            "prompt_router": (
                {
                    "type": "learned_text_embedding_gate",
                    "threshold": method["gate_threshold"],
                    "positive_anchor_vocabulary_size": len(cars_names),
                    "negative_anchor_vocabulary_size": len(general_names),
                    "routing_and_general_AP": "measured independently at every retained epoch",
                }
                if args.method == "gated"
                else None
            ),
            "files": {
                "curve": str(curve_csv),
                "training_curve": str(out / "ultralytics_results.csv"),
                "auxiliary_curve": str(out / "retention_aux.csv") if aux_csv.is_file() else None,
                "evaluations": str(evaluation_dir),
            },
        }
        write_json(summary_path, summary)
        run.summary["best_harmonic_epoch"] = int(best_harmonic["epoch"])
        run.summary["best_harmonic_all_AP50"] = float(best_harmonic["H_all_AP50"])
        run.summary["best_harmonic_model189_AP50"] = float(best_harmonic["model189_AP50"])
        run.summary["best_harmonic_coco_AP50"] = float(best_harmonic["coco_AP50"])
        run.summary["best_harmonic_minilvis_AP50"] = float(best_harmonic["minilvis_AP50"])
        run.summary["best_model189_epoch"] = int(best_cars["epoch"])
        run.summary["frozen_original_audit"] = runtime_frozen_audit["status"]
        artifact = wandb.Artifact(f"{args.wandb_run_id}-compact-results", type="training-results")
        artifact.add_file(str(summary_path), name="summary.json")
        artifact.add_file(str(curve_csv), name="central_retention_curve.csv")
        artifact.add_file(str(out / "ultralytics_results.csv"), name="ultralytics_results.csv")
        artifact.add_file(
            str(out / "frozen_original_runtime_audit.json"),
            name="frozen_original_runtime_audit.json",
        )
        artifact.add_file(
            str(out / "frozen_original_serialized_audit.json"),
            name="frozen_original_serialized_audit.json",
        )
        if (out / "retention_aux.csv").is_file():
            artifact.add_file(str(out / "retention_aux.csv"), name="retention_aux.csv")
        run.log_artifact(artifact)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    except Exception as exc:
        write_json(
            out / "FAILED.json",
            {
                "status": "failed",
                "method": args.method,
                "error": repr(exc),
                "completed_training_recovery_checkpoint": (
                    str(recovery_checkpoint) if recovery_checkpoint.is_file() else None
                ),
            },
        )
        raise
    finally:
        run.finish()
        # Temporary optimizer-bearing epoch checkpoints live only on compute-
        # node scratch.  Selected stripped checkpoints have already been copied.
        shutil.rmtree(train_project, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
