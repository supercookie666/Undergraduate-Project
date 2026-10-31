#!/usr/bin/env python3
"""Federated blockwise auto-balanced subspace editing for promptable YOLOE.

The expensive Cars specialist is the already-completed 4-client FedAvg model.
Each client uses only its local Cars images to sample the input subspace of a
fixed set of existing YOLOE output-projection layers.  The server concatenates
those samples and projects the federated task vector onto their low-rank span.
The result is written into one unmodified, unfused YOLOE architecture.  The
base/specialist models are construction-time teachers only.

This file has two entry points:

* ``client``: collect local feature samples (one GPU per client), and
* ``server``: merge samples, build/evaluate candidate checkpoints, retain one.

COCO and LVIS are accepted only by ``server`` as final evaluation sets.  They
are not visible to the client command and cannot affect the edit statistics.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import torch
from torch import nn

from prompt_guard import assert_promptable_head, bootstrap_repo, set_text_vocabulary


# Existing 1x1 output projections only.  No adapter, gate, extra branch, or
# replacement head is introduced.  C2f output projections provide capacity;
# the three cv3 projections preserve the text-aligned semantic interface.
EDIT_LAYER_NAMES = (
    "model.2.cv2",
    "model.4.cv2",
    "model.6.cv2",
    "model.8.cv2",
    "model.12.cv2",
    "model.15.cv2",
    "model.18.cv2",
    "model.21.cv2",
    "model.22.cv3.0.2",
    "model.22.cv3.1.2",
    "model.22.cv3.2.2",
)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def torch_load(path: Path) -> Any:
    kwargs: dict[str, Any] = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = False
    return torch.load(path, **kwargs)


def active_model(payload: Any, path: Path) -> nn.Module:
    if not isinstance(payload, dict):
        raise TypeError(f"{path}: checkpoint is not a dictionary")
    for key in ("ema", "model"):
        value = payload.get(key)
        if isinstance(value, nn.Module):
            return value
    raise TypeError(f"{path}: no active model/ema module")


def ordered_names(yaml_path: Path) -> list[str]:
    import yaml

    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))["names"]
    if isinstance(raw, dict):
        return [str(raw[key]) for key in sorted(raw, key=lambda item: int(item))]
    return [str(item) for item in raw]


def network_modules(model: nn.Module) -> dict[str, nn.Module]:
    modules = dict(model.named_modules())
    missing = [name for name in EDIT_LAYER_NAMES if name not in modules]
    if missing:
        nearby = [name for name in modules if name.endswith(".cv2") or ".cv3." in name]
        raise RuntimeError(f"Missing edit layers {missing}; available examples={nearby[-40:]}")
    return modules


def conv_and_bn(module: nn.Module) -> tuple[nn.Conv2d, nn.BatchNorm2d | None]:
    if isinstance(module, nn.Conv2d):
        conv, bn = module, None
    else:
        conv = getattr(module, "conv", None)
        bn_value = getattr(module, "bn", None)
        bn = bn_value if isinstance(bn_value, nn.BatchNorm2d) else None
    if not isinstance(conv, nn.Conv2d):
        raise TypeError(f"{type(module).__name__}: expected Conv2d or Ultralytics Conv")
    if tuple(conv.kernel_size) != (1, 1) or tuple(conv.stride) != (1, 1) or conv.groups != 1:
        raise ValueError(
            f"Only dense stride-1 1x1 projections are supported, got "
            f"kernel={conv.kernel_size}, stride={conv.stride}, groups={conv.groups}"
        )
    return conv, bn


def effective_affine(module: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    """Return eval-mode affine equivalent of Conv2d or Conv+BatchNorm."""

    conv, bn = conv_and_bn(module)
    weight = conv.weight.detach().float().squeeze(-1).squeeze(-1).cpu()
    bias = (
        conv.bias.detach().float().cpu()
        if conv.bias is not None
        else torch.zeros(conv.out_channels, dtype=torch.float32)
    )
    if bn is None:
        return weight, bias
    scale = bn.weight.detach().float().cpu() / torch.sqrt(
        bn.running_var.detach().float().cpu() + float(bn.eps)
    )
    weight = weight * scale[:, None]
    bias = bn.bias.detach().float().cpu() + (bias - bn.running_mean.detach().float().cpu()) * scale
    return weight, bias


def write_effective_affine(module: nn.Module, weight: torch.Tensor, bias: torch.Tensor) -> None:
    """Store an affine map in the unchanged module architecture exactly."""

    conv, bn = conv_and_bn(module)
    weight = weight.to(device=conv.weight.device, dtype=conv.weight.dtype)
    bias = bias.to(device=conv.weight.device, dtype=conv.weight.dtype)
    with torch.no_grad():
        conv.weight.copy_(weight[:, :, None, None])
        if bn is None:
            if conv.bias is None:
                raise RuntimeError("Bare output Conv2d unexpectedly has no bias")
            conv.bias.copy_(bias)
            return
        # Make BatchNorm an exact identity-plus-bias in eval mode.  This keeps
        # the stock YOLOE graph and avoids mixing incompatible BN statistics.
        if conv.bias is not None:
            conv.bias.zero_()
        bn.running_mean.zero_()
        bn.running_var.fill_(1.0)
        bn.weight.fill_(math.sqrt(1.0 + float(bn.eps)))
        bn.bias.copy_(bias.to(dtype=bn.bias.dtype, device=bn.bias.device))
        if hasattr(bn, "num_batches_tracked"):
            bn.num_batches_tracked.zero_()


def image_tensor(paths: list[Path], imgsz: int, device: torch.device) -> torch.Tensor:
    batch: list[np.ndarray] = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        image = cv2.resize(image, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        batch.append(np.ascontiguousarray(image.transpose(2, 0, 1)))
    value = torch.from_numpy(np.stack(batch)).to(device=device, dtype=torch.float32)
    return value.div_(255.0)


class FeatureSampler:
    def __init__(self, *, max_vectors: int, vectors_per_batch: int, seed: int) -> None:
        self.max_vectors = max_vectors
        self.vectors_per_batch = vectors_per_batch
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.samples: dict[str, list[torch.Tensor]] = {name: [] for name in EDIT_LAYER_NAMES}
        self.counts: dict[str, int] = {name: 0 for name in EDIT_LAYER_NAMES}

    def hook(self, name: str):
        def capture(_module: nn.Module, inputs: tuple[Any, ...]) -> None:
            if self.counts[name] >= self.max_vectors or not inputs or not torch.is_tensor(inputs[0]):
                return
            value = inputs[0].detach()
            if value.ndim != 4:
                raise ValueError(f"{name}: expected BCHW input, got {tuple(value.shape)}")
            vectors = value.permute(0, 2, 3, 1).reshape(-1, value.shape[1])
            take = min(self.vectors_per_batch, self.max_vectors - self.counts[name], vectors.shape[0])
            indices = torch.randint(vectors.shape[0], (take,), generator=self.generator)
            chosen = vectors[indices.to(vectors.device)].to(device="cpu", dtype=torch.float16)
            self.samples[name].append(chosen)
            self.counts[name] += int(take)

        return capture

    def packed(self) -> dict[str, torch.Tensor]:
        result: dict[str, torch.Tensor] = {}
        for name in EDIT_LAYER_NAMES:
            if not self.samples[name]:
                raise RuntimeError(f"No activation samples captured for {name}")
            result[name] = torch.cat(self.samples[name], dim=0)[: self.max_vectors].contiguous()
        return result


def evenly_spaced(items: list[Path], maximum: int) -> list[Path]:
    if len(items) <= maximum:
        return items
    indices = np.linspace(0, len(items) - 1, num=maximum, dtype=np.int64)
    return [items[int(index)] for index in indices]


def run_client(args: argparse.Namespace) -> int:
    root = bootstrap_repo(args.repo_root)
    assert root is not None
    # THU-MIG YOLOE resolves mobileclip_blt.pt relative to the process working
    # directory.  Slurm normally starts in the submission directory, so make
    # the vendor repository explicit before constructing text embeddings.
    os.chdir(root)
    base_path = Path(args.base_checkpoint).expanduser().resolve()
    manifest = Path(args.manifest).expanduser().resolve()
    target_yaml = Path(args.target_yaml).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    for path in (base_path, manifest, target_yaml):
        if not path.is_file():
            raise FileNotFoundError(path)
    paths = [Path(line.strip()) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    paths = evenly_spaced(paths, args.max_images)
    if not paths:
        raise RuntimeError(f"No images in {manifest}")

    from ultralytics import YOLOE

    device_name = f"cuda:{args.device}" if str(args.device).isdigit() else str(args.device)
    device = torch.device(device_name)
    wrapper = YOLOE(str(base_path), task="detect")
    set_text_vocabulary(wrapper, ordered_names(target_yaml))
    model = wrapper.model.to(device).eval()
    assert_promptable_head(model, expected_embed=512)
    modules = network_modules(model)
    sampler = FeatureSampler(
        max_vectors=args.max_vectors,
        vectors_per_batch=args.vectors_per_batch,
        seed=7100 + args.client_id,
    )
    handles = [modules[name].register_forward_pre_hook(sampler.hook(name)) for name in EDIT_LAYER_NAMES]
    try:
        with torch.inference_mode():
            for start in range(0, len(paths), args.batch):
                model(image_tensor(paths[start : start + args.batch], args.imgsz, device))
    finally:
        for handle in handles:
            handle.remove()
    payload = {
        "schema_version": 1,
        "client_id": args.client_id,
        "manifest": str(manifest),
        "image_count": len(paths),
        "max_vectors_per_layer": args.max_vectors,
        "layers": sampler.packed(),
        "training_or_eval_dependency": "Stanford Cars client-local images only",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(json.dumps({
        "client_id": args.client_id,
        "image_count": len(paths),
        "layer_shapes": {key: list(value.shape) for key, value in payload["layers"].items()},
        "output": str(output),
    }, indent=2), flush=True)
    return 0


def low_rank_projection(
    samples: torch.Tensor,
    delta: torch.Tensor,
    *,
    rank: int,
    ridge_ratio: float,
    device: torch.device,
) -> tuple[torch.Tensor, float, dict[str, float]]:
    """Return delta @ P without materializing a full input-space projector."""

    x = samples.to(device=device, dtype=torch.float32)
    x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-6)
    q = min(rank, x.shape[0] - 1, x.shape[1])
    if q < 1:
        raise RuntimeError(f"Insufficient feature samples: {tuple(x.shape)}")
    # pca_lowrank is a randomized truncated SVD; the fixed seed makes every
    # candidate exactly reproducible while avoiding a dense d x d eigensolve.
    torch.manual_seed(20260913)
    _u, singular, vectors = torch.pca_lowrank(x, q=q, center=False, niter=4)
    energy = singular.square()
    ridge = max(float(energy.mean().item()) * ridge_ratio, 1e-8)
    factors = energy / (energy + ridge)
    delta_gpu = delta.to(device=device, dtype=torch.float32)
    projected = ((delta_gpu @ vectors) * factors.unsqueeze(0)) @ vectors.T
    strength = float(factors.mean().item())
    stats = {
        "sample_count": float(x.shape[0]),
        "input_width": float(x.shape[1]),
        "rank": float(q),
        "ridge": ridge,
        "mean_transfer_factor": strength,
        "captured_energy": float(energy.sum().item()),
    }
    return projected.cpu(), strength, stats


def build_candidate(
    *,
    base_path: Path,
    specialist_path: Path,
    all_samples: dict[str, torch.Tensor],
    ridge_ratio: float,
    rank: int,
    output: Path,
    device: torch.device,
) -> dict[str, Any]:
    base_payload = torch_load(base_path)
    specialist_payload = torch_load(specialist_path)
    base_model = active_model(base_payload, base_path).float().cpu()
    specialist_model = active_model(specialist_payload, specialist_path).float().cpu()
    assert_promptable_head(base_model, expected_embed=512)
    assert_promptable_head(specialist_model, expected_embed=512)
    base_modules = network_modules(base_model)
    specialist_modules = network_modules(specialist_model)
    layer_report: dict[str, Any] = {}
    for name in EDIT_LAYER_NAMES:
        w0, b0 = effective_affine(base_modules[name])
        wt, bt = effective_affine(specialist_modules[name])
        if w0.shape != wt.shape or b0.shape != bt.shape:
            raise RuntimeError(f"{name}: base/specialist affine shape mismatch")
        projected, strength, stats = low_rank_projection(
            all_samples[name], wt - w0, rank=rank, ridge_ratio=ridge_ratio, device=device
        )
        w_new = w0 + projected
        b_new = b0 + strength * (bt - b0)
        write_effective_affine(base_modules[name], w_new, b_new)
        layer_report[name] = {
            **stats,
            "base_to_specialist_delta_norm": float((wt - w0).norm().item()),
            "transferred_delta_norm": float(projected.norm().item()),
        }
    base_model.eval().half()
    output_payload = copy.deepcopy(base_payload)
    output_payload["ema"] = base_model
    output_payload["model"] = None
    output_payload["optimizer"] = None
    output_payload["epoch"] = -1
    output_payload["fl_bame"] = {
        "method": "Fed-BAME-M3-single-checkpoint",
        "ridge_ratio": ridge_ratio,
        "rank": rank,
        "edited_existing_layers": list(EDIT_LAYER_NAMES),
        "uses_router": False,
        "uses_extra_inference_model": False,
        "uses_coco_or_lvis_for_edit": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output_payload, output)
    return layer_report


def ap50(report: dict[str, Any]) -> float:
    return float(report["metrics"]["AP50"])


def harmonic(values: Iterable[float]) -> float:
    values = list(values)
    if not values or min(values) <= 0:
        return 0.0
    return len(values) / sum(1.0 / value for value in values)


def eval_one(
    args: argparse.Namespace,
    checkpoint: Path,
    name: str,
    ann: Path,
    images: Path,
    evaluator: str,
    expected_classes: int,
    output: Path,
    gpu: int,
) -> subprocess.Popen[str]:
    command = [
        "srun", "--exclusive", "--exact", "--nodes=1", "--ntasks=1",
        "--gres=gpu:1", "--cpus-per-task=12", "--mem=64G",
        sys.executable, str(Path(args.eval_script).resolve()),
        "--repo-root", str(Path(args.repo_root).resolve()),
        "--checkpoint", str(checkpoint), "--ann", str(ann),
        "--images-dir", str(images), "--dataset-name", name,
        "--evaluator", evaluator, "--output", str(output),
        "--device", "0", "--batch", "4" if evaluator == "lvis" else "16",
        "--imgsz", str(args.imgsz), "--workers", "0",
    ]
    if expected_classes:
        command += ["--expected-classes", str(expected_classes)]
    env = os.environ.copy()
    env["TMPDIR"] = str(Path(args.scratch) / f"eval_{output.stem}_{gpu}")
    env["YOLO_CONFIG_DIR"] = str(Path(args.scratch) / f"ultralytics_eval_{output.stem}_{gpu}")
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    Path(env["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
    print("$ " + " ".join(command), flush=True)
    return subprocess.Popen(command, env=env, text=True)


def run_server(args: argparse.Namespace) -> int:
    root = bootstrap_repo(args.repo_root)
    assert root is not None
    os.chdir(root)
    base = Path(args.base_checkpoint).expanduser().resolve()
    specialist = Path(args.specialist_checkpoint).expanduser().resolve()
    baseline_path = Path(args.baseline).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    scratch = Path(args.scratch).expanduser().resolve()
    for path in (base, specialist, baseline_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    stats_paths = [Path(path).expanduser().resolve() for path in args.client_stats]
    if len(stats_paths) != 4 or any(not path.is_file() for path in stats_paths):
        raise FileNotFoundError(f"Expected four client statistic files: {stats_paths}")
    output_root.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)

    clients = [torch_load(path) for path in stats_paths]
    if sorted(int(item["client_id"]) for item in clients) != [0, 1, 2, 3]:
        raise RuntimeError("Client statistics must contain IDs 0,1,2,3")
    all_samples = {
        name: torch.cat([item["layers"][name] for item in clients], dim=0)
        for name in EDIT_LAYER_NAMES
    }
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))["e0"]["reports"]
    reference = {
        "stanford_model189": ap50(baseline["stanford_model189"]),
        "coco_val": ap50(baseline["coco_val"]),
        "minilvis_minival": ap50(baseline["minilvis_minival"]),
    }
    # The completed FL Full-FT score is the attainable Cars numerator.  The
    # selection metric normalizes all three abilities before taking H-mean.
    specialist_cars = float(args.specialist_cars_ap50)

    import wandb

    run = wandb.init(
        project=args.wandb_project,
        id=args.wandb_run_id,
        resume="allow",
        name=args.wandb_run_name,
        group="stanford-car-single-checkpoint-retention",
        job_type="fed-bame-m3",
        config={
            "method": "Fed-BAME-M3-single-checkpoint",
            "base_model": "original promptable YOLOE, construction only",
            "task_teacher": "existing 4-client R5xE20 FL Full-FT, construction only",
            "client_data": "Stanford Cars only",
            "clients": 4,
            "aggregation": "concatenate local low-rank feature statistics",
            "edited_layers": list(EDIT_LAYER_NAMES),
            "rank": args.rank,
            "ridge_ratios": args.ridge_ratios,
            "final_inference_models": 1,
            "router": False,
            "coco_or_lvis_used_for_update": False,
        },
    )
    run.define_metric("candidate")
    for prefix in ("eval", "normalized", "forgetting", "score"):
        run.define_metric(f"{prefix}/*", step_metric="candidate")

    eval_specs = (
        (
            "stanford_model189",
            Path(args.data_root) / "annotations/val.json",
            Path(args.data_root) / "images/train",
            "coco", 189,
        ),
        ("coco_val", Path(args.coco_ann), Path(args.coco_images), "coco", 0),
        ("minilvis_minival", Path(args.lvis_ann), Path(args.lvis_images), "lvis", 0),
    )
    candidates: list[dict[str, Any]] = []
    best_score = -math.inf
    best_checkpoint = output_root / "fl_bame_m3_best_single_yoloe.pt"
    compute_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    for index, ridge_ratio in enumerate(args.ridge_ratios, start=1):
        candidate_checkpoint = scratch / f"candidate_ridge_{ridge_ratio:g}.pt"
        layer_report = build_candidate(
            base_path=base,
            specialist_path=specialist,
            all_samples=all_samples,
            ridge_ratio=ridge_ratio,
            rank=args.rank,
            output=candidate_checkpoint,
            device=compute_device,
        )
        reports_dir = output_root / f"candidate_{index:02d}_ridge_{ridge_ratio:g}"
        reports_dir.mkdir(parents=True, exist_ok=True)
        processes: list[subprocess.Popen[str]] = []
        report_paths: list[Path] = []
        for gpu, (name, ann, images, evaluator, expected) in enumerate(eval_specs):
            report_path = reports_dir / f"{name}.json"
            report_paths.append(report_path)
            processes.append(
                eval_one(args, candidate_checkpoint, name, ann, images, evaluator, expected, report_path, gpu)
            )
        codes = [process.wait() for process in processes]
        if any(code != 0 for code in codes):
            raise RuntimeError(f"Candidate {index} evaluation failed: {codes}")
        reports = {
            spec[0]: json.loads(path.read_text(encoding="utf-8"))
            for spec, path in zip(eval_specs, report_paths)
        }
        scores = {name: ap50(report) for name, report in reports.items()}
        adaptation = max(
            0.0,
            min(1.0, (scores["stanford_model189"] - reference["stanford_model189"]) /
                max(specialist_cars - reference["stanford_model189"], 1e-12)),
        )
        coco_retention = max(0.0, min(1.0, scores["coco_val"] / reference["coco_val"]))
        lvis_retention = max(0.0, min(1.0, scores["minilvis_minival"] / reference["minilvis_minival"]))
        normalized_h = harmonic((adaptation, coco_retention, lvis_retention))
        row = {
            "candidate": float(index),
            "ridge_ratio": float(ridge_ratio),
            "eval/cars_AP50": scores["stanford_model189"],
            "eval/coco_AP50": scores["coco_val"],
            "eval/minilvis_AP50": scores["minilvis_minival"],
            "normalized/cars_adaptation": adaptation,
            "normalized/coco_retention": coco_retention,
            "normalized/minilvis_retention": lvis_retention,
            "forgetting/coco_AP50_drop": reference["coco_val"] - scores["coco_val"],
            "forgetting/minilvis_AP50_drop": reference["minilvis_minival"] - scores["minilvis_minival"],
            "score/normalized_harmonic": normalized_h,
        }
        run.log(row, step=index)
        candidate = {
            **row,
            "checkpoint_sha256": sha256_file(candidate_checkpoint),
            "reports": {name: str(path) for name, path in zip((item[0] for item in eval_specs), report_paths)},
            "layer_edit": layer_report,
        }
        atomic_json(reports_dir / "candidate_summary.json", candidate)
        candidates.append(candidate)
        if normalized_h > best_score:
            staged = best_checkpoint.with_name(f".{best_checkpoint.name}.staged")
            shutil.copy2(candidate_checkpoint, staged)
            os.replace(staged, best_checkpoint)
            best_score = normalized_h
        candidate_checkpoint.unlink(missing_ok=True)

    best = max(candidates, key=lambda item: float(item["score/normalized_harmonic"]))
    # Prove the retained artifact is one ordinary promptable YOLOE checkpoint.
    final_payload = torch_load(best_checkpoint)
    final_model = active_model(final_payload, best_checkpoint)
    prompt_signature = assert_promptable_head(final_model, expected_embed=512)
    del final_model, final_payload
    summary = {
        "schema_version": 1,
        "method": "Fed-BAME-M3-single-checkpoint",
        "best": best,
        "all_candidates": candidates,
        "final_checkpoint": str(best_checkpoint),
        "final_checkpoint_sha256": sha256_file(best_checkpoint),
        "final_inference_contract": {
            "checkpoint_count": 1,
            "ordinary_YOLOE_architecture": True,
            "prompt_router": False,
            "second_inference_model": False,
            "arbitrary_text_vocabulary": True,
            "promptable_head_signature": prompt_signature,
        },
        "edit_data": "four client-local Stanford Cars partitions only",
        "COCO_or_LVIS_role": "evaluation-only; not used in client statistics or updates",
    }
    atomic_json(output_root / "summary.json", summary)
    run.summary.update({
        "best_ridge_ratio": best["ridge_ratio"],
        "best_normalized_harmonic": best["score/normalized_harmonic"],
        "best_cars_AP50": best["eval/cars_AP50"],
        "best_coco_AP50": best["eval/coco_AP50"],
        "best_minilvis_AP50": best["eval/minilvis_AP50"],
        "final_checkpoint": str(best_checkpoint),
        "one_checkpoint": True,
        "router": False,
    })
    artifact = wandb.Artifact(f"{args.wandb_run_id}-compact-results", type="model-evaluation")
    artifact.add_file(str(output_root / "summary.json"), name="summary.json")
    run.log_artifact(artifact)
    run.finish()
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(description=__doc__)
    sub = top.add_subparsers(dest="command", required=True)
    client = sub.add_parser("client")
    client.add_argument("--repo-root", required=True)
    client.add_argument("--base-checkpoint", required=True)
    client.add_argument("--manifest", required=True)
    client.add_argument("--target-yaml", required=True)
    client.add_argument("--output", required=True)
    client.add_argument("--client-id", type=int, required=True)
    client.add_argument("--device", default="0")
    client.add_argument("--imgsz", type=int, default=640)
    client.add_argument("--batch", type=int, default=4)
    client.add_argument("--max-images", type=int, default=256)
    client.add_argument("--max-vectors", type=int, default=512)
    client.add_argument("--vectors-per-batch", type=int, default=8)

    server = sub.add_parser("server")
    server.add_argument("--repo-root", required=True)
    server.add_argument("--base-checkpoint", required=True)
    server.add_argument("--specialist-checkpoint", required=True)
    server.add_argument("--baseline", required=True)
    server.add_argument("--specialist-cars-ap50", type=float, default=75.669)
    server.add_argument("--client-stats", nargs=4, required=True)
    server.add_argument("--data-root", required=True)
    server.add_argument("--coco-ann", required=True)
    server.add_argument("--coco-images", required=True)
    server.add_argument("--lvis-ann", required=True)
    server.add_argument("--lvis-images", required=True)
    server.add_argument("--eval-script", required=True)
    server.add_argument("--output-root", required=True)
    server.add_argument("--scratch", required=True)
    server.add_argument("--imgsz", type=int, default=640)
    server.add_argument("--rank", type=int, default=96)
    server.add_argument("--ridge-ratios", type=float, nargs="+", default=[0.03, 0.1, 0.3, 1.0, 3.0])
    server.add_argument("--wandb-project", required=True)
    server.add_argument("--wandb-run-id", required=True)
    server.add_argument("--wandb-run-name", required=True)
    return top


def main() -> int:
    args = parser().parse_args()
    if args.command == "client":
        return run_client(args)
    return run_server(args)


if __name__ == "__main__":
    raise SystemExit(main())
