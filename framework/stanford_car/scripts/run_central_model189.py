#!/usr/bin/env python3
"""Run E0 (pretrained evaluation) and E1 (central Model-189 fine-tune)."""

from __future__ import annotations
import os as _research_os  # Publication: configurable private paths.

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", required=True, help="THU-MIG/yoloe checkout")
    p.add_argument("--data-root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out-root", required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="0,1,2,3")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--wandb-project", default="fgovd_stanford_central")
    p.add_argument("--wandb-entity")
    p.add_argument("--wandb-run-id", default="stanford_model189_central")
    return p.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_checked(command: list[str], env: dict[str, str]) -> None:
    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, env=env, check=True)


def eval_one(args: argparse.Namespace, checkpoint: Path, name: str, ann: Path, images: Path, evaluator: str, out: Path, device: str, batch: int, expected: int = 0) -> dict[str, Any]:
    command = [sys.executable, str(Path(__file__).with_name("evaluate_open_vocab.py")), "--repo-root", args.repo_root, "--checkpoint", str(checkpoint), "--ann", str(ann), "--images-dir", str(images), "--dataset-name", name, "--evaluator", evaluator, "--output", str(out), "--device", device, "--batch", str(batch), "--imgsz", str(args.imgsz), "--workers", "0"]
    if expected:
        command += ["--expected-classes", str(expected)]
    run_checked(command, os.environ.copy())
    return read_json(out)


def log_wandb(args: argparse.Namespace, e0: dict[str, Any], e1: dict[str, Any], train_csv: Path | None, summary_path: Path) -> None:
    try:
        import wandb
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("wandb is required for the experiment record") from exc
    run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, id=args.wandb_run_id, resume="allow", name="E0_E1_Model189_central", job_type="central", config={"dataset": "Stanford Cars Model-189", "epochs": args.epochs, "batch": args.batch, "gpu": args.device})
    run.define_metric("round")
    run.define_metric("eval/*", step_metric="round")
    def emit(phase: str, report: dict[str, Any]) -> None:
        values: dict[str, float] = {}
        for key, value in report.get("metrics", {}).items():
            if isinstance(value, (int, float)):
                values[f"eval/{phase}/{report['dataset']}/{key}"] = float(value)
        values["round"] = 0 if phase == "E0" else args.epochs
        run.log(values)
    emit("E0", e0); emit("E1", e1)
    e0_model = e0["reports"]["stanford_model189"]["metrics"]["AP50"]
    e1_model = e1["reports"]["stanford_model189"]["metrics"]["AP50"]
    run.summary["adaptation/model189_AP50_gain"] = float(e1_model - e0_model)
    for ds in ("coco_val", "minilvis_minival"):
        if ds in e0["reports"] and ds in e1["reports"]:
            k = "AP50"
            run.summary[f"forgetting/{ds}_AP50_drop"] = float(e0["reports"][ds]["metrics"].get(k, 0.0) - e1["reports"][ds]["metrics"].get(k, 0.0))
    if train_csv and train_csv.is_file():
        artifact = wandb.Artifact("stanford-central-training-curves", type="training-results")
        artifact.add_file(str(train_csv), name="results.csv")
        run.log_artifact(artifact)
    run.summary["summary_json"] = str(summary_path)
    run.finish()


def main() -> int:
    args = parse_args()
    if args.epochs < 1 or args.batch < 1:
        raise ValueError("epochs and batch must be positive")
    data_root = Path(args.data_root).expanduser().resolve()
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    out = Path(args.out_root).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    for path in (data_root / "config/model189_central.yaml", data_root / "annotations/val.json", checkpoint):
        if not path.exists():
            raise FileNotFoundError(path)
    env = os.environ.copy(); env.setdefault("WANDB_MODE", "online"); env["TMPDIR"] = "/tmp/stanford_model189_central"; Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    eval_specs = [("stanford_model189", data_root / "annotations/val.json", data_root / "images/train", "coco", "0", 16, 189), ("coco_val", Path(_research_os.path.expandvars('${DATA_ROOT}/coco/annotations/instances_val2017.json')), Path(_research_os.path.expandvars('${DATA_ROOT}/coco/val2017')), "coco", "1", 16, 0), ("minilvis_minival", Path(_research_os.path.expandvars('${DATA_ROOT}/minilvis/annotations/lvis_v1_minival_inserted_image_name.json')), Path(_research_os.path.expandvars('${DATA_ROOT}/minilvis/val2017')), "lvis", "2", 4, 0)]
    for _, ann, images, _, _, _, _ in eval_specs:
        if not ann.is_file() or not images.is_dir():
            raise FileNotFoundError(f"Evaluation input missing: {ann}, {images}")

    def phase(phase_name: str, ckpt: Path) -> dict[str, Any]:
        reports: dict[str, Any] = {}
        phase_dir = out / phase_name.lower(); phase_dir.mkdir(parents=True, exist_ok=True)
        for name, ann, images, evaluator, device, batch, expected in eval_specs:
            reports[name] = eval_one(args, ckpt, name, ann, images, evaluator, phase_dir / f"{name}.json", device, batch, expected)
        result = {"phase": phase_name, "checkpoint": str(ckpt), "reports": reports}
        (phase_dir / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return result

    e0 = phase("E0", checkpoint)
    train_dir = out / "train"
    train_cmd = [sys.executable, str(Path(__file__).with_name("train_prompt_preserving.py")), "--repo-root", args.repo_root, "--checkpoint", str(checkpoint), "--data", str(data_root / "config/model189_central.yaml"), "--mode", "central", "--project", str(train_dir), "--name", "model189_20ep", "--epochs", str(args.epochs), "--batch", str(args.batch), "--imgsz", str(args.imgsz), "--device", args.device, "--workers", str(args.workers), "--save-period", "-1", "--val-interval", "1", "--no-plots", "--expected-classes", "189", "--embedding-cache-policy", "ensure", "--wandb-project", args.wandb_project, "--wandb-run-id", args.wandb_run_id, "--wandb-run-name", "E0_E1_Model189_central", "--wandb-group", "stanford-car-model189", "--wandb-job-type", "central", "--wandb-mode", "online", "--no-trainer-wandb"]
    if args.wandb_entity:
        train_cmd += ["--wandb-entity", args.wandb_entity]
    run_checked(train_cmd, env)
    run_dir = train_dir / "model189_20ep"
    last = run_dir / "weights/last.pt"
    best = run_dir / "weights/best.pt"
    final_ckpt = out / "model189_central_final.pt"
    shutil.copy2(best if best.is_file() else last, final_ckpt)
    e1 = phase("E1", final_ckpt)
    summary = {"experiment": "E0+E1 central Stanford Cars Model-189", "e0": e0, "e1": e1, "final_checkpoint": str(final_ckpt)}
    summary_path = out / "central_summary.json"; summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log_wandb(args, e0, e1, run_dir / "results.csv", summary_path)
    # Only the compact curve/manifest and selected final checkpoint remain.
    shutil.rmtree(run_dir / "weights", ignore_errors=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
