#!/usr/bin/env python3
"""Run Fed-RTEP v2 as a one-round validation or five-round FL experiment."""

from __future__ import annotations
import os as _research_os  # Publication: configurable private paths.

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from run_fl_rtep_iid import (
    ap50,
    harmonic3,
    last_csv_row,
    one_gpu_step,
    read_json,
    run_checked,
    run_parallel,
    sha256_file,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--rounds", type=int, choices=(1, 4, 5, 20), required=True)
    parser.add_argument("--local-epochs", type=int, default=20)
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--branch-protected", action="store_true")
    parser.add_argument("--adaptive-consensus", action="store_true")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--nbs", type=int, default=16)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lr0", type=float, default=1e-4)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--warmup-epochs", type=float, default=1.0)
    parser.add_argument("--probe-candidates", type=int, default=1024)
    parser.add_argument("--probe-count", type=int, default=64)
    parser.add_argument("--probe-seed", type=int, default=20260914)
    parser.add_argument("--semantic-batch", type=int, default=2)
    parser.add_argument("--max-points-per-region", type=int, default=512)
    parser.add_argument("--background-weight", type=float, default=1.0)
    parser.add_argument("--foreground-weight", type=float, default=0.25)
    parser.add_argument("--budget-rms", type=float, default=0.20)
    parser.add_argument("--trigger-ratio", type=float, default=0.8)
    parser.add_argument("--gradient-cap-ratio", type=float, default=0.25)
    parser.add_argument("--pullback-cap-ratio", type=float, default=1.0)
    parser.add_argument("--proximal-cap-ratio", type=float, default=0.10)
    parser.add_argument("--consensus-floor", type=float, default=0.50)
    parser.add_argument("--consensus-power", type=float, default=2.0)
    parser.add_argument("--orthogonal-guard", action="store_true")
    parser.add_argument("--orthogonal-cap-ratio", type=float, default=0.50)
    parser.add_argument("--cars-upper-ap50", type=float, default=0.902569)
    parser.add_argument("--wandb-project", required=True)
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-run-id", required=True)
    parser.add_argument("--wandb-run-name", required=True)
    parser.add_argument("--method-label")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    method_name = args.method_label or (
        "Fed-RTEP-v3"
        if args.adaptive_consensus
        else ("Fed-RTEP-v2.1" if args.branch_protected else "Fed-RTEP-v2")
    )
    if (args.batch, args.nbs) != (16, 16):
        raise ValueError("Protocol requires batch=nbs=16 per client")
    allowed = {(1, 20), (5, 20), (4, 5), (20, 5)}
    if (args.rounds, args.local_epochs) not in allowed:
        raise ValueError(f"Unsupported rounds/local-epochs protocol: {(args.rounds, args.local_epochs)}")
    if args.adaptive_consensus != (args.local_epochs == 5):
        raise ValueError("Adaptive-consensus requires the R4/R20 x E5 protocol")
    if args.orthogonal_guard and not args.adaptive_consensus:
        raise ValueError("Orthogonal guard requires the adaptive-consensus protocol")
    if args.validation != (args.rounds * args.local_epochs == 20):
        raise ValueError("Use --validation exactly for a 20-total-local-epoch decision run")
    repo = Path(args.repo_root).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    initial = Path(args.checkpoint).expanduser().resolve()
    baseline_path = Path(args.baseline).expanduser().resolve()
    out = Path(args.out_root).expanduser().resolve()
    for path in (repo, data_root):
        if not path.is_dir():
            raise FileNotFoundError(path)
    for path in (initial, baseline_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    for client in range(4):
        for path in (
            data_root / f"config/model189_client_{client}_isolated.yaml",
            data_root / f"manifests/client_{client}_train.txt",
        ):
            if not path.is_file():
                raise FileNotFoundError(path)

    eval_specs = (
        ("stanford_model189", data_root / "annotations/val.json", data_root / "images/train", "coco", 16, 189),
        ("coco_val", Path(_research_os.path.expandvars('${DATA_ROOT}/coco/annotations/instances_val2017.json')), Path(_research_os.path.expandvars('${DATA_ROOT}/coco/val2017')), "coco", 16, 0),
        ("minilvis_minival", Path(_research_os.path.expandvars('${DATA_ROOT}/minilvis/annotations/lvis_v1_minival_inserted_image_name.json')), Path(_research_os.path.expandvars('${DATA_ROOT}/minilvis/val2017')), "lvis", 4, 0),
    )
    for _, ann, images, *_ in eval_specs:
        if not ann.is_file() or not images.is_dir():
            raise FileNotFoundError(f"Missing evaluation input: {ann}, {images}")
    baseline_reports = read_json(baseline_path)["e0"]["reports"]
    baseline_scores = {name: ap50(baseline_reports[name]) for name, *_ in eval_specs}
    if args.cars_upper_ap50 <= baseline_scores["stanford_model189"]:
        raise ValueError("Cars upper bound must exceed zero-shot Cars AP50")

    out.mkdir(parents=True, exist_ok=True)
    global_path = out / "global.pt"
    history_path = out / "fl_metrics.jsonl"
    shutil.copy2(initial, global_path)
    final_name = (
        "fed_rtep_v4_final.pt"
        if args.orthogonal_guard
        else ("fed_rtep_v3_final.pt" if args.adaptive_consensus else "fed_rtep_v2_final.pt")
    )
    for stale in (history_path, out / "latest.json", out / "summary.json", out / final_name):
        stale.unlink(missing_ok=True)

    environment = os.environ.copy()
    environment.setdefault("WANDB_MODE", "online")
    scratch = Path(environment.get("TMPDIR", f"/tmp/fed_rtep_v2_{os.getpid()}")) / "rounds"
    scratch.mkdir(parents=True, exist_ok=True)
    scripts = Path(__file__).resolve().parent
    train_script = scripts / "train_fed_rtep_v2.py"
    aggregate_script = scripts / (
        "strict_fedavg_rtep_v3.py"
        if args.adaptive_consensus
        else ("strict_fedavg_rtep_v21.py" if args.branch_protected else "strict_fedavg_rtep_v2.py")
    )
    eval_script = scripts / "evaluate_open_vocab.py"
    for path in (train_script, aggregate_script, eval_script):
        if not path.is_file():
            raise FileNotFoundError(path)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    from fed_rtep_modules import build_random_text_probe_bank
    import torch

    probe_payload = build_random_text_probe_bank(
        text_model="mobileclip:blt",
        candidates=args.probe_candidates,
        probes=args.probe_count,
        seed=args.probe_seed,
        device="cpu",
    )
    probe_path = scratch / "random_text_probe_bank.pt"
    torch.save(probe_payload, probe_path)
    write_json(
        out / "probe_bank_metadata.json",
        {key: value for key, value in probe_payload.items() if not isinstance(value, torch.Tensor)},
    )

    import wandb

    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        id=args.wandb_run_id,
        resume="allow",
        name=args.wandb_run_name,
        group="stanford-car-single-checkpoint-retention",
        job_type=(
            ("fed-rtep-v4-validation" if args.validation else "fed-rtep-v4")
            if args.orthogonal_guard
            else (
                ("fed-rtep-v3-validation" if args.validation else "fed-rtep-v3")
                if args.adaptive_consensus
                else ("fed-rtep-v2-validation" if args.validation else "fed-rtep-v2")
            )
        ),
        config={
            "method": method_name,
            "validation_only": args.validation,
            "model": "ordinary unfused YOLOE-v8l-seg-det",
            "clients": 4,
            "condition": "IID",
            "rounds": args.rounds,
            "local_epochs": args.local_epochs,
            "formal_schedule_epochs": 100,
            "batch_per_client": 16,
            "total_parallel_batch": 64,
            "optimizer": "AdamW",
            "local_guard": "pre-optimizer conflict projection",
            "gradient_cap_ratio": args.gradient_cap_ratio,
            "adaptive_pullback": args.adaptive_consensus and not args.orthogonal_guard,
            "pullback_cap_ratio": args.pullback_cap_ratio,
            "proximal_cap_ratio": 0.0 if args.orthogonal_guard else args.proximal_cap_ratio,
            "orthogonal_guard": args.orthogonal_guard,
            "orthogonal_cap_ratio": args.orthogonal_cap_ratio,
            "post_step_parameter_edit": False,
            "branch_protected": args.branch_protected,
            "server_update": (
                "sample-weighted FedAvg delta with soft client sign consensus"
                if args.adaptive_consensus
                else "convex previous-global to raw-FedAvg line"
            ),
            "consensus_floor": args.consensus_floor if args.adaptive_consensus else None,
            "consensus_power": args.consensus_power if args.adaptive_consensus else None,
            "server_extrapolation": False,
            "training_data": "Stanford Cars only",
            "COCO_or_LVIS_used_for_training_calibration_or_selection": False,
            "final_inference_models": 1,
        },
    )
    run.define_metric("round")
    run.define_metric("global_epoch")
    for namespace in ("eval", "raw_fedavg", "local", "adaptation", "retention", "forgetting", "harmonic", "schedule", "guard"):
        run.define_metric(f"{namespace}/*", step_metric="global_epoch")
    run.log(
        {
            "round": 0.0,
            "global_epoch": 0.0,
            "eval/stanford_model189/AP50": baseline_scores["stanford_model189"],
            "eval/coco_val/AP50": baseline_scores["coco_val"],
            "eval/minilvis_minival/AP50": baseline_scores["minilvis_minival"],
            "retention/coco_AP50_ratio": 1.0,
            "retention/minilvis_AP50_ratio": 1.0,
            "harmonic/normalized_AP50": 0.0,
        },
        step=0,
    )

    def eval_command(checkpoint: Path, spec, output: Path, label: str):
        name, ann, images, evaluator, batch, expected = spec
        command = [
            sys.executable, str(eval_script), "--repo-root", str(repo),
            "--checkpoint", str(checkpoint), "--ann", str(ann),
            "--images-dir", str(images), "--dataset-name", label,
            "--evaluator", evaluator, "--output", str(output), "--device", "0",
            "--batch", str(batch), "--imgsz", str(args.imgsz), "--workers", "0",
        ]
        if expected:
            command += ["--expected-classes", str(expected)]
        env = environment.copy()
        env["TMPDIR"] = str(output.parent / f"tmp_{label}")
        env["YOLO_CONFIG_DIR"] = str(output.parent / f"ultralytics_{label}")
        Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
        Path(env["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
        return one_gpu_step(command), env

    try:
        for rnd in range(1, args.rounds + 1):
            round_dir = scratch / f"round_{rnd:03d}"
            shutil.rmtree(round_dir, ignore_errors=True)
            round_dir.mkdir(parents=True)
            # A decision run and a formal run both follow the same 100-epoch
            # learning-rate curve; only the communication interval differs.
            local_epochs = args.local_epochs
            global_epoch_start = (rnd - 1) * local_epochs
            total_epochs = 100
            schedule = lambda epoch: max(1.0 - epoch / total_epochs, 0.0) * (1.0 - args.lrf) + args.lrf
            start_factor = schedule(global_epoch_start)
            round_lr0 = args.lr0 * start_factor
            desired_last = schedule(global_epoch_start + local_epochs - 1) / start_factor
            round_lrf = (
                (local_epochs * desired_last - 1.0) / (local_epochs - 1)
                if local_epochs > 1 else desired_last
            )
            warmup = args.warmup_epochs if rnd == 1 else 0.0
            close_mosaic = 0 if global_epoch_start + local_epochs <= 95 else global_epoch_start + local_epochs - 95

            commands: list[list[str]] = []
            environments: list[dict[str, str]] = []
            records: list[dict[str, Any]] = []
            for index in range(4):
                client_id = index + 1
                client_dir = round_dir / f"client_{client_id}"
                command = [
                    sys.executable, str(train_script),
                    "--repo-root", str(repo), "--checkpoint", str(global_path),
                    "--teacher-checkpoint", str(initial), "--probe-bank", str(probe_path),
                    "--data", str(data_root / f"config/model189_client_{index}_isolated.yaml"),
                    "--project", str(client_dir), "--name", "local",
                    "--client-id", str(client_id), "--epochs", str(local_epochs),
                    "--batch", "16", "--nbs", "16", "--imgsz", str(args.imgsz),
                    "--device", "0", "--workers", str(args.workers),
                    "--lr0", str(round_lr0), "--lrf", str(round_lrf),
                    "--warmup-epochs", str(warmup), "--close-mosaic", str(close_mosaic),
                    "--semantic-batch", str(args.semantic_batch),
                    "--max-points-per-region", str(args.max_points_per_region),
                    "--background-weight", str(args.background_weight),
                    "--foreground-weight", str(args.foreground_weight),
                    "--budget-rms", str(args.budget_rms),
                    "--trigger-ratio", str(args.trigger_ratio),
                    "--gradient-cap-ratio", str(args.gradient_cap_ratio),
                    "--seed", str(1000 * rnd + index),
                ]
                if args.branch_protected:
                    command.append("--branch-protected")
                if args.adaptive_consensus:
                    if args.orthogonal_guard:
                        command += [
                            "--orthogonal-guard",
                            "--orthogonal-cap-ratio", str(args.orthogonal_cap_ratio),
                            "--proximal-cap-ratio", "0.0",
                        ]
                    else:
                        command += [
                            "--adaptive-pullback",
                            "--pullback-cap-ratio", str(args.pullback_cap_ratio),
                            "--proximal-cap-ratio", str(args.proximal_cap_ratio),
                        ]
                client_env = environment.copy()
                client_env["TMPDIR"] = str(round_dir / f"tmp_client_{client_id}")
                client_env["YOLO_CONFIG_DIR"] = str(round_dir / f"ultralytics_client_{client_id}")
                Path(client_env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
                Path(client_env["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
                client_env["RANK"] = "-1"
                commands.append(one_gpu_step(command))
                environments.append(client_env)
                manifest = data_root / f"manifests/client_{index}_train.txt"
                records.append(
                    {
                        "client_id": client_id,
                        "checkpoint": str(client_dir / "local/weights/last.pt"),
                        "safe_alpha_report": str(client_dir / "local/rtep_v2_safe_alpha.json"),
                        "aux_csv": str(client_dir / "local/rtep_v2_aux.csv"),
                        "sample_count": sum(1 for line in manifest.open(encoding="utf-8") if line.strip()),
                    }
                )
            version = "v4" if args.orthogonal_guard else ("v3" if args.adaptive_consensus else "v2")
            print(
                f"Round {rnd}: launching four Fed-RTEP {version} clients "
                f"for {local_epochs} local epochs",
                flush=True,
            )
            run_parallel(commands, environments)
            for record in records:
                for key in ("checkpoint", "safe_alpha_report", "aux_csv"):
                    if not Path(record[key]).is_file():
                        raise FileNotFoundError(record[key])
            client_manifest = round_dir / "clients.json"
            write_json(client_manifest, {"round": rnd, "clients": records})
            raw_candidate = round_dir / "raw_fedavg.pt"
            pending = round_dir / "global_pending.pt"
            aggregate_metrics = round_dir / "fed_rtep_v2_aggregate.json"
            run_checked(
                [
                    sys.executable, str(aggregate_script), "--repo-root", str(repo),
                    "--template", str(global_path), "--client-manifest", str(client_manifest),
                    "--raw-output", str(raw_candidate), "--output", str(pending),
                    "--metrics-out", str(aggregate_metrics), "--round", str(rnd),
                    "--local-epochs", str(local_epochs),
                    *(
                        [
                            "--consensus-floor", str(args.consensus_floor),
                            "--consensus-power", str(args.consensus_power),
                        ]
                        if args.adaptive_consensus else []
                    ),
                ],
                environment,
            )

            local_reports: dict[str, dict[str, Any]] = {}
            if args.validation:
                local_commands, local_envs, local_outputs = [], [], []
                cars_spec = eval_specs[0]
                for record in records:
                    output = round_dir / f"local_client_{record['client_id']}_cars.json"
                    command, env = eval_command(Path(record["checkpoint"]), cars_spec, output, f"local_client_{record['client_id']}_cars")
                    local_commands.append(command); local_envs.append(env); local_outputs.append(output)
                run_parallel(local_commands, local_envs)
                local_reports = {
                    f"client_{record['client_id']}": read_json(output)
                    for record, output in zip(records, local_outputs)
                }

            combined_commands, combined_envs = [], []
            raw_output = round_dir / "raw_fedavg_cars.json"
            command, env = eval_command(raw_candidate, eval_specs[0], raw_output, "raw_fedavg_cars")
            combined_commands.append(command); combined_envs.append(env)
            safe_outputs: list[Path] = []
            for spec in eval_specs:
                output = round_dir / f"safe_{spec[0]}.json"
                command, env = eval_command(pending, spec, output, f"safe_{spec[0]}")
                combined_commands.append(command); combined_envs.append(env); safe_outputs.append(output)
            run_parallel(combined_commands, combined_envs)
            raw_report = read_json(raw_output)
            reports = {spec[0]: read_json(path) for spec, path in zip(eval_specs, safe_outputs)}
            aggregation = read_json(aggregate_metrics)
            cars = ap50(reports["stanford_model189"])
            coco = ap50(reports["coco_val"])
            lvis = ap50(reports["minilvis_minival"])
            cars_progress = max(0.0, min(1.0, (cars - baseline_scores["stanford_model189"]) / (args.cars_upper_ap50 - baseline_scores["stanford_model189"])))
            coco_retention = max(0.0, min(1.0, coco / baseline_scores["coco_val"]))
            lvis_retention = max(0.0, min(1.0, lvis / baseline_scores["minilvis_minival"]))
            row: dict[str, float] = {
                "round": float(rnd),
                "global_epoch": float(rnd * local_epochs),
                "schedule/lr0": round_lr0,
                "schedule/local_lrf": round_lrf,
                "raw_fedavg/stanford_model189_AP50": ap50(raw_report),
                "eval/stanford_model189/AP50": cars,
                "eval/coco_val/AP50": coco,
                "eval/minilvis_minival/AP50": lvis,
                "adaptation/model189_AP50_gain": cars - baseline_scores["stanford_model189"],
                "retention/coco_AP50_ratio": coco_retention,
                "retention/minilvis_AP50_ratio": lvis_retention,
                "forgetting/coco_val_AP50_drop": baseline_scores["coco_val"] - coco,
                "forgetting/minilvis_minival_AP50_drop": baseline_scores["minilvis_minival"] - lvis,
                "harmonic/raw_AP50": harmonic3(cars, coco, lvis),
                "harmonic/normalized_AP50": harmonic3(cars_progress, coco_retention, lvis_retention),
                "guard/server_alpha": float(aggregation["server_alpha"]),
                "guard/raw_predictions_cars": float(raw_report["predictions"]),
                "guard/safe_predictions_cars": float(reports["stanford_model189"]["predictions"]),
            }
            for calibration in aggregation["client_calibration"]:
                client_id = calibration["client_id"]
                row[f"guard/client_{client_id}_safe_alpha"] = float(calibration["selected_alpha"])
                row[f"guard/client_{client_id}_candidate_rms"] = float(calibration["candidate_guard_rms"])
                aux = last_csv_row(Path(records[client_id - 1]["aux_csv"]))
                for key in (
                    "guard_rms",
                    "correction_to_task_ratio",
                    "conflict_blocks",
                    "adaptive_pullback_blocks",
                    "proximal_blocks",
                    "orthogonal_guard_blocks",
                ):
                    if key in aux:
                        row[f"guard/client_{client_id}_{key}"] = aux[key]
            if args.validation:
                for label, report in local_reports.items():
                    row[f"local/{label}_cars_AP50"] = ap50(report)
                    row[f"local/{label}_cars_predictions"] = float(report["predictions"])

            validation_pass = (
                reports["stanford_model189"]["predictions"] > 0
                and cars > baseline_scores["stanford_model189"]
                and raw_report["predictions"] > 0
                and all(report["predictions"] > 0 for report in local_reports.values())
            ) if args.validation else None
            record = {
                "round": rnd,
                "logged": row,
                "validation_pass": validation_pass,
                "reports": reports,
                "raw_fedavg_cars": raw_report,
                "local_client_cars": local_reports,
                "aggregation": aggregation,
            }
            staged = global_path.with_name(f".{global_path.name}.staged")
            shutil.copy2(pending, staged)
            if sha256_file(staged) != sha256_file(pending):
                raise OSError("Checkpoint staging verification failed")
            os.replace(staged, global_path)
            with history_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            write_json(out / "latest.json", record)
            run.log(row, step=rnd)

            if not args.validation and reports["stanford_model189"]["predictions"] == 0:
                run.summary["fail_fast_reason"] = "zero Cars predictions after safe aggregation"
                raise RuntimeError("Fed-RTEP v2 fail-fast: safe global model has zero Cars predictions")
            shutil.rmtree(round_dir, ignore_errors=True)

        final_path = out / final_name
        final_path.unlink(missing_ok=True)
        try:
            os.link(global_path, final_path)
        except OSError:
            shutil.copy2(global_path, final_path)
        latest = read_json(out / "latest.json")
        summary = {
            "status": "complete",
            "method": method_name,
            "protocol": (
                f"validation R{args.rounds}xE{args.local_epochs}"
                if args.validation else f"formal R{args.rounds}xE{args.local_epochs}"
            ),
            "validation_pass": latest["validation_pass"] if args.validation else None,
            "final_checkpoint": str(final_path),
            "final_checkpoint_sha256": sha256_file(final_path),
            "final_metrics": latest["logged"],
            "one_ordinary_promptable_YOLOE_checkpoint": True,
            "COCO_or_LVIS_used_for_training_calibration_or_selection": False,
        }
        write_json(out / "summary.json", summary)
        run.summary.update(summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return 0
    finally:
        run.finish()


if __name__ == "__main__":
    raise SystemExit(main())
