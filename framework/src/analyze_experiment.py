#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any

try:
    import torch
except Exception as exc:  # pragma: no cover - user-facing runtime guard
    raise SystemExit(
        "This script needs PyTorch to read fl_client_meta.pt. "
        "Run it inside the yoloe conda/SIF environment. Original error: " + repr(exc)
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Summarize YOLOE FL experiment metrics: time, mAP, upload/transfer size."
    )
    parser.add_argument("exp_dir", type=Path, help="Experiment directory, e.g. experiments/kitti_fedavg_full_4C_6R_...")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory. Default: <exp_dir>/analysis",
    )
    parser.add_argument("--rounds", type=int, default=None, help="Expected number of rounds. Auto-detected by default.")
    parser.add_argument("--clients", type=int, default=None, help="Expected number of clients. Auto-detected by default.")
    parser.add_argument(
        "--client-output-id",
        default=None,
        help="Client output subdirectory under <exp_dir>/client_outputs. "
        "Default: auto-select the directory with the most r*_c* runs.",
    )
    return parser.parse_args()


def safe_float(value: Any, default: float | None = None):
    try:
        if value is None or value == "":
            return default
        return float(value)
    except Exception:
        return default


def safe_int(value: Any, default: int | None = None):
    try:
        if value is None or value == "":
            return default
        return int(value)
    except Exception:
        return default


def load_torch_dict(path: Path):
    if not path.exists():
        return {}
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return payload if isinstance(payload, dict) else {}


def load_json(path: Path):
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_results_last(path: Path):
    if not path.exists():
        return {}, []
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = reader.fieldnames or []
    return (rows[-1] if rows else {}), fieldnames


def metric_from_row(row: dict[str, Any], wanted: str):
    aliases = {
        "map50": ["metrics/map50(b)", "metrics/map50", "map50"],
        "map5095": ["metrics/map50-95(b)", "metrics/map50-95", "map50-95", "map5095"],
        "precision": ["metrics/precision(b)", "metrics/precision", "precision"],
        "recall": ["metrics/recall(b)", "metrics/recall", "recall"],
    }[wanted]
    normalized = {key.strip().lower(): value for key, value in row.items()}
    for key in aliases:
        if key in normalized:
            return safe_float(normalized[key])
    for key, value in normalized.items():
        compact = key.replace(" ", "")
        if wanted == "map50" and "map50" in compact and "map50-95" not in compact:
            return safe_float(value)
        if wanted == "map5095" and ("map50-95" in compact or "map5095" in compact):
            return safe_float(value)
    return None


def is_client_run_dir(path: Path):
    name = path.name
    if not path.is_dir() or not name.startswith("r") or "_c" not in name:
        return False
    try:
        int(name.split("_c", 1)[0][1:])
        int(name.rsplit("_c", 1)[1])
    except Exception:
        return False
    return True


def find_client_root(exp_dir: Path, client_output_id: str | None = None):
    base = exp_dir / "client_outputs"
    if client_output_id:
        root = base / client_output_id
        if not root.exists():
            raise SystemExit(f"Client output directory does not exist: {root}")
        return root

    preferred = base / exp_dir.name
    candidates = []
    if preferred.exists():
        candidates.append(preferred)
    if base.exists():
        candidates.extend(path for path in base.iterdir() if path.is_dir() and path != preferred)

    scored = []
    for candidate in candidates:
        run_count = sum(1 for path in candidate.glob("r*_c*") if is_client_run_dir(path))
        meta_count = sum(1 for path in candidate.glob("r*_c*/weights/fl_client_meta.pt"))
        result_count = sum(1 for path in candidate.glob("r*_c*/results.csv"))
        scored.append((run_count, meta_count, result_count, candidate))
    scored = [item for item in scored if item[0] > 0]
    if not scored:
        raise SystemExit(f"No client run directories found under {base}")
    scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return scored[0][3]


def detect_rounds(client_root: Path, exp_dir: Path):
    rounds = set()
    for path in (exp_dir / "aggregated_weights").glob("round_*_metrics.json"):
        try:
            rounds.add(int(path.stem.split("_")[1]))
        except Exception:
            pass
    for path in client_root.glob("r*_c*"):
        name = path.name
        if is_client_run_dir(path):
            try:
                rounds.add(int(name.split("_c", 1)[0][1:]))
            except Exception:
                pass
    return sorted(rounds)


def detect_clients(client_root: Path):
    clients = set()
    for path in client_root.glob("r*_c*"):
        name = path.name
        if is_client_run_dir(path):
            try:
                clients.add(int(name.rsplit("_c", 1)[1]))
            except Exception:
                pass
    return sorted(clients)


def avg(values):
    values = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return mean(values) if values else None


def weighted_avg(items, value_key: str, weight_key: str):
    total = 0.0
    weighted = 0.0
    for item in items:
        value = item.get(value_key)
        weight = item.get(weight_key) or 0
        if value is None or weight <= 0:
            continue
        total += float(weight)
        weighted += float(value) * float(weight)
    return weighted / total if total > 0 else None


def fmt(value, digits=4):
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    args = parse_args()
    exp_dir = args.exp_dir.resolve()
    if not exp_dir.exists():
        raise SystemExit(f"Experiment directory does not exist: {exp_dir}")

    out_dir = (args.out_dir or (exp_dir / "analysis")).resolve()
    client_root = find_client_root(exp_dir, args.client_output_id)
    agg_dir = exp_dir / "aggregated_weights"

    rounds = list(range(1, args.rounds + 1)) if args.rounds else detect_rounds(client_root, exp_dir)
    clients = list(range(1, args.clients + 1)) if args.clients else detect_clients(client_root)
    if not rounds:
        raise SystemExit(f"No rounds detected under {exp_dir}")
    if not clients:
        raise SystemExit(f"No clients detected under {client_root}")

    client_rows: list[dict[str, Any]] = []
    round_rows: list[dict[str, Any]] = []
    result_headers: list[str] = []

    for round_num in rounds:
        round_metrics = load_json(agg_dir / f"round_{round_num}_metrics.json")
        round_clients = []
        for client_id in clients:
            run_dir = client_root / f"r{round_num}_c{client_id}"
            weights_dir = run_dir / "weights"
            meta = load_torch_dict(weights_dir / "fl_client_meta.pt")
            last_result, headers = read_results_last(run_dir / "results.csv")
            if headers and not result_headers:
                result_headers = headers

            selected_checkpoint = Path(str(meta.get("selected_checkpoint", ""))) if meta.get("selected_checkpoint") else None
            upload_artifact = Path(str(meta.get("upload_artifact", ""))) if meta.get("upload_artifact") else None
            selected_checkpoint_bytes = safe_int(meta.get("selected_checkpoint_bytes"), 0) or 0
            upload_artifact_bytes = safe_int(meta.get("upload_artifact_bytes"), 0) or 0
            if upload_artifact_bytes <= 0 and upload_artifact and upload_artifact.exists():
                upload_artifact_bytes = upload_artifact.stat().st_size
            if selected_checkpoint_bytes <= 0 and selected_checkpoint and selected_checkpoint.exists():
                selected_checkpoint_bytes = selected_checkpoint.stat().st_size

            row = {
                "round": round_num,
                "client_id": client_id,
                "sample_count": safe_int(meta.get("sample_count"), 0) or 0,
                "local_steps": safe_int(meta.get("local_steps"), 0) or 0,
                "train_wall_seconds": safe_float(meta.get("train_wall_seconds"), None),
                "train_wall_minutes": None,
                "upload_artifact_bytes": upload_artifact_bytes,
                "upload_artifact_mb": upload_artifact_bytes / (1024.0 * 1024.0) if upload_artifact_bytes else None,
                "selected_checkpoint_bytes": selected_checkpoint_bytes,
                "selected_checkpoint_mb": selected_checkpoint_bytes / (1024.0 * 1024.0) if selected_checkpoint_bytes else None,
                "mAP50": metric_from_row(last_result, "map50"),
                "mAP50_95": metric_from_row(last_result, "map5095"),
                "precision": metric_from_row(last_result, "precision"),
                "recall": metric_from_row(last_result, "recall"),
                "results_epoch": safe_int(last_result.get("epoch"), None),
                "results_time": safe_float(last_result.get("time"), None),
                "selected_checkpoint": str(selected_checkpoint) if selected_checkpoint else "",
                "upload_artifact": str(upload_artifact) if upload_artifact else "",
            }
            if row["train_wall_seconds"] is not None:
                row["train_wall_minutes"] = row["train_wall_seconds"] / 60.0
            client_rows.append(row)
            round_clients.append(row)

        global_ckpt = agg_dir / f"global_round_{round_num}.pt"
        transfer_bytes = safe_int(round_metrics.get("transfer_bytes"), None)
        if transfer_bytes is None:
            transfer_bytes = sum((row.get("upload_artifact_bytes") or 0) for row in round_clients)
        transfer_mb = safe_float(round_metrics.get("transfer_mb"), None)
        if transfer_mb is None and transfer_bytes is not None:
            transfer_mb = transfer_bytes / (1024.0 * 1024.0)

        round_rows.append(
            {
                "round": round_num,
                "num_clients": len(round_clients),
                "total_transfer_bytes": transfer_bytes,
                "total_transfer_mb": transfer_mb,
                "avg_upload_mb_per_client": avg([row.get("upload_artifact_mb") for row in round_clients]),
                "avg_train_wall_seconds": avg([row.get("train_wall_seconds") for row in round_clients]),
                "max_train_wall_seconds": max([row.get("train_wall_seconds") or 0 for row in round_clients]) if round_clients else None,
                "min_train_wall_seconds": min([row.get("train_wall_seconds") or 0 for row in round_clients]) if round_clients else None,
                "avg_mAP50": avg([row.get("mAP50") for row in round_clients]),
                "avg_mAP50_95": avg([row.get("mAP50_95") for row in round_clients]),
                "weighted_mAP50_by_samples": weighted_avg(round_clients, "mAP50", "sample_count"),
                "weighted_mAP50_95_by_samples": weighted_avg(round_clients, "mAP50_95", "sample_count"),
                "global_checkpoint_bytes": global_ckpt.stat().st_size if global_ckpt.exists() else 0,
                "global_checkpoint_mb": global_ckpt.stat().st_size / (1024.0 * 1024.0) if global_ckpt.exists() else None,
            }
        )

    client_fields = [
        "round",
        "client_id",
        "sample_count",
        "local_steps",
        "train_wall_seconds",
        "train_wall_minutes",
        "upload_artifact_bytes",
        "upload_artifact_mb",
        "selected_checkpoint_bytes",
        "selected_checkpoint_mb",
        "mAP50",
        "mAP50_95",
        "precision",
        "recall",
        "results_epoch",
        "results_time",
        "selected_checkpoint",
        "upload_artifact",
    ]
    round_fields = [
        "round",
        "num_clients",
        "total_transfer_bytes",
        "total_transfer_mb",
        "avg_upload_mb_per_client",
        "avg_train_wall_seconds",
        "max_train_wall_seconds",
        "min_train_wall_seconds",
        "avg_mAP50",
        "avg_mAP50_95",
        "weighted_mAP50_by_samples",
        "weighted_mAP50_95_by_samples",
        "global_checkpoint_bytes",
        "global_checkpoint_mb",
    ]

    write_csv(out_dir / "client_summary.csv", client_rows, client_fields)
    write_csv(out_dir / "round_summary.csv", round_rows, round_fields)

    summary = {
        "exp_dir": str(exp_dir),
        "exp_id": exp_dir.name,
        "client_root": str(client_root),
        "rounds": rounds,
        "clients": clients,
        "round_summary": round_rows,
        "client_summary": client_rows,
        "results_csv_headers": result_headers,
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)

    final_round = round_rows[-1]
    text_lines = [
        f"Experiment: {exp_dir.name}",
        f"Directory: {exp_dir}",
        f"Client outputs: {client_root}",
        f"Detected rounds: {len(rounds)} ({rounds[0]}..{rounds[-1]})",
        f"Detected clients: {len(clients)} ({','.join(map(str, clients))})",
        "",
        "Final Round Summary",
        f"  round: {final_round['round']}",
        f"  avg_mAP50: {fmt(final_round['avg_mAP50'])}",
        f"  avg_mAP50-95: {fmt(final_round['avg_mAP50_95'])}",
        f"  weighted_mAP50_by_samples: {fmt(final_round['weighted_mAP50_by_samples'])}",
        f"  weighted_mAP50-95_by_samples: {fmt(final_round['weighted_mAP50_95_by_samples'])}",
        f"  avg_train_wall_seconds/client: {fmt(final_round['avg_train_wall_seconds'], 1)}",
        f"  max_train_wall_seconds/client: {fmt(final_round['max_train_wall_seconds'], 1)}",
        f"  avg_upload_mb/client: {fmt(final_round['avg_upload_mb_per_client'], 3)}",
        f"  total_transfer_mb/round: {fmt(final_round['total_transfer_mb'], 3)}",
        f"  global_checkpoint_mb: {fmt(final_round['global_checkpoint_mb'], 3)}",
        "",
        "Round Summary",
    ]
    for row in round_rows:
        text_lines.append(
            "  "
            f"r{row['round']}: "
            f"mAP50={fmt(row['avg_mAP50'])}, "
            f"mAP50-95={fmt(row['avg_mAP50_95'])}, "
            f"avg_time_s={fmt(row['avg_train_wall_seconds'], 1)}, "
            f"transfer_mb={fmt(row['total_transfer_mb'], 3)}"
        )
    (out_dir / "summary.txt").write_text("\n".join(text_lines) + "\n", encoding="utf-8")

    print("Analysis written to:")
    print(f"  {out_dir / 'summary.txt'}")
    print(f"  {out_dir / 'round_summary.csv'}")
    print(f"  {out_dir / 'client_summary.csv'}")
    print(f"  {out_dir / 'summary.json'}")
    print("")
    print("Final round:")
    print(f"  avg_mAP50={fmt(final_round['avg_mAP50'])}")
    print(f"  avg_mAP50-95={fmt(final_round['avg_mAP50_95'])}")
    print(f"  avg_time_s/client={fmt(final_round['avg_train_wall_seconds'], 1)}")
    print(f"  total_transfer_mb={fmt(final_round['total_transfer_mb'], 3)}")


if __name__ == "__main__":
    main()
