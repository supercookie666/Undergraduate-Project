#!/usr/bin/env python3
"""Run strict four-client YOLOE FedAvg inside one four-GPU allocation.

Protocol invariants are intentionally fixed:

* exactly four clients and four distinct visible GPUs;
* one local epoch per client per round;
* 100% participation (any client failure aborts the round);
* sample-size-weighted aggregation through ``strict_fedavg.py``;
* prompt guard must pass before a pending checkpoint is atomically promoted;
* no computation is submitted by this program -- it must run inside a Slurm
  compute allocation (normally one Singularity process with all four GPUs).

The data condition is selected with ``--condition`` or ``OVOD_CONDITION`` and
must be one of ``iid``, ``mild``, ``medium``, or ``severe``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import platform
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


CLIENT_COUNT = 4
LOCAL_EPOCHS = 1
PARTICIPATION_RATE = 1.0
CONDITIONS = ("iid", "mild", "medium", "severe")
CONDITION_DIRS = {
    "iid": "iid",
    "mild": "noniid_mild",
    "medium": "noniid_medium",
    "severe": "noniid_severe",
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LOGGER = logging.getLogger("ovod_federated")


class ProtocolError(RuntimeError):
    """A fail-closed FL protocol violation."""


@dataclass(frozen=True)
class ClientData:
    client_id: int
    source_client_id: int
    data_yaml: str
    sample_count: int


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ProtocolError(f"cannot read JSON {path}: {exc}") from exc


def setup_logging(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    LOGGER.addHandler(stream)
    file_handler = logging.FileHandler(run_dir / "orchestrator.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    LOGGER.addHandler(file_handler)


class RunLock(AbstractContextManager["RunLock"]):
    def __init__(self, run_dir: Path, force_unlock: bool = False):
        self.path = run_dir / ".orchestrator.lock"
        self.force_unlock = force_unlock
        self.token = str(uuid.uuid4())

    def __enter__(self) -> "RunLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            if not self.force_unlock:
                owner = self.path.read_text(encoding="utf-8", errors="replace")
                raise ProtocolError(f"run is already locked by {owner!r}; use --force-unlock only after verification")
            archived = self.path.with_name(f".orchestrator.lock.stale.{int(time.time())}")
            os.replace(self.path, archived)
        payload = {
            "token": self.token,
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "created_utc": utc_now(),
        }
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        try:
            payload = read_json(self.path) if self.path.exists() else {}
            if payload.get("token") == self.token:
                self.path.unlink(missing_ok=True)
        except Exception:
            LOGGER.exception("failed to remove orchestrator lock %s", self.path)


def load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise ProtocolError("PyYAML is required to count samples from client dataset YAML files") from exc
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ProtocolError(f"dataset YAML must be an object: {path}")
    return raw


def count_training_samples(data_yaml: Path) -> int:
    data = load_yaml(data_yaml)
    root = Path(data.get("path", data_yaml.parent)).expanduser()
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    train = data.get("train")
    if train is None:
        raise ProtocolError(f"dataset YAML has no train entry: {data_yaml}")
    items = train if isinstance(train, list) else [train]
    total = 0
    for item in items:
        path = Path(str(item)).expanduser()
        if not path.is_absolute():
            path = (root / path).resolve()
        if path.is_file() and path.suffix.lower() == ".txt":
            total += sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        elif path.is_dir():
            total += sum(1 for child in path.rglob("*") if child.is_file() and child.suffix.lower() in IMAGE_SUFFIXES)
        elif path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            total += 1
        else:
            raise ProtocolError(f"cannot count training samples from {path} (declared by {data_yaml})")
    if total <= 0:
        raise ProtocolError(f"client dataset contains no training images: {data_yaml}")
    return total


def condition_block(raw: dict[str, Any], condition: str) -> dict[str, Any]:
    accepted_names = (condition, CONDITION_DIRS[condition])
    for container_name in ("conditions", "splits", "partitions"):
        container = raw.get(container_name)
        if isinstance(container, dict):
            for accepted_name in accepted_names:
                if accepted_name in container:
                    block = container[accepted_name]
                    if not isinstance(block, dict):
                        raise ProtocolError(f"manifest {container_name}.{accepted_name} must be an object")
                    return block
    for accepted_name in accepted_names:
        if accepted_name in raw and isinstance(raw[accepted_name], dict):
            return raw[accepted_name]
    manifest_condition = raw.get("condition")
    if manifest_condition is not None and str(manifest_condition).lower() not in accepted_names:
        raise ProtocolError(f"partition manifest condition={manifest_condition!r}, requested={condition!r}")
    return raw


def normalize_client_records(clients: Any) -> list[dict[str, Any]]:
    if isinstance(clients, dict):
        normalized = []
        for key, value in clients.items():
            if isinstance(value, dict):
                item = dict(value)
            elif isinstance(value, list):
                item = {"images": value, "sample_count": len(value)}
            else:
                raise ProtocolError(f"invalid client manifest entry {key!r}")
            token = str(key).lower().removeprefix("client_").removeprefix("client").removeprefix("c")
            item.setdefault("client_id", token)
            normalized.append(item)
        clients = normalized
    if not isinstance(clients, list) or len(clients) != CLIENT_COUNT:
        raise ProtocolError(f"partition must define exactly {CLIENT_COUNT} clients")
    if not all(isinstance(item, dict) for item in clients):
        raise ProtocolError("every partition client entry must be an object")
    return [dict(item) for item in clients]


def resolve_manifest_path(value: str, manifest: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (manifest.parent / path).resolve()


def find_client_yaml(
    record: dict[str, Any],
    client_id: int,
    source_client_id: int,
    args: argparse.Namespace,
    manifest_path: Path | None,
) -> Path:
    # P1-only safety override: a verified node-local data view keeps
    # Ultralytics' per-dataset labels.cache writes off the read-only /work
    # partition.  The canonical partition manifest is still loaded below for
    # IDs, counts, QA, and assignment provenance.
    if args.client_data_view_root is not None:
        if not args.client_data_template:
            raise ProtocolError("--client-data-view-root requires --client-data-template")
        values = {
            "partition_root": str(args.partition_root.resolve()),
            "condition": args.condition,
            "condition_dir": CONDITION_DIRS[args.condition],
            "client_id": client_id,
            "source_client_id": source_client_id,
            "client_index": client_id - 1,
        }
        path = Path(args.client_data_template.format(**values)).expanduser().resolve()
        try:
            path.relative_to(args.client_data_view_root)
        except ValueError as exc:
            raise ProtocolError(f"client {client_id} data-view YAML escapes its root: {path}") from exc
        return path

    for key in ("data_yaml", "dataset_yaml", "yaml", "client_yaml"):
        if record.get(key):
            value = str(record[key])
            return resolve_manifest_path(value, manifest_path) if manifest_path else Path(value).expanduser().resolve()

    values = {
        "partition_root": str(args.partition_root.resolve()),
        "condition": args.condition,
        "condition_dir": CONDITION_DIRS[args.condition],
        "client_id": client_id,
        "source_client_id": source_client_id,
        "client_index": client_id - 1,
    }
    if args.client_data_template:
        return Path(args.client_data_template.format(**values)).expanduser().resolve()

    condition_dir = args.partition_root.resolve() / CONDITION_DIRS[args.condition]
    candidates = [
        condition_dir / f"client_{client_id}.yaml",
        condition_dir / f"c{client_id}.yaml",
        condition_dir / f"client_{client_id}" / "data.yaml",
        condition_dir / "clients" / f"client_{client_id}.yaml",
        condition_dir / f"client_{source_client_id}.yaml",
        condition_dir / f"c{source_client_id}.yaml",
    ]
    existing = [path.resolve() for path in candidates if path.is_file()]
    if len(existing) == 1:
        return existing[0]
    if len(existing) > 1:
        raise ProtocolError(f"ambiguous YAML paths for client {client_id}: {existing}")
    raise ProtocolError(
        f"cannot discover YAML for client {client_id}; use manifest data_yaml or --client-data-template"
    )


def integer_field(record: dict[str, Any], keys: Iterable[str]) -> int | None:
    for key in keys:
        if record.get(key) is not None:
            try:
                return int(record[key])
            except (TypeError, ValueError) as exc:
                raise ProtocolError(f"invalid integer {key}={record[key]!r}") from exc
    return None


def validate_partition_qa(
    meta: dict[str, Any],
    manifest_path: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Require the canonical partitioner's fail-closed QA evidence before training."""

    if meta.get("audit_pass") is not True:
        raise ProtocolError(f"partition meta audit_pass is not true: {manifest_path}")
    meta_condition = str(meta.get("condition", "")).lower()
    accepted_names = {args.condition, CONDITION_DIRS[args.condition]}
    if meta_condition not in accepted_names:
        raise ProtocolError(
            f"partition meta condition={meta_condition!r}, requested={args.condition!r}"
        )
    partition = meta.get("partition")
    if not isinstance(partition, dict):
        raise ProtocolError(f"partition meta lacks partition object: {manifest_path}")
    try:
        meta_seed = int(partition["seed"])
        meta_client_count = int(partition["num_clients"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ProtocolError(f"partition meta lacks a valid seed/num_clients: {manifest_path}") from exc
    if meta_client_count != CLIENT_COUNT:
        raise ProtocolError(f"partition meta num_clients={meta_client_count}; expected {CLIENT_COUNT}")

    evidence: dict[str, Any] = {
        "meta": str(manifest_path),
        "meta_sha256": sha256_file(manifest_path),
        "meta_audit_pass": True,
        "seed": meta_seed,
    }
    audit_path = manifest_path.parent / "audit.json"
    if audit_path.exists():
        if not audit_path.is_file():
            raise ProtocolError(f"partition audit path is not a file: {audit_path}")
        audit = read_json(audit_path)
        if not isinstance(audit, dict) or audit.get("pass") is not True:
            raise ProtocolError(f"partition audit pass is not true: {audit_path}")
        audit_condition = str(audit.get("condition", "")).lower()
        if audit_condition not in accepted_names:
            raise ProtocolError(f"partition audit condition mismatch: {audit_condition!r}")
        evidence.update({"audit": str(audit_path), "audit_sha256": sha256_file(audit_path)})

    index_candidates = [
        args.partition_root.resolve() / "index.json",
        manifest_path.parent.parent / "index.json",
    ]
    index_path = next((path for path in index_candidates if path.is_file()), None)
    if index_path is None:
        raise ProtocolError(
            "canonical partition index.json is missing; rerun prepare_ovcoco.py QA before FL"
        )
    index = read_json(index_path)
    if not isinstance(index, dict) or index.get("pass") is not True:
        raise ProtocolError(f"partition index pass is not true: {index_path}")
    try:
        index_seed = int(index["seed"])
        index_client_count = int(index["num_clients"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ProtocolError(f"partition index lacks a valid seed/num_clients: {index_path}") from exc
    if index_seed != meta_seed:
        raise ProtocolError(f"partition seed mismatch: meta={meta_seed}, index={index_seed}")
    if index_client_count != CLIENT_COUNT:
        raise ProtocolError(f"partition index num_clients={index_client_count}; expected {CLIENT_COUNT}")
    index_conditions = index.get("conditions")
    if not isinstance(index_conditions, dict):
        raise ProtocolError(f"partition index lacks conditions object: {index_path}")
    index_condition = index_conditions.get(CONDITION_DIRS[args.condition]) or index_conditions.get(args.condition)
    if not isinstance(index_condition, dict) or index_condition.get("pass") is not True:
        raise ProtocolError(f"partition index condition pass is not true for {args.condition}")
    evidence.update(
        {
            "index": str(index_path),
            "index_sha256": sha256_file(index_path),
            "index_pass": True,
            "condition_pass": True,
        }
    )
    return evidence


def resolve_client_data(args: argparse.Namespace) -> tuple[list[ClientData], str | None]:
    manifest_path = args.partition_manifest.expanduser().resolve() if args.partition_manifest else None
    if manifest_path is None:
        automatic = args.partition_root.resolve() / CONDITION_DIRS[args.condition] / "meta.json"
        if automatic.is_file():
            manifest_path = automatic
            args.partition_manifest = automatic
    records: list[dict[str, Any]]
    manifest_sha: str | None = None
    if manifest_path:
        if not manifest_path.is_file():
            raise ProtocolError(f"partition manifest not found: {manifest_path}")
        raw = read_json(manifest_path)
        if not isinstance(raw, dict):
            raise ProtocolError("partition manifest root must be an object")
        args.partition_qa_evidence = validate_partition_qa(raw, manifest_path, args)
        block = condition_block(raw, args.condition)
        records = normalize_client_records(block.get("clients"))
        manifest_sha = sha256_file(manifest_path)
    else:
        raise ProtocolError(
            "canonical condition meta.json is required; prepare the partition before federated training"
        )

    raw_ids = [integer_field(record, ("client_id", "id")) for record in records]
    if any(value is None for value in raw_ids):
        raise ProtocolError("each client record needs client_id")
    source_ids = [int(value) for value in raw_ids if value is not None]
    if sorted(source_ids) == [0, 1, 2, 3]:
        id_map = {source_id: source_id + 1 for source_id in source_ids}
    elif sorted(source_ids) == [1, 2, 3, 4]:
        id_map = {source_id: source_id for source_id in source_ids}
    else:
        raise ProtocolError(f"client IDs must be exactly 0..3 or 1..4, got {source_ids}")

    explicit_counts: list[int] | None = None
    if args.sample_counts:
        try:
            explicit_counts = [int(token.strip()) for token in args.sample_counts.split(",")]
        except ValueError as exc:
            raise ProtocolError("--sample-counts must be four comma-separated integers") from exc
        if len(explicit_counts) != CLIENT_COUNT or any(count <= 0 for count in explicit_counts):
            raise ProtocolError("--sample-counts must contain four positive integers")

    clients: list[ClientData] = []
    for record, source_id in zip(records, source_ids):
        client_id = id_map[source_id]
        data_yaml = find_client_yaml(record, client_id, source_id, args, manifest_path)
        if not data_yaml.is_file():
            raise ProtocolError(f"client {client_id} dataset YAML not found: {data_yaml}")
        count = integer_field(record, ("sample_count", "num_images", "train_images", "n_images"))
        if explicit_counts is not None:
            count = explicit_counts[client_id - 1]
        counted = count_training_samples(data_yaml)
        if count is None:
            count = counted
        elif count != counted:
            raise ProtocolError(
                f"client {client_id}: manifest sample_count={count} but YAML resolves to {counted} images"
            )
        clients.append(ClientData(client_id, source_id, str(data_yaml), int(count)))

    clients.sort(key=lambda item: item.client_id)
    if [item.client_id for item in clients] != [1, 2, 3, 4]:
        raise ProtocolError("normalized client IDs are not 1..4")
    args.client_data_view_evidence = validate_client_data_view(args, clients)
    return clients, manifest_sha


def validate_client_data_view(
    args: argparse.Namespace, clients: list[ClientData]
) -> dict[str, Any] | None:
    """Authenticate a transient view without putting node-local paths in the resume fingerprint."""

    if args.client_data_view_root is None:
        return None
    root = args.client_data_view_root.resolve()
    manifest_path = args.client_data_view_manifest.resolve()
    try:
        manifest_path.relative_to(root)
    except ValueError as exc:
        raise ProtocolError("client data-view manifest is outside its declared root") from exc
    if str(root) == "/work" or str(root).startswith("/work/"):
        raise ProtocolError("P1 client data view must not be under /work")
    payload = read_json(manifest_path)
    if not isinstance(payload, dict):
        raise ProtocolError("client data-view manifest must be an object")
    if payload.get("kind") != "p1_node_local_client_data_view" or payload.get("status") != "PASS":
        raise ProtocolError("client data-view manifest is not PASS")
    if Path(str(payload.get("runtime_root", ""))).resolve() != root:
        raise ProtocolError("client data-view runtime root mismatch")
    protocol_payload = payload.get("protocol_payload")
    if not isinstance(protocol_payload, dict):
        raise ProtocolError("client data-view manifest lacks protocol_payload")
    protocol_sha = str(payload.get("protocol_sha256", ""))
    if canonical_hash(protocol_payload) != protocol_sha:
        raise ProtocolError("client data-view stable protocol SHA mismatch")
    stable_clients = protocol_payload.get("clients")
    if not isinstance(stable_clients, list) or len(stable_clients) != CLIENT_COUNT:
        raise ProtocolError("client data-view stable payload must contain four clients")
    stable_by_id = {int(item.get("client_id", -1)): item for item in stable_clients if isinstance(item, dict)}
    if set(stable_by_id) != {1, 2, 3, 4}:
        raise ProtocolError("client data-view stable client IDs are not exactly 1..4")
    runtime_clients = payload.get("runtime_clients")
    if not isinstance(runtime_clients, list) or len(runtime_clients) != CLIENT_COUNT:
        raise ProtocolError("client data-view runtime manifest must contain four clients")
    runtime_by_id = {int(item.get("client_id", -1)): item for item in runtime_clients if isinstance(item, dict)}
    if set(runtime_by_id) != {1, 2, 3, 4}:
        raise ProtocolError("client data-view runtime client IDs are not exactly 1..4")
    for client in clients:
        data_yaml = Path(client.data_yaml).resolve()
        try:
            relative = data_yaml.relative_to(root).as_posix()
        except ValueError as exc:
            raise ProtocolError(f"client {client.client_id} YAML is outside data-view root") from exc
        runtime = runtime_by_id[client.client_id]
        stable = stable_by_id[client.client_id]
        checks = {
            "runtime_relative_yaml": runtime.get("data_yaml_relative") == relative,
            "runtime_yaml_sha": runtime.get("data_yaml_sha256") == sha256_file(data_yaml),
            "runtime_sample_count": int(runtime.get("sample_count", -1)) == client.sample_count,
            "stable_relative_yaml": stable.get("data_yaml_relative") == relative,
            "stable_sample_count": int(stable.get("sample_count", -1)) == client.sample_count,
            "source_client_id": int(stable.get("source_client_id", -1)) == client.source_client_id,
        }
        if not all(checks.values()):
            raise ProtocolError(f"client {client.client_id} data-view provenance failed: {checks}")
    return {
        "kind": payload["kind"],
        "protocol_sha256": protocol_sha,
        "protocol_payload": protocol_payload,
        "runtime_paths_excluded_from_protocol_fingerprint": True,
    }


def visible_gpu_tokens(args: argparse.Namespace) -> list[str]:
    raw = args.gpus or os.environ.get("OVOD_GPU_IDS") or os.environ.get("CUDA_VISIBLE_DEVICES") or "0,1,2,3"
    tokens = [token.strip() for token in raw.split(",") if token.strip()]
    if len(tokens) != CLIENT_COUNT or len(set(tokens)) != CLIENT_COUNT:
        raise ProtocolError(f"exactly four distinct GPU tokens are required, got {tokens}")
    slurm_count = os.environ.get("SLURM_GPUS_ON_NODE")
    if slurm_count and slurm_count.isdigit() and int(slurm_count) < CLIENT_COUNT:
        raise ProtocolError(f"Slurm allocated only {slurm_count} GPUs, four are required")
    return tokens


def parse_extra_train_args(raw: str) -> list[str]:
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ProtocolError("--train-extra-json must be a JSON array of argument tokens") from exc
    if not isinstance(value, list) or not all(isinstance(token, str) for token in value):
        raise ProtocolError("--train-extra-json must be a JSON array of strings")
    for index, token in enumerate(value):
        if token == "--epochs" and (index + 1 >= len(value) or value[index + 1] != "1"):
            raise ProtocolError("local epochs are fixed at 1")
        if token.startswith("--epochs=") and token != "--epochs=1":
            raise ProtocolError("local epochs are fixed at 1")
    return value


def client_command(
    args: argparse.Namespace,
    client: ClientData,
    current_checkpoint: Path,
    client_project: Path,
    round_num: int,
) -> list[str]:
    command = [
        str(args.python),
        str(args.train_script),
        "--repo-root",
        str(args.repo_root),
        "--checkpoint",
        str(current_checkpoint),
        "--data",
        client.data_yaml,
        "--mode",
        "client",
        "--client-id",
        str(client.client_id),
        "--project",
        str(client_project),
        "--name",
        f"client_{client.client_id}",
        "--epochs",
        str(LOCAL_EPOCHS),
        "--batch",
        str(args.batch),
        "--imgsz",
        str(args.imgsz),
        "--device",
        "0",
        "--workers",
        str(args.workers),
        # Disable scheduled client validation.  This fork may still perform its
        # mandatory final-epoch Base validation before saving; it is diagnostic
        # only.  The registered FL metric is the shared All-65 global evaluator
        # that runs after aggregation for every condition.
        "--no-val",
        # A one-epoch local job that reinitializes its optimizer every round
        # must not spend that entire epoch in Ultralytics' default warmup.
        "--warmup-epochs",
        "0.0",
        "--seed",
        str(args.seed + round_num * 1000 + client.client_id),
    ]
    if args.wandb_project and args.client_wandb:
        # Keep every client-round as a run in the condition's stable project.
        # Ultralytics' callback is disabled because it incorrectly treats the
        # filesystem output path as the W&B project; the validated results.csv
        # is uploaded manually by train_prompt_preserving.py instead.
        command.extend(
            [
                "--wandb-project",
                args.wandb_project,
                "--wandb-group",
                f"{args.wandb_group}_round_{round_num:04d}",
                "--wandb-mode",
                args.wandb_mode,
                "--wandb-run-id",
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{args.run_id}:round:{round_num}:client:{client.client_id}",
                ).hex[:16],
                "--wandb-run-name",
                f"round_{round_num:04d}_client_{client.client_id}",
                "--wandb-job-type",
                "client",
                "--no-trainer-wandb",
            ]
        )
        if args.wandb_entity:
            command.extend(["--wandb-entity", args.wandb_entity])
        command.append("--wandb-required" if args.wandb_required else "--no-wandb-required")
    elif args.wandb_project:
        # train_prompt_preserving.py requires a project value even in disabled
        # mode. Keep client logging fully disabled while the server process
        # embeds all four clients' CSV curves in its single W&B run.
        command.extend(
            [
                "--wandb-project",
                args.wandb_project,
                "--wandb-group",
                f"{args.wandb_group}_round_{round_num:04d}",
                "--wandb-mode",
                "disabled",
                "--no-wandb-required",
                "--no-trainer-wandb",
            ]
        )
    command.extend(parse_extra_train_args(args.train_extra_json))
    return command


def terminate_processes(processes: dict[int, subprocess.Popen[Any]], grace_seconds: float = 15.0) -> None:
    live = [process for process in processes.values() if process.poll() is None]
    for process in live:
        try:
            if os.name != "nt":
                os.killpg(process.pid, signal.SIGTERM)
            else:  # pragma: no cover - NANO4 is Linux
                process.terminate()
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + grace_seconds
    while any(process.poll() is None for process in live) and time.monotonic() < deadline:
        time.sleep(0.25)
    for process in live:
        if process.poll() is None:
            try:
                if os.name != "nt":
                    os.killpg(process.pid, signal.SIGKILL)
                else:  # pragma: no cover
                    process.kill()
            except ProcessLookupError:
                pass


def run_clients(
    args: argparse.Namespace,
    clients: list[ClientData],
    gpu_tokens: list[str],
    current_checkpoint: Path,
    attempt_dir: Path,
    round_num: int,
) -> list[dict[str, Any]]:
    client_project = attempt_dir / "clients"
    log_dir = attempt_dir / "client_logs"
    tmp_root = Path(args.tmp_root) / f"r{round_num:04d}_a{attempt_dir.name.split('_')[-1]}"
    client_project.mkdir(parents=True, exist_ok=False)
    log_dir.mkdir(parents=True, exist_ok=False)
    tmp_root.mkdir(parents=True, exist_ok=True)

    processes: dict[int, subprocess.Popen[Any]] = {}
    handles: dict[int, Any] = {}
    started: dict[int, float] = {}
    commands: dict[int, list[str]] = {}
    try:
        for client, gpu_token in zip(clients, gpu_tokens):
            command = client_command(args, client, current_checkpoint, client_project, round_num)
            commands[client.client_id] = command
            log_path = log_dir / f"client_{client.client_id}.log"
            handle = log_path.open("w", encoding="utf-8", buffering=1)
            handles[client.client_id] = handle
            handle.write(f"started_utc={utc_now()}\n")
            handle.write(f"gpu_token={gpu_token}\n")
            handle.write(f"command={shlex.join(command)}\n")
            handle.flush()
            environment = os.environ.copy()
            environment.update(
                {
                    "CUDA_VISIBLE_DEVICES": gpu_token,
                    "OVOD_CONDITION": args.condition,
                    "OVOD_CLIENT_ID": str(client.client_id),
                    "OVOD_ROUND": str(round_num),
                    "OVOD_LOCAL_EPOCHS": str(LOCAL_EPOCHS),
                    "OVOD_CLIENT_DATA": client.data_yaml,
                    "OVOD_GLOBAL_CHECKPOINT": str(current_checkpoint),
                    "OVOD_CLIENT_OUTPUT": str(client_project / f"client_{client.client_id}"),
                    "TOKENIZERS_PARALLELISM": "false",
                    "OMP_NUM_THREADS": str(args.cpus_per_client),
                    "TMPDIR": str(tmp_root / f"c{client.client_id}"),
                }
            )
            Path(environment["TMPDIR"]).mkdir(parents=True, exist_ok=True)
            started[client.client_id] = time.monotonic()
            processes[client.client_id] = subprocess.Popen(
                command,
                cwd=args.repo_root,
                env=environment,
                stdout=handle,
                stderr=subprocess.STDOUT,
                start_new_session=(os.name != "nt"),
            )
            LOGGER.info(
                "round=%d launched client=%d gpu=%s pid=%d log=%s",
                round_num,
                client.client_id,
                gpu_token,
                processes[client.client_id].pid,
                log_path,
            )

        while True:
            return_codes = {client_id: process.poll() for client_id, process in processes.items()}
            failures = {client_id: code for client_id, code in return_codes.items() if code not in (None, 0)}
            if failures:
                terminate_processes(processes)
                raise ProtocolError(f"round {round_num}: client failure(s) {failures}; aggregation is forbidden")
            if all(code == 0 for code in return_codes.values()):
                break
            time.sleep(0.5)
    except BaseException:
        terminate_processes(processes)
        raise
    finally:
        for handle in handles.values():
            handle.close()

    results = []
    for client, gpu_token in zip(clients, gpu_tokens):
        results.append(
            {
                "client_id": client.client_id,
                "gpu_token": gpu_token,
                "pid": processes[client.client_id].pid,
                "return_code": processes[client.client_id].returncode,
                "duration_seconds": time.monotonic() - started[client.client_id],
                "command": commands[client.client_id],
                "log": str(log_dir / f"client_{client.client_id}.log"),
                "output_dir": str(client_project / f"client_{client.client_id}"),
            }
        )
    return results


def manifest_string(payload: dict[str, Any], keys: Iterable[str]) -> str | None:
    for key in keys:
        value = payload.get(key)
        if value:
            return str(value)
    return None


def stable_manifest_head_signature(signature: dict[str, Any]) -> dict[str, Any]:
    """Remove process-local diagnostics before comparing client architectures."""

    stable = dict(signature)
    # prompt_guard deliberately records this for its A->B->A in-process check;
    # independently loaded client checkpoints can never share a Python id.
    stable.pop("python_object_id", None)
    return stable


def resolve_client_checkpoint(
    client: ClientData,
    client_output: Path,
    input_sha256: str,
) -> dict[str, Any]:
    manifest_path = client_output / "prompt_preserving_manifest.json"
    if not manifest_path.is_file():
        raise ProtocolError(f"client {client.client_id}: missing {manifest_path}")
    payload = read_json(manifest_path)
    if not isinstance(payload, dict):
        raise ProtocolError(f"client {client.client_id}: prompt manifest must be an object")
    if payload.get("status") != "complete":
        raise ProtocolError(f"client {client.client_id}: prompt manifest status is not complete")
    if payload.get("prompt_preserving") is not True:
        raise ProtocolError(f"client {client.client_id}: prompt_preserving is not true")
    if str(payload.get("mode", "client")) != "client":
        raise ProtocolError(f"client {client.client_id}: prompt manifest mode is not client")
    if payload.get("client_id") is not None and int(payload["client_id"]) != client.client_id:
        raise ProtocolError(f"client {client.client_id}: prompt manifest client_id mismatch")

    input_record = payload.get("input_checkpoint")
    if isinstance(input_record, dict):
        recorded_input_sha = manifest_string(input_record, ("sha256", "checkpoint_sha256", "sha"))
    else:
        recorded_input_sha = manifest_string(
            payload,
            ("input_checkpoint_sha256", "input_checkpoint_sha", "checkpoint_input_sha256"),
        )
    if recorded_input_sha != input_sha256:
        raise ProtocolError(
            f"client {client.client_id}: input checkpoint SHA mismatch; "
            f"expected={input_sha256}, manifest={recorded_input_sha}"
        )

    last_record = payload.get("last_checkpoint")
    if isinstance(last_record, dict):
        checkpoint_text = manifest_string(last_record, ("path", "checkpoint", "last"))
        recorded_output_sha = manifest_string(last_record, ("sha256", "checkpoint_sha256", "sha"))
        head_signature = last_record.get("head")
        state_sha256 = manifest_string(last_record, ("state_sha256", "state_digest"))
    else:
        checkpoint_text = manifest_string(payload, ("last_checkpoint", "last", "output_checkpoint"))
        recorded_output_sha = manifest_string(
            payload,
            ("last_checkpoint_sha256", "output_checkpoint_sha256", "last_sha256"),
        )
        head_signature = payload.get("head_signature")
        state_sha256 = manifest_string(payload, ("last_state_sha256", "state_sha256"))
    if checkpoint_text is None and isinstance(payload.get("outputs"), dict):
        checkpoint_text = manifest_string(payload["outputs"], ("last_checkpoint", "last"))
    if checkpoint_text is None:
        raise ProtocolError(f"client {client.client_id}: prompt manifest has no last_checkpoint")
    checkpoint = Path(checkpoint_text).expanduser()
    if not checkpoint.is_absolute():
        checkpoint = (manifest_path.parent / checkpoint).resolve()
    else:
        checkpoint = checkpoint.resolve()
    if not checkpoint.is_file():
        raise ProtocolError(f"client {client.client_id}: last checkpoint not found: {checkpoint}")

    actual_sha = sha256_file(checkpoint)
    if recorded_output_sha and recorded_output_sha != actual_sha:
        raise ProtocolError(f"client {client.client_id}: output checkpoint SHA mismatch")
    if not isinstance(head_signature, dict):
        raise ProtocolError(f"client {client.client_id}: last checkpoint lacks a head signature")
    if not state_sha256:
        raise ProtocolError(f"client {client.client_id}: last checkpoint lacks state_sha256")

    results_record = payload.get("results_csv")
    if not isinstance(results_record, dict):
        raise ProtocolError(f"client {client.client_id}: prompt manifest lacks results_csv record")
    results_text = manifest_string(results_record, ("path", "csv"))
    results_sha = manifest_string(results_record, ("sha256", "sha"))
    if not results_text or not results_sha:
        raise ProtocolError(f"client {client.client_id}: incomplete results_csv record")
    results_csv = Path(results_text).expanduser()
    if not results_csv.is_absolute():
        results_csv = (manifest_path.parent / results_csv).resolve()
    else:
        results_csv = results_csv.resolve()
    if not results_csv.is_file() or sha256_file(results_csv) != results_sha:
        raise ProtocolError(f"client {client.client_id}: results_csv missing or SHA mismatch")

    return {
        "client_id": client.client_id,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": actual_sha,
        "sample_count": client.sample_count,
        "data_yaml": client.data_yaml,
        "prompt_manifest": str(manifest_path),
        "prompt_manifest_sha256": sha256_file(manifest_path),
        "state_sha256": state_sha256,
        "head_signature": head_signature,
        "results_csv": str(results_csv),
        "results_csv_sha256": results_sha,
    }


def collect_client_training_metrics(client_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Read the final local-epoch row for all four clients into one server record."""

    collected: list[dict[str, Any]] = []
    for record in sorted(client_records, key=lambda item: int(item["client_id"])):
        client_id = int(record["client_id"])
        path = Path(str(record["results_csv"])).expanduser().resolve()
        if not path.is_file() or sha256_file(path) != record["results_csv_sha256"]:
            raise ProtocolError(f"client {client_id}: cannot collect verified results.csv")
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ProtocolError(f"client {client_id}: results.csv has no metric rows")
        numeric: dict[str, float] = {}
        for raw_name, raw_value in rows[-1].items():
            name = str(raw_name or "").strip()
            value = str(raw_value or "").strip()
            if not name or not value:
                continue
            try:
                numeric[name] = float(value)
            except ValueError:
                continue
        if not numeric:
            raise ProtocolError(f"client {client_id}: results.csv final row has no numeric metrics")
        collected.append(
            {
                "client_id": client_id,
                "results_csv": str(path),
                "results_csv_sha256": record["results_csv_sha256"],
                "metrics": numeric,
            }
        )
    if len(collected) != CLIENT_COUNT:
        raise ProtocolError(f"expected {CLIENT_COUNT} client metric rows, got {len(collected)}")
    return collected


def run_logged_command(command: list[str], log_path: Path, cwd: Path, environment: dict[str, str] | None = None) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", buffering=1) as handle:
        handle.write(f"started_utc={utc_now()}\n")
        handle.write(f"command={shlex.join(command)}\n")
        handle.flush()
        result = subprocess.run(
            command,
            cwd=cwd,
            env=environment,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
        handle.write(f"return_code={result.returncode}\n")
    if result.returncode != 0:
        raise ProtocolError(f"command failed with exit code {result.returncode}; see {log_path}")


def formatted_command(raw: str, values: dict[str, Any]) -> list[str]:
    try:
        tokens = shlex.split(raw)
        return [token.format(**values) for token in tokens]
    except (ValueError, KeyError) as exc:
        raise ProtocolError(f"invalid validation command template: {exc}") from exc


class ServerCurveLogger:
    def __init__(self, args: argparse.Namespace, run_manifest: dict[str, Any]):
        self.run = None
        if not args.wandb_project:
            return
        try:
            import wandb

            self.run = wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity or None,
                group=args.wandb_group,
                job_type=f"fl-{args.condition}",
                name=args.run_id,
                id=run_manifest["wandb_run_id"],
                resume="allow",
                mode=args.wandb_mode,
                config=run_manifest["protocol"],
                reinit=True,
            )
        except Exception as exc:
            if args.wandb_required:
                raise ProtocolError(f"W&B server initialization failed: {exc}") from exc
            LOGGER.warning("W&B server curves disabled after initialization failure: %s", exc)

    def log_round(self, metrics: dict[str, Any], round_seconds: float) -> None:
        if self.run is None:
            return
        round_num = int(metrics["round"])
        payload: dict[str, Any] = {
            "server/round": round_num,
            "server/round_seconds": float(round_seconds),
            "server/aggregation_seconds": float(metrics["aggregation_seconds"]),
            "server/total_samples": int(metrics["total_samples"]),
            "server/global_l2_norm": float(metrics["global_l2_norm"]),
            "server/delta_l2_norm": float(metrics["delta_l2_norm"]),
            "server/max_abs_delta": float(metrics["max_abs_delta"]),
            "server/participation_rate": PARTICIPATION_RATE,
        }
        for client in metrics.get("clients", []):
            client_id = int(client["client_id"])
            payload[f"server/client_{client_id}_sample_count"] = int(client["sample_count"])
            payload[f"server/client_{client_id}_weight"] = float(client["weight"])
            payload[f"server/client_{client_id}_state_l2_norm"] = float(client["state_l2_norm"])
        for client in metrics.get("client_training", []):
            client_id = int(client["client_id"])
            for metric_name, value in client.get("metrics", {}).items():
                if isinstance(value, (int, float)):
                    clean_name = str(metric_name).strip().replace(" ", "_")
                    payload[f"clients/client_{client_id}/{clean_name}"] = float(value)
        evaluation = metrics.get("ovcoco_evaluation")
        if isinstance(evaluation, dict):
            for split in ("Base", "Novel", "All"):
                split_metrics = evaluation.get("evaluation", {}).get(split, {}).get("metrics", {})
                if isinstance(split_metrics, dict):
                    for metric_name, value in split_metrics.items():
                        if isinstance(value, (int, float)):
                            payload[f"ovcoco/{split}/{metric_name}"] = float(value)
            tradeoff = evaluation.get("tradeoff", {})
            if isinstance(tradeoff, dict):
                for name, value in tradeoff.items():
                    if isinstance(value, (int, float)):
                        payload[f"ovcoco/tradeoff/{name}"] = float(value)
        self.run.log(payload, step=round_num)

    def finish(self, status: str, error: str | None = None) -> None:
        if self.run is None:
            return
        self.run.summary["protocol_status"] = status
        if error:
            self.run.summary["protocol_error"] = error
        self.run.finish(exit_code=0 if status == "complete" else 1)


def next_attempt(round_dir: Path) -> tuple[int, Path]:
    existing = []
    for path in round_dir.glob("attempt_*"):
        try:
            existing.append(int(path.name.split("_")[-1]))
        except ValueError:
            continue
    number = max(existing, default=0) + 1
    attempt = round_dir / f"attempt_{number:03d}"
    attempt.mkdir(parents=True, exist_ok=False)
    return number, attempt


def normalize_promoted_metrics(manifest: dict[str, Any], final_checkpoint: Path) -> dict[str, Any]:
    """Make durable metrics point at the promoted checkpoint, not a vanished pending path."""

    metrics_value = manifest.get("aggregation_metrics")
    if not metrics_value:
        raise ProtocolError("round manifest lacks aggregation_metrics")
    metrics_path = Path(str(metrics_value)).expanduser()
    if not metrics_path.is_absolute():
        metrics_path = (final_checkpoint.parent / metrics_path).resolve()
    else:
        metrics_path = metrics_path.resolve()
    if not metrics_path.is_file():
        raise ProtocolError(f"aggregation metrics are missing: {metrics_path}")
    metrics = read_json(metrics_path)
    if not isinstance(metrics, dict):
        raise ProtocolError(f"aggregation metrics must be an object: {metrics_path}")

    expected_sha = str(manifest.get("global_checkpoint_sha256") or "")
    actual_sha = sha256_file(final_checkpoint)
    if not expected_sha or actual_sha != expected_sha:
        raise ProtocolError("promoted checkpoint SHA does not match the round transaction")
    if metrics.get("output_sha256") != actual_sha:
        raise ProtocolError("aggregation metrics SHA does not match the promoted checkpoint")

    final_text = str(final_checkpoint.resolve())
    old_output = metrics.get("output_checkpoint")
    changed = old_output != final_text or metrics.get("promoted_checkpoint") != final_text
    if changed:
        if old_output and old_output != final_text:
            metrics.setdefault("aggregation_output_checkpoint", old_output)
        metrics["output_checkpoint"] = final_text
        metrics["promoted_checkpoint"] = final_text
        metrics.setdefault("promoted_utc", manifest.get("completed_utc") or utc_now())
        atomic_write_json(metrics_path, metrics)
    return metrics


def sync_recovered_attempt_manifest(manifest: dict[str, Any]) -> None:
    attempt_dir_value = manifest.get("attempt_dir")
    if not attempt_dir_value:
        return
    attempt_manifest = Path(str(attempt_dir_value)).expanduser() / "attempt_manifest.json"
    if attempt_manifest.parent.is_dir():
        atomic_write_json(attempt_manifest, manifest)


def compact_completed_round(args: argparse.Namespace, round_num: int, attempt_dir: Path) -> dict[str, Any]:
    """Remove only redundant large artifacts after a round is durably complete.

    The promoted global checkpoint, metrics, manifests, logs, prompt guard, and
    evaluation summaries remain. Client ``.pt`` files are redundant after
    strict FedAvg has recorded their hashes, and the merged COCO prediction JSON
    is redundant after its digest and metrics have been recorded.
    """

    if args.artifact_retention != "compact":
        return {"mode": "full", "status": "not_requested", "bytes_freed": 0}

    attempt_dir = attempt_dir.resolve()
    round_dir = args.run_dir / "rounds" / f"round_{round_num:04d}"
    try:
        attempt_dir.relative_to(round_dir.resolve())
    except ValueError as exc:
        raise ProtocolError(f"refusing compact retention outside round directory: {attempt_dir}") from exc
    if not attempt_dir.name.startswith("attempt_"):
        raise ProtocolError(f"refusing compact retention for unexpected attempt path: {attempt_dir}")

    report_path = attempt_dir / "artifact_retention.json"
    if report_path.is_file():
        existing = read_json(report_path)
        if isinstance(existing, dict) and existing.get("status") == "complete":
            return existing

    candidates: list[Path] = []
    clients_root = attempt_dir / "clients"
    if clients_root.is_dir():
        candidates.extend(path for path in clients_root.rglob("*.pt") if path.is_file() or path.is_symlink())
    merged_predictions = attempt_dir / "ovcoco_evaluation" / "predictions.all65.json"
    if merged_predictions.is_file() or merged_predictions.is_symlink():
        candidates.append(merged_predictions)

    unique_candidates = sorted(set(candidates), key=lambda path: str(path))
    records: list[dict[str, Any]] = []
    total_bytes = 0
    for path in unique_candidates:
        try:
            path.relative_to(attempt_dir)
        except ValueError as exc:
            raise ProtocolError(f"refusing to prune artifact outside attempt directory: {path}") from exc
        size = path.lstat().st_size
        records.append({"path": str(path), "bytes": size})
        total_bytes += size

    plan = {
        "version": 1,
        "mode": "compact",
        "status": "planned",
        "round": round_num,
        "created_utc": utc_now(),
        "files": records,
        "bytes_planned": total_bytes,
        "kept": [
            "promoted global checkpoint",
            "aggregation inputs and metrics",
            "Base/Novel/All evaluation metrics",
            "promptability evidence",
            "client and server logs/manifests/curves",
        ],
    }
    atomic_write_json(report_path, plan)
    for path in unique_candidates:
        path.unlink(missing_ok=True)

    # Per-client temporary directories are scoped to this exact run/round and
    # are never part of the scientific result. Remove them only after success.
    tmp_root = Path(args.tmp_root).expanduser().resolve()
    tmp_round = (tmp_root / f"r{round_num:04d}_a{attempt_dir.name.split('_')[-1]}").resolve()
    try:
        tmp_round.relative_to(tmp_root)
    except ValueError as exc:
        raise ProtocolError(f"refusing to prune temporary path outside tmp-root: {tmp_round}") from exc
    if tmp_round != tmp_root and tmp_round.is_dir():
        shutil.rmtree(tmp_round)

    complete = plan | {
        "status": "complete",
        "completed_utc": utc_now(),
        "bytes_freed": total_bytes,
        "temporary_round_dir_removed": str(tmp_round),
    }
    atomic_write_json(report_path, complete)
    LOGGER.info("round=%d compact retention freed_bytes=%d files=%d", round_num, total_bytes, len(records))
    return complete


def recover_or_scan_rounds(args: argparse.Namespace) -> int:
    completed = 0
    for round_num in range(1, args.rounds + 1):
        round_dir = args.run_dir / "rounds" / f"round_{round_num:04d}"
        manifest_path = round_dir / "round_manifest.json"
        final_checkpoint = args.run_dir / "global_checkpoints" / f"global_round_{round_num:04d}.pt"
        if not manifest_path.exists():
            if final_checkpoint.exists():
                raise ProtocolError(f"round {round_num}: global checkpoint exists without transaction manifest")
            break
        manifest = read_json(manifest_path)
        status = manifest.get("status")
        expected_sha = manifest.get("global_checkpoint_sha256")
        if status == "promoting":
            pending = Path(manifest["pending_checkpoint"])
            if final_checkpoint.exists():
                if not final_checkpoint.is_file() or sha256_file(final_checkpoint) != expected_sha:
                    raise ProtocolError(
                        f"round {round_num}: refusing to overwrite a mismatched promoted checkpoint"
                    )
            elif pending.is_file() and sha256_file(pending) == expected_sha:
                final_checkpoint.parent.mkdir(parents=True, exist_ok=True)
                os.replace(pending, final_checkpoint)
            else:
                raise ProtocolError(f"round {round_num}: cannot recover interrupted checkpoint promotion")
            manifest["status"] = "complete"
            manifest["global_checkpoint"] = str(final_checkpoint)
            manifest["recovered_utc"] = utc_now()
            normalize_promoted_metrics(manifest, final_checkpoint)
            atomic_write_json(manifest_path, manifest)
            sync_recovered_attempt_manifest(manifest)
            status = "complete"
        if status == "complete":
            if not final_checkpoint.is_file():
                raise ProtocolError(f"round {round_num}: complete manifest but global checkpoint is missing")
            if sha256_file(final_checkpoint) != expected_sha:
                raise ProtocolError(f"round {round_num}: completed global checkpoint SHA mismatch")
            normalize_promoted_metrics(manifest, final_checkpoint)
            attempt_dir_value = manifest.get("attempt_dir")
            if attempt_dir_value:
                compact_completed_round(args, round_num, Path(str(attempt_dir_value)).expanduser())
            completed = round_num
            continue
        break

    for later_round in range(completed + 2, args.rounds + 1):
        later_manifest = args.run_dir / "rounds" / f"round_{later_round:04d}" / "round_manifest.json"
        if later_manifest.exists() and read_json(later_manifest).get("status") == "complete":
            raise ProtocolError(f"non-contiguous completed round detected at round {later_round}")
    return completed


def server_metrics_row(metrics: dict[str, Any], round_seconds: float) -> dict[str, Any]:
    row = {
        "round": int(metrics["round"]),
        "condition": metrics["condition"],
        "total_samples": int(metrics["total_samples"]),
        "participation_rate": float(metrics["participation_rate"]),
        "aggregation_seconds": float(metrics["aggregation_seconds"]),
        "round_seconds": float(round_seconds),
        "global_l2_norm": float(metrics["global_l2_norm"]),
        "delta_l2_norm": float(metrics["delta_l2_norm"]),
        "max_abs_delta": float(metrics["max_abs_delta"]),
        "global_checkpoint": metrics["output_checkpoint"],
        "global_checkpoint_sha256": metrics["output_sha256"],
        "client_weights": {str(item["client_id"]): float(item["weight"]) for item in metrics["clients"]},
    }
    if isinstance(metrics.get("ovcoco_evaluation"), dict):
        row["ovcoco_evaluation"] = metrics["ovcoco_evaluation"]
    if isinstance(metrics.get("client_training"), list):
        row["client_training"] = metrics["client_training"]
    return row


def load_ovcoco_evaluation_report(path: Path) -> dict[str, Any]:
    payload = read_json(path)
    if not isinstance(payload, dict):
        raise ProtocolError(f"OV-COCO evaluation report must be an object: {path}")
    if payload.get("passed_prompt_guard") is not True:
        raise ProtocolError("OV-COCO evaluation report did not pass its prompt guard")
    evaluation_manifest = payload.get("manifest")
    if not isinstance(evaluation_manifest, dict) or not evaluation_manifest.get("checkpoint_sha256"):
        raise ProtocolError("OV-COCO report lacks manifest.checkpoint_sha256")
    evaluation = payload.get("evaluation")
    tradeoff = payload.get("tradeoff")
    if not isinstance(evaluation, dict) or not isinstance(tradeoff, dict):
        raise ProtocolError("OV-COCO report lacks evaluation/tradeoff objects")
    compact_evaluation: dict[str, Any] = {}
    for split in ("Base", "Novel", "All"):
        split_record = evaluation.get(split)
        if not isinstance(split_record, dict) or not isinstance(split_record.get("metrics"), dict):
            raise ProtocolError(f"OV-COCO report lacks evaluation.{split}.metrics")
        metrics: dict[str, float] = {}
        for name, value in split_record["metrics"].items():
            if isinstance(value, (int, float)):
                metrics[name] = float(value)
        for required in ("AP", "AP50"):
            if required not in metrics:
                raise ProtocolError(f"OV-COCO report lacks {split}.{required}")
        compact_evaluation[split] = {"metrics": metrics}
    compact_tradeoff = {
        name: float(value)
        for name, value in tradeoff.items()
        if isinstance(value, (int, float))
    }
    for required in ("harmonic_mean_AP", "harmonic_mean_AP50"):
        if required not in compact_tradeoff:
            raise ProtocolError(f"OV-COCO report lacks tradeoff.{required}")
    return {
        "report_path": str(path.resolve()),
        "report_sha256": sha256_file(path),
        "partial_evaluation": bool(payload.get("partial_evaluation", False)),
        "checkpoint_sha256": str(evaluation_manifest["checkpoint_sha256"]),
        "evaluation": compact_evaluation,
        "tradeoff": compact_tradeoff,
    }


def rebuild_server_metrics(args: argparse.Namespace) -> None:
    rows = []
    for round_num in range(1, args.rounds + 1):
        manifest_path = args.run_dir / "rounds" / f"round_{round_num:04d}" / "round_manifest.json"
        if not manifest_path.exists():
            break
        manifest = read_json(manifest_path)
        if manifest.get("status") != "complete":
            break
        metrics_path = Path(manifest["aggregation_metrics"])
        metrics = read_json(metrics_path)
        rows.append(server_metrics_row(metrics, float(manifest.get("round_seconds", 0.0))))
    target = args.run_dir / "server_metrics.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".server_metrics.", suffix=".tmp", dir=target.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, target)
    finally:
        temporary_path.unlink(missing_ok=True)


def immutable_protocol(args: argparse.Namespace, clients: list[ClientData], partition_sha: str | None) -> dict[str, Any]:
    initial = args.initial_checkpoint.resolve()
    data_view = getattr(args, "client_data_view_evidence", None)
    if data_view is None:
        client_protocol = [
            asdict(client) | {"data_yaml_sha256": sha256_file(Path(client.data_yaml))}
            for client in clients
        ]
    else:
        # The stable payload authenticates source lists, normalized generated
        # YAML/list content, counts, and logical paths.  Absolute node-local
        # paths deliberately stay out so a failed job can resume on a new node.
        client_protocol = data_view["protocol_payload"]["clients"]
    return {
        "name": "ovod_strict_fedavg",
        "version": 1,
        "condition": args.condition,
        "client_count": CLIENT_COUNT,
        "local_epochs": LOCAL_EPOCHS,
        "participation_rate": PARTICIPATION_RATE,
        "total_rounds": args.rounds,
        "aggregation": "sample_size_weighted_fedavg",
        "non_floating_policy": args.non_floating_policy,
        "initial_checkpoint": str(initial),
        "initial_checkpoint_sha256": sha256_file(initial),
        "repo_root": str(args.repo_root.resolve()),
        "train_script": str(args.train_script.resolve()),
        "train_script_sha256": sha256_file(args.train_script.resolve()),
        "strict_fedavg_script": str(args.strict_fedavg_script.resolve()),
        "strict_fedavg_script_sha256": sha256_file(args.strict_fedavg_script.resolve()),
        "prompt_guard_required": not args.skip_prompt_guard,
        "prompt_guard_script": None if args.skip_prompt_guard else str(args.prompt_guard_script.resolve()),
        "prompt_guard_script_sha256": None if args.skip_prompt_guard else sha256_file(args.prompt_guard_script.resolve()),
        "post_aggregate_command": args.post_aggregate_command or None,
        "final_validation_command": args.final_validation_command or None,
        "partition_manifest": str(args.partition_manifest.resolve()) if args.partition_manifest else None,
        "partition_manifest_sha256": partition_sha,
        "partition_qa_evidence": getattr(args, "partition_qa_evidence", None),
        "clients": client_protocol,
        "client_data_view": data_view,
        "batch_per_client": args.batch,
        "imgsz": args.imgsz,
        "workers_per_client": args.workers,
        "cpus_per_client": args.cpus_per_client,
        "seed": args.seed,
        "train_extra_args": parse_extra_train_args(args.train_extra_json),
        "artifact_retention": args.artifact_retention,
        "client_wandb": args.client_wandb,
        "wandb_layout": (
            "client_runs_grouped_by_round_plus_global_run"
            if args.client_wandb
            else "single_global_run_with_embedded_client_curves"
        ),
    }


def prepare_run_manifest(
    args: argparse.Namespace,
    clients: list[ClientData],
    partition_sha: str | None,
) -> dict[str, Any]:
    path = args.run_dir / "run_manifest.json"
    protocol = immutable_protocol(args, clients, partition_sha)
    fingerprint = canonical_hash(protocol)
    if path.exists():
        if not args.resume:
            raise ProtocolError(f"run manifest already exists; use --resume after verifying {path}")
        manifest = read_json(path)
        if manifest.get("protocol_fingerprint") != fingerprint:
            raise ProtocolError("resume configuration differs from immutable run protocol")
        manifest["status"] = "running"
        manifest["resumed_utc"] = utc_now()
        atomic_write_json(path, manifest)
        return manifest

    if args.resume:
        raise ProtocolError(f"--resume requested but run manifest does not exist: {path}")
    manifest = {
        "run_id": args.run_id,
        "created_utc": utc_now(),
        "status": "running",
        "protocol_fingerprint": fingerprint,
        "protocol": protocol,
        "wandb_run_id": uuid.uuid5(uuid.NAMESPACE_URL, f"ovod-fedavg:{args.run_dir}:{fingerprint}").hex[:16],
        "environment": {
            "hostname": platform.node(),
            "python": sys.version,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_job_name": os.environ.get("SLURM_JOB_NAME"),
            "slurm_node_list": os.environ.get("SLURM_JOB_NODELIST"),
        },
    }
    atomic_write_json(path, manifest)
    return manifest


def current_checkpoint_for_round(args: argparse.Namespace, round_num: int) -> Path:
    if round_num == 1:
        return args.initial_checkpoint.resolve()
    return args.run_dir / "global_checkpoints" / f"global_round_{round_num - 1:04d}.pt"


def execute_round(
    args: argparse.Namespace,
    clients: list[ClientData],
    gpu_tokens: list[str],
    round_num: int,
    curve_logger: ServerCurveLogger,
) -> None:
    round_started = time.monotonic()
    round_dir = args.run_dir / "rounds" / f"round_{round_num:04d}"
    round_dir.mkdir(parents=True, exist_ok=True)
    attempt_number, attempt_dir = next_attempt(round_dir)
    round_manifest_path = round_dir / "round_manifest.json"
    attempt_manifest_path = attempt_dir / "attempt_manifest.json"
    current_checkpoint = current_checkpoint_for_round(args, round_num)
    if not current_checkpoint.is_file():
        raise ProtocolError(f"round {round_num}: input global checkpoint is missing: {current_checkpoint}")
    current_sha = sha256_file(current_checkpoint)

    transaction = {
        "round": round_num,
        "attempt": attempt_number,
        "status": "running",
        "condition": args.condition,
        "started_utc": utc_now(),
        "input_checkpoint": str(current_checkpoint),
        "input_checkpoint_sha256": current_sha,
        "local_epochs": LOCAL_EPOCHS,
        "participation_rate": PARTICIPATION_RATE,
    }
    atomic_write_json(attempt_manifest_path, transaction)
    atomic_write_json(round_manifest_path, transaction | {"attempt_dir": str(attempt_dir)})

    try:
        client_runs = run_clients(args, clients, gpu_tokens, current_checkpoint, attempt_dir, round_num)
        client_records = []
        for client in clients:
            client_records.append(
                resolve_client_checkpoint(
                    client,
                    attempt_dir / "clients" / f"client_{client.client_id}",
                    current_sha,
                )
            )
        head_signatures = {
            canonical_hash(stable_manifest_head_signature(record["head_signature"]))
            for record in client_records
        }
        if len(head_signatures) != 1:
            raise ProtocolError("client prompt-preserving head signatures are not identical")

        aggregation_inputs = {
            "round": round_num,
            "condition": args.condition,
            "participation_rate": PARTICIPATION_RATE,
            "clients": client_records,
        }
        inputs_path = attempt_dir / "aggregation_inputs.json"
        atomic_write_json(inputs_path, aggregation_inputs)

        pending_checkpoint = attempt_dir / f"global_round_{round_num:04d}.pending.pt"
        metrics_path = attempt_dir / "aggregation_metrics.json"
        aggregate_command = [
            str(args.python),
            str(args.strict_fedavg_script),
            "--repo-root",
            str(args.repo_root),
            "--template",
            str(current_checkpoint),
            "--client-manifest",
            str(inputs_path),
            "--output",
            str(pending_checkpoint),
            "--metrics-out",
            str(metrics_path),
            "--round",
            str(round_num),
            "--condition",
            args.condition,
            "--expected-clients",
            str(CLIENT_COUNT),
            "--non-floating-policy",
            args.non_floating_policy,
        ]
        run_logged_command(aggregate_command, attempt_dir / "aggregation.log", args.repo_root)
        if not pending_checkpoint.is_file() or not metrics_path.is_file():
            raise ProtocolError("strict FedAvg returned success without checkpoint/metrics outputs")

        guard_path = attempt_dir / "prompt_guard.json"
        if not args.skip_prompt_guard:
            guard_command = [
                str(args.python),
                str(args.prompt_guard_script),
                "--repo-root",
                str(args.repo_root),
                "--checkpoint",
                str(pending_checkpoint),
                "--output",
                str(guard_path),
            ]
            run_logged_command(guard_command, attempt_dir / "prompt_guard.log", args.repo_root)
            if not guard_path.is_file():
                raise ProtocolError("prompt guard returned success without its JSON evidence")
            guard_report = read_json(guard_path)
            if not isinstance(guard_report, dict) or guard_report.get("passed") is not True:
                raise ProtocolError("prompt guard JSON does not record passed=true")
            if guard_report.get("checkpoint_sha256") != sha256_file(pending_checkpoint):
                raise ProtocolError("prompt guard checkpoint SHA does not match pending global checkpoint")

        validation_values = {
            "checkpoint": str(pending_checkpoint),
            "pending_checkpoint": str(pending_checkpoint),
            "repo_root": str(args.repo_root),
            "run_dir": str(args.run_dir),
            "round_dir": str(round_dir),
            "attempt_dir": str(attempt_dir),
            "round": round_num,
            "condition": args.condition,
            "post_output": str(attempt_dir / "post_aggregate_evaluation.json"),
            "final_output": str(attempt_dir / "final_validation.json"),
        }
        validation_values["output"] = validation_values["post_output"]
        environment = os.environ.copy()
        environment.update({f"OVOD_{key.upper()}": str(value) for key, value in validation_values.items()})
        if args.post_aggregate_command:
            command = formatted_command(args.post_aggregate_command, validation_values)
            run_logged_command(command, attempt_dir / "post_aggregate_validation.log", args.repo_root, environment)
        evaluation_record = None
        post_output = Path(validation_values["post_output"])
        if args.post_aggregate_command:
            if not post_output.is_file():
                raise ProtocolError(
                    f"post-aggregate evaluation succeeded but did not create {{output}}: {post_output}"
                )
            evaluation_record = load_ovcoco_evaluation_report(post_output)
            if evaluation_record["checkpoint_sha256"] != sha256_file(pending_checkpoint):
                raise ProtocolError("OV-COCO evaluation report checkpoint SHA does not match pending global")
        if args.final_validation_command and round_num == args.rounds:
            final_values = validation_values | {"output": validation_values["final_output"]}
            final_environment = environment | {
                "OVOD_OUTPUT": str(final_values["output"]),
                "OVOD_FINAL_OUTPUT": str(final_values["final_output"]),
            }
            command = formatted_command(args.final_validation_command, final_values)
            run_logged_command(command, attempt_dir / "final_validation.log", args.repo_root, final_environment)
            final_output = Path(final_values["output"])
            if not final_output.is_file():
                raise ProtocolError(
                    f"final validation succeeded but did not create {{output}}: {final_output}"
                )
            final_report = read_json(final_output)
            if not isinstance(final_report, dict) or final_report.get("passed") is not True:
                raise ProtocolError("final validation JSON does not record passed=true")
            for digest_key in ("checkpoint_sha256", "checkpoint_sha256_before", "checkpoint_sha256_after"):
                if digest_key in final_report and final_report[digest_key] != sha256_file(pending_checkpoint):
                    raise ProtocolError(f"final validation {digest_key} does not match pending checkpoint")

        metrics = read_json(metrics_path)
        metrics["client_training"] = collect_client_training_metrics(client_records)
        if evaluation_record is not None:
            metrics["ovcoco_evaluation"] = evaluation_record
        atomic_write_json(metrics_path, metrics)
        pending_sha = sha256_file(pending_checkpoint)
        if metrics.get("output_sha256") != pending_sha:
            raise ProtocolError("strict FedAvg output SHA does not match its metrics record")
        final_checkpoint = args.run_dir / "global_checkpoints" / f"global_round_{round_num:04d}.pt"
        final_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        if final_checkpoint.exists():
            raise ProtocolError(f"refusing to overwrite existing global checkpoint: {final_checkpoint}")

        round_seconds = time.monotonic() - round_started
        validated = transaction | {
            "status": "promoting",
            "client_runs": client_runs,
            "client_checkpoints": client_records,
            "aggregation_inputs": str(inputs_path),
            "aggregation_metrics": str(metrics_path),
            "prompt_guard": None if args.skip_prompt_guard else str(guard_path),
            "ovcoco_evaluation": evaluation_record,
            "final_validation": (
                validation_values["final_output"]
                if Path(validation_values["final_output"]).is_file()
                else None
            ),
            "pending_checkpoint": str(pending_checkpoint),
            "global_checkpoint": str(final_checkpoint),
            "global_checkpoint_sha256": pending_sha,
            "round_seconds": round_seconds,
            "validated_utc": utc_now(),
        }
        atomic_write_json(attempt_manifest_path, validated)
        atomic_write_json(round_manifest_path, validated | {"attempt_dir": str(attempt_dir)})
        os.replace(pending_checkpoint, final_checkpoint)
        metrics = normalize_promoted_metrics(validated, final_checkpoint)
        complete = validated | {
            "status": "complete",
            "global_checkpoint": str(final_checkpoint),
            "completed_utc": utc_now(),
        }
        atomic_write_json(attempt_manifest_path, complete)
        atomic_write_json(round_manifest_path, complete | {"attempt_dir": str(attempt_dir)})
        rebuild_server_metrics(args)
        curve_logger.log_round(metrics, round_seconds)
        retention = compact_completed_round(args, round_num, attempt_dir)
        complete["artifact_retention"] = retention
        atomic_write_json(attempt_manifest_path, complete)
        atomic_write_json(round_manifest_path, complete | {"attempt_dir": str(attempt_dir)})
        LOGGER.info(
            "round=%d complete global=%s sha256=%s",
            round_num,
            final_checkpoint,
            pending_sha,
        )
    except BaseException as exc:
        error_record = transaction | {
            "status": "failed",
            "failed_utc": utc_now(),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "attempt_dir": str(attempt_dir),
        }
        # Once the canonical transaction says "promoting", never downgrade it
        # to "failed": the atomic rename may already have happened.  Resume can
        # verify the SHA and finish that transaction without retraining clients.
        canonical_status = None
        if round_manifest_path.is_file():
            try:
                canonical_status = read_json(round_manifest_path).get("status")
            except Exception:
                canonical_status = None
        if canonical_status in {"promoting", "complete"}:
            atomic_write_json(attempt_dir / "post_promotion_error.json", error_record | {
                "preserved_transaction_status": canonical_status,
            })
            LOGGER.error(
                "round=%d error after transaction reached %s; preserving manifest for resume recovery",
                round_num,
                canonical_status,
            )
        else:
            atomic_write_json(attempt_manifest_path, error_record)
            atomic_write_json(round_manifest_path, error_record)
        raise


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=CONDITIONS, default=os.environ.get("OVOD_CONDITION"))
    parser.add_argument("--partition-root", type=Path, required=True)
    parser.add_argument("--partition-manifest", type=Path)
    parser.add_argument("--client-data-template", default=os.environ.get("OVOD_CLIENT_DATA_TEMPLATE", ""))
    parser.add_argument("--client-data-view-root", type=Path)
    parser.add_argument("--client-data-view-manifest", type=Path)
    parser.add_argument("--sample-counts", default=os.environ.get("OVOD_SAMPLE_COUNTS", ""))
    parser.add_argument("--initial-checkpoint", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--run-id", default=os.environ.get("OVOD_RUN_ID", ""))
    parser.add_argument("--rounds", type=int, default=int(os.environ.get("OVOD_TOTAL_ROUNDS", "10")))
    parser.add_argument("--batch", type=int, default=int(os.environ.get("OVOD_CLIENT_BATCH", "16")))
    parser.add_argument("--imgsz", type=int, default=int(os.environ.get("OVOD_IMGSZ", "640")))
    parser.add_argument("--workers", type=int, default=int(os.environ.get("OVOD_WORKERS_PER_CLIENT", "8")))
    parser.add_argument("--cpus-per-client", type=int, default=int(os.environ.get("OVOD_CPUS_PER_CLIENT", "12")))
    parser.add_argument("--seed", type=int, default=int(os.environ.get("OVOD_SEED", "20260811")))
    parser.add_argument("--gpus", default=os.environ.get("OVOD_GPU_IDS", ""))
    parser.add_argument("--tmp-root", default=os.environ.get("OVOD_TMP_ROOT", f"/tmp/ovod_fl_{os.environ.get('SLURM_JOB_ID', os.getpid())}"))
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--train-script", type=Path, default=script_dir / "train_prompt_preserving.py")
    parser.add_argument("--strict-fedavg-script", type=Path, default=script_dir / "strict_fedavg.py")
    parser.add_argument("--prompt-guard-script", type=Path, default=script_dir / "prompt_guard.py")
    parser.add_argument("--skip-prompt-guard", action="store_true")
    parser.add_argument("--non-floating-policy", choices=["require-equal", "template"], default="require-equal")
    parser.add_argument(
        "--artifact-retention",
        choices=["compact", "full"],
        default=os.environ.get("OVOD_ARTIFACT_RETENTION", "compact"),
        help="compact removes redundant client .pt files and merged prediction JSON after each durable round",
    )
    parser.add_argument("--train-extra-json", default=os.environ.get("OVOD_TRAIN_EXTRA_JSON", ""))
    parser.add_argument("--post-aggregate-command", default=os.environ.get("OVOD_POST_AGGREGATE_COMMAND", ""))
    parser.add_argument("--final-validation-command", default=os.environ.get("OVOD_FINAL_VALIDATION_COMMAND", ""))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force-unlock", action="store_true")
    parser.add_argument(
        "--allow-outside-slurm",
        action="store_true",
        help="explicit local-test override; never use this on a NANO4 login node",
    )
    parser.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", ""))
    parser.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY", ""))
    parser.add_argument("--wandb-group", default=os.environ.get("WANDB_GROUP", ""))
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default=os.environ.get("WANDB_MODE", "online"))
    parser.add_argument("--wandb-required", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--client-wandb",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="create separate client-round W&B runs; disable to keep only the global server run",
    )
    args = parser.parse_args(argv)

    if not args.condition:
        parser.error("--condition or OVOD_CONDITION is required")
    if args.rounds < 1:
        parser.error("--rounds must be >= 1")
    for name in ("batch", "imgsz", "workers", "cpus_per_client"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be >= 1")
    args.partition_root = args.partition_root.expanduser().resolve()
    args.partition_manifest = args.partition_manifest.expanduser().resolve() if args.partition_manifest else None
    args.client_data_view_root = (
        args.client_data_view_root.expanduser().resolve() if args.client_data_view_root else None
    )
    args.client_data_view_manifest = (
        args.client_data_view_manifest.expanduser().resolve()
        if args.client_data_view_manifest
        else None
    )
    if (args.client_data_view_root is None) != (args.client_data_view_manifest is None):
        parser.error("--client-data-view-root and --client-data-view-manifest are required together")
    if args.client_data_view_root is not None and not args.client_data_template:
        parser.error("--client-data-view-root requires --client-data-template")
    args.initial_checkpoint = args.initial_checkpoint.expanduser().resolve()
    args.repo_root = args.repo_root.expanduser().resolve()
    args.run_dir = args.run_dir.expanduser().resolve()
    args.python = args.python.expanduser().resolve()
    args.train_script = args.train_script.expanduser().resolve()
    args.strict_fedavg_script = args.strict_fedavg_script.expanduser().resolve()
    args.prompt_guard_script = args.prompt_guard_script.expanduser().resolve()
    args.run_id = args.run_id or args.run_dir.name
    args.wandb_group = args.wandb_group or args.run_id
    return args


def preflight(args: argparse.Namespace) -> None:
    if not os.environ.get("SLURM_JOB_ID") and not args.allow_outside_slurm:
        raise ProtocolError(
            "SLURM_JOB_ID is absent; refusing to compute on a login node. "
            "Run inside sbatch/salloc; --allow-outside-slurm is only for an intentional local test."
        )
    try:
        import torch
    except ImportError as exc:
        raise ProtocolError("PyTorch is unavailable in the orchestrator environment") from exc
    if not torch.cuda.is_available() or torch.cuda.device_count() < CLIENT_COUNT:
        raise ProtocolError(
            f"four visible CUDA devices are required; torch sees {torch.cuda.device_count()}"
        )
    for label, path, kind in (
        ("initial checkpoint", args.initial_checkpoint, "file"),
        ("YOLOE repo root", args.repo_root, "dir"),
        ("client train script", args.train_script, "file"),
        ("strict FedAvg script", args.strict_fedavg_script, "file"),
        ("Python executable", args.python, "file"),
    ):
        exists = path.is_file() if kind == "file" else path.is_dir()
        if not exists:
            raise ProtocolError(f"{label} not found: {path}")
    if not args.skip_prompt_guard and not args.prompt_guard_script.is_file():
        raise ProtocolError(f"prompt guard script not found: {args.prompt_guard_script}")
    if not args.wandb_project:
        raise ProtocolError("WANDB_PROJECT/--wandb-project is required for the feasibility protocol")
    if args.wandb_required and args.wandb_mode == "disabled":
        raise ProtocolError("--wandb-required conflicts with --wandb-mode disabled")
    if args.run_dir == args.repo_root or args.run_dir == args.partition_root:
        raise ProtocolError("run-dir must be a dedicated experiment directory")


def run(args: argparse.Namespace) -> None:
    preflight(args)
    setup_logging(args.run_dir)
    clients, partition_sha = resolve_client_data(args)
    gpu_tokens = visible_gpu_tokens(args)
    LOGGER.info("condition=%s clients=%d rounds=%d local_epochs=%d", args.condition, CLIENT_COUNT, args.rounds, LOCAL_EPOCHS)
    LOGGER.info("gpu_tokens=%s", gpu_tokens)
    LOGGER.info("client_samples=%s", {client.client_id: client.sample_count for client in clients})

    with RunLock(args.run_dir, args.force_unlock):
        run_manifest = prepare_run_manifest(args, clients, partition_sha)
        curve_logger: ServerCurveLogger | None = None
        try:
            completed = recover_or_scan_rounds(args)
            rebuild_server_metrics(args)
            LOGGER.info("resume_scan completed_rounds=%d next_round=%d", completed, completed + 1)
            curve_logger = ServerCurveLogger(args, run_manifest)
            for round_num in range(completed + 1, args.rounds + 1):
                execute_round(args, clients, gpu_tokens, round_num, curve_logger)
            final_checkpoint = args.run_dir / "global_checkpoints" / f"global_round_{args.rounds:04d}.pt"
            if not final_checkpoint.is_file():
                raise ProtocolError("final global checkpoint is missing after all rounds")
            run_manifest["status"] = "complete"
            run_manifest["completed_utc"] = utc_now()
            run_manifest["final_checkpoint"] = str(final_checkpoint)
            run_manifest["final_checkpoint_sha256"] = sha256_file(final_checkpoint)
            atomic_write_json(args.run_dir / "run_manifest.json", run_manifest)
            curve_logger.finish("complete")
            LOGGER.info("FEDERATED_RUN_COMPLETE final=%s", final_checkpoint)
        except BaseException as exc:
            run_manifest["status"] = "failed"
            run_manifest["failed_utc"] = utc_now()
            run_manifest["error_type"] = type(exc).__name__
            run_manifest["error"] = str(exc)
            atomic_write_json(args.run_dir / "run_manifest.json", run_manifest)
            if curve_logger is not None:
                curve_logger.finish("failed", str(exc))
            raise


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run(args)
    except ProtocolError as exc:
        print(f"FEDERATED_PROTOCOL_FAILED: {exc}", file=sys.stderr, flush=True)
        return 2
    except Exception as exc:
        print(f"FEDERATED_RUN_FAILED: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
