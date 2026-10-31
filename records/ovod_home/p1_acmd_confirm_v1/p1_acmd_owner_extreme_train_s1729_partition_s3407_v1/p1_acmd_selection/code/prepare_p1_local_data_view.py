#!/usr/bin/env python3
"""Build a verified node-local YOLO view so labels.cache never touches /work.

The canonical partition, images, labels, and lists are read-only inputs.  Each
client receives its own local images/<split> and labels/<split> symlink parents;
Ultralytics therefore derives a distinct local labels/<split>.cache path while
reading the exact same source files.  The emitted stable protocol payload omits
the transient absolute root, allowing a failed P1 job to resume on another
compute node without changing the scientific fingerprint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence


KIND = "p1_node_local_client_data_view"
PLACEHOLDER = "${P1_DATA_VIEW_ROOT}"


class ViewError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def ordered_names(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(item) for item in raw]
    if isinstance(raw, Mapping):
        try:
            return [str(raw[key]) for key in sorted(raw, key=lambda item: int(item))]
        except (TypeError, ValueError) as exc:
            raise ViewError("YAML names mapping keys are not integer-like") from exc
    raise ViewError("YAML names must be a list or mapping")


def parse_image_path(raw: str) -> tuple[str, str, str]:
    """Return (dataset root, split, relative image) for an absolute POSIX path."""

    path = PurePosixPath(raw)
    if not path.is_absolute() or "\x00" in raw or "\n" in raw or "\r" in raw:
        raise ViewError(f"image path is not a safe absolute POSIX path: {raw!r}")
    positions = [index for index, part in enumerate(path.parts) if part == "images"]
    if not positions:
        raise ViewError(f"image path has no /images/ component: {raw}")
    index = positions[-1]
    if index + 2 >= len(path.parts):
        raise ViewError(f"image path lacks split/filename after /images/: {raw}")
    root = PurePosixPath(*path.parts[:index])
    split = path.parts[index + 1]
    relative = PurePosixPath(*path.parts[index + 2 :])
    if split in {"", ".", ".."} or any(part in {"", ".", ".."} for part in relative.parts):
        raise ViewError(f"unsafe image split/relative path: {raw}")
    return str(root), split, str(relative)


def normalize_runtime_text(text: str, runtime_root: Path) -> str:
    root = str(runtime_root)
    if root not in text:
        raise ViewError("generated view text does not contain its runtime root")
    return text.replace(root, PLACEHOLDER)


def safe_symlink(source: Path, destination: Path) -> None:
    if not source.is_dir():
        raise ViewError(f"source split directory is missing: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        raise ViewError(f"refusing to replace local data-view path: {destination}")
    destination.symlink_to(source, target_is_directory=True)


def read_nonempty_lines(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise ViewError(f"image list is empty: {path}")
    if len(lines) != len(set(lines)):
        raise ViewError(f"image list contains duplicates: {path}")
    return lines


def stage_list(
    source_list: Path,
    destination: Path,
    *,
    client_root: Path,
    view_root: Path,
) -> dict[str, Any]:
    source_lines = read_nonempty_lines(source_list)
    rewritten: list[str] = []
    mapping_records: dict[tuple[str, str], dict[str, Any]] = {}
    for raw in source_lines:
        dataset_root_text, split, relative_text = parse_image_path(raw)
        source_image = Path(raw)
        if not source_image.is_file():
            raise ViewError(f"source image is missing: {source_image}")
        dataset_root = Path(dataset_root_text)
        source_images = dataset_root / "images" / split
        source_labels = dataset_root / "labels" / split
        token = hashlib.sha256(dataset_root_text.encode("utf-8")).hexdigest()[:16]
        local_source = client_root / "sources" / f"source_{token}"
        key = (dataset_root_text, split)
        if key not in mapping_records:
            local_images = local_source / "images" / split
            local_labels = local_source / "labels" / split
            safe_symlink(source_images, local_images)
            safe_symlink(source_labels, local_labels)
            cache_path = local_source / "labels" / f"{split}.cache"
            try:
                cache_relative = cache_path.resolve(strict=False).relative_to(view_root.resolve()).as_posix()
            except ValueError as exc:
                raise ViewError(f"derived label cache escapes node-local view: {cache_path}") from exc
            mapping_records[key] = {
                "dataset_root": dataset_root_text,
                "split": split,
                "source_images": str(source_images),
                "source_labels": str(source_labels),
                "local_source_relative": local_source.relative_to(view_root).as_posix(),
                "label_cache_relative": cache_relative,
            }
        rewritten.append(str(local_source / "images" / split / relative_text))
    destination.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(rewritten) + "\n"
    destination.write_text(text, encoding="utf-8")
    return {
        "source_path": str(source_list.resolve()),
        "source_sha256": sha256_file(source_list),
        "output_relative": destination.relative_to(view_root).as_posix(),
        "output_sha256": sha256_file(destination),
        "normalized_output_sha256": hashlib.sha256(
            normalize_runtime_text(text, view_root).encode("utf-8")
        ).hexdigest(),
        "image_count": len(rewritten),
        "mappings": [mapping_records[key] for key in sorted(mapping_records)],
    }


def resolve_record_path(record: Mapping[str, Any], keys: Sequence[str], label: str) -> Path:
    for key in keys:
        value = record.get(key)
        if value:
            path = Path(str(value)).expanduser().resolve()
            if not path.is_file():
                raise ViewError(f"{label} path is missing: {path}")
            return path
    raise ViewError(f"client metadata lacks {label}: tried {keys}")


def load_source_yaml(path: Path) -> Mapping[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise ViewError("PyYAML is required in the Nano4 training environment") from exc
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ViewError(f"source client YAML is not an object: {path}")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition-root", type=Path, required=True)
    parser.add_argument("--condition-dir", required=True)
    parser.add_argument("--validation-list", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-seed", type=int, default=3407)
    parser.add_argument("--expected-clients", type=int, default=4)
    parser.add_argument("--forbid-write-prefix", type=Path, default=Path("/work"))
    args = parser.parse_args()
    if args.expected_clients != 4:
        raise ViewError("P1 data view is locked to four clients")
    partition_root = args.partition_root.expanduser().resolve()
    validation_list = args.validation_list.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    forbidden = args.forbid_write_prefix.expanduser().resolve()
    try:
        output_root.relative_to(forbidden)
    except ValueError:
        pass
    else:
        raise ViewError(f"output root must not be under {forbidden}: {output_root}")
    if output_root.exists() or output_root.is_symlink():
        raise FileExistsError(f"refusing to overwrite node-local data view: {output_root}")

    condition_root = partition_root / args.condition_dir
    meta_path = condition_root / "meta.json"
    audit_path = condition_root / "audit.json"
    index_path = partition_root / "index.json"
    assignment_path = condition_root / "assignment.csv"
    meta, audit, index = (load_json(meta_path), load_json(audit_path), load_json(index_path))
    if meta.get("audit_pass") is not True or audit.get("pass") is not True or index.get("pass") is not True:
        raise ViewError("canonical partition QA is not PASS")
    partition = meta.get("partition", {})
    if int(partition.get("seed", -1)) != args.expected_seed or int(index.get("seed", -1)) != args.expected_seed:
        raise ViewError("canonical partition seed differs from the locked seed")
    if int(partition.get("num_clients", -1)) != 4 or int(index.get("num_clients", -1)) != 4:
        raise ViewError("canonical partition does not contain four clients")
    if meta.get("assignment_sha256") != sha256_file(assignment_path):
        raise ViewError("canonical assignment SHA does not match metadata")
    raw_clients = meta.get("clients")
    if not isinstance(raw_clients, Mapping) or len(raw_clients) != 4:
        raise ViewError("canonical metadata clients are not a four-entry mapping")
    source_ids = sorted(int(key) for key in raw_clients)
    if source_ids == [0, 1, 2, 3]:
        normalized = {source_id: source_id + 1 for source_id in source_ids}
    elif source_ids == [1, 2, 3, 4]:
        normalized = {source_id: source_id for source_id in source_ids}
    else:
        raise ViewError(f"canonical source client IDs are invalid: {source_ids}")
    categories = meta.get("dataset", {}).get("categories")
    if not isinstance(categories, list) or len(categories) != 48:
        raise ViewError("canonical metadata does not contain 48 Base categories")
    categories = sorted(categories, key=lambda item: int(item["yolo_index"]))
    names = [str(item["name"]) for item in categories]

    output_root.mkdir(parents=True, exist_ok=False)
    runtime_clients: list[dict[str, Any]] = []
    stable_clients: list[dict[str, Any]] = []
    try:
        for source_id in source_ids:
            client_id = normalized[source_id]
            record = raw_clients[str(source_id)]
            if not isinstance(record, Mapping):
                raise ViewError(f"client {source_id} metadata is not an object")
            source_yaml_path = resolve_record_path(record, ("yaml", "data_yaml"), "YAML")
            source_train_path = resolve_record_path(record, ("image_list",), "training list")
            source_yaml = load_source_yaml(source_yaml_path)
            if ordered_names(source_yaml.get("names")) != names or int(source_yaml.get("nc", -1)) != 48:
                raise ViewError(f"client {source_id} YAML vocabulary differs from metadata")
            if Path(str(source_yaml.get("train", ""))).expanduser().resolve() != source_train_path:
                raise ViewError(f"client {source_id} YAML training list differs from metadata")
            if Path(str(source_yaml.get("val", ""))).expanduser().resolve() != validation_list:
                raise ViewError(f"client {source_id} YAML validation list differs from locked input")
            client_root = output_root / f"client_{source_id}"
            train = stage_list(
                source_train_path,
                client_root / "train.txt",
                client_root=client_root,
                view_root=output_root,
            )
            val = stage_list(
                validation_list,
                client_root / "val.txt",
                client_root=client_root,
                view_root=output_root,
            )
            sample_count = int(record.get("sample_count", -1))
            if sample_count <= 0 or train["image_count"] != sample_count:
                raise ViewError(
                    f"client {source_id} staged count={train['image_count']} metadata={sample_count}"
                )
            yaml_path = client_root / "data.yaml"
            yaml_payload = {
                "path": str(client_root),
                "train": str(client_root / "train.txt"),
                "val": str(client_root / "val.txt"),
                "test": None,
                "nc": 48,
                "names": names,
            }
            yaml_text = json.dumps(yaml_payload, indent=2, ensure_ascii=False) + "\n"
            yaml_path.write_text(yaml_text, encoding="utf-8")
            relative_yaml = yaml_path.relative_to(output_root).as_posix()
            stable_clients.append(
                {
                    "client_id": client_id,
                    "source_client_id": source_id,
                    "sample_count": sample_count,
                    "data_yaml_relative": relative_yaml,
                    "normalized_data_yaml_sha256": hashlib.sha256(
                        normalize_runtime_text(yaml_text, output_root).encode("utf-8")
                    ).hexdigest(),
                    "source_yaml_sha256": sha256_file(source_yaml_path),
                    "train": {key: train[key] for key in ("source_sha256", "normalized_output_sha256", "image_count", "mappings")},
                    "val": {key: val[key] for key in ("source_sha256", "normalized_output_sha256", "image_count", "mappings")},
                }
            )
            runtime_clients.append(
                {
                    "client_id": client_id,
                    "source_client_id": source_id,
                    "sample_count": sample_count,
                    "data_yaml_relative": relative_yaml,
                    "data_yaml_sha256": sha256_file(yaml_path),
                    "train_list_relative": train["output_relative"],
                    "train_list_sha256": train["output_sha256"],
                    "val_list_relative": val["output_relative"],
                    "val_list_sha256": val["output_sha256"],
                }
            )
        stable_clients.sort(key=lambda item: item["client_id"])
        runtime_clients.sort(key=lambda item: item["client_id"])
        protocol_payload = {
            "schema_version": 1,
            "kind": KIND,
            "condition_dir": args.condition_dir,
            "partition_seed": args.expected_seed,
            "canonical_partition_root": str(partition_root),
            "canonical_inputs": {
                "index_sha256": sha256_file(index_path),
                "meta_sha256": sha256_file(meta_path),
                "audit_sha256": sha256_file(audit_path),
                "assignment_sha256": sha256_file(assignment_path),
                "validation_list_sha256": sha256_file(validation_list),
            },
            "clients": stable_clients,
            "writes_to_canonical_partition": False,
            "label_cache_policy": "unique node-local client/source/split parent",
        }
        manifest = {
            "schema_version": 1,
            "kind": KIND,
            "status": "PASS",
            "runtime_root": str(output_root),
            "forbidden_write_prefix": str(forbidden),
            "protocol_payload": protocol_payload,
            "protocol_sha256": canonical_hash(protocol_payload),
            "runtime_clients": runtime_clients,
        }
        manifest_path = output_root / "view_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"status": "PASS", "root": str(output_root), "clients": 4, "protocol_sha256": manifest["protocol_sha256"]}, indent=2))
    except BaseException:
        shutil.rmtree(output_root, ignore_errors=True)
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

