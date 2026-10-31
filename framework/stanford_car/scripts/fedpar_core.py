#!/usr/bin/env python3
"""Core utilities for Fed-PAR full-delta prompt routing.

Fed-PAR keeps the original promptable YOLOE checkpoint immutable and treats a
federated full-fine-tuned checkpoint as ``theta_0 + delta``.  Prompts in the
downstream target vocabulary use the specialist checkpoint; every other prompt
uses the immutable base checkpoint.  The router therefore needs no replay
images, old labels, or benchmark-specific vocabulary.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

import yaml


def file_sha256(path: Path, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_prompt(value: str) -> str:
    """Normalize only spelling/layout, never map benchmark semantics."""

    value = value.casefold().strip()
    value = re.sub(r"[_-]+", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value


def ordered_yaml_names(path: Path) -> list[str]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw = payload.get("names") if isinstance(payload, dict) else None
    if isinstance(raw, list):
        names = [str(value).strip() for value in raw]
    elif isinstance(raw, dict):
        names = [str(raw[key]).strip() for key in sorted(raw, key=lambda key: int(key))]
    else:
        raise ValueError(f"{path}: expected a names list/dict")
    if not names or any(not name for name in names):
        raise ValueError(f"{path}: empty target vocabulary")
    return names


def target_aliases(names: Iterable[str]) -> set[str]:
    # A slash can be a literal part of an official class name (for example
    # ``Ram C/V Cargo Van Minivan``), so routing must not reinterpret it as an
    # alias separator.  Only the 189 strings in the supervised YAML are used.
    return {normalize_prompt(str(name)) for name in names if normalize_prompt(str(name))}


def route_prompts(prompts: Iterable[str], target_names: Iterable[str]) -> dict[str, Any]:
    prompts = [str(value).strip() for value in prompts]
    aliases = target_aliases(target_names)
    target_indices: list[int] = []
    general_indices: list[int] = []
    for index, prompt in enumerate(prompts):
        (target_indices if normalize_prompt(prompt) in aliases else general_indices).append(index)
    return {
        "prompts": prompts,
        "target_indices": target_indices,
        "general_indices": general_indices,
        "target_prompts": [prompts[index] for index in target_indices],
        "general_prompts": [prompts[index] for index in general_indices],
        "policy": "exact_normalized_membership_in_supervised_target_vocabulary",
    }


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
