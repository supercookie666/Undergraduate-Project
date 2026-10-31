#!/usr/bin/env python3
"""H0 integrity test: one checkpoint performs vocabulary A -> B -> A.

Passing means no training, export, head replacement, or parameter mutation was
needed to switch arbitrary text vocabularies.  It is a necessary structural
test for open-vocabulary promptability; it is not an accuracy test by itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from prompt_guard import (
    PromptabilityError,
    assert_promptable_head,
    assert_same_head_structure,
    assert_ultralytics_origin,
    bootstrap_repo,
    file_sha256,
    normalize_vocabulary,
    predict_no_fuse,
    set_text_vocabulary,
    state_digest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source", nargs="+", required=True, help="one or more local images")
    parser.add_argument("--vocab-a", nargs="+", required=True)
    parser.add_argument("--vocab-b", nargs="+", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--expected-embed", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument(
        "--require-disjoint", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--require-different-size", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--require-detections", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def _tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(str(tuple(value.shape)).encode("ascii"))
    digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _result_names(result: Any) -> list[str]:
    names = result.names
    if isinstance(names, Mapping):
        try:
            return [str(names[index]) for index in range(len(names))]
        except KeyError as exc:
            raise PromptabilityError("Result.names is not contiguous from zero") from exc
    return [str(name) for name in names]


def _capture_results(results: Sequence[Any], vocabulary: Sequence[str]) -> dict[str, Any]:
    captured: list[torch.Tensor] = []
    summaries: list[dict[str, Any]] = []
    for result in results:
        if _result_names(result) != list(vocabulary):
            raise PromptabilityError(
                f"Predictor retained stale names: {_result_names(result)} != {list(vocabulary)}"
            )
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            table = torch.empty((0, 6), dtype=torch.float32)
        else:
            xyxy = boxes.xyxy.detach().cpu().float()
            confidence = boxes.conf.detach().cpu().float().unsqueeze(1)
            classes = boxes.cls.detach().cpu().float().unsqueeze(1)
            table = torch.cat((xyxy, confidence, classes), dim=1)
            if torch.any(classes < 0) or torch.any(classes >= len(vocabulary)):
                raise PromptabilityError("Prediction contains an out-of-range class index")
        captured.append(table)
        summaries.append(
            {
                "source": str(result.path),
                "detections": int(table.shape[0]),
                "tensor_sha256": _tensor_sha256(table),
                "class_ids": sorted({int(value) for value in table[:, 5].tolist()}),
            }
        )
    return {"tables": captured, "summary": summaries}


def _compare_a_runs(
    first: Sequence[torch.Tensor],
    second: Sequence[torch.Tensor],
    *,
    atol: float,
    rtol: float,
) -> dict[str, Any]:
    if len(first) != len(second):
        raise PromptabilityError("A1 and A2 returned a different image count")
    maximum_difference = 0.0
    for index, (left, right) in enumerate(zip(first, second)):
        if left.shape != right.shape:
            raise PromptabilityError(
                f"A1/A2 detection shape changed for source {index}: "
                f"{tuple(left.shape)} != {tuple(right.shape)}"
            )
        if left.numel() == 0:
            continue
        if not torch.equal(left[:, 5], right[:, 5]):
            raise PromptabilityError(f"A1/A2 class IDs changed for source {index}")
        delta = float((left[:, :5] - right[:, :5]).abs().max())
        maximum_difference = max(maximum_difference, delta)
        if not torch.allclose(left[:, :5], right[:, :5], atol=atol, rtol=rtol):
            raise PromptabilityError(
                f"A1/A2 boxes or scores changed for source {index}; max delta={delta}"
            )
    return {
        "same_shapes": True,
        "same_class_ids": True,
        "allclose": True,
        "maximum_abs_difference": maximum_difference,
        "atol": atol,
        "rtol": rtol,
    }


def _atomic_json_dump(payload: Mapping[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, output)


def main() -> int:
    args = parse_args()
    vocab_a = normalize_vocabulary(args.vocab_a)
    vocab_b = normalize_vocabulary(args.vocab_b)
    if vocab_a == vocab_b:
        raise ValueError("Vocabulary B must differ from vocabulary A")
    if args.require_disjoint and set(vocab_a) & set(vocab_b):
        raise ValueError("Use disjoint vocabularies for the strongest H0 test")
    if args.require_different_size and len(vocab_a) == len(vocab_b):
        raise ValueError("Use different vocabulary sizes to reject a fixed-size class head")

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    sources = [Path(value).expanduser().resolve() for value in args.source]
    if not checkpoint.is_file() or checkpoint.suffix != ".pt":
        raise FileNotFoundError(f"Checkpoint is not a local .pt file: {checkpoint}")
    missing_sources = [str(path) for path in sources if not path.is_file()]
    if missing_sources:
        raise FileNotFoundError(f"Missing H0 source images: {missing_sources}")

    repo_root = bootstrap_repo(args.repo_root)
    assert repo_root is not None
    os.chdir(repo_root)  # MobileCLIP checkpoint is resolved from the repo root.
    from ultralytics import YOLOE

    origin = assert_ultralytics_origin(repo_root)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    checkpoint_digest_before = file_sha256(checkpoint)
    model = YOLOE(str(checkpoint), task="detect")
    initial_head = assert_promptable_head(model, expected_embed=args.expected_embed)
    learned_state_digest = state_digest(model)
    stages: list[dict[str, Any]] = []

    def record_stage(label: str) -> None:
        signature = assert_promptable_head(model, expected_embed=args.expected_embed)
        assert_same_head_structure(initial_head, signature)
        digest = state_digest(model)
        if digest != learned_state_digest:
            raise PromptabilityError(
                f"Learned state changed at {label}: {digest} != {learned_state_digest}"
            )
        stages.append({"label": label, "state_sha256": digest, "head": signature})

    record_stage("loaded")
    embedding_a1 = set_text_vocabulary(model, vocab_a).detach().cpu()
    record_stage("set_A1")
    result_a1 = predict_no_fuse(
        model,
        [str(path) for path in sources],
        device=args.device,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        agnostic_nms=False,
        augment=False,
        half=False,
        save=False,
        verbose=False,
    )
    capture_a1 = _capture_results(result_a1, vocab_a)
    record_stage("predict_A1")

    embedding_b = set_text_vocabulary(model, vocab_b).detach().cpu()
    record_stage("set_B")
    result_b = predict_no_fuse(
        model,
        [str(path) for path in sources],
        device=args.device,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        agnostic_nms=False,
        augment=False,
        half=False,
        save=False,
        verbose=False,
    )
    capture_b = _capture_results(result_b, vocab_b)
    record_stage("predict_B")

    embedding_a2 = set_text_vocabulary(model, vocab_a).detach().cpu()
    if not torch.allclose(embedding_a1, embedding_a2, atol=args.atol, rtol=args.rtol):
        raise PromptabilityError("MobileCLIP/RepRTA embedding for A changed after B")
    record_stage("set_A2")
    result_a2 = predict_no_fuse(
        model,
        [str(path) for path in sources],
        device=args.device,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        agnostic_nms=False,
        augment=False,
        half=False,
        save=False,
        verbose=False,
    )
    capture_a2 = _capture_results(result_a2, vocab_a)
    record_stage("predict_A2")

    if args.require_detections:
        for label, capture in (("A1", capture_a1), ("B", capture_b), ("A2", capture_a2)):
            if sum(item["detections"] for item in capture["summary"]) == 0:
                raise PromptabilityError(f"{label} produced no detections at conf={args.conf}")
    a_reproducibility = _compare_a_runs(
        capture_a1["tables"], capture_a2["tables"], atol=args.atol, rtol=args.rtol
    )
    checkpoint_digest_after = file_sha256(checkpoint)
    if checkpoint_digest_after != checkpoint_digest_before:
        raise PromptabilityError("Checkpoint file changed during read-only H0 test")

    output = Path(args.output).expanduser().resolve()
    report = {
        "schema_version": 1,
        "passed": True,
        "claim": "same checkpoint supports arbitrary text vocabulary without training/head rebuild/export",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256_before": checkpoint_digest_before,
        "checkpoint_sha256_after": checkpoint_digest_after,
        "learned_state_sha256": learned_state_digest,
        "ultralytics_origin": str(origin),
        "sources": [str(path) for path in sources],
        "vocabulary_A": vocab_a,
        "vocabulary_B": vocab_b,
        "embedding_A_sha256": _tensor_sha256(embedding_a1),
        "embedding_B_sha256": _tensor_sha256(embedding_b),
        "A1": capture_a1["summary"],
        "B": capture_b["summary"],
        "A2": capture_a2["summary"],
        "A1_vs_A2": a_reproducibility,
        "stages": stages,
        "inference": {
            "fuse": False,
            "half": False,
            "device": args.device,
            "imgsz": args.imgsz,
            "conf": args.conf,
            "iou": args.iou,
            "max_det": args.max_det,
            "agnostic_nms": False,
            "augment": False,
        },
    }
    _atomic_json_dump(report, output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
