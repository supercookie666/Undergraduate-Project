#!/usr/bin/env python3
"""Fail-closed guards for prompt-preserving THU-MIG YOLOE experiments.

This module deliberately targets an *unfused detection* YOLOE checkpoint.  A
checkpoint that has been converted to a fixed-class prediction head (for
example by a PE trainer or an inference fuse) must never pass these guards.
"""

from __future__ import annotations

import hashlib
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
from torch import nn


class PromptabilityError(RuntimeError):
    """Raised when a model no longer has the open-vocabulary YOLOE head."""


def bootstrap_repo(repo_root: str | os.PathLike[str] | None) -> Path | None:
    """Put the requested THU-MIG/yoloe checkout first on ``sys.path``.

    Call this before importing ``ultralytics``.  Returning ``None`` permits a
    normal installed-package lookup, which is useful for local smoke tests but
    is less reproducible than supplying ``--repo-root``.
    """

    if repo_root is None:
        return None
    root = Path(repo_root).expanduser().resolve()
    if not (root / "ultralytics").is_dir():
        raise FileNotFoundError(f"Not a THU-MIG/yoloe checkout: {root}")
    root_string = str(root)
    if sys.path[0] != root_string:
        sys.path.insert(0, root_string)
    return root


def assert_ultralytics_origin(repo_root: str | os.PathLike[str] | None) -> Path:
    """Verify that Python imported Ultralytics from the intended checkout."""

    import ultralytics

    origin = Path(ultralytics.__file__).resolve()
    if repo_root is not None:
        root = Path(repo_root).expanduser().resolve()
        try:
            origin.relative_to(root)
        except ValueError as exc:
            raise PromptabilityError(
                f"Imported ultralytics from {origin}, not requested repo {root}"
            ) from exc
    return origin


def normalize_vocabulary(names: Iterable[str]) -> list[str]:
    cleaned = [str(name).strip() for name in names]
    if not cleaned or any(not name for name in cleaned):
        raise ValueError("A text vocabulary must contain non-empty names")
    if len(set(cleaned)) != len(cleaned):
        raise ValueError(f"Vocabulary contains duplicates: {cleaned}")
    return cleaned


def unwrap_network(model_or_network: Any) -> nn.Module:
    """Return the YOLOEModel from either a high-level YOLOE or trainer model."""

    candidate = getattr(model_or_network, "model", None)
    # High-level YOLOE.model -> YOLOEModel.model -> nn.Sequential.
    if isinstance(candidate, nn.Module) and isinstance(
        getattr(candidate, "model", None), (nn.Sequential, nn.ModuleList)
    ):
        return candidate
    # Trainer.model is normally the YOLOEModel itself.
    if isinstance(model_or_network, nn.Module) and isinstance(
        getattr(model_or_network, "model", None), (nn.Sequential, nn.ModuleList)
    ):
        return model_or_network
    raise PromptabilityError(
        f"Could not unwrap a YOLOE network from {type(model_or_network).__name__}"
    )


def get_head(model_or_network: Any) -> nn.Module:
    network = unwrap_network(model_or_network)
    layers = getattr(network, "model")
    if len(layers) == 0:
        raise PromptabilityError("YOLOE network has no layers")
    return layers[-1]


def _final_out_channels(branch: nn.Module, index: int) -> int:
    try:
        final = branch[-1]  # type: ignore[index]
    except Exception as exc:  # noqa: BLE001 - guard should explain malformed heads
        raise PromptabilityError(f"head.cv3[{index}] is not indexable") from exc
    out_channels = getattr(final, "out_channels", None)
    if not isinstance(out_channels, int):
        raise PromptabilityError(
            f"head.cv3[{index}][-1] is {type(final).__name__}, not an output Conv2d"
        )
    return out_channels


def head_signature(model_or_network: Any) -> dict[str, Any]:
    """Return a JSON-safe signature; ``nc`` is runtime vocabulary state."""

    head = get_head(model_or_network)
    cv3 = getattr(head, "cv3", None)
    cv3_out = []
    if isinstance(cv3, (nn.ModuleList, nn.Sequential, list, tuple)):
        cv3_out = [_final_out_channels(branch, i) for i, branch in enumerate(cv3)]
    return {
        "python_object_id": id(head),
        "class": f"{type(head).__module__}.{type(head).__name__}",
        "embed": getattr(head, "embed", None),
        "nc": getattr(head, "nc", None),
        "is_fused": bool(getattr(head, "is_fused", False)),
        "reprta_class": type(getattr(head, "reprta", None)).__name__,
        "has_lrpc": hasattr(head, "lrpc"),
        "cv3_out_channels": cv3_out,
        "parameter_shapes": {
            name: list(parameter.shape) for name, parameter in head.named_parameters()
        },
    }


def assert_promptable_head(
    model_or_network: Any,
    *,
    expected_embed: int = 512,
) -> dict[str, Any]:
    """Assert the structural invariants of an unfused text-prompt YOLOE head."""

    try:
        from ultralytics.nn.modules.head import YOLOEDetect
    except ImportError as exc:
        raise PromptabilityError(
            "The imported Ultralytics tree does not expose YOLOEDetect"
        ) from exc

    network = unwrap_network(model_or_network)
    head = get_head(network)
    if type(head) is not YOLOEDetect:  # exact type rejects YOLOESegment/closed-set Detect
        raise PromptabilityError(
            f"Expected exact YOLOEDetect head, got {type(head).__name__}"
        )
    if bool(getattr(head, "is_fused", False)):
        raise PromptabilityError("YOLOEDetect.is_fused is true")
    if hasattr(head, "lrpc"):
        raise PromptabilityError("YOLOEDetect has LRPC layers created by head fusion")
    reprta = getattr(head, "reprta", None)
    if reprta is None or isinstance(reprta, nn.Identity):
        raise PromptabilityError("YOLOEDetect.reprta is absent/Identity")
    embed = getattr(head, "embed", None)
    if embed != expected_embed:
        raise PromptabilityError(
            f"Expected text embedding width {expected_embed}, got {embed}"
        )
    cv3 = getattr(head, "cv3", None)
    if not isinstance(cv3, (nn.ModuleList, nn.Sequential, list, tuple)) or not cv3:
        raise PromptabilityError("YOLOEDetect.cv3 branches are missing")
    cv3_out = [_final_out_channels(branch, i) for i, branch in enumerate(cv3)]
    if any(width != embed for width in cv3_out):
        raise PromptabilityError(
            f"Closed-set cv3 output detected: {cv3_out}; expected all {embed}"
        )
    if not callable(getattr(network, "get_text_pe", None)):
        raise PromptabilityError("YOLOE network has no get_text_pe API")
    if not callable(getattr(network, "set_classes", None)):
        raise PromptabilityError("YOLOE network has no set_classes API")
    return head_signature(network)


def structural_head_signature(signature: Mapping[str, Any]) -> dict[str, Any]:
    """Drop values that legitimately change when only the vocabulary changes."""

    return {
        key: value
        for key, value in signature.items()
        if key not in {"nc"}
    }


def assert_same_head_structure(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> None:
    if structural_head_signature(before) != structural_head_signature(after):
        raise PromptabilityError(
            "YOLOE head identity/structure changed while switching text vocabulary"
        )


def state_digest(model_or_network: Any) -> str:
    """SHA-256 over tensor names, dtypes, shapes and bytes in ``state_dict``."""

    network = unwrap_network(model_or_network)
    digest = hashlib.sha256()
    for name, tensor in sorted(network.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        # A scalar tensor is 0-D.  Reinterpret-casting it directly to uint8
        # fails when the element size changes (for example Long -> Byte).
        # Flattening first also gives one byte path for scalar, empty, and
        # ordinary tensors without changing the logical state being hashed.
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).expanduser().resolve().open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.inference_mode()
def set_text_vocabulary(model_or_network: Any, names: Sequence[str]) -> torch.Tensor:
    """Set arbitrary text classes without rebuilding or fusing the head."""

    vocabulary = normalize_vocabulary(names)
    before = assert_promptable_head(model_or_network)
    api = model_or_network
    if not callable(getattr(api, "get_text_pe", None)):
        api = unwrap_network(model_or_network)
    embeddings = api.get_text_pe(vocabulary)
    api.set_classes(vocabulary, embeddings)
    after = assert_promptable_head(model_or_network)
    assert_same_head_structure(before, after)
    if int(getattr(get_head(model_or_network), "nc")) != len(vocabulary):
        raise PromptabilityError("set_classes did not update YOLOEDetect.nc")
    return embeddings


def predict_no_fuse(model: Any, source: Any, **kwargs: Any) -> Any:
    """The only prediction entry point used by these scripts."""

    if kwargs.pop("fuse", False) is not False:
        raise PromptabilityError("Prompt-preserving prediction requires fuse=False")
    assert_promptable_head(model)
    results = model.predict(source=source, fuse=False, **kwargs)
    assert_promptable_head(model)
    return results


def _guard_cli() -> int:
    parser = argparse.ArgumentParser(
        description="Validate that a YOLOE checkpoint still has an unfused prompt head"
    )
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--expected-embed", type=int, default=512)
    parser.add_argument("--output")
    args = parser.parse_args()

    root = bootstrap_repo(args.repo_root)
    assert root is not None
    os.chdir(root)
    from ultralytics import YOLOE

    origin = assert_ultralytics_origin(root)
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint.is_file() or checkpoint.suffix != ".pt":
        raise FileNotFoundError(f"Checkpoint is not a local .pt file: {checkpoint}")
    model = YOLOE(str(checkpoint), task="detect")
    report = {
        "schema_version": 1,
        "passed": True,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "learned_state_sha256": state_digest(model),
        "head": assert_promptable_head(model, expected_embed=args.expected_embed),
        "ultralytics_origin": str(origin),
    }
    if args.output:
        output = Path(args.output).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
        temporary.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_guard_cli())
