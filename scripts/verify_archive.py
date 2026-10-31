"""Verify a research snapshot without installing model dependencies or using GPUs.

Run from any directory: python scripts/verify_archive.py
This checks archive integrity and Python syntax, not scientific reproducibility.
"""
from __future__ import annotations

import ast
import hashlib
import json
import warnings
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "RESEARCH_MANIFEST.json").read_text(encoding="utf-8"))
    errors: list[str] = []
    for entry in manifest["files"]:
        path = (root / entry["path"]).resolve()
        if not path.is_relative_to(root):
            errors.append(f"Manifest path escapes archive: {entry['path']}")
        elif not path.is_file():
            errors.append(f"Missing: {entry['path']}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != entry["published_sha256"]:
            errors.append(f"Modified: {entry['path']}")
    python_count = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        for path in root.rglob("*.py"):
            if ".git" in path.parts or ".runtime" in path.parts:
                continue
            python_count += 1
            try:
                ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
            except (SyntaxError, UnicodeError) as exc:
                errors.append(f"Syntax/encoding: {path.relative_to(root)}: {exc}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(json.dumps({
        "branch": manifest["research_branch"],
        "recorded_files_verified": len(manifest["files"]),
        "python_files_parsed": python_count,
        "status": "PASS",
        "scope": "Archive hashes and Python syntax only; no model execution.",
    }, indent=2))


if __name__ == "__main__":
    main()
