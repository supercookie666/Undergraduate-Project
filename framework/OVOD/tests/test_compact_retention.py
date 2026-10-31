from __future__ import annotations

import argparse
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_federated.py"
SPEC = importlib.util.spec_from_file_location("run_federated", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
RUN_FEDERATED = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUN_FEDERATED
SPEC.loader.exec_module(RUN_FEDERATED)


class CompactRetentionTest(unittest.TestCase):
    def test_removes_only_redundant_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_dir = root / "run"
            attempt = run_dir / "rounds" / "round_0001" / "attempt_001"
            weights = attempt / "clients" / "client_0" / "weights"
            evaluation = attempt / "ovcoco_evaluation"
            weights.mkdir(parents=True)
            evaluation.mkdir(parents=True)
            (weights / "best.pt").write_bytes(b"best")
            (weights / "last.pt").write_bytes(b"last")
            (weights.parent / "prompt_preserving_manifest.json").write_text("{}", encoding="utf-8")
            (evaluation / "predictions.all65.json").write_bytes(b"predictions")
            (evaluation / "metrics.base_novel_all.json").write_text("{}", encoding="utf-8")
            global_checkpoint = run_dir / "global_checkpoints" / "global_round_0001.pt"
            global_checkpoint.parent.mkdir(parents=True)
            global_checkpoint.write_bytes(b"global")
            tmp_root = root / "tmp"
            tmp_round = tmp_root / "r0001_a001" / "c0"
            tmp_round.mkdir(parents=True)
            (tmp_round / "cache.bin").write_bytes(b"cache")

            args = argparse.Namespace(
                artifact_retention="compact",
                run_dir=run_dir,
                tmp_root=str(tmp_root),
            )
            report = RUN_FEDERATED.compact_completed_round(args, 1, attempt)

            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["bytes_freed"], len(b"bestlastpredictions"))
            self.assertFalse((weights / "best.pt").exists())
            self.assertFalse((weights / "last.pt").exists())
            self.assertFalse((evaluation / "predictions.all65.json").exists())
            self.assertFalse(tmp_round.exists())
            self.assertTrue((weights.parent / "prompt_preserving_manifest.json").is_file())
            self.assertTrue((evaluation / "metrics.base_novel_all.json").is_file())
            self.assertTrue(global_checkpoint.is_file())
            self.assertTrue((attempt / "artifact_retention.json").is_file())

            repeated = RUN_FEDERATED.compact_completed_round(args, 1, attempt)
            self.assertEqual(repeated, report)

    def test_refuses_attempt_outside_round(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = argparse.Namespace(
                artifact_retention="compact",
                run_dir=root / "run",
                tmp_root=str(root / "tmp"),
            )
            outside = root / "attempt_001"
            outside.mkdir()
            with self.assertRaises(RUN_FEDERATED.ProtocolError):
                RUN_FEDERATED.compact_completed_round(args, 1, outside)


if __name__ == "__main__":
    unittest.main()
