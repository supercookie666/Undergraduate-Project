from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_federated.py"
SPEC = importlib.util.spec_from_file_location("run_federated_wandb_test", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
RUN_FEDERATED = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUN_FEDERATED
SPEC.loader.exec_module(RUN_FEDERATED)


class FakeRun:
    def __init__(self) -> None:
        self.logged: list[tuple[dict[str, float], int]] = []

    def log(self, payload: dict[str, float], step: int) -> None:
        self.logged.append((payload, step))


class WandbLayoutTest(unittest.TestCase):
    def test_client_command_uses_condition_project_and_disables_trainer_callback(self) -> None:
        args = argparse.Namespace(
            python=Path("/python"),
            train_script=Path("/train.py"),
            repo_root=Path("/repo"),
            batch=16,
            imgsz=640,
            workers=8,
            seed=3407,
            wandb_project="ovod_fl_ovcoco_iid",
            wandb_group="exp04_fl_iid_s3407_v2",
            run_id="exp04_fl_iid_s3407_v2",
            wandb_mode="online",
            wandb_entity="",
            wandb_required=True,
            train_extra_json="",
        )
        client = RUN_FEDERATED.ClientData(0, 0, "/data/client_0.yaml", 100)
        command = RUN_FEDERATED.client_command(args, client, Path("/global.pt"), Path("/runs"), 3)

        self.assertEqual(command[command.index("--wandb-project") + 1], "ovod_fl_ovcoco_iid")
        self.assertEqual(command[command.index("--wandb-mode") + 1], "online")
        self.assertEqual(command[command.index("--wandb-group") + 1], "exp04_fl_iid_s3407_v2_round_0003")
        self.assertEqual(command[command.index("--wandb-run-name") + 1], "round_0003_client_0")
        self.assertIn("--wandb-run-id", command)
        self.assertIn("--no-trainer-wandb", command)
        self.assertIn("--wandb-required", command)

    def test_collects_four_csv_curves_and_logs_them_in_one_run(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = []
            for client_id in range(4):
                path = root / f"client_{client_id}.csv"
                with path.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=["epoch", "train/box_loss", "train/cls_loss"])
                    writer.writeheader()
                    writer.writerow(
                        {
                            "epoch": 0,
                            "train/box_loss": 1.0 + client_id,
                            "train/cls_loss": 2.0 + client_id,
                        }
                    )
                records.append(
                    {
                        "client_id": client_id,
                        "results_csv": str(path),
                        "results_csv_sha256": RUN_FEDERATED.sha256_file(path),
                    }
                )

            collected = RUN_FEDERATED.collect_client_training_metrics(records)
            logger = RUN_FEDERATED.ServerCurveLogger.__new__(RUN_FEDERATED.ServerCurveLogger)
            logger.run = FakeRun()
            metrics = {
                "round": 3,
                "aggregation_seconds": 1.5,
                "total_samples": 400,
                "global_l2_norm": 10.0,
                "delta_l2_norm": 0.2,
                "max_abs_delta": 0.1,
                "clients": [],
                "client_training": collected,
            }
            logger.log_round(metrics, 9.0)

            payload, step = logger.run.logged[0]
            self.assertEqual(step, 3)
            self.assertEqual(payload["clients/client_0/train/box_loss"], 1.0)
            self.assertEqual(payload["clients/client_3/train/cls_loss"], 5.0)
            self.assertEqual(len([key for key in payload if key.endswith("train/box_loss")]), 4)


if __name__ == "__main__":
    unittest.main()
