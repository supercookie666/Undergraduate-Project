from __future__ import annotations

import argparse
import importlib.util
import sys
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_federated_p1.py"
SPEC = importlib.util.spec_from_file_location("run_federated_p1_wandb_test", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
RUN_FEDERATED = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUN_FEDERATED
SPEC.loader.exec_module(RUN_FEDERATED)


class P1WandbLayoutTest(unittest.TestCase):
    def test_client_wandb_can_be_disabled_without_disabling_server_curves(self) -> None:
        args = argparse.Namespace(
            python=Path("/python"),
            train_script=Path("/train.py"),
            repo_root=Path("/repo"),
            batch=16,
            imgsz=640,
            workers=8,
            seed=1729,
            wandb_project="ovod_p1_acmd_confirm_v1",
            wandb_group="p1_iid_s1729",
            run_id="p1_iid_s1729",
            wandb_mode="online",
            wandb_entity="",
            wandb_required=True,
            client_wandb=False,
            train_extra_json="",
        )
        client = RUN_FEDERATED.ClientData(0, 0, "/data/client_0.yaml", 100)
        command = RUN_FEDERATED.client_command(
            args, client, Path("/global.pt"), Path("/runs"), 1
        )

        self.assertEqual(
            command[command.index("--wandb-project") + 1],
            "ovod_p1_acmd_confirm_v1",
        )
        self.assertEqual(command[command.index("--wandb-mode") + 1], "disabled")
        self.assertIn("--no-wandb-required", command)
        self.assertIn("--no-trainer-wandb", command)
        self.assertNotIn("--wandb-run-id", command)
        self.assertNotIn("--wandb-run-name", command)


if __name__ == "__main__":
    unittest.main()
