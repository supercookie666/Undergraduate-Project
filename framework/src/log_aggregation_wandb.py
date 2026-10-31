#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--group", required=True)
    args = parser.parse_args()
    data = json.loads(args.metrics.read_text(encoding="utf-8"))
    try:
        import wandb
        run = wandb.init(
            project=args.project,
            entity=os.environ.get("WANDB_ENTITY") or None,
            group=args.group,
            job_type="aggregation",
            name=f"{args.group}_aggregation_r{data['round']}",
            mode=os.environ.get("WANDB_MODE", "online"),
            config=data,
            reinit=True,
        )
        payload = {
            "fl/round": data["round"],
            "fl/transfer_mb": data["transfer_mb"],
            "fl/num_clients": data["expected_clients"],
        }
        for client in data.get("clients", []):
            cid = client["client_id"]
            payload[f"client_{cid}/upload_mb"] = client["upload_artifact_mb"]
            payload[f"client_{cid}/sample_count"] = client["sample_count"]
            payload[f"client_{cid}/local_steps"] = client["local_steps"]
        wandb.log(payload, step=int(data["round"]))
        wandb.save(str(args.metrics))
        run.finish()
    except Exception as exc:
        print(f"[WARN] Aggregation W&B logging failed: {exc}")


if __name__ == "__main__":
    main()
