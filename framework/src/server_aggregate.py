#!/usr/bin/env python3
import argparse
import inspect
import json
import os
import sys
from pathlib import Path

import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aggregation import AGGREGATORS
from yoloe.lora import apply_lora, load_lora_state_dict, merge_lora


FL_CLIENT_META_FILENAME = "fl_client_meta.pt"
SCAFFOLD_DELTA_FILENAME = "scaffold_client_control_delta.pt"


def torch_load(path: Path):
    kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = False
    return torch.load(path, **kwargs)


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        if "model" in checkpoint and hasattr(checkpoint["model"], "state_dict"):
            return checkpoint["model"].float().state_dict(), "dict_model"
        if "ema" in checkpoint and hasattr(checkpoint["ema"], "state_dict"):
            return checkpoint["ema"].float().state_dict(), "dict_ema"
        if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            return checkpoint["state_dict"], "dict_state_dict"
        if checkpoint and all(torch.is_tensor(v) for v in checkpoint.values()):
            return checkpoint, "plain_state_dict"

    if hasattr(checkpoint, "state_dict"):
        return checkpoint.float().state_dict(), "model_object"

    raise TypeError("Unsupported checkpoint format. Expected model object, state_dict, or dict containing model/state_dict.")


def write_state_dict_to_checkpoint(template_checkpoint, aggregated_state, checkpoint_kind):
    def load_state_safely(module, state_dict):
        current_state = module.state_dict()
        filtered = {}
        skipped = []
        for key, value in state_dict.items():
            if key not in current_state:
                skipped.append((key, "missing"))
                continue
            current_value = current_state[key]
            if hasattr(current_value, "shape") and hasattr(value, "shape") and current_value.shape != value.shape:
                skipped.append((key, f"shape {tuple(value.shape)} != {tuple(current_value.shape)}"))
                continue
            filtered[key] = value
        if skipped:
            print(f"[WARN] Skipped {len(skipped)} incompatible keys while loading aggregated state.")
            for key, reason in skipped[:10]:
                print(f"       - {key}: {reason}")
            if len(skipped) > 10:
                print(f"       - ... and {len(skipped) - 10} more")
        module.load_state_dict(filtered, strict=False)

    if checkpoint_kind == "dict_model":
        load_state_safely(template_checkpoint["model"], aggregated_state)
        if "ema" in template_checkpoint and hasattr(template_checkpoint["ema"], "load_state_dict"):
            load_state_safely(template_checkpoint["ema"], aggregated_state)
        template_checkpoint["fl_aggregated"] = True
        return template_checkpoint

    if checkpoint_kind == "dict_ema":
        load_state_safely(template_checkpoint["ema"], aggregated_state)
        template_checkpoint["fl_aggregated"] = True
        return template_checkpoint

    if checkpoint_kind == "dict_state_dict":
        template_checkpoint["state_dict"] = aggregated_state
        template_checkpoint["fl_aggregated"] = True
        return template_checkpoint

    if checkpoint_kind == "plain_state_dict":
        return aggregated_state

    if checkpoint_kind == "model_object":
        load_state_safely(template_checkpoint, aggregated_state)
        return template_checkpoint

    raise ValueError(f"Unknown checkpoint kind: {checkpoint_kind}")


def checkpoint_state_incompatibilities(template_checkpoint, aggregated_state, checkpoint_kind):
    if checkpoint_kind == "dict_model":
        current_state = template_checkpoint["model"].state_dict()
    elif checkpoint_kind == "dict_ema":
        current_state = template_checkpoint["ema"].state_dict()
    elif checkpoint_kind == "dict_state_dict":
        current_state = template_checkpoint.get("state_dict", {})
    elif checkpoint_kind == "plain_state_dict":
        current_state = template_checkpoint
    elif checkpoint_kind == "model_object":
        current_state = template_checkpoint.state_dict()
    else:
        return []

    skipped = []
    for key, value in aggregated_state.items():
        if key not in current_state:
            skipped.append((key, "missing"))
            continue
        current_value = current_state[key]
        if hasattr(current_value, "shape") and hasattr(value, "shape") and current_value.shape != value.shape:
            skipped.append((key, f"shape {tuple(value.shape)} != {tuple(current_value.shape)}"))
    return skipped


def is_batchnorm_key(key: str):
    lowered = key.lower()
    return (
        ".bn." in lowered
        or ".batchnorm" in lowered
        or lowered.endswith(".running_mean")
        or lowered.endswith(".running_var")
        or lowered.endswith(".num_batches_tracked")
    )


def compute_d_bn(client_state, global_state, gamma=1.0):
    keys = [key for key in client_state if "running_mean" in key and key in global_state]
    if not keys:
        return 0.0
    total = 0.0
    weight_total = 0.0
    count = len(keys)
    for index, key in enumerate(keys):
        client_value = client_state[key]
        global_value = global_state[key]
        if not torch.is_tensor(client_value) or not torch.is_tensor(global_value):
            continue
        if tuple(client_value.shape) != tuple(global_value.shape):
            continue
        weight = torch.exp(torch.tensor(-float(gamma) * index / max(count, 1))).item()
        total += weight * torch.norm(client_value.detach().float() - global_value.detach().float(), p=2).item()
        weight_total += weight
    if weight_total <= 0:
        return 0.0
    return float(total / weight_total)


def save_dbn_records(output_dir: Path, round_num: int, records, dbn_list, algorithm: str):
    path = output_dir / f"dbn_r{round_num}.json"
    payload = {
        "round": int(round_num),
        "algorithm": algorithm,
        "clients": {},
    }
    for record, value in zip(records, dbn_list):
        cid = int(record["client_id"])
        payload["clients"][f"c{cid}"] = float(value)
        payload["clients"][f"client_{cid}"] = float(value)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    print(f"Saved d_BN records for DDPT: {path}")
    print(f"d_BN list: {[round(float(x), 6) for x in dbn_list]}")
    return path


def find_client_records(input_dir: Path, round_num: int, expected_clients: int, update_mode: str, checkpoint_policy: str):
    records = []
    for client_id in range(1, expected_clients + 1):
        base = input_dir / f"r{round_num}_c{client_id}" / "weights"
        meta_path = base / FL_CLIENT_META_FILENAME
        if update_mode == "lora":
            adapter = base / "lora_adapter.pt"
            if adapter.exists():
                records.append({"client_id": client_id, "checkpoint": adapter, "meta_path": meta_path, "weights_dir": base})
                continue
            raise FileNotFoundError(f"No lora_adapter.pt found for client {client_id}: {base}")

        best = base / "best.pt"
        last = base / "last.pt"
        checkpoint_policy = (checkpoint_policy or "last").lower()
        if checkpoint_policy == "last" and last.exists():
            checkpoint = last
        elif checkpoint_policy == "last" and best.exists():
            checkpoint = best
        elif checkpoint_policy == "best" and best.exists():
            checkpoint = best
        elif checkpoint_policy == "best" and last.exists():
            checkpoint = last
        else:
            raise FileNotFoundError(f"No best.pt or last.pt found for client {client_id}: {base}")
        records.append({"client_id": client_id, "checkpoint": checkpoint, "meta_path": meta_path, "weights_dir": base})
    return records


def parse_args():
    parser = argparse.ArgumentParser(description="Aggregate YOLOE client checkpoints.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    parser.add_argument("--template-checkpoint", type=Path, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--expected-clients", type=int, required=True)
    parser.add_argument("--algorithm", choices=AGGREGATORS.keys(), default="fedavg")
    parser.add_argument("--update-mode", choices=["full", "lora"], default="full")
    parser.add_argument("--checkpoint-policy", choices=["last", "best"], default="last")
    parser.add_argument("--client-weight-mode", choices=["examples", "uniform"], default="examples")
    return parser.parse_args()


def canonical_algorithm(name: str):
    aliases = {
        "avg": "fedavg",
        "avgm": "fedavgm",
        "prox": "fedprox",
        "proxy": "fedprox",
        "awa": "fedawa",
        "nova": "fednova",
        "hla": "fedhla",
        "yoga": "fedhla",
        "fedyoga": "fedhla",
    }
    return aliases.get(name, name)


def load_client_metadata(record):
    path = record["meta_path"]
    if not path.exists():
        return {"client_id": record["client_id"], "sample_count": 1, "local_steps": 1, "tau_eff": 1.0}
    meta = torch_load(path)
    if not isinstance(meta, dict):
        raise TypeError(f"Client metadata is not a dict: {path}")
    meta.setdefault("client_id", record["client_id"])
    meta.setdefault("sample_count", 1)
    meta.setdefault("local_steps", 1)
    meta.setdefault("tau_eff", float(meta.get("local_steps", 1)))
    return meta


def client_sizes_from_metadata(metadata, mode):
    if mode == "uniform":
        return [1] * len(metadata)
    sizes = [int(meta.get("sample_count", 0) or 0) for meta in metadata]
    if any(size <= 0 for size in sizes):
        print("[WARN] Missing/non-positive sample_count in metadata; falling back to uniform client weights.")
        return [1] * len(metadata)
    return sizes


def extract_lora_adapter(adapter_checkpoint):
    if not isinstance(adapter_checkpoint, dict):
        raise TypeError("LoRA adapter checkpoint must be a dict")
    if adapter_checkpoint.get("format") != "yoloe_lora_adapter":
        raise ValueError(f"Unsupported LoRA adapter format: {adapter_checkpoint.get('format')}")
    state = adapter_checkpoint.get("state_dict")
    modules = adapter_checkpoint.get("modules")
    if not isinstance(state, dict) or not state:
        raise ValueError("LoRA adapter checkpoint has no state_dict")
    if not isinstance(modules, list) or not modules:
        raise ValueError("LoRA adapter checkpoint has no module metadata")
    return state, adapter_checkpoint


def zero_like_state(state):
    return {
        key: torch.zeros_like(value, dtype=value.dtype) if torch.is_tensor(value) else value
        for key, value in state.items()
    }


def average_control_deltas(delta_states, weights):
    if not delta_states:
        return {}
    total = float(sum(weights))
    keys = delta_states[0].keys()
    averaged = {}
    for key in keys:
        first = delta_states[0][key]
        if not torch.is_tensor(first):
            continue
        value = torch.zeros_like(first, dtype=torch.float32)
        for state, weight in zip(delta_states, weights):
            value += state[key].detach().float() * (float(weight) / total)
        averaged[key] = value
    return averaged


def load_state_payload(path: Path):
    payload = torch_load(path)
    if isinstance(payload, dict) and "state_dict" in payload:
        return payload["state_dict"]
    if isinstance(payload, dict):
        return payload
    raise TypeError(f"State payload is not a dict: {path}")


def update_scaffold_controls(args, records, metadata, client_sizes):
    control_dir = args.output_file.parent / "scaffold_client_controls"
    control_dir.mkdir(parents=True, exist_ok=True)
    server_control_path = args.output_file.parent / "scaffold_server_control.pt"
    server_payload = load_state_payload(server_control_path) if server_control_path.exists() else {}

    delta_states = []
    for record in records:
        delta_path = record["weights_dir"] / SCAFFOLD_DELTA_FILENAME
        if not delta_path.exists():
            raise FileNotFoundError(f"SCAFFOLD client control delta missing: {delta_path}")
        delta = load_state_payload(delta_path)
        delta_states.append(delta)

        client_control_path = control_dir / f"client_{record['client_id']}.pt"
        old_control = load_state_payload(client_control_path) if client_control_path.exists() else {}
        next_control = {}
        for key, delta_value in delta.items():
            old_value = old_control.get(key, torch.zeros_like(delta_value))
            next_control[key] = old_value.detach().float() + delta_value.detach().float()
        torch.save({"state_dict": next_control, "client_id": record["client_id"]}, client_control_path)

    avg_delta = average_control_deltas(delta_states, client_sizes)
    participation = len(records) / max(float(os.environ.get("CLIENT_NUM", len(records))), 1.0)
    next_server = {}
    for key, delta_value in avg_delta.items():
        old_value = server_payload.get(key, torch.zeros_like(delta_value))
        next_server[key] = old_value.detach().float() + participation * delta_value.detach().float()
    torch.save({"state_dict": next_server}, server_control_path)
    print(f"Updated SCAFFOLD controls: server_tensors={len(next_server)}, clients={len(records)}")


def checkpoint_modules_for_lora(template_checkpoint, checkpoint_kind):
    if checkpoint_kind == "dict_model":
        modules = [("model", template_checkpoint["model"])]
        if "ema" in template_checkpoint and hasattr(template_checkpoint["ema"], "state_dict"):
            modules.append(("ema", template_checkpoint["ema"]))
        return modules
    if checkpoint_kind == "dict_ema":
        return [("ema", template_checkpoint["ema"])]
    if checkpoint_kind == "model_object":
        return [("model", template_checkpoint)]
    raise ValueError(f"LoRA merge requires a model-object checkpoint, got {checkpoint_kind}")


def write_lora_to_checkpoint(template_checkpoint, checkpoint_kind, adapter_state, adapter_meta):
    module_names = [module["name"] for module in adapter_meta["modules"]]
    rank = int(adapter_meta["rank"])
    alpha = float(adapter_meta["alpha"])
    dropout = float(adapter_meta.get("dropout", 0.0))
    target_modules = adapter_meta.get("target_modules", "")

    for label, module in checkpoint_modules_for_lora(template_checkpoint, checkpoint_kind):
        adapted = apply_lora(
            module,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            target_modules=target_modules,
            target_names=module_names,
        )
        if set(adapted) != set(module_names):
            missing = sorted(set(module_names) - set(adapted))
            extra = sorted(set(adapted) - set(module_names))
            raise RuntimeError(f"LoRA module mismatch for {label}. missing={missing[:5]} extra={extra[:5]}")
        loaded = load_lora_state_dict(module, adapter_state)
        merged = merge_lora(module)
        print(f"Merged LoRA into {label}: loaded_tensors={loaded}, modules={len(merged)}")

    if isinstance(template_checkpoint, dict):
        template_checkpoint["fl_aggregated"] = True
        template_checkpoint["fl_update_mode"] = "lora"
        template_checkpoint["fl_lora"] = {
            "rank": rank,
            "alpha": alpha,
            "dropout": dropout,
            "num_modules": len(module_names),
            "num_tensors": len(adapter_state),
            "num_parameters": sum(value.numel() for value in adapter_state.values() if torch.is_tensor(value)),
        }
    return template_checkpoint


def write_lora_to_existing_lora_checkpoint(template_checkpoint, checkpoint_kind, adapter_state, adapter_meta):
    for label, module in checkpoint_modules_for_lora(template_checkpoint, checkpoint_kind):
        loaded = load_lora_state_dict(module, adapter_state)
        merged = merge_lora(module)
        print(f"Merged averaged LoRA into existing-LoRA {label}: loaded_tensors={loaded}, modules={len(merged)}")

    if isinstance(template_checkpoint, dict):
        template_checkpoint["fl_aggregated"] = True
        template_checkpoint["fl_update_mode"] = "lora"
        template_checkpoint["fl_lora"] = {
            "rank": int(adapter_meta["rank"]),
            "alpha": float(adapter_meta["alpha"]),
            "dropout": float(adapter_meta.get("dropout", 0.0)),
            "num_modules": len(adapter_meta["modules"]),
            "num_tensors": len(adapter_state),
            "num_parameters": sum(value.numel() for value in adapter_state.values() if torch.is_tensor(value)),
            "template_source": "client_checkpoint_shape_fallback",
        }
    return template_checkpoint


def lora_template_fallback_checkpoint(client_records, client_metadata):
    for record, meta in zip(client_records, client_metadata):
        candidate = meta.get("selected_checkpoint")
        if candidate and Path(candidate).exists():
            return Path(candidate)
        weights_dir = record.get("weights_dir")
        if weights_dir:
            for name in ("last.pt", "best.pt"):
                candidate = Path(weights_dir) / name
                if candidate.exists():
                    return candidate
    raise FileNotFoundError("No client checkpoint available for LoRA template fallback")


def main():
    args = parse_args()
    algorithm = canonical_algorithm(args.algorithm)

    print("============================================================")
    print("YOLOE Federated Aggregation")
    print(f"Input dir:          {args.input_dir}")
    print(f"Output file:        {args.output_file}")
    print(f"Template ckpt:      {args.template_checkpoint}")
    print(f"Round:              {args.round}")
    print(f"Expected clients:   {args.expected_clients}")
    print(f"Algorithm:          {algorithm}")
    print(f"Update mode:        {args.update_mode}")
    print(f"Checkpoint policy:  {args.checkpoint_policy}")
    print(f"Client weight mode: {args.client_weight_mode}")
    print("============================================================")

    client_records = find_client_records(
        args.input_dir,
        args.round,
        args.expected_clients,
        args.update_mode,
        args.checkpoint_policy,
    )
    client_metadata = [load_client_metadata(record) for record in client_records]
    client_sizes = client_sizes_from_metadata(client_metadata, args.client_weight_mode)
    print("Client checkpoints:")
    transfer_bytes = 0
    for record, meta, size in zip(client_records, client_metadata, client_sizes):
        artifact_bytes = int(meta.get("upload_artifact_bytes", 0) or 0)
        if artifact_bytes <= 0 and Path(record["checkpoint"]).exists():
            artifact_bytes = Path(record["checkpoint"]).stat().st_size
        transfer_bytes += artifact_bytes
        print(
            f"  - c{record['client_id']}: {record['checkpoint']} "
            f"size={size} steps={meta.get('local_steps')} upload_bytes={artifact_bytes}"
        )
    transfer_mb = transfer_bytes / (1024.0 * 1024.0)
    print(f"Round transfer size: {transfer_bytes} bytes ({transfer_mb:.4f} MB)")

    template_checkpoint = torch_load(args.template_checkpoint)
    global_state, checkpoint_kind = extract_state_dict(template_checkpoint)
    print(f"Template checkpoint kind: {checkpoint_kind}")
    print(f"Parameter tensors: {len(global_state)}")

    client_states = []
    adapter_meta = None
    if args.update_mode == "lora":
        for record in client_records:
            path = record["checkpoint"]
            ckpt = torch_load(path)
            state, meta = extract_lora_adapter(ckpt)
            print(f"Loaded {path} as lora_adapter, tensors={len(state)}, params={ckpt.get('num_parameters', 'N/A')}")
            if adapter_meta is None:
                adapter_meta = meta
            elif [m["name"] for m in adapter_meta["modules"]] != [m["name"] for m in meta["modules"]]:
                raise RuntimeError(f"LoRA module list mismatch in {path}")
            client_states.append(state)
    else:
        for record in client_records:
            path = record["checkpoint"]
            ckpt = torch_load(path)
            state, kind = extract_state_dict(ckpt)
            print(f"Loaded {path} as {kind}, tensors={len(state)}")
            client_states.append(state)

    agg_kwargs = {
        "client_sizes": client_sizes,
        "client_metadata": client_metadata,
    }

    dbn_list = None
    if args.update_mode == "full" and int(os.environ.get("SAVE_DBN_RECORDS", "1")):
        dbn_gamma = float(os.environ.get("SERVER_DBN_GAMMA", "1.0"))
        dbn_list = [compute_d_bn(state, global_state, gamma=dbn_gamma) for state in client_states]
        save_dbn_records(args.output_file.parent, args.round, client_records, dbn_list, algorithm)

    if algorithm == "fedavgm":
        momentum_path = args.output_file.parent / "fedavgm_momentum.pt"
        server_momentum = torch_load(momentum_path) if momentum_path.exists() else None
        agg_kwargs.update(
            {
                "global_state": zero_like_state(client_states[0]) if args.update_mode == "lora" else global_state,
                "server_momentum": server_momentum,
                "lr": float(os.environ.get("SERVER_FEDAVGM_LR", "1.0")),
                "momentum": float(os.environ.get("SERVER_FEDAVGM_MOMENTUM", "0.9")),
            }
        )

    if algorithm == "fedawa":
        state_path = args.output_file.parent / "fedawa_state.pt"
        t_weights_state = torch_load(state_path) if state_path.exists() else None
        agg_kwargs.update(
            {
                "global_state": zero_like_state(client_states[0]) if args.update_mode == "lora" else global_state,
                "t_weights_state": t_weights_state,
                "server_epochs": int(os.environ.get("SERVER_FEDAWA_SERVER_EPOCHS", "1")),
                "server_lr": float(os.environ.get("SERVER_FEDAWA_SERVER_LR", "0.001")),
                "gamma": float(os.environ.get("SERVER_FEDAWA_GAMMA", "1.0")),
            }
        )

    if algorithm == "fedhla":
        state_path = args.output_file.parent / "fedhla_state.pt"
        fedhla_state = torch_load(state_path) if state_path.exists() else None
        ratios = [
            float(value.strip())
            for value in os.environ.get("FEDHLA_STRUCT_RATIOS", os.environ.get("FEDYOGA_STRUCT_RATIOS", "0.5,0.3,0.2")).split(",")
            if value.strip()
        ]
        agg_kwargs.update(
            {
                "global_state": zero_like_state(client_states[0]) if args.update_mode == "lora" else global_state,
                "fedhla_state": fedhla_state,
                "server_epochs": int(os.environ.get("SERVER_FEDHLA_SERVER_EPOCHS", os.environ.get("SERVER_FEDYOGA_SERVER_EPOCHS", "1"))),
                "server_lr": float(os.environ.get("SERVER_FEDHLA_SERVER_LR", os.environ.get("SERVER_FEDYOGA_SERVER_LR", "0.001"))),
                "gamma": float(os.environ.get("SERVER_FEDHLA_GAMMA", os.environ.get("SERVER_FEDYOGA_GAMMA", "1.0"))),
                "group_mode": os.environ.get("FEDHLA_GROUP_MODE", os.environ.get("FEDYOGA_GROUP_MODE", "struct")),
                "struct_ratios": ratios,
                "layer_group_size": int(os.environ.get("SERVER_FEDHLA_LAYER_GROUP_SIZE", os.environ.get("SERVER_FEDYOGA_LAYER_GROUP_SIZE", "1"))),
                "dbn_list": dbn_list,
                "da_lambda": float(os.environ.get("SERVER_DA_LAMBDA") or "0.0"),
            }
        )

    if algorithm == "fedprox":
        agg_kwargs["mu"] = float(os.environ.get("SERVER_FEDPROX_MU", "0.01"))
        print(f"FedProx mu={agg_kwargs['mu']} (client objective uses proximal term; server aggregation is FedAvg)")

    if algorithm == "fednova":
        agg_kwargs.update(
            {
                "global_state": zero_like_state(client_states[0]) if args.update_mode == "lora" else global_state,
                "server_lr": float(os.environ.get("SERVER_FEDNOVA_LR", "1.0")),
            }
        )

    if algorithm == "fedbn":
        agg_kwargs["global_state"] = global_state

    if algorithm == "scaffold":
        agg_kwargs["global_state"] = zero_like_state(client_states[0]) if args.update_mode == "lora" else global_state

    aggregator = AGGREGATORS[algorithm]
    aggregated = aggregator(client_states, **agg_kwargs)

    if algorithm == "fedavgm":
        aggregated, server_momentum = aggregated
        momentum_path = args.output_file.parent / "fedavgm_momentum.pt"
        torch.save(server_momentum, momentum_path)
        print(f"Saved FedAvgM momentum: {momentum_path}")

    if algorithm == "fedawa":
        aggregated, t_weights_state = aggregated
        state_path = args.output_file.parent / "fedawa_state.pt"
        torch.save(t_weights_state, state_path)
        print(f"Saved FedAWA state: {state_path}")

    if algorithm == "fedhla":
        aggregated, fedhla_state = aggregated
        state_path = args.output_file.parent / "fedhla_state.pt"
        torch.save(fedhla_state, state_path)
        print(f"Saved FedHLA state: {state_path}")

    if algorithm == "scaffold":
        update_scaffold_controls(args, client_records, client_metadata, client_sizes)

    if args.update_mode == "lora":
        try:
            output_checkpoint = write_lora_to_checkpoint(template_checkpoint, checkpoint_kind, aggregated, adapter_meta)
        except ValueError as exc:
            if "LoRA tensor shape mismatch" not in str(exc):
                raise
            fallback_path = lora_template_fallback_checkpoint(client_records, client_metadata)
            print(
                "[WARN] Template checkpoint is not shape-compatible with client LoRA adapter. "
                f"Falling back to client checkpoint template: {fallback_path}"
            )
            fallback_checkpoint = torch_load(fallback_path)
            _fallback_state, fallback_kind = extract_state_dict(fallback_checkpoint)
            output_checkpoint = write_lora_to_existing_lora_checkpoint(
                fallback_checkpoint,
                fallback_kind,
                aggregated,
                adapter_meta,
            )
    else:
        shape_issues = checkpoint_state_incompatibilities(template_checkpoint, aggregated, checkpoint_kind)
        if shape_issues and int(os.environ.get("FULL_CHECKPOINT_SHAPE_FALLBACK", "1")):
            fallback_path = lora_template_fallback_checkpoint(client_records, client_metadata)
            print(
                "[WARN] Template checkpoint is not shape-compatible with aggregated full-model state. "
                f"Falling back to client checkpoint template: {fallback_path}"
            )
            print(f"[WARN] Original template incompatibilities: {len(shape_issues)}")
            for key, reason in shape_issues[:10]:
                print(f"       - {key}: {reason}")
            template_checkpoint = torch_load(fallback_path)
            _fallback_state, checkpoint_kind = extract_state_dict(template_checkpoint)
        output_checkpoint = write_state_dict_to_checkpoint(template_checkpoint, aggregated, checkpoint_kind)
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output_checkpoint, args.output_file)
    round_metrics = {
        "round": int(args.round),
        "algorithm": algorithm,
        "update_mode": args.update_mode,
        "expected_clients": int(args.expected_clients),
        "client_weight_mode": args.client_weight_mode,
        "transfer_bytes": int(transfer_bytes),
        "transfer_mb": float(transfer_mb),
        "client_sizes": [int(x) for x in client_sizes],
        "clients": [
            {
                "client_id": int(record["client_id"]),
                "checkpoint": str(record["checkpoint"]),
                "sample_count": int(meta.get("sample_count", 0) or 0),
                "local_steps": int(meta.get("local_steps", 0) or 0),
                "upload_artifact_bytes": int(meta.get("upload_artifact_bytes", 0) or 0),
                "upload_artifact_mb": float(meta.get("upload_artifact_mb", 0.0) or 0.0),
            }
            for record, meta in zip(client_records, client_metadata)
        ],
    }
    metrics_path = args.output_file.parent / f"round_{args.round}_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(round_metrics, handle, indent=2, sort_keys=True)
    print(f"Saved round metrics: {metrics_path}")
    print(f"Saved aggregated checkpoint: {args.output_file}")


if __name__ == "__main__":
    main()
