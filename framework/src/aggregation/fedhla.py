from __future__ import annotations

from collections import OrderedDict

import torch


def _common_client_keys(client_states):
    keys = []
    first = client_states[0]
    for key, value in first.items():
        if not torch.is_tensor(value):
            continue
        if not value.is_floating_point():
            continue
        shape = tuple(value.shape)
        if all(key in state and torch.is_tensor(state[key]) and tuple(state[key].shape) == shape for state in client_states[1:]):
            keys.append(key)
    return keys


def _global_compatible_keys(keys, client_states, global_state):
    if global_state is None:
        return []
    result = []
    for key in keys:
        if key not in global_state or not torch.is_tensor(global_state[key]):
            continue
        if not global_state[key].is_floating_point():
            continue
        if tuple(global_state[key].shape) == tuple(client_states[0][key].shape):
            result.append(key)
    return result


def _build_groups(keys, mode="struct", layer_group_size=1, struct_ratios=None):
    if not keys:
        return []
    if mode == "struct":
        ratios = struct_ratios or [0.5, 0.3, 0.2]
        total = sum(ratios)
        ratios = [value / total for value in ratios]
        cumsum = []
        acc = 0.0
        for value in ratios:
            acc += value
            cumsum.append(acc)
        groups = [[] for _ in ratios]
        for index, key in enumerate(keys):
            rel = (index + 1) / len(keys)
            group_idx = next(i for i, boundary in enumerate(cumsum) if rel <= boundary + 1e-9)
            groups[group_idx].append(key)
        return [group for group in groups if group]

    size = max(1, int(layer_group_size))
    return [keys[index : index + size] for index in range(0, len(keys), size)]


def _flatten_state(state, keys, device):
    parts = [state[key].detach().float().flatten().to(device) for key in keys]
    if not parts:
        return torch.empty(0, dtype=torch.float32, device=device)
    return torch.cat(parts)


def _cos_distance(a, b):
    denom = torch.norm(a).clamp_min(1e-12) * torch.norm(b).clamp_min(1e-12)
    return 1.0 - torch.dot(a, b) / denom


def _da_loss(probs, dbn_list, da_lambda):
    if not dbn_list:
        return probs.new_zeros(())
    n = min(len(dbn_list), probs.numel())
    if n <= 0:
        return probs.new_zeros(())
    dbn = torch.tensor(dbn_list[:n], dtype=probs.dtype, device=probs.device)
    return float(da_lambda) * torch.sum(probs[:n] * dbn)


def aggregate(
    client_states,
    global_state=None,
    fedhla_state=None,
    client_sizes=None,
    server_epochs=1,
    server_lr=0.001,
    gamma=1.0,
    group_mode="struct",
    struct_ratios=None,
    layer_group_size=1,
    dbn_list=None,
    da_lambda=0.0,
    **_kwargs,
):
    """FedHLA/FedYOGA-style hierarchical group-wise aggregation.

    This is adapted from the mentor FedYOGA repo for the YOLOE framework.  The
    returned checkpoint keeps client-side tensor shapes, so a car-only YOLOE
    prompt head can be aggregated and later saved with a compatible template.
    """
    if not client_states:
        raise ValueError("client_states is empty")
    if global_state is None:
        raise ValueError("fedhla requires global_state")

    num_clients = len(client_states)
    if client_sizes is None:
        client_sizes = [1] * num_clients

    agg_keys = sorted(_common_client_keys(client_states))
    opt_keys = set(_global_compatible_keys(agg_keys, client_states, global_state))
    if not agg_keys:
        raise ValueError("No common floating-point client tensors found for FedHLA")
    if not opt_keys:
        print("[FedHLA] WARNING: no global-compatible tensors for optimisation; using prior group weights.")

    groups = _build_groups(
        agg_keys,
        mode=(group_mode or "struct").lower(),
        layer_group_size=layer_group_size,
        struct_ratios=struct_ratios,
    )
    num_groups = len(groups)
    device = torch.device("cpu")

    if fedhla_state is not None and "logits" in fedhla_state:
        logits = fedhla_state["logits"].detach().float().clone()
        if tuple(logits.shape) != (num_groups, num_clients):
            print(f"[FedHLA] WARNING: state shape {tuple(logits.shape)} != {(num_groups, num_clients)}; reinitializing")
            logits = None
    else:
        logits = None
    if logits is None:
        priors = torch.tensor(client_sizes, dtype=torch.float32)
        priors = priors / priors.sum().clamp_min(1e-12)
        logits = torch.log(priors.clamp_min(1e-12)).repeat(num_groups, 1)

    logits = logits.to(device)
    logits.requires_grad = True
    optimizer = torch.optim.Adam([logits], lr=float(server_lr), betas=(0.5, 0.999))

    print(
        f"[FedHLA] clients={num_clients} groups={num_groups} "
        f"mode={group_mode} epochs={server_epochs} lr={server_lr} gamma={gamma}"
    )

    for epoch in range(int(server_epochs)):
        optimizer.zero_grad()
        total_reg = logits.new_zeros(())
        total_sim = logits.new_zeros(())
        total_da = logits.new_zeros(())

        for group_idx, group_keys in enumerate(groups):
            train_keys = [key for key in group_keys if key in opt_keys]
            if not train_keys:
                continue

            probs = torch.softmax(logits[group_idx], dim=0)
            global_vec = _flatten_state(global_state, train_keys, device)
            client_vecs = torch.stack([_flatten_state(state, train_keys, device) for state in client_states])
            updates = client_vecs - global_vec.unsqueeze(0)
            weighted_update = torch.sum(probs[:, None] * updates, dim=0)

            reg_terms = torch.stack([_cos_distance(global_vec, client_vecs[i]) for i in range(num_clients)])
            total_reg = total_reg + torch.sum(probs * reg_terms)

            sim_terms = torch.norm(updates - weighted_update.unsqueeze(0), p=2, dim=1)
            total_sim = total_sim + torch.sum(probs * sim_terms)

            if dbn_list is not None and float(da_lambda) > 0:
                total_da = total_da + _da_loss(probs, dbn_list, da_lambda)

        loss = total_reg + total_sim + total_da
        if torch.isnan(loss) or torch.isinf(loss):
            print("[FedHLA] WARNING: loss is NaN/Inf; stopping optimisation and using current logits.")
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_([logits], max_norm=10.0)
        optimizer.step()
        if epoch == 0 or epoch + 1 == int(server_epochs):
            print(
                f"[FedHLA] epoch={epoch + 1}/{server_epochs} "
                f"loss={float(loss):.6f} reg={float(total_reg):.6f} "
                f"sim={float(total_sim):.6f} da={float(total_da):.6f}"
            )

    with torch.no_grad():
        probs_by_group = torch.softmax(logits, dim=1)
        if float(gamma) != 1.0:
            probs_by_group = torch.softmax(torch.log(probs_by_group.clamp_min(1e-12)) * float(gamma), dim=1)

    aggregated = OrderedDict()
    key_to_group = {}
    for group_idx, group_keys in enumerate(groups):
        for key in group_keys:
            key_to_group[key] = group_idx

    for key, first in client_states[0].items():
        if not torch.is_tensor(first) or not first.is_floating_point() or key not in key_to_group:
            aggregated[key] = first.clone() if torch.is_tensor(first) else first
            continue
        probs = probs_by_group[key_to_group[key]]
        value = torch.zeros_like(first, dtype=torch.float32)
        for prob, state in zip(probs, client_states):
            value += float(prob) * state[key].detach().float()
        aggregated[key] = value.to(dtype=first.dtype)

    for group_idx in {0, len(groups) // 2, len(groups) - 1}:
        if 0 <= group_idx < len(groups):
            probs = [round(float(p), 6) for p in probs_by_group[group_idx]]
            print(f"[FedHLA] group={group_idx} keys={len(groups[group_idx])} weights={probs}")

    state = {
        "logits": logits.detach().cpu(),
        "probs": probs_by_group.detach().cpu(),
        "num_groups": num_groups,
        "num_clients": num_clients,
        "group_mode": group_mode,
        "struct_ratios": struct_ratios,
        "layer_group_size": layer_group_size,
    }
    return aggregated, state
