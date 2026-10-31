from collections import OrderedDict

import torch


def _floating_keys(state):
    return [key for key, value in state.items() if torch.is_tensor(value) and value.is_floating_point()]


def _flatten_state(state, keys):
    return torch.cat([state[key].detach().float().flatten() for key in keys])


def aggregate(
    client_states,
    global_state=None,
    t_weights_state=None,
    client_sizes=None,
    server_epochs=1,
    server_lr=0.001,
    gamma=1.0,
    **_kwargs,
):
    """A lightweight FedAWA-style adaptive weighted average.

    This keeps the framework-level "fedawa" option runnable. It learns client
    aggregation logits from distances between client updates and the current
    global state. The implementation is intentionally generic so it can work
    with YOLOE checkpoints without changing the model code.
    """
    if not client_states:
        raise ValueError("client_states is empty")
    if global_state is None:
        raise ValueError("fedawa requires global_state")

    keys = _floating_keys(global_state)
    if not keys:
        raise ValueError("No floating-point tensors found for FedAWA")

    num_clients = len(client_states)
    device = torch.device("cpu")
    if client_sizes is None:
        client_sizes = [1] * num_clients

    global_vec = _flatten_state(global_state, keys).to(device)
    client_vecs = torch.stack([_flatten_state(state, keys).to(device) for state in client_states])
    client_updates = client_vecs - global_vec.unsqueeze(0)

    if t_weights_state is not None and "t_weights" in t_weights_state:
        logits = t_weights_state["t_weights"].detach().float().clone()
        if logits.numel() != num_clients:
            logits = torch.zeros(num_clients, dtype=torch.float32)
    else:
        priors = torch.tensor(client_sizes, dtype=torch.float32)
        priors = priors / priors.sum()
        logits = torch.log(priors.clamp_min(1e-12))

    logits.requires_grad = True
    optimizer = torch.optim.Adam([logits], lr=server_lr)

    for _epoch in range(server_epochs):
        optimizer.zero_grad()
        probs = torch.softmax(logits, dim=0)
        weighted_update = torch.sum(probs[:, None] * client_updates, dim=0)
        update_norm = torch.norm(weighted_update).clamp_min(1e-12)
        client_norms = torch.norm(client_updates, dim=1).clamp_min(1e-12)
        distances = 1.0 - torch.sum(client_updates * weighted_update.unsqueeze(0), dim=1) / (client_norms * update_norm)
        next_global = global_vec + weighted_update
        global_alignment = 1.0 - torch.dot(global_vec, next_global) / (
            torch.norm(global_vec).clamp_min(1e-12) * torch.norm(next_global).clamp_min(1e-12)
        )
        loss = torch.sum(probs * distances) + gamma * global_alignment
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        probs = torch.softmax(logits, dim=0)
        print(f"[FedAWA] client weights: {[round(float(p), 6) for p in probs]}")

    aggregated = OrderedDict()
    for key, global_value in global_state.items():
        if not torch.is_tensor(global_value) or not global_value.is_floating_point():
            aggregated[key] = global_value.clone() if torch.is_tensor(global_value) else global_value
            continue

        update = torch.zeros_like(global_value, dtype=torch.float32)
        for prob, state in zip(probs, client_states):
            update += float(prob) * (state[key].detach().float() - global_value.detach().float())
        aggregated[key] = (global_value.detach().float() + update).to(dtype=global_value.dtype)

    return aggregated, {"t_weights": logits.detach().cpu()}
