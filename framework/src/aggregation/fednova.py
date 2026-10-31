from collections import OrderedDict

import torch


def aggregate(client_states, global_state=None, client_sizes=None, client_metadata=None, server_lr=1.0, **_kwargs):
    if not client_states:
        raise ValueError("client_states is empty")
    if global_state is None:
        raise ValueError("fednova requires global_state")

    if client_sizes is None:
        client_sizes = [1] * len(client_states)
    if client_metadata is None:
        client_metadata = [{} for _ in client_states]

    total = float(sum(client_sizes))
    weights = [float(size) / total for size in client_sizes]
    tau_eff = [float(meta.get("tau_eff", meta.get("local_steps", 1)) or 1.0) for meta in client_metadata]
    normalized_tau = sum(weight * tau for weight, tau in zip(weights, tau_eff))

    aggregated = OrderedDict()
    for key, global_value in global_state.items():
        if not torch.is_tensor(global_value) or not global_value.is_floating_point():
            aggregated[key] = global_value.clone() if torch.is_tensor(global_value) else global_value
            continue

        update = torch.zeros_like(global_value, dtype=torch.float32)
        for state, weight, tau in zip(client_states, weights, tau_eff):
            if key not in state:
                continue
            tau = max(float(tau), 1e-12)
            update += weight * (state[key].detach().float() - global_value.detach().float()) / tau
        next_value = global_value.detach().float() + float(server_lr) * normalized_tau * update
        aggregated[key] = next_value.to(dtype=global_value.dtype)

    print(f"[FedNova] tau_eff={tau_eff}, normalized_tau={normalized_tau:.6g}, server_lr={server_lr}")
    return aggregated
