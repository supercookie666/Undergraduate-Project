from collections import OrderedDict

import torch

from .fedavg import aggregate as fedavg


def aggregate(client_states, global_state=None, server_momentum=None, lr=1.0, momentum=0.9, **kwargs):
    if global_state is None:
        raise ValueError("fedavgm requires global_state")

    avg_state = fedavg(client_states, **kwargs)
    if server_momentum is None:
        server_momentum = {
            key: torch.zeros_like(value, dtype=torch.float32)
            for key, value in global_state.items()
            if torch.is_tensor(value) and value.is_floating_point()
        }

    next_state = OrderedDict()
    next_momentum = {}

    for key, global_value in global_state.items():
        if not torch.is_tensor(global_value) or not global_value.is_floating_point():
            next_state[key] = avg_state.get(key, global_value)
            continue

        delta = avg_state[key].detach().float() - global_value.detach().float()
        velocity = momentum * server_momentum.get(key, torch.zeros_like(delta)) + delta
        next_momentum[key] = velocity
        next_state[key] = (global_value.detach().float() + lr * velocity).to(dtype=global_value.dtype)

    return next_state, next_momentum
