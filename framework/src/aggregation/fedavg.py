from collections import OrderedDict

import torch


def aggregate(client_states, client_sizes=None, **_kwargs):
    if not client_states:
        raise ValueError("client_states is empty")

    if client_sizes is None:
        client_sizes = [1] * len(client_states)

    total = float(sum(client_sizes))
    keys = client_states[0].keys()
    aggregated = OrderedDict()

    for key in keys:
        first = client_states[0][key]
        if not torch.is_tensor(first) or not first.is_floating_point():
            aggregated[key] = first.clone() if torch.is_tensor(first) else first
            continue

        value = torch.zeros_like(first, dtype=torch.float32)
        for state, size in zip(client_states, client_sizes):
            value += state[key].detach().float() * (float(size) / total)
        aggregated[key] = value.to(dtype=first.dtype)

    return aggregated
