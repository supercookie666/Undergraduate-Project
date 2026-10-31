from collections import OrderedDict

import torch

from .fedavg import aggregate as fedavg


def is_batchnorm_key(key: str):
    lowered = key.lower()
    parts = lowered.split(".")
    has_bn_module = any(part == "bn" or (part.startswith("bn") and part[2:].isdigit()) or "batchnorm" in part for part in parts)
    return (
        has_bn_module
        or
        ".bn." in lowered
        or ".batchnorm" in lowered
        or lowered.endswith(".running_mean")
        or lowered.endswith(".running_var")
        or lowered.endswith(".num_batches_tracked")
    )


def aggregate(client_states, global_state=None, **kwargs):
    if global_state is None:
        raise ValueError("fedbn requires global_state so BN tensors can remain server/global-side unchanged")

    avg_state = fedavg(client_states, **kwargs)
    aggregated = OrderedDict()
    skipped = 0
    for key, global_value in global_state.items():
        if is_batchnorm_key(key):
            aggregated[key] = global_value.clone() if torch.is_tensor(global_value) else global_value
            skipped += 1
        else:
            aggregated[key] = avg_state.get(key, global_value)
    print(f"[FedBN] Kept {skipped} BatchNorm tensors local/unaggregated.")
    return aggregated
