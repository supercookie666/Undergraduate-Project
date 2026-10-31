from .fedavg import aggregate as fedavg


def aggregate(client_states, mu=0.01, **kwargs):
    # FedProx changes the client-side objective:
    # F_k(w) + (mu / 2) * ||w - w_global||^2.
    # Server aggregation remains the same weighted averaging step as FedAvg.
    return fedavg(client_states, **kwargs)
