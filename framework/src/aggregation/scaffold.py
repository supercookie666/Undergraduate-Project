from .fedavg import aggregate as fedavg


def aggregate(client_states, **kwargs):
    # SCAFFOLD corrects client drift through client/server control variates.
    # The model aggregation itself is the average of corrected local models.
    return fedavg(client_states, **kwargs)
