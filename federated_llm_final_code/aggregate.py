"""
Aggregation rules for federated fine-tuning.

FedAvg:
    Weights each client update by its number of local training samples.

q-FFL-style fairness weighting:
    Upweights clients with higher local training loss, so under-served / low-resource
    nodes have more influence on the global update.
"""
from typing import Dict, List, Tuple
import torch


Weights = Dict[str, torch.Tensor]


def _weighted_average(client_weights: List[Weights], weights: List[float]) -> Weights:
    total = sum(weights)
    if total <= 0:
        raise ValueError("Aggregation weights must sum to a positive value.")
    norm = [w / total for w in weights]

    out = {}
    for key in client_weights[0].keys():
        acc = None
        for cw, a in zip(client_weights, norm):
            term = cw[key].float() * float(a)
            acc = term if acc is None else acc + term
        out[key] = acc
    return out


def fedavg(client_weights: List[Weights], client_sizes: List[int]) -> Weights:
    return _weighted_average(client_weights, [float(s) for s in client_sizes])


def qffl(
    client_weights: List[Weights],
    client_sizes: List[int],
    client_losses: List[float],
    q: float = 2.0,
    eps: float = 1e-6,
) -> Tuple[Weights, List[float]]:
    """
    Lightweight q-FFL-inspired aggregation.

    q=0 becomes close to size-weighted FedAvg.
    Higher q increases the influence of high-loss clients.
    """
    raw = []
    for size, loss in zip(client_sizes, client_losses):
        raw.append(float(size) * float(max(loss, eps)) ** float(q))

    total = sum(raw)
    if total <= 0:
        raw = [1.0 for _ in raw]
        total = sum(raw)

    used = [x / total for x in raw]
    return _weighted_average(client_weights, used), used
