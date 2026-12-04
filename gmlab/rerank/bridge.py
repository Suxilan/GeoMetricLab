"""Domain-independent auxiliary retrieval by score or feature propagation."""

import math

import torch
from torch.nn import functional as F


def bridge_retrieval(
    queries,
    gallery,
    aux_query,
    aux_gallery,
    *,
    mode="score",
    top_k=10,
    temperature=0.1,
    alpha=0.5,
    metric="cosine",
):
    """Fuse direct retrieval through an aligned auxiliary pool [A,D].

    query/aux_gallery define Q->A affinity, aux_query/gallery define A->G.
    Each role may use a different stream, but paired feature dimensions must
    match. Return score matrix [Q,G] for score mode, or (queries [Q,D], gallery)
    for feature mode. Larger scores are better, including negative L2 distances.
    This opt-in dense baseline stores auxiliary/gallery and query/gallery scores;
    it makes no bounded-memory claim for large galleries. No GT is consulted.
    """
    if mode not in {"score", "feature"} or metric not in {"cosine", "l2"}:
        raise ValueError("Unknown bridge mode or metric")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("bridge top_k must be positive")
    if not math.isfinite(temperature) or temperature <= 0 or not 0 <= alpha <= 1:
        raise ValueError("bridge requires temperature > 0 and alpha in [0,1]")
    tensors = [
        torch.as_tensor(value).detach().float()
        for value in (queries, gallery, aux_query, aux_gallery)
    ]
    q, g, aq, ak = tensors
    if (
        any(
            value.ndim != 2 or not value.shape[1] or not torch.isfinite(value).all()
            for value in tensors
        )
        or len({value.device for value in tensors}) != 1
        or not len(aq)
        or len(aq) != len(ak)
        or q.shape[1] != ak.shape[1]
        or aq.shape[1] != g.shape[1]
        or q.shape[1] != g.shape[1]
    ):
        raise ValueError(
            "Bridge requires finite compatible descriptors and aligned auxiliary rows"
        )
    if metric == "cosine":
        q, g, aq, ak = [F.normalize(value, dim=-1) for value in tensors]
    if alpha == 0:
        if mode == "feature":
            return q, g
        return q @ g.T if metric == "cosine" else -torch.cdist(q, g)
    affinity = q @ ak.T if metric == "cosine" else -torch.cdist(q, ak)
    values, positions = affinity.topk(min(top_k, len(aq)), dim=1)
    weights = (values / temperature).softmax(dim=1)
    if mode == "feature":
        propagated = (weights[:, :, None] * aq[positions]).sum(dim=1)
        fused = (1 - alpha) * q + alpha * propagated
        return (F.normalize(fused, dim=-1) if metric == "cosine" else fused), g
    direct = q @ g.T if metric == "cosine" else -torch.cdist(q, g)
    onward = aq @ g.T if metric == "cosine" else -torch.cdist(aq, g)
    propagation = torch.zeros_like(affinity).scatter(1, positions, weights)
    return (1 - alpha) * direct + alpha * (propagation @ onward)
