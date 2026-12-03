"""Shared static GT resolution for binary and continuous metric objectives."""

import torch

from ..utils.distributed import check_rank_consistency
from .candidates import bind_relations, apply_candidate_policy


def bind_relation_resolver(resolvers, resolver):
    """Register an authoritative source without replacing another GT."""
    if resolver.key is None:
        raise ValueError("A bound relation resolver requires a source key")
    if resolver.key in resolvers:
        raise ValueError(f"Duplicate relation source: {resolver.key}")
    resolvers[resolver.key] = resolver


def resolve_relation_gt(batch, source, resolvers, collectives):
    """Resolve all candidate rows once, preserving known neutral annotations."""
    if source is None:
        return batch
    error, signature = None, None
    try:
        resolver = resolvers[source]
        scores, known, positive, negative = resolver.resolve(
            batch.scene_ids, batch.sample_ids
        )
        signature = resolver.provenance
        if (
            (batch.known & ~known).any()
            or (batch.positive & ~positive).any()
            or (batch.negative & ~negative).any()
        ):
            raise ValueError("Full GT query contradicts observed batch supervision")
        if batch.scores is not None and not torch.allclose(
            scores[batch.known], batch.scores[batch.known], rtol=1e-5, atol=1e-6
        ):
            raise ValueError("Full GT query contradicts observed continuous scores")
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        error = f"ValueError: Cannot resolve relation source {source!r}: {exc}"
    check_rank_consistency(error, signature, enabled=collectives.active)
    return batch._replace(
        positive=positive,
        negative=negative,
        known=known,
        scores=scores if batch.scores is not None else None,
    )


def prepare_relation_candidates(
    query,
    relations,
    pair_weights,
    collectives,
    resolvers,
    *,
    key=None,
    scores=None,
    modalities=None,
):
    """Bind aligned [M,D] streams, gather ranks, resolve GT and apply identity policy.

    Scores and modalities are explicit top-level supervision, never binary PML
    metadata. Every rank evaluates the same gathered objective. Differentiable
    gather sums embedding gradients; DDP's parameter averaging cancels that
    replication. Loss parameters must therefore use the unscaled global loss.
    """
    batch = bind_relations(query, relations, pair_weights)._replace(
        references=key,
        scores=scores,
        modalities=modalities,
    )
    if collectives.active:
        batch = collectives.global_relations(batch)
    batch = resolve_relation_gt(batch, relations.source, resolvers, collectives)
    return apply_candidate_policy(batch, relations.exclusive_scenes)
