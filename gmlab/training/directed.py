"""Runtime preparation for interchangeable continuous metric objectives."""

from collections.abc import Mapping

import torch
from torch import nn

from ..components import build_component
from ..losses.contracts import ContextualLoss
from ..losses.soft_sigmoid import (
    SoftSigmoidLoss,
    modality_weights,
    validate_modality_weights,
)
from ..utils.distributed import check_rank_consistency
from .collectives import CandidateCollectives
from .candidates import validate_modality_pairs, filter_modality_pairs
from .candidate_audit import continuous_candidate_audit, audit_stages
from .metric import validate_metric_inputs
from .relations import bind_relation_resolver, prepare_relation_candidates


class DirectedRelationObjective(ContextualLoss):
    """Gather aligned q/k [M,D], resolve authoritative GT and call a soft loss.

    Explicit top-level scores [M,M] and optional modality strings [M] follow
    relations' valid-row order. Injected losses receive query, key, targets,
    known, pair_weights, modalities and optional modality_pair_matrix, returning
    a scalar loss mapping. They own tensor math and their learnable parameters.
    The default is SoftSigmoidLoss. No dataset, model or GPU queue is owned.
    """

    supervision_keys = ("relations", "scores", "modalities")

    def __init__(
        self,
        loss=None,
        *,
        distributed=True,
        modality_pair_weights=None,
        default_pair_weight=None,
        modality_pairs=None,
    ):
        super().__init__()
        if type(distributed) is not bool:
            raise TypeError("distributed must be bool")
        self.loss = SoftSigmoidLoss() if loss is None else build_component(loss)
        if not isinstance(self.loss, nn.Module):
            raise TypeError("loss must construct an nn.Module")
        if getattr(self.loss, "modality_pair_weights", None) is not None and (
            modality_pair_weights is not None or default_pair_weight is not None
        ):
            raise ValueError(
                "Configure modality pair weights on the wrapper or loss, not both"
            )
        self.distributed = distributed
        self.modality_pairs = validate_modality_pairs(modality_pairs)
        self.relation_resolvers = {}
        self.modality_pair_weights = (
            None if modality_pair_weights is None else dict(modality_pair_weights)
        )
        self.default_pair_weight = (
            (1.0 if modality_pair_weights is None else 0.0)
            if default_pair_weight is None
            else default_pair_weight
        )
        validate_modality_weights(modality_pair_weights, self.default_pair_weight)
        self.last_pair_shape = None
        self.last_candidate_audit = {}

    def bind_relation_resolver(self, resolver):
        """Bind a source-scoped full-scene query, including through BoundObjective."""
        bind_relation_resolver(self.relation_resolvers, resolver)

    def forward(
        self,
        query,
        key,
        *,
        relations,
        scores,
        modalities=None,
        pair_weights=None,
        gather_fn=None,
    ):
        """Return globally replicated loss with exact DDP parameter gradients.

        Global scalar reports are unscaled. Autograd gather sums contributions
        to local embeddings; DDP parameter averaging cancels world-size copies.
        This differs from the raw local embedding gradient, which is multiplied
        by world size. Independent use falls back to PyTorch communication;
        Lightning-managed steps inherit their public all_gather binding.
        """
        self.last_candidate_audit = {}
        collectives = CandidateCollectives(self.distributed, gather_fn)
        error, signature = None, None
        try:
            validate_metric_inputs(query, None, relations, None)
            if (
                key.shape != query.shape
                or not key.is_floating_point()
                or key.device != query.device
                or key.dtype != query.dtype
            ):
                raise ValueError("key must match query shape, dtype and device [M,D]")
            if not torch.isfinite(query).all() or not torch.isfinite(key).all():
                raise ValueError("Descriptor streams must be finite")
            if scores.shape != relations.known.shape or not scores.is_floating_point():
                raise ValueError("scores must be floating [M,M] in valid-row order")
            observed = relations.known.to(scores.device)
            if (
                not torch.isfinite(scores[observed]).all()
                or ((scores[observed] < 0) | (scores[observed] > 1)).any()
            ):
                raise ValueError("Known scores must be finite probabilities")
            if modalities is not None:
                if (
                    isinstance(modalities, (str, bytes))
                    or len(modalities) != len(query)
                    or any(not isinstance(name, str) or not name for name in modalities)
                ):
                    raise ValueError("modalities must contain M nonempty strings")
                modalities = tuple(modalities)
            if (
                self.modality_pair_weights is not None or bool(self.modality_pairs)
            ) and modalities is None:
                raise ValueError("Configured modality weights require modalities")
            if pair_weights is not None and (
                pair_weights.shape != scores.shape
                or not pair_weights.is_floating_point()
                or not torch.isfinite(pair_weights).all()
                or (pair_weights < 0).any()
            ):
                raise ValueError("pair_weights must be finite nonnegative [M,M]")
            signature = (
                query.shape[1],
                str(query.dtype),
                relations.source,
                relations.exclusive_scenes,
                modalities is not None,
                pair_weights is not None,
                self.modality_pair_weights,
                self.default_pair_weight,
                repr(self.loss),
                self.modality_pairs,
            )
        except (ValueError, TypeError, AttributeError, IndexError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        check_rank_consistency(error, signature, enabled=collectives.active)
        scores = scores.to(device=query.device, dtype=torch.float32).masked_fill(
            ~relations.known.to(query.device), 0
        )
        batch = prepare_relation_candidates(
            query,
            relations,
            pair_weights,
            collectives,
            self.relation_resolvers,
            key=key,
            scores=scores,
            modalities=modalities,
        )
        before = continuous_candidate_audit(
            batch.known, batch.modalities, batch.rank_ids
        )
        batch = filter_modality_pairs(batch, self.modality_pairs)
        after = continuous_candidate_audit(
            batch.known, batch.modalities, batch.rank_ids
        )
        self.last_candidate_audit = audit_stages(before, after)
        modal = None
        if self.modality_pair_weights is not None or self.default_pair_weight != 1:
            modal = modality_weights(
                batch.modalities,
                self.modality_pair_weights,
                self.default_pair_weight,
                device=query.device,
            )
            if modal is None:
                modal = torch.full_like(batch.scores, self.default_pair_weight)
        self.last_pair_shape = tuple(batch.known.shape)
        # Pair weights without full-graph coverage remain rank-block observations.
        # Cross-rank weights are never silently fabricated for custom annotations.
        result = self.loss(
            batch.embeddings,
            batch.references,
            batch.scores,
            batch.known,
            pair_weights=None if pair_weights is None else batch.pair_weights,
            modalities=batch.modalities,
            modality_pair_matrix=modal,
        )
        if (
            not isinstance(result, Mapping)
            or not torch.is_tensor(result.get("loss"))
            or result["loss"].ndim != 0
        ):
            raise ValueError("Injected soft loss must return a scalar loss mapping")
        return dict(result)
