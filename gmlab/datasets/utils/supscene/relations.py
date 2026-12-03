"""Query static scene GT for an arbitrary selected candidate set."""

import math

import torch


class SceneRelations:
    """Resolve [M] scene/node IDs to [M,M] positive and negative masks.

    Missing edges retain the graph's declared known/unknown semantics.
    Different scenes are left to the caller's mutual-exclusion contract.
    Repeated physical nodes are excluded, including across rank boundaries.
    """

    def __init__(self, graphs, *, pos_th=0.3, neg_th=None, source=None):
        if not math.isfinite(pos_th) or (
            neg_th is not None and (not math.isfinite(neg_th) or neg_th >= pos_th)
        ):
            raise ValueError("Relation thresholds must be finite and ordered")
        self.key = None if source is None else (source, pos_th, neg_th)
        self.graphs = dict(graphs)
        semantics = tuple(
            sorted(
                (
                    identity,
                    getattr(graph, "directed", False),
                    getattr(graph, "missing_as_unknown", False),
                    getattr(graph, "weight_field", None),
                )
                for identity, graph in self.graphs.items()
            )
        )
        self.provenance = (self.key, semantics)
        self.pos_th = pos_th
        self.neg_th = neg_th

    def __call__(self, scene_ids, sample_ids):
        """Return backward-compatible positive and negative masks [M,M]."""
        return self.resolve(scene_ids, sample_ids)[2:]

    def resolve(
        self, scene_ids, sample_ids
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return scores (float32), known, positive and negative [M,M].

        Cross-scene entries stay unknown; the training exclusivity policy owns
        those negatives. Self and duplicate physical images are excluded.
        """
        if scene_ids.ndim != 1 or sample_ids.shape != scene_ids.shape:
            raise ValueError("Scene and sample identities must be aligned vectors")
        scenes = scene_ids.detach().cpu()
        nodes = sample_ids.detach().cpu()
        positive = torch.zeros((len(scenes), len(scenes)), dtype=torch.bool)
        negative = torch.zeros_like(positive)
        known = torch.zeros_like(positive)
        all_scores = torch.zeros(positive.shape, dtype=torch.float32)
        for identity in scenes.unique().tolist():
            if identity not in self.graphs:
                raise ValueError(f"No GT source registered for scene {identity}")
            rows = torch.where(scenes == identity)[0]
            selected = nodes[rows]
            values, observed = self.graphs[identity].dense_relations(
                selected.numpy(), add_self=False
            )
            scores = torch.from_numpy(values)
            observed = torch.from_numpy(observed)
            distinct = selected[:, None] != selected[None, :]
            observed &= distinct
            known[rows[:, None], rows[None, :]] = observed
            all_scores[rows[:, None], rows[None, :]] = scores.masked_fill(~observed, 0)
            positive[rows[:, None], rows[None, :]] = (scores >= self.pos_th) & observed
            negatives = (
                scores < self.pos_th if self.neg_th is None else scores <= self.neg_th
            )
            negative[rows[:, None], rows[None, :]] = negatives & observed
        return tuple(
            value.to(scene_ids.device)
            for value in (all_scores, known, positive, negative)
        )
