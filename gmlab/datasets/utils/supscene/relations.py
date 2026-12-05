"""Query static scene GT for an arbitrary selected candidate set."""

import math

import torch

from ..identities import integer_tensor
from ..relations import relation_score_view
from ....artifacts import identity_key


class SceneRelations:
    """Resolve [M] scene/node IDs to [M,M] positive and negative masks.

    Missing edges retain the graph's declared known/unknown semantics.
    Different scenes are left to the caller's mutual-exclusion contract.
    Repeated physical nodes are excluded, including across rank boundaries.
    """

    def __init__(
        self,
        graphs,
        *,
        pos_th=0.3,
        neg_th=None,
        source=None,
        node_maps=None,
        score_view="directed",
    ):
        if not math.isfinite(pos_th) or (
            neg_th is not None and (not math.isfinite(neg_th) or neg_th >= pos_th)
        ):
            raise ValueError("Relation thresholds must be finite and ordered")
        self.key = None if source is None else (source, pos_th, neg_th)
        self.graphs = dict(graphs)
        if score_view not in {"directed", "symmetric_max"}:
            raise ValueError("Invalid score_view")
        self.score_view = score_view
        self.node_maps = None
        mapping_key = None
        if node_maps is not None:
            if not set(self.graphs) <= set(node_maps):
                raise ValueError("node_maps must declare every registered scene")
            self.node_maps = {}
            for scene, mapping in node_maps.items():
                keys = integer_tensor(
                    list(mapping), name="Physical sample IDs", minimum=0
                )
                values = integer_tensor(
                    list(mapping.values()),
                    name="Graph node IDs",
                    minimum=-1,
                    maximum=self.graphs[scene].N - 1 if scene in self.graphs else -1,
                )
                valid = values[values >= 0]
                if len(valid.unique()) != len(valid):
                    raise ValueError("Graph node mapping must be injective")
                self.node_maps[scene] = dict(zip(keys.tolist(), values.tolist()))
            mapping_key = identity_key(
                {
                    str(key): sorted(value.items())
                    for key, value in self.node_maps.items()
                }
            )
        if self.key is not None and score_view != "directed":
            self.key += (score_view,)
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
        self.provenance = (self.key, semantics, mapping_key)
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
            if identity not in self.graphs and (
                self.node_maps is None or identity not in self.node_maps
            ):
                raise ValueError(f"No GT source registered for scene {identity}")
            rows = torch.where(scenes == identity)[0]
            selected = nodes[rows]
            mapped = (
                selected
                if self.node_maps is None
                else torch.tensor(
                    [
                        self.node_maps[identity].get(node, -1)
                        for node in selected.tolist()
                    ],
                    dtype=torch.long,
                )
            )
            valid = torch.where(mapped >= 0)[0]
            scores = torch.zeros((len(rows), len(rows)), dtype=torch.float32)
            observed = torch.zeros_like(scores, dtype=torch.bool)
            if len(valid):
                values, mask = self.graphs[identity].dense_relations(
                    mapped[valid].numpy(), add_self=False
                )
                scores[valid[:, None], valid[None, :]] = torch.from_numpy(values)
                observed[valid[:, None], valid[None, :]] = torch.from_numpy(mask)
            scores = relation_score_view(scores, observed, mode=self.score_view)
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
