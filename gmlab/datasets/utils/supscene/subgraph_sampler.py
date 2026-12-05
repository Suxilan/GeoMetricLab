"""Node-selection policies over static scene overlap graphs."""

import random
import math
from numbers import Integral
from typing import List, Dict
from collections.abc import Sequence
import numpy as np

from .scenegraph import SceneGraph


class SubgraphSampler:
    """Select static image nodes using uniform, anchor-expand or balanced sampling.

    anchor_expand uses overlap-threshold BFS from a random eligible anchor.
    seed_modality optionally restricts anchors using aligned graph.modalities;
    it never restricts the modalities of neighbors. balanced greedily targets
    a positive-pair ratio. Neither policy reads model
    embeddings, changes annotation semantics or manages distributed candidates."""

    def __init__(
        self,
        mode: str = "anchor_expand",
        iou_th: float = 0.0,
        topk_per_hop: int = 32,
        max_hops: int = 3,
        balanced_small_graph: bool = True,
        small_graph_threshold: int = 16,
        target_positive_ratio: float = 0.5,
        seed_modality: str | None = None,
    ):
        if mode not in {"uniform", "anchor_expand", "balanced"}:
            raise ValueError(f"Unknown subgraph sampling mode: {mode}")
        for name, value in (
            ("topk_per_hop", topk_per_hop),
            ("max_hops", max_hops),
            ("small_graph_threshold", small_graph_threshold),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if not math.isfinite(iou_th):
            raise ValueError("iou_th must be finite")
        if not 0 <= target_positive_ratio <= 1:
            raise ValueError("target_positive_ratio must be in [0,1]")
        if type(balanced_small_graph) is not bool:
            raise TypeError("balanced_small_graph must be bool")
        if seed_modality is not None:
            if not isinstance(seed_modality, str) or not seed_modality:
                raise ValueError("seed_modality must be a nonempty modality name")
            if mode != "anchor_expand":
                raise ValueError("seed_modality requires anchor_expand sampling")
        self.seed_modality = seed_modality
        self.mode = mode
        self.iou_th = iou_th
        self.topk_per_hop = topk_per_hop
        self.max_hops = max_hops
        self.balanced_small_graph = balanced_small_graph
        self.small_graph_threshold = small_graph_threshold
        self.target_positive_ratio = target_positive_ratio

    def sample(self, graph: SceneGraph, n_sub: int) -> np.ndarray:
        """Return up to n_sub scene-local node indices as NumPy int64 [N].

        The scene graph supplies image count and static overlaps. Existing small-
        scene, expansion, ordering and RNG behavior are preserved."""
        if isinstance(n_sub, bool) or not isinstance(n_sub, Integral) or n_sub < 1:
            raise ValueError("n_sub must be a positive integer")
        node_count = graph.N
        seed_candidates = self._seed_candidates(graph)
        if n_sub >= node_count:
            return np.arange(node_count, dtype=np.int64)

        if (
            self.balanced_small_graph
            and n_sub <= self.small_graph_threshold
            and self.mode in ["uniform", "balanced"]
        ):
            return self._balanced_sample(graph, n_sub)

        if self.mode == "uniform":
            return np.random.choice(node_count, size=n_sub, replace=False)
        elif self.mode == "balanced":
            return self._balanced_sample(graph, n_sub)

        # anchor expansion based on adjacency
        # Annotation record multiplicity/order is part of the established
        # exposure protocol; canonical GT still uses one max per physical edge.
        adjacency = graph.neighbor_lists(self.iou_th, preserve_multiplicity=True)
        anchor = (
            np.random.randint(0, node_count)
            if seed_candidates is None
            else np.random.choice(seed_candidates)
        )
        visited = set([int(anchor)])
        frontier = [int(anchor)]
        hops = 0
        while len(visited) < n_sub and len(frontier) > 0 and hops < self.max_hops:
            new_frontier = []
            for source in frontier:
                neighbors = adjacency[source]
                if len(neighbors) == 0:
                    continue
                if len(neighbors) > self.topk_per_hop:
                    neighbors = random.sample(neighbors, self.topk_per_hop)
                for target in neighbors:
                    if target not in visited:
                        visited.add(int(target))
                        new_frontier.append(int(target))
                        if len(visited) >= n_sub:
                            break
                if len(visited) >= n_sub:
                    break
            frontier = new_frontier
            hops += 1

        if len(visited) < n_sub:
            remaining_nodes = [x for x in range(node_count) if x not in visited]
            additional_nodes = np.random.choice(
                remaining_nodes, size=(n_sub - len(visited)), replace=False
            )
            visited.update(additional_nodes.tolist())

        indices = np.fromiter(visited, dtype=np.int64)
        np.random.shuffle(indices)
        return indices[:n_sub]

    def _seed_candidates(self, graph):
        """Select seed eligibility from node metadata, never dataset names.

        Missing requested modalities fail rather than silently falling back to
        random seeds. The chosen seed remains in the sampled subgraph, although
        final row order is shuffled independently of expansion order.
        """
        if self.seed_modality is None:
            return None
        modalities = getattr(graph, "modalities", None)
        if modalities is None or len(modalities) != graph.N:
            raise ValueError(
                "Modality-seeded sampling requires aligned node modalities"
            )
        candidates = [
            index for index, name in enumerate(modalities) if name == self.seed_modality
        ]
        if not candidates:
            raise ValueError(f"Scene has no seed modality {self.seed_modality!r}")
        return candidates

    def _balanced_sample(self, graph: SceneGraph, n_sub: int) -> np.ndarray:
        """Greedily select nodes toward the configured positive/negative pair ratio."""
        node_count = graph.N
        if n_sub >= node_count:
            return np.arange(node_count, dtype=np.int64)

        # Cache static overlap lookups for repeated greedy candidate comparisons.
        positive_overlaps: Dict[tuple, float] = {}
        for source, target, overlap in zip(graph.row, graph.col, graph.val):
            if overlap >= self.iou_th:
                positive_overlaps[(source, target)] = overlap
                positive_overlaps[(target, source)] = overlap

        def has_overlap(i: int, j: int) -> bool:
            return (i, j) in positive_overlaps

        def positive_ratio(nodes: List[int]) -> float:
            if len(nodes) < 2:
                return 0.0
            positive_count, pair_count = 0, 0
            for i in range(len(nodes)):
                for j in range(i + 1, len(nodes)):
                    pair_count += 1
                    if has_overlap(nodes[i], nodes[j]):
                        positive_count += 1
            return positive_count / pair_count if pair_count > 0 else 0.0

        nodes = np.random.choice(node_count, size=n_sub, replace=False).tolist()
        current_ratio = positive_ratio(nodes)

        max_iterations = min(50, node_count)  # max iterations
        tolerance = 0.05
        for _ in range(max_iterations):
            if abs(current_ratio - self.target_positive_ratio) <= tolerance:
                break
            need_more_positive = current_ratio < self.target_positive_ratio
            unused = [i for i in range(node_count) if i not in nodes]
            if not unused:
                break

            best_improvement = 0.0
            best_swap = None
            candidate_limit = min(20, len(unused))
            for replace_index in range(len(nodes)):
                for candidate in unused[:candidate_limit]:
                    trial = nodes.copy()
                    trial[replace_index] = candidate
                    candidate_ratio = positive_ratio(trial)
                    improvement = (
                        (candidate_ratio - current_ratio)
                        if need_more_positive
                        else (current_ratio - candidate_ratio)
                    )
                    if improvement > best_improvement:
                        best_improvement, best_swap = (
                            improvement,
                            (
                                replace_index,
                                candidate,
                            ),
                        )

            if best_swap and best_improvement > 1e-2:
                replace_index, candidate = best_swap
                nodes[replace_index] = candidate
                current_ratio = positive_ratio(nodes)
            else:
                break

        indices = np.array(nodes, dtype=np.int64)
        np.random.shuffle(indices)
        return indices


class PrioritySubgraphSampler:
    """Select unique nodes by ordered modality caps and outgoing static GT.

    Quotas are maxima; None consumes the remaining budget. Unused capacity
    flows to later modalities without exceeding their caps. Unlisted modalities
    are excluded. rng accepts a NumPy Generator; None uses worker-seeded NumPy.
    anchor_modalities restricts relation guidance to selected nodes of those
    modalities; None uses all previously selected nodes. Missing anchors leave
    ordinary candidate selection in effect. Hard negatives must be known and
    have no positive edge from any eligible anchor.
    """

    def __init__(
        self,
        modality_priority,
        modality_quotas,
        *,
        pos_th=0.2,
        hard_neg_th=0.0,
        hard_neg_ratio=0.0,
        rng=None,
        anchor_modalities: Sequence[str] | None = None,
    ):
        if isinstance(modality_priority, (str, bytes)):
            raise TypeError("modality_priority must be a sequence")
        self.priority = tuple(modality_priority)
        if (
            not self.priority
            or len(set(self.priority)) != len(self.priority)
            or any(not isinstance(name, str) or not name for name in self.priority)
        ):
            raise ValueError("modality_priority must contain unique nonempty names")
        if set(modality_quotas) != set(self.priority):
            raise ValueError("Provide a quota for every priority modality")
        if anchor_modalities is not None:
            if isinstance(anchor_modalities, (str, bytes)) or not isinstance(
                anchor_modalities, Sequence
            ):
                raise TypeError("anchor_modalities must be a sequence of names")
            if (
                any(not isinstance(name, str) or not name for name in anchor_modalities)
                or not set(anchor_modalities) <= set(self.priority)
                or len(set(anchor_modalities)) != len(anchor_modalities)
            ):
                raise ValueError("anchor_modalities must be a unique priority subset")
            anchor_modalities = tuple(anchor_modalities)
        self.anchor_modalities = anchor_modalities
        self.quotas = dict(modality_quotas)
        for quota in self.quotas.values():
            if quota is not None and (
                isinstance(quota, bool) or not isinstance(quota, Integral) or quota < 0
            ):
                raise ValueError("Quotas must be nonnegative integers or None")
        if (
            not math.isfinite(pos_th)
            or not 0 <= hard_neg_ratio <= 1
            or (
                hard_neg_th is not None
                and (not math.isfinite(hard_neg_th) or hard_neg_th >= pos_th)
            )
        ):
            raise ValueError("Invalid relation thresholds or hard-negative ratio")
        self.pos_th = pos_th
        self.hard_neg_th = hard_neg_th
        self.hard_neg_ratio = hard_neg_ratio
        self.rng = rng

    def sample(self, graph, n_sub, *, rng=None):
        """Return int64 [N] indices, N <= n_sub, without fabricated repeats."""
        if isinstance(n_sub, bool) or not isinstance(n_sub, Integral) or n_sub < 1:
            raise ValueError("n_sub must be a positive integer")
        modalities = getattr(graph, "modalities", None)
        if modalities is None or len(modalities) != graph.N:
            raise ValueError("Priority sampling requires aligned graph modalities")
        rng = rng if rng is not None else self.rng
        rng = np.random if rng is None else rng
        selected = []
        for name in self.priority:
            candidates = np.array(
                [i for i, value in enumerate(modalities) if value == name]
            )
            quota = self.quotas[name]
            count = min(
                len(candidates),
                n_sub - len(selected),
                n_sub if quota is None else quota,
            )
            if count == 0:
                continue
            candidates = rng.permutation(candidates).tolist()
            positives, negatives = [], []
            anchors = [
                node
                for node in selected
                if self.anchor_modalities is None
                or modalities[node] in self.anchor_modalities
            ]
            if anchors:
                positive, negative = _priority_relation_masks(
                    graph, anchors, candidates, self.pos_th, self.hard_neg_th
                )
                positives = [node for node, keep in zip(candidates, positive) if keep]
                negatives = [node for node, keep in zip(candidates, negative) if keep]
            reserve = min(len(negatives), int(count * self.hard_neg_ratio))
            chosen = positives[: count - reserve] + negatives[:reserve]
            chosen_set = set(chosen)
            for node in positives + negatives + candidates:
                if len(chosen) == count:
                    break
                if node not in chosen_set:
                    chosen.append(node)
                    chosen_set.add(node)
            selected.extend(chosen)
        return np.asarray(selected, dtype=np.int64)


def _priority_relation_masks(graph, anchors, candidates, pos_th, hard_neg_th):
    """Classify outgoing anchor/candidate relations from canonical sparse COO.

    SceneGraph has at most one record per directed pair. Count exceptions when
    missing known-zero edges meet a threshold; otherwise select matching stored
    edges directly. Memory is O(E + N + C), never O(C*C) or O(A*C).
    """
    count = len(candidates)
    positions = np.full(graph.N, -1, dtype=np.int64)
    positions[candidates] = np.arange(count)
    outgoing = np.isin(graph.row, anchors)
    targets = positions[graph.col[outgoing]]
    values = graph.val[outgoing]
    keep = targets >= 0
    targets, values = targets[keep], values[keep]
    missing_known = not getattr(graph, "missing_as_unknown", False)

    def matches(selected, missing_matches):
        if missing_known and missing_matches:
            # A candidate fails only if every anchor has a stored exception.
            exceptions = np.bincount(targets[~selected], minlength=count)
            return exceptions < len(anchors)
        result = np.zeros(count, dtype=bool)
        result[targets[selected]] = True
        return result

    positive = matches(values >= pos_th, 0 >= pos_th)
    negative = np.zeros(count, dtype=bool)
    if hard_neg_th is not None:
        negative = matches(values <= hard_neg_th, 0 <= hard_neg_th) & ~positive
    return positive, negative
