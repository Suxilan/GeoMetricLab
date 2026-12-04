"""Protocol-explicit retrieval with shared exact search and independent GT semantics."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real

import torch
from ..retrieval import retrieve_chunks, rank_score_chunks


@dataclass(frozen=True)
class RetrievalContext:
    """Detached evaluation inputs for explicitly enabled custom metrics.

    Rankings are gallery positions, one CPU int64 vector per query after self
    exclusion. Scores follow those vectors and are higher-is-better similarities
    (negative distances for L2). Positive sets use the same gallery position
    space. Manifest indices remain separate; metadata is caller-owned context.
    Collection is opt-in and stores O(Q*K) results, including full rankings when
    requested by the evaluation protocol.
    """

    rankings: tuple[torch.Tensor, ...]
    scores: tuple[torch.Tensor, ...]
    positive_sets: tuple[frozenset[int], ...]
    query_indices: torch.Tensor
    gallery_indices: torch.Tensor
    metadata: Mapping | None = None


def _streams(embeddings, query_stream, gallery_stream):
    if not isinstance(embeddings, Mapping):
        if query_stream is not None or gallery_stream is not None:
            raise ValueError("Stream names require a mapping of embeddings")
        x = torch.as_tensor(embeddings).detach().float()
        if x.ndim != 2 or not torch.isfinite(x).all():
            raise ValueError("Expected finite embeddings [N,D]")
        return {"": x}, "", ""
    if not embeddings or query_stream is None or gallery_stream is None:
        raise ValueError("Named embeddings require query_stream and gallery_stream")
    if query_stream not in embeddings or gallery_stream not in embeddings:
        raise ValueError("Missing query/gallery stream")
    result, count = {}, None
    for name, value in embeddings.items():
        if (
            not isinstance(name, str)
            or not name
            or not torch.is_tensor(value)
            or value.ndim != 2
            or not value.is_floating_point()
            or not torch.isfinite(value).all()
        ):
            raise ValueError("Named embeddings must be finite floating [N,D] tensors")
        if count is not None and len(value) != count:
            raise ValueError("All streams must share manifest row count")
        count = len(value)
        result[name] = value.detach().float()
    return result, query_stream, gallery_stream


def _percent_ks(values, gallery_size):
    result = {}
    for percent in values:
        if (
            isinstance(percent, bool)
            or not isinstance(percent, Real)
            or not math.isfinite(percent)
            or not 0 < percent <= 100
        ):
            raise ValueError("percent_k_values must be finite percentages in (0,100]")
        number = float(percent)
        label = str(int(number)) if number.is_integer() else repr(number)
        result[f"{label}%"] = max(1, math.ceil(number / 100 * gallery_size))
    return result


def _extra_metric_values(callbacks, context, occupied):
    if callbacks is None:
        return {}
    if isinstance(callbacks, Mapping) and any(
        not isinstance(name, str) or not name for name in callbacks
    ):
        raise ValueError("Custom metric callback names must be nonempty strings")
    functions = callbacks.values() if isinstance(callbacks, Mapping) else callbacks
    result = {}
    for function in functions:
        if not callable(function):
            raise TypeError("extra_metrics must contain callables")
        values = function(context)
        if not isinstance(values, Mapping):
            raise TypeError("Each custom metric must return a metric mapping")
        for name, value in values.items():
            if not isinstance(name, str) or not name or name != name.strip():
                raise ValueError("Metric names must be nonempty strings")
            if name in occupied or name in result:
                raise ValueError(f"Duplicate retrieval metric name: {name}")
            scalar = torch.as_tensor(value)
            if scalar.ndim != 0 or not torch.isfinite(scalar):
                raise ValueError("Custom metrics must return finite scalars")
            result[name] = float(scalar)
    return result


def _bridge_result(
    bridge,
    streams,
    qname,
    gname,
    qids,
    gids,
    aux_indices,
    aux_query_stream,
    aux_gallery_stream,
    metric,
):
    from ..rerank.bridge import bridge_retrieval

    if aux_indices is None:
        raise ValueError("bridge requires aux_indices")
    aqname = qname if aux_query_stream is None else aux_query_stream
    akname = gname if aux_gallery_stream is None else aux_gallery_stream
    if aqname not in streams or akname not in streams:
        raise ValueError("Missing auxiliary stream")
    aux = _role_indices(aux_indices, len(streams[qname]), streams[qname].device)
    arguments = (
        streams[qname][qids],
        streams[gname][gids],
        streams[aqname][aux],
        streams[akname][aux],
    )
    if callable(bridge):
        return bridge(*arguments, metric=metric)
    if not isinstance(bridge, Mapping):
        raise TypeError("bridge must be a configuration mapping or callable")
    return bridge_retrieval(*arguments, metric=metric, **bridge)


def _role_indices(values, num_samples, device):
    indices = torch.as_tensor(values, device=device)
    if (
        indices.ndim != 1
        or indices.dtype not in (torch.int32, torch.int64)
        or not len(indices)
    ):
        raise ValueError("Query/gallery indices must be nonempty integer vectors")
    if (
        indices.min() < 0
        or indices.max() >= num_samples
        or len(indices.unique()) != len(indices)
    ):
        raise ValueError("Invalid or repeated manifest indices within a role")
    return indices


def _positive_sets(ground_truth, query_indices, gallery_indices, exclude_self):
    if ground_truth is None or len(ground_truth) != len(query_indices):
        raise ValueError("Evaluation requires one GT row per query")
    positives = []
    for query, row in enumerate(ground_truth):
        values = torch.as_tensor(row)
        if values.ndim != 1 or (
            values.numel() and values.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("GT rows must contain integer gallery positions")
        positive = set(values.tolist())
        if any(value < 0 or value >= len(gallery_indices) for value in positive):
            raise ValueError("GT gallery position out of range")
        if exclude_self and any(
            int(gallery_indices[value]) == int(query_indices[query])
            for value in positive
        ):
            raise ValueError("Self image must not appear in positive GT")
        positives.append(positive)
    return positives


def _search_options(k_values, metric, tie_break, query_chunk_size):
    ks = sorted(set(k_values))
    if not ks or any(type(k) is not int or k < 1 for k in ks):
        raise ValueError("k_values must contain positive integers")
    if metric not in {"cosine", "l2"} or tie_break not in {"native", "torch", "index"}:
        raise ValueError("Unknown distance or tie policy")
    if type(query_chunk_size) is not int or query_chunk_size < 1:
        raise ValueError("query_chunk_size must be a positive integer")
    return ks


def _accumulate_query(totals, ranking, positive, ks, full_ranking):
    """Accumulate macro numerators; AP@k retains all positives as denominator."""
    hits = [(rank, value) for rank, value in enumerate(ranking, 1) if value in positive]
    precisions = [(rank, count / rank) for count, (rank, _) in enumerate(hits, 1)]
    if full_ranking:
        totals["mAP"] += sum(precision for _, precision in precisions) / len(positive)
    for k in ks:
        totals[f"mAP@{k}"] += sum(
            precision for rank, precision in precisions if rank <= k
        ) / len(positive)
        totals[f"R@{k}"] += sum(rank <= k for rank, _ in precisions) / len(positive)
        totals[f"CMC@{k}"] += float(bool(hits) and hits[0][0] <= k)


def evaluate_retrieval(
    embeddings,
    *,
    query_indices,
    gallery_indices,
    ground_truth,
    exclude_self=False,
    k_values=(1, 5, 10),
    metric="cosine",
    full_ranking=True,
    tie_break="native",
    query_chunk_size=128,
    search_backend="auto",
    faiss_threshold=4000,
    prefer_gpu=True,
    gpu_device=None,
    reranking=None,
    query_stream=None,
    gallery_stream=None,
    percent_k_values=(),
    extra_metrics=None,
    metric_metadata=None,
    aux_indices=None,
    aux_query_stream=None,
    aux_gallery_stream=None,
    bridge=None,
):
    """Compute macro percentages using the project's existing metric definitions.

    embeddings [N,D] (or each named stream) follow stable manifest order.
    Mapping inputs require explicit query_stream/gallery_stream. Optional bridge
    uses aux_indices with auxiliary stream names defaulting to these selections.
    percent_k_values adds R/CMC percentages with ceil(p/100*G) cutoffs.
    extra_metrics callbacks consume RetrievalContext and must return distinct
    finite scalar metrics. This opt-in context stores all requested rankings
    and scores. Custom values retain the callback's units.
    query/gallery_indices address
    that manifest; each GT row lists *gallery positions*, not manifest indices.
    R@k is positive coverage, CMC@k is any-positive hit rate. AP@k divides by all
    query positives; mAP requires full ranking. Queries without positives are
    skipped, with zero metrics when none are valid. Self GT is rejected when
    excluding self, instead of silently changing its denominator.

    Default native ties follow the automatically selected exact-search backend.
    tie_break='torch' preserves the old torch.topk behavior on the same device
    and search width (ties have no portable order); 'index' explicitly chooses
    ascending gallery position for equal scores. k beyond gallery size is
    clamped for search, while output names retain the requested k.
    """
    if type(exclude_self) is not bool or type(full_ranking) is not bool:
        raise TypeError("exclude_self and full_ranking must be bool")
    streams, qname, gname = _streams(embeddings, query_stream, gallery_stream)
    x = streams[qname]
    qids = _role_indices(query_indices, len(x), x.device)
    gids = _role_indices(gallery_indices, len(x), x.device)
    positives = _positive_sets(ground_truth, qids, gids, exclude_self)
    base_ks = _search_options(k_values, metric, tie_break, query_chunk_size)
    percentages = _percent_ks(percent_k_values, len(gids))
    ks = sorted(set(base_ks) | set(percentages.values()))
    gallery = streams[gname][gids]
    queries = x[qids]
    search_k = (
        len(gids) if full_ranking else min(len(gids), max(ks) + int(exclude_self))
    )
    names = [f"{name}@{k}" for k in ks for name in ("mAP", "R", "CMC")]
    totals = dict.fromkeys(names + (["mAP"] if full_ranking else []), 0.0)
    valid = sum(bool(positive) for positive in positives)
    # Ranking entries are gallery positions. Resolve physical self identities
    # once instead of converting two Tensor scalars per candidate in Python.
    gallery_positions = {
        identity: index for index, identity in enumerate(gids.tolist())
    }
    self_positions = [gallery_positions.get(identity) for identity in qids.tolist()]
    bridge_scores = None
    if bridge is not None:
        if reranking is not None:
            raise ValueError("bridge and descriptor reranking cannot be combined")
        fused = _bridge_result(
            bridge,
            streams,
            qname,
            gname,
            qids,
            gids,
            aux_indices,
            aux_query_stream,
            aux_gallery_stream,
            metric,
        )
        if isinstance(fused, tuple) and len(fused) == 2:
            queries, gallery = fused
            if len(queries) != len(qids) or len(gallery) != len(gids):
                raise ValueError(
                    "Bridge descriptors must preserve query/gallery row order"
                )
        else:
            bridge_scores = torch.as_tensor(fused)
            if bridge_scores.shape != (len(qids), len(gids)):
                raise ValueError("Bridge scores must be [Q,G]")
    if bridge_scores is None:
        chunks = retrieve_chunks(
            queries,
            gallery,
            metric=metric,
            tie_break=tie_break,
            k=search_k,
            backend=search_backend,
            faiss_threshold=faiss_threshold,
            prefer_gpu=prefer_gpu,
            gpu_device=gpu_device,
            chunk_size=query_chunk_size,
            reranking=reranking,
            return_scores=extra_metrics is not None,
        )
    else:
        chunks = rank_score_chunks(
            bridge_scores,
            k=search_k,
            tie_break=tie_break,
            chunk_size=query_chunk_size,
            return_scores=extra_metrics is not None,
        )
    observed_rankings, observed_scores = [], []
    for chunk in chunks:
        start, rankings = chunk[:2]
        for offset, ranking in enumerate(rankings.tolist()):
            query = start + offset
            selected = [
                i
                for i, value in enumerate(ranking)
                if not exclude_self or value != self_positions[query]
            ]
            ranking = [ranking[i] for i in selected]
            if extra_metrics is not None:
                observed_rankings.append(torch.tensor(ranking, dtype=torch.long))
                observed_scores.append(chunk[2][offset, selected])
            if not positives[query]:
                continue
            _accumulate_query(totals, ranking, positives[query], ks, full_ranking)
    requested = {f"{name}@{k}" for k in base_ks for name in ("mAP", "R", "CMC")}
    if full_ranking:
        requested.add("mAP")
    result = {
        **{
            key: value * 100 / max(valid, 1)
            for key, value in totals.items()
            if key in requested
        },
        "num_valid_queries": float(valid),
        "num_queries_total": float(len(qids)),
    }
    for name, k in percentages.items():
        for metric_name in ("R", "CMC"):
            result[f"{metric_name}@{name}"] = (
                totals[f"{metric_name}@{k}"] * 100 / max(valid, 1)
            )
    if extra_metrics is not None:
        context = RetrievalContext(
            tuple(observed_rankings),
            tuple(observed_scores),
            tuple(frozenset(row) for row in positives),
            qids.cpu(),
            gids.cpu(),
            metric_metadata,
        )
        result.update(_extra_metric_values(extra_metrics, context, result))
    return result
