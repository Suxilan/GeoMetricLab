"""Coverage-aware diagnostics of rankings against original observed relations."""

import math

import torch


def evaluate_relation_ranking(
    rankings,
    ranking_scores,
    targets,
    known,
    *,
    query_names=None,
    gallery_names=None,
    candidate_mask=None,
    k_values=(1, 5, 10),
    require_fully_known=False,
):
    """Return coverage, conditional NDCG percentages and per-query raw exports.

    targets/known [Q,G] must be ORIGINAL annotations, before policy negatives or
    score symmetrization. rankings are integer gallery positions in retrieval
    order; ranking_scores align with them and are higher-is-better model scores.
    candidate_mask defines the diagnostic pool independently of GT. No unknown
    edge is interpreted as zero relevance. known_NDCG filters unknown results
    first and ranks the remaining observed candidates, with gains 2**target-1;
    its ideal ordering uses all known eligible candidates. Queries with no
    positive ideal gain are omitted and counted explicitly. require_fully_known
    rejects an eligible pool containing unknowns. This function never retrieves
    candidates, selects a bridge, changes GT or writes files.
    """
    values = torch.as_tensor(targets).detach().float().cpu()
    mask = torch.as_tensor(known).cpu()
    if values.ndim != 2 or mask.shape != values.shape or mask.dtype != torch.bool:
        raise ValueError("targets and boolean known must align [Q,G]")
    if not torch.isfinite(values[mask]).all() or (values[mask] < 0).any():
        raise ValueError("Observed relevance must be finite and nonnegative")
    eligible = (
        torch.ones_like(mask)
        if candidate_mask is None
        else torch.as_tensor(candidate_mask).cpu()
    )
    if eligible.shape != mask.shape or eligible.dtype != torch.bool:
        raise ValueError("candidate_mask must be boolean [Q,G]")
    if require_fully_known and (eligible & ~mask).any():
        raise ValueError("The declared diagnostic candidate pool is not fully known")
    nq, ng = values.shape
    if len(rankings) != nq or len(ranking_scores) != nq:
        raise ValueError("Rankings must contain one row per query")
    query_names = list(range(nq)) if query_names is None else list(query_names)
    gallery_names = list(range(ng)) if gallery_names is None else list(gallery_names)
    if len(query_names) != nq or len(gallery_names) != ng:
        raise ValueError("Names must align with the query/gallery pools")
    ks = sorted(set(k_values))
    if not ks or any(type(k) is not int or k < 1 for k in ks):
        raise ValueError("k_values must be positive integers")
    metrics = {f"known_NDCG@{k}": 0.0 for k in ks}
    counts = dict.fromkeys(ks, 0)
    records = []
    ranked_positions = []
    for query, (indices, scores) in enumerate(zip(rankings, ranking_scores)):
        indices, scores = torch.as_tensor(indices).cpu(), torch.as_tensor(scores).cpu()
        if (
            indices.ndim != 1
            or indices.dtype not in (torch.int32, torch.int64)
            or scores.shape != indices.shape
            or not torch.isfinite(scores).all()
            or (indices < 0).any()
            or (indices >= ng).any()
            or len(indices.unique()) != len(indices)
        ):
            raise ValueError(
                "Ranked positions/scores must be finite unique gallery rows"
            )
        positions = [i for i in indices.tolist() if eligible[query, i]]
        ranked_positions.append(positions)
        observed = [i for i in positions if mask[query, i]]
        ideal = (
            values[query, mask[query] & eligible[query]]
            .sort(descending=True)
            .values.tolist()
        )
        for k in ks:

            def dcg(relevance):
                return sum(
                    math.expm1(value * math.log(2)) / math.log2(rank + 2)
                    for rank, value in enumerate(relevance[:k])
                )

            denominator = dcg(ideal)
            if denominator > 0:
                metrics[f"known_NDCG@{k}"] += (
                    100 * dcg([float(values[query, i]) for i in observed]) / denominator
                )
                counts[k] += 1
        records.append(
            {
                "query_name": query_names[query],
                "results": [
                    {
                        "gallery_index": int(i),
                        "gallery_name": gallery_names[i],
                        "score": float(score),
                        "known": bool(mask[query, i]),
                        "raw_relevance": float(values[query, i])
                        if mask[query, i]
                        else None,
                    }
                    for i, score in zip(indices.tolist(), scores.tolist())
                    if eligible[query, i]
                ],
            }
        )
    for k in ks:
        metrics[f"known_NDCG@{k}"] /= max(counts[k], 1)
        metrics[f"known_NDCG_queries@{k}"] = float(counts[k])
        numerator = sum(
            bool(mask[query, i])
            for query, positions in enumerate(ranked_positions)
            for i in positions[:k]
        )
        # Denominator is actual retrieved eligible rows, not requested slots.
        actual = sum(min(k, len(positions)) for positions in ranked_positions)
        metrics[f"retrieved_known_fraction@{k}"] = numerator / max(actual, 1)
    metrics["candidate_known_fraction"] = float((mask & eligible).sum()) / max(
        int(eligible.sum()), 1
    )
    return {"metrics": metrics, "queries": records}
