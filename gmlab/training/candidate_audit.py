"""Detached same-step candidate counts without changing objective mathematics."""

from collections import Counter

import torch


def _within_counts(values):
    counts = Counter(values)
    return sum(count * (count - 1) for count in counts.values())


def label_candidate_audit(labels, modalities=None, rank_ids=None):
    """Count native directed non-self ID pairs with O(N) storage, never N*N."""
    labels = labels.detach().cpu().tolist()
    positive = _within_counts(labels)
    total = len(labels) * (len(labels) - 1)
    result = {"positive_pairs": positive, "negative_pairs": total - positive}
    for names, same, cross in (
        (modalities, "intra_modal", "cross_modal"),
        (
            None if rank_ids is None else rank_ids.detach().cpu().tolist(),
            "intra_rank",
            "cross_rank",
        ),
    ):
        if names is None:
            continue
        within_positive = _within_counts(list(zip(labels, names)))
        within_negative = _within_counts(names) - within_positive
        for polarity, local, global_count in (
            ("positive", within_positive, positive),
            ("negative", within_negative, total - positive),
        ):
            result[f"{same}_{polarity}_pairs"] = local
            result[f"{cross}_{polarity}_pairs"] = global_count - local
    return result


def _pair_facts(rows, cols, modalities, rank_ids):
    pairs = torch.stack((rows, cols), dim=1).detach().unique(dim=0).cpu()
    result = {"pairs": len(pairs)}
    groups = []
    if modalities is not None:
        vocabulary = {name: i for i, name in enumerate(dict.fromkeys(modalities))}
        groups.append(
            (
                torch.tensor([vocabulary[name] for name in modalities]),
                "intra_modal",
                "cross_modal",
            )
        )
    if rank_ids is not None:
        groups.append((rank_ids.detach().cpu(), "intra_rank", "cross_rank"))
    for ids, same, cross in groups:
        within = int((ids[pairs[:, 0]] == ids[pairs[:, 1]]).sum())
        result[f"{same}_pairs"] = within
        result[f"{cross}_pairs"] = len(pairs) - within
    return result


def candidate_audit(indices, modalities=None, rank_ids=None):
    """Count unique directed pairs; triplets are projected to their pair sets."""
    if len(indices) == 3:
        anchors, positives, negatives = indices
        groups = ((anchors, positives), (anchors, negatives))
    else:
        groups = (indices[:2], indices[2:])
    result = {}
    for polarity, (rows, cols) in zip(("positive", "negative"), groups):
        for name, value in _pair_facts(rows, cols, modalities, rank_ids).items():
            key = (
                f"{polarity}_pairs"
                if name == "pairs"
                else name.replace("_pairs", f"_{polarity}_pairs")
            )
            result[key] = value
    return result


def continuous_candidate_audit(known, modalities=None, rank_ids=None):
    """Count observed eligible continuous pairs without binary threshold labels."""
    return {
        (
            "known_pairs" if key == "pairs" else key.replace("_pairs", "_known_pairs")
        ): value
        for key, value in _pair_facts(*torch.where(known), modalities, rank_ids).items()
    }


def audit_stages(before, after=None, mined=None):
    """Return independent scalar snapshots; no tensors or computation graph held."""
    after = before if after is None else after
    mined = after if mined is None else mined
    return {
        "pre_filter": dict(before),
        "post_filter": dict(after),
        "pre_miner": dict(after),
        "post_miner": dict(mined),
    }
