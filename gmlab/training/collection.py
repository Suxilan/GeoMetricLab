"""Detached evaluation collection and weight identity; no optimization state."""

from collections.abc import Callable, Mapping, Sequence

import torch

from ..utils.distributed import broadcast_object, gather_objects, rank
from ..utils.features import align_embeddings


def evaluate_records(
    records: Sequence[tuple[torch.Tensor, torch.Tensor | Mapping[str, torch.Tensor]]],
    num_samples: int,
    evaluator: Callable[
        [torch.Tensor | Mapping[str, torch.Tensor]], Mapping[str, float]
    ],
) -> dict[str, float]:
    """Gather variable/empty CPU records, evaluate globally once, broadcast result.

    Object collectives suit this bounded CPU validation path; no GPU throughput
    or large-gallery communication claim is made. All ranks participate even
    with zero local records. Errors are broadcast before raising on every rank.
    Each record contains stable indices [K] and descriptors [K,D] or a named
    stream mapping with those rows. Every stream is aligned independently. Alignment
    removes distributed sampler duplicates and requires all num_samples rows.
    """
    gathered = gather_objects(records)
    result = None
    if rank() == 0:
        try:
            all_records = [
                record for rank_records in gathered for record in rank_records
            ]
            embeddings = align_record_streams(all_records, num_samples)
            metrics = evaluator(embeddings)
            if not isinstance(metrics, Mapping):
                raise TypeError("Retrieval evaluator must return a metric mapping")
            validated = {}
            for name, value in metrics.items():
                if not isinstance(name, str) or not name or name != name.strip():
                    raise ValueError("Retrieval metric names must be nonempty strings")
                scalar = torch.as_tensor(value, dtype=torch.float64)
                if scalar.ndim != 0 or not scalar.isfinite().item():
                    raise ValueError(
                        f"Retrieval metric {name!r} must be a finite scalar"
                    )
                validated[name] = scalar.item()
            result = {"metrics": validated}
        except Exception as error:
            result = {"error": f"{type(error).__name__}: {error}"}
    result = broadcast_object(result)
    if "error" in result:
        raise ValueError(result["error"])
    return dict(result["metrics"])


def align_record_streams(records, num_samples):
    """Align a consistent Tensor or named-stream record schema to manifest rows.

    Streams can have different descriptor widths; all must cover the manifest.
    Empty ranks contribute no records. Nonempty records must declare the same
    stream names, preventing incomplete streams from being silently discarded.
    """
    if not records or not isinstance(records[0][1], Mapping):
        if any(isinstance(value, Mapping) for _, value in records):
            raise ValueError("Mixed Tensor and mapping retrieval records")
        return align_embeddings(records, num_samples)
    names = tuple(records[0][1])
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("Retrieval stream names must be nonempty strings")
    if any(
        not isinstance(value, Mapping) or set(value) != set(names)
        for _, value in records
    ):
        raise ValueError("Retrieval stream schemas differ between records")
    return {
        name: align_embeddings(
            [(indices, value[name]) for indices, value in records], num_samples
        )
        for name in names
    }
