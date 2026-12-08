"""Explicit row merging and forward-local reuse for four-stage branch models."""

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten


def _merge_rows(values, sizes):
    """Concatenate matching Tensor trees; never resize or change dtype/device."""
    flattened = [tree_flatten(value) for value in values]
    leaves, specification = flattened[0]
    if any(spec != specification for _, spec in flattened):
        raise ValueError("Execution group inputs must share one Tensor-tree structure")
    merged = []
    for index in range(len(leaves)):
        parts = [items[index] for items, _ in flattened]
        first = parts[0]
        if all(value is None for value in parts):
            merged.append(None)
            continue
        if any(
            not torch.is_tensor(value) or value.ndim < 1 or len(value) != size
            for value, size in zip(parts, sizes)
        ):
            raise ValueError("Execution groups require Tensor leaves with aligned rows")
        if any(
            value.shape[1:] != first.shape[1:]
            or value.dtype != first.dtype
            or value.device != first.device
            for value in parts
        ):
            raise ValueError("Execution group shape, dtype and device must match")
        merged.append(torch.cat(parts))
    return tree_unflatten(merged, specification)


def _split_rows(output, sizes):
    leaves, specification = tree_flatten(output)
    chunks = []
    for value in leaves:
        if value is None:
            chunks.append([None] * len(sizes))
            continue
        if not torch.is_tensor(value) or value.ndim < 1 or len(value) != sum(sizes):
            raise ValueError("Merged stage output must retain Tensor-tree batch rows")
        chunks.append(value.split(sizes))
    return [
        tree_unflatten([parts[i] for parts in chunks], specification)
        for i in range(len(sizes))
    ]


def execute_stage(values, requests, groups, sizes):
    """Apply (module, adapter) requests to explicit (modality, slot) rows.

    Reuse requires the same execution members, actual input objects, module and
    adapter. Thus two slots can share work while unrelated upstream results can
    never collide. Cache lifetime is one stage of one forward; no graph persists.
    """
    result, cache = {}, {}
    membership = {name: group for group in groups for name in group}
    for row, (module, adapter) in requests.items():
        if row in result:
            continue
        if module is None:
            result[row] = values[row]
            continue
        modality, slot = row
        members = tuple(
            (name, slot)
            for name in membership.get(modality, (modality,))
            if (name, slot) in requests
        )
        # Scalar/Tensor object identity is insufficient for Tensor-tree inputs:
        # every selected upstream object must itself be the reused result.
        key = (
            id(module),
            id(adapter),
            tuple((name, id(values[name, slot])) for name, _ in members),
        )
        if key not in cache:
            counts = [sizes[name] for name, _ in members]
            inputs = [values[member] for member in members]
            merged = inputs[0] if len(inputs) == 1 else _merge_rows(inputs, counts)
            output = module(merged)
            if adapter is not None:
                output = adapter(output)
            cache[key] = [output] if len(inputs) == 1 else _split_rows(output, counts)
        result.update(zip(members, cache[key]))
    return result
