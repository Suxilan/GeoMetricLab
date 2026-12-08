"""Explicit named descriptor branches built from ordinary PyTorch modules."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from ..components import build_component, resolve_component
from .branch_execution import execute_stage


def pooled_descriptor(output: tuple) -> torch.Tensor:
    """Select [N,D] from an aggregator's (descriptors, auxiliary) output."""
    if not isinstance(output, tuple) or len(output) != 2:
        raise ValueError("Expected aggregator output (descriptors, auxiliary)")
    return output[0]


def run_descriptor_head(
    features: Any,
    head: nn.Module,
    *,
    output_adapter: Callable | None = None,
    normalization: nn.Module | None = None,
    postprocess: nn.Module | None = None,
    normalize: bool = False,
    dimension: int | None = None,
) -> tuple[torch.Tensor, Any]:
    """Execute head -> adapter -> normalization -> postprocess -> optional L2.

    The selected head output is floating [N,D]. dimension, when declared, is D
    before normalization/postprocessing, not an affine's reduced output width.
    Return the descriptor and untouched head output so existing aggregators can
    retain auxiliary data. Shared BN is called separately for each invocation;
    concatenating branches would change training statistics and is not done.
    """
    raw_output = head(features)
    descriptors = (
        output_adapter(raw_output) if output_adapter is not None else raw_output
    )
    if (
        not isinstance(descriptors, torch.Tensor)
        or descriptors.ndim != 2
        or not descriptors.is_floating_point()
    ):
        raise ValueError("A descriptor head adapter must select floating [N,D]")
    if dimension is not None and descriptors.shape[1] != dimension:
        raise ValueError("Descriptor head output differs from its declared dimension")
    row_count = len(descriptors)
    if normalization is not None:
        descriptors = normalization(descriptors)
    if postprocess is not None:
        descriptors = postprocess(descriptors)
    if (
        not isinstance(descriptors, torch.Tensor)
        or descriptors.ndim != 2
        or not descriptors.is_floating_point()
        or len(descriptors) != row_count
    ):
        raise ValueError("Descriptor postprocessing must retain floating [N,D] rows")
    if normalize:
        descriptors = F.normalize(descriptors, dim=-1)
    return descriptors, raw_output


@dataclass(frozen=True)
class DescriptorBranch:
    """References into NamedBranches module pools; dimension is pre-affine D."""

    encoder: str
    head: str
    normalization: str | None = None
    postprocess: str | None = None
    normalize: bool = False
    dimension: int | None = None

    def __post_init__(self) -> None:
        for field in ("encoder", "head", "normalization", "postprocess"):
            value = getattr(self, field)
            if value is not None and (
                not isinstance(value, str) or not value or value != value.strip()
            ):
                raise ValueError(f"Branch {field} must be a nonempty module reference")
        if self.encoder is None or self.head is None:
            raise ValueError("Each branch needs explicit encoder and head references")
        if type(self.normalize) is not bool:
            raise ValueError("Branch normalize must be boolean")
        if self.dimension is not None and (
            type(self.dimension) is not int or self.dimension < 1
        ):
            raise ValueError("Branch dimension must be a positive integer")


def _module_pool(modules: Mapping[str, nn.Module], name: str) -> nn.ModuleDict:
    if not isinstance(modules, Mapping):
        raise TypeError(f"{name} must be a mapping of constructed modules")
    if any(not isinstance(value, nn.Module) for value in modules.values()):
        raise TypeError(f"{name} values must be constructed nn.Modules")
    return nn.ModuleDict(modules)


def _adapters(adapters: Mapping[str, Callable] | None, modules: nn.ModuleDict) -> dict:
    values = dict(adapters or {})
    if values.keys() - modules.keys() or any(
        not callable(value) for value in values.values()
    ):
        raise ValueError("Adapters must be callable and name an existing module")
    return values


def _adapter_modules(adapters: Mapping, registered: nn.Module) -> nn.ModuleDict:
    """Register callable modules once, including sharing across adapter pools."""
    existing = {id(module) for module in registered.modules()}
    modules = {}
    for name, value in adapters.items():
        if isinstance(value, nn.Module) and id(value) not in existing:
            modules[name] = value
            existing.update(id(module) for module in value.modules())
    return nn.ModuleDict(modules)


def grouped_input_order(inputs: Mapping, modalities) -> torch.Tensor:
    """Validate grouped Tensor rows before forward; return their CPU sort order.

    Each present group is nonempty. Missing modalities must be omitted, not
    represented by zero-row tensors. Positions partition [0,N) exactly.
    """
    if not isinstance(inputs, Mapping):
        raise ValueError("Grouped inputs must be a mapping")
    groups = inputs.get("inputs", inputs.get("images"))
    positions = inputs.get("positions")
    if (
        not isinstance(groups, Mapping)
        or not isinstance(positions, Mapping)
        or not groups
        or set(groups) != set(positions)
    ):
        raise ValueError("Inputs and positions need matching nonempty modalities")
    if set(groups) - set(modalities):
        raise ValueError("Unknown model modalities")
    rows = []
    for name, value in groups.items():
        index = positions[name]
        if (
            not isinstance(value, torch.Tensor)
            or value.ndim < 1
            or not len(value)
            or not isinstance(index, torch.Tensor)
            or index.ndim != 1
            or index.dtype != torch.long
            or len(index) != len(value)
        ):
            raise ValueError(
                "Each modality requires nonempty Tensor inputs and int64 positions [Nm]"
            )
        rows.append(index.detach().cpu())
    indices = torch.cat(rows)
    sorted_indices, order = indices.sort()
    if not torch.equal(sorted_indices, torch.arange(len(indices))):
        raise ValueError("Modality positions must partition the original rows")
    return order


class NamedBranches(nn.Module):
    """Compose encoder -> head -> normalization -> postprocess with explicit sharing.

    Tensor inputs produce named branch outputs. Grouped inputs use modality_routes:
    each modality maps to one branch (descriptor output) or a slot-to-branch map
    (named outputs). All modalities declare the same slots; each output restores
    original input row order [N,D]. Different slots may have different widths.

    execution_groups explicitly merges compatible modalities at selected stages.
    Without it, shared parameters execute separately per modality. Within one
    execution unit, identical module/adapter/input requests reuse stage outputs.
    Caches live only inside one forward. Feature outputs are encoder Tensor rows,
    available only without modality routing. No modality implies a retrieval role.
    """

    @property
    def input_layout(self):
        return "grouped" if self.modality_routes else "tensor"

    @property
    def input_modalities(self):
        return tuple(self.modality_routes or {})

    @property
    def output_layout(self):
        return (
            "named" if not self.modality_routes or self._named_routes else "descriptor"
        )

    def __init__(
        self,
        encoders: Mapping[str, nn.Module],
        heads: Mapping[str, nn.Module],
        branches: Mapping[str, Mapping | DescriptorBranch],
        *,
        normalizations: Mapping[str, nn.Module] | None = None,
        postprocessors: Mapping[str, nn.Module] | None = None,
        encoder_adapters: Mapping[str, Callable] | None = None,
        head_adapters: Mapping[str, Callable] | None = None,
        feature_outputs: Mapping[str, str] | None = None,
        modality_routes: Mapping[str, str | Mapping[str, str]] | None = None,
        execution_groups: Mapping[str, Sequence[Sequence[str]]] | None = None,
    ) -> None:
        super().__init__()
        self.encoders = _module_pool(encoders, "encoders")
        self.heads = _module_pool(heads, "heads")
        self.normalizations = _module_pool(normalizations or {}, "normalizations")
        self.postprocessors = _module_pool(postprocessors or {}, "postprocessors")
        self.encoder_adapters = _adapters(encoder_adapters, self.encoders)
        self.head_adapters = _adapters(head_adapters, self.heads)
        if not isinstance(branches, Mapping) or not branches:
            raise ValueError("Declare at least one named descriptor branch")
        self.branches = {}
        for name, specification in branches.items():
            if not isinstance(name, str) or not name or name != name.strip():
                raise ValueError("Branch output names must be nonempty strings")
            branch = (
                specification
                if isinstance(specification, DescriptorBranch)
                else DescriptorBranch(**specification)
            )
            for field, pool in (
                ("encoder", self.encoders),
                ("head", self.heads),
                ("normalization", self.normalizations),
                ("postprocess", self.postprocessors),
            ):
                reference = getattr(branch, field)
                if reference is not None and reference not in pool:
                    raise ValueError(
                        f"Branch {name} references unknown {field}: {reference}"
                    )
            head_dimension = getattr(self.heads[branch.head], "out_channels", None)
            head_adapter = self.head_adapters.get(branch.head)
            if (
                branch.dimension is not None
                and head_dimension is not None
                and (head_adapter is None or head_adapter is pooled_descriptor)
                and branch.dimension != head_dimension
            ):
                raise ValueError(
                    f"Branch {name} dimension differs from head.out_channels"
                )
            self.branches[name] = branch
        self.modality_routes = dict(modality_routes or {})
        self._routes, self._named_routes = self._validate_routes()
        self.execution_groups = self._validate_execution_groups(execution_groups)
        # Functions select tensors; module adapters may also own trainable state.
        self.encoder_adapter_modules = _adapter_modules(self.encoder_adapters, self)
        self.head_adapter_modules = _adapter_modules(self.head_adapters, self)
        self.feature_outputs = dict(feature_outputs or {})
        if self.modality_routes and self.feature_outputs:
            raise ValueError(
                "Routed descriptors do not expose unaligned feature outputs"
            )
        if self.feature_outputs.keys() & self.branches.keys():
            raise ValueError("Feature and descriptor output names must be distinct")
        for name, reference in self.feature_outputs.items():
            if (
                not isinstance(name, str)
                or not name
                or name != name.strip()
                or reference not in self.encoders
            ):
                raise ValueError("Feature outputs must name an existing encoder")

    def _validate_routes(self):
        routes, named = {}, None
        for modality, route in self.modality_routes.items():
            if not isinstance(modality, str) or not modality:
                raise ValueError("Modality names must be nonempty strings")
            is_named = isinstance(route, Mapping)
            if named is not None and named != is_named:
                raise ValueError("Cannot mix single and named modality routes")
            named = is_named
            slots = dict(route) if is_named else {"descriptor": route}
            if not slots or any(
                not isinstance(name, str) or not name for name in slots
            ):
                raise ValueError("Named modality routes need nonempty slot names")
            if any(
                not isinstance(name, str) or name not in self.branches
                for name in slots.values()
            ):
                raise ValueError("Each modality route must name an existing branch")
            if routes and set(slots) != set(next(iter(routes.values()))):
                raise ValueError("Modalities must expose identical output slots")
            routes[modality] = slots
        return routes, named

    def _validate_execution_groups(self, specification):
        if specification is None:
            return {}
        if not self.modality_routes:
            raise ValueError("execution_groups requires modality_routes")
        fields = {
            "encoders": "encoder",
            "heads": "head",
            "normalizations": "normalization",
            "postprocessors": "postprocess",
        }
        if not isinstance(specification, Mapping) or set(specification) - fields.keys():
            raise ValueError("Unknown execution_groups stage")
        result = {}
        for stage, groups in specification.items():
            if isinstance(groups, (str, bytes)) or not isinstance(groups, Sequence):
                raise ValueError("Execution groups must be sequences")
            seen, validated = set(), []
            for group in groups:
                if isinstance(group, (str, bytes)) or not isinstance(group, Sequence):
                    raise ValueError("Each execution group must be a modality sequence")
                if (
                    any(not isinstance(name, str) for name in group)
                    or len(group) < 2
                    or len(set(group)) != len(group)
                ):
                    raise ValueError("An execution group needs >=2 unique modalities")
                if set(group) - self._routes.keys() or seen & set(group):
                    raise ValueError(
                        "Execution groups have unknown or overlapping modalities"
                    )
                seen.update(group)
                for slot in next(iter(self._routes.values())):
                    references = [
                        getattr(self.branches[self._routes[name][slot]], fields[stage])
                        for name in group
                    ]
                    if references[0] is None or len(set(references)) != 1:
                        raise ValueError(
                            f"Execution group {stage}/{slot} requires identical module references"
                        )
                validated.append(tuple(group))
            result[stage] = tuple(validated)
        return result

    def _stage(self, stage, values, routes, sizes):
        field = {
            "encoders": "encoder",
            "heads": "head",
            "normalizations": "normalization",
            "postprocessors": "postprocess",
        }[stage]
        pool = getattr(self, stage)
        adapters = (
            self.encoder_adapters
            if stage == "encoders"
            else self.head_adapters
            if stage == "heads"
            else {}
        )
        requests = {}
        for modality, slots in routes.items():
            for slot, name in slots.items():
                reference = getattr(self.branches[name], field)
                requests[modality, slot] = (
                    None if reference is None else pool[reference],
                    adapters.get(reference),
                )
        return execute_stage(
            values, requests, self.execution_groups.get(stage, ()), sizes
        )

    def _forward_branches(self, groups, routes):
        sizes = {name: len(value) for name, value in groups.items()}
        values = {
            (modality, slot): groups[modality]
            for modality, slots in routes.items()
            for slot in slots
        }
        requests = {
            (modality, slot): (
                self.encoders[self.branches[name].encoder],
                self.encoder_adapters.get(self.branches[name].encoder),
            )
            for modality, slots in routes.items()
            for slot, name in slots.items()
        }
        for output, reference in self.feature_outputs.items():
            values[None, output] = groups[None]
            requests[None, output] = (
                self.encoders[reference],
                self.encoder_adapters.get(reference),
            )
        encoded = execute_stage(
            values, requests, self.execution_groups.get("encoders", ()), sizes
        )
        features = {output: encoded[None, output] for output in self.feature_outputs}
        values = self._stage("heads", encoded, routes, sizes)
        for (modality, slot), value in values.items():
            branch = self.branches[routes[modality][slot]]
            self._validate_descriptor(value, sizes[modality])
            if branch.dimension is not None and value.shape[1] != branch.dimension:
                raise ValueError(
                    "Descriptor head output differs from its declared dimension"
                )
        values = self._stage("normalizations", values, routes, sizes)
        values = self._stage("postprocessors", values, routes, sizes)
        for row, value in values.items():
            modality, slot = row
            self._validate_descriptor(value, sizes[modality])
            if self.branches[routes[modality][slot]].normalize:
                values[row] = F.normalize(value, dim=-1)
        return values, features

    @staticmethod
    def _validate_descriptor(value, count):
        if (
            not torch.is_tensor(value)
            or value.ndim != 2
            or not value.is_floating_point()
            or len(value) != count
        ):
            raise ValueError("Descriptor stages must retain floating [N,D] rows")

    def forward(
        self, inputs: torch.Tensor | Mapping
    ) -> dict[str, torch.Tensor] | torch.Tensor:
        if self.modality_routes:
            order = grouped_input_order(inputs, self.modality_routes)
            groups = inputs.get("inputs", inputs.get("images"))
            routes = {name: self._routes[name] for name in groups}
        else:
            if not torch.is_tensor(inputs) or inputs.ndim < 1:
                raise ValueError(
                    "NamedBranches expects an input Tensor with a batch axis"
                )
            groups, routes = (
                {None: inputs},
                {None: {name: name for name in self.branches}},
            )
            order = None
        values, features = self._forward_branches(groups, routes)
        outputs = {}
        for slot in next(iter(routes.values())):
            chunks = [values[name, slot] for name in groups]
            if len({value.shape[1] for value in chunks}) != 1:
                raise ValueError(
                    "Routed descriptors must share one embedding dimension per slot"
                )
            output = torch.cat(chunks) if order is not None else chunks[0]
            outputs[slot] = (
                output[order.to(output.device)] if order is not None else output
            )
        for name, value in features.items():
            if (
                not torch.is_tensor(value)
                or value.ndim < 1
                or len(value) != len(inputs)
            ):
                raise ValueError("Feature output must retain input Tensor rows")
            outputs[name] = value
        return outputs if self.output_layout == "named" else outputs["descriptor"]


def _build_pool(specifications: Mapping | None) -> dict[str, nn.Module]:
    return {
        name: build_component(spec) for name, spec in (specifications or {}).items()
    }


def _build_adapters(specifications: Mapping | None) -> dict[str, Callable]:
    return {
        name: resolve_component(value)
        if isinstance(value, str)
        else build_component(value)
        for name, value in (specifications or {}).items()
    }


def build_named_branches(
    encoders: Mapping,
    heads: Mapping,
    branches: Mapping,
    *,
    normalizations: Mapping | None = None,
    postprocessors: Mapping | None = None,
    encoder_adapters: Mapping | None = None,
    head_adapters: Mapping | None = None,
    feature_outputs: Mapping[str, str] | None = None,
    modality_routes: Mapping[str, str | Mapping[str, str]] | None = None,
    execution_groups: Mapping[str, Sequence[Sequence[str]]] | None = None,
    shared_encoders: Mapping | None = None,
) -> NamedBranches:
    """Build each local module pool once; branch references express YAML sharing."""
    shared = _build_pool(shared_encoders)
    encoder_pool = {}
    for name, specification in encoders.items():
        if isinstance(specification, Mapping) and "backbone" in specification:
            arguments = dict(specification)
            reference = arguments["backbone"]
            if isinstance(reference, Mapping) and set(reference) == {"ref"}:
                if reference["ref"] not in shared:
                    raise ValueError("Unknown shared encoder reference")
                arguments["backbone"] = shared[reference["ref"]]
            specification = arguments
        encoder_pool[name] = build_component(specification)
    return NamedBranches(
        encoders=encoder_pool,
        heads=_build_pool(heads),
        branches=branches,
        normalizations=_build_pool(normalizations),
        postprocessors=_build_pool(postprocessors),
        encoder_adapters=_build_adapters(encoder_adapters),
        head_adapters=_build_adapters(head_adapters),
        feature_outputs=feature_outputs,
        modality_routes=modality_routes,
        execution_groups=execution_groups,
    )
