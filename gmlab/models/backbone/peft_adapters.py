"""Native PEFT adapter injection and explicit views over one frozen backbone."""

from collections.abc import Sequence

from torch import nn


def adapter_names(adapters):
    """Validate names before model mutation; None retains native default keys."""
    if adapters is None:
        return None
    if isinstance(adapters, (str, bytes)) or not isinstance(adapters, Sequence):
        raise ValueError("adapters must be a sequence of names")
    names = tuple(adapters)
    if (
        not names
        or any(not isinstance(name, str) or not name or "." in name for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("adapters must contain unique nonempty module names")
    return names


def inject_adapters(model, config, names):
    """Inject native LoRA in place; the wrapper is a control handle, not a child."""
    from copy import deepcopy
    from peft import get_peft_model

    wrapper = get_peft_model(
        model, config, adapter_name="default" if names is None else names[0]
    )
    for name in () if names is None else names[1:]:
        wrapper.add_adapter(name, deepcopy(config))
    for name, parameter in model.named_parameters():
        parameter.requires_grad_("lora_" in name)
    return wrapper


def select_adapter(backbone, adapter):
    """Select one adapter while preserving all explicit parameter freeze choices.

    PEFT set_adapter changes requires_grad on every adapter. Restore the caller's
    flags so inactive adapters remain eligible for backward from earlier forwards.
    This also preserves optimizer-prefix freezing. Shared views execute serially.
    """
    names = backbone.adapters
    if names is None:
        if adapter not in (None, "default"):
            raise ValueError("Single-adapter mode accepts None or default")
        return
    if adapter not in names:
        raise ValueError("Multi-adapter mode requires an explicit declared adapter")
    flags = [(p, p.requires_grad) for p in backbone.dino.parameters()]
    try:
        backbone._peft_control.set_adapter(adapter)
    finally:
        for parameter, flag in flags:
            parameter.requires_grad_(flag)


class PEFTAdapterView(nn.Module):
    """Expose one named adapter of an existing backbone without copying weights."""

    def __init__(self, backbone, adapter):
        super().__init__()
        if not isinstance(backbone, nn.Module) or not hasattr(backbone, "adapters"):
            raise TypeError("Adapter view requires a PEFT adapter-aware backbone")
        names = backbone.adapters
        if adapter not in (("default",) if names is None else names):
            raise ValueError("Adapter view requires a declared adapter")
        self.backbone = backbone
        self.adapter = adapter
        self.out_channels = backbone.out_channels

    def forward(self, inputs):
        return self.backbone(inputs, adapter=self.adapter)
