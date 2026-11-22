"""
Fine-tuning CNN Image Retrieval with No Human Annotation

Paper: https://arxiv.org/abs/1711.02512
Code repo: https://cmp.felk.cvut.cz/cnnimageretrieval/

Reference:
@article{radenovic2018fine,
    title={Fine-tuning CNN image retrieval with no human annotation},
    author={Radenovi{\'c}, Filip and Tolias, Giorgos and Chum, Ond{\v{r}}ej},
    journal={IEEE transactions on pattern analysis and machine intelligence},
    volume={41},
    number={7},
    pages={1655--1668},
    year={2018},
    publisher={IEEE}
}

"""

import torch
from torch import nn
from torch.nn import functional as F

from .base import AggregatorBase
from ..modules.signed_power import signed_power


# Adapted from cnnimageretrieval-pytorch (MIT).
# Copyright (c) 2016-2019 VRG, CTU Prague
# See LICENSES/GeM.txt and NOTICE for the retained license.
# https://github.com/filipradenovic/cnnimageretrieval-pytorch/blob/master/cirtorch/layers/pooling.py
class GeM(AggregatorBase):
    """Generalized Mean Pooling (GeM) Aggregator.

    Paper: Fine-tuning CNN Image Retrieval with No Human Annotation (TPAMI 2018)

    Args:
        p (float): Initial power value. Defaults to 3.0.
        eps (float): Epsilon for numerical stability. Defaults to 1e-6.
        mode (str): Default "clamp" matches the official GeM operator.
            "signed" pools positive and negative magnitudes separately with the
            same exponent, then subtracts their pooled values.

    The exponent is an unconstrained shared parameter, as in the original.
    Callers must keep it away from zero and choose suitable optimizer settings.
    Both modes return a [B,C] descriptor and the shared exponent for observation.
    """

    def __init__(
        self,
        in_channels: int | None = None,
        p: float = 3.0,
        eps: float = 1e-6,
        mode: str = "clamp",
    ) -> None:
        super().__init__(in_channels=in_channels)
        self.out_channels = in_channels
        self.p = nn.Parameter(torch.full((1,), float(p)))
        self.eps = eps
        if mode not in {"clamp", "signed"}:
            raise ValueError(f"Unsupported GeM mode: {mode!r}")
        self.mode = mode

    def _pow_input(self, x: torch.Tensor) -> torch.Tensor:
        return x.clamp_min(self.eps)

    def _pool_side(self, values: torch.Tensor) -> torch.Tensor:
        """Average over all patches, including zeros on the inactive side."""
        moment = signed_power(values, self.p, self.eps).mean(dim=(-2, -1))
        return signed_power(moment, self.p.reciprocal(), self.eps)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Forward pass.

        Args:
            x (torch.Tensor): Input tensor of shape (B, C, H, W).

        Returns:
            Descriptor [B,C] and differentiable global exponent p [1,1,1].
        """
        if self.mode == "signed":
            x = x.float()
            positive = self._pool_side(x.clamp_min(0))
            negative = self._pool_side((-x).clamp_min(0))
            descriptor = positive - negative
        else:
            powered = self._pow_input(x).pow(self.p)
            pooled = F.avg_pool2d(powered, x.shape[-2:])
            descriptor = pooled.pow(1.0 / self.p).flatten(1)
        return descriptor, {"p": self.p.view(1, 1, 1)}
