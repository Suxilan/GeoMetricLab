"""Odd extension of a positive power with a finite slope at the origin."""

import torch


def signed_power(x: torch.Tensor, exponent: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute sign(x)*abs(x)**exponent, linearly continued within +/-eps.

    eps is in the units of x: for an inverse power it bounds the derivative
    near a cancelling spatial moment. Use FP32 even under mixed precision.
    """
    x = x.float()
    return x * x.abs().clamp_min(eps).pow(exponent.float() - 1)
