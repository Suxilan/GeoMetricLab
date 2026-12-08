"""Continuous pairwise sigmoid mathematics, independent of training runtimes."""

import math
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F


def modality_weights(modalities, mapping, default, *, device, ref_modalities=None):
    """Build directed [M,M] weights from opaque names; omitted pairs use default."""
    if modalities is None:
        if mapping is not None:
            raise ValueError("Modality pair weights require aligned modalities")
        return None
    references = modalities if ref_modalities is None else ref_modalities
    return torch.tensor(
        [
            [
                mapping.get(f"{source}->{target}", default)
                if mapping is not None
                else default
                for target in references
            ]
            for source in modalities
        ],
        device=device,
        dtype=torch.float32,
    ).reshape(len(modalities), len(references))


def validate_modality_weights(mapping, default):
    """Validate configured pair weights without interpreting modality names."""
    if not math.isfinite(default) or default < 0:
        raise ValueError("default_pair_weight must be finite and nonnegative")
    if mapping is not None:
        if not isinstance(mapping, Mapping) or any(
            not isinstance(name, str)
            or len(name.split("->")) != 2
            or not all(name.split("->"))
            or not math.isfinite(weight)
            or weight < 0
            for name, weight in mapping.items()
        ):
            raise ValueError(
                "modality_pair_weights requires src->dst nonnegative weights"
            )


class _PairCalibration(nn.Module):
    """One ordered pair's scalar calibration; keys live in a deterministic pool."""

    def __init__(self, scale, bias, learnable_scale, learnable_bias):
        super().__init__()
        for name, value, trainable in (
            ("logit_scale", math.log(scale), learnable_scale),
            ("logit_bias", bias, learnable_bias),
        ):
            tensor = torch.tensor(value, dtype=torch.float32)
            if trainable:
                self.register_parameter(name, nn.Parameter(tensor))
            else:
                self.register_buffer(name, tensor)


class SoftSigmoidLoss(nn.Module):
    """Evaluate directed soft targets [A,R] for query [A,D] and key [R,D] streams.

    Computation uses FP32 with autocast disabled. Targets must lie in [0,1] at
    known entries; unknown values never enter BCE. Zero-weight pairs are absent.
    mean averages weighted pairs, per_row averages nonempty row means,
    pos_neg_balanced averages active target partitions. per_modality_pair first
    averages sample-weighted pairs per ordered modality pair, then combines those
    groups with modality weights (once, rather than weighting group counts).
    per_modality_pair_row_sum instead sums valid weighted columns per query,
    averages queries with at least one active pair inside each ordered group,
    and combines groups with the same modality-weighted mean. It scales both
    positive and negative contributions with the observed candidate count.
    Unspecified modality pairs default to zero with a mapping, otherwise one.
    All reports are detached; empty loss retains both streams and parameters.
    """

    def __init__(
        self,
        *,
        normalize=True,
        init_logit_scale=10.0,
        learnable_scale=True,
        max_logit_scale=100.0,
        init_logit_bias=-10.0,
        learnable_bias=True,
        reduction="mean",
        pos_threshold=0.0,
        modality_pair_weights=None,
        default_pair_weight=None,
        pair_calibration=None,
    ):
        super().__init__()
        if reduction not in {
            "mean",
            "per_row",
            "per_modality_pair",
            "per_modality_pair_row_sum",
            "pos_neg_balanced",
        }:
            raise ValueError("Unknown soft sigmoid reduction")
        if (
            not math.isfinite(init_logit_scale)
            or init_logit_scale <= 0
            or not math.isfinite(max_logit_scale)
            or max_logit_scale <= 0
            or not math.isfinite(init_logit_bias)
            or not math.isfinite(pos_threshold)
        ):
            raise ValueError(
                "Scale, bias and threshold must be finite; scales positive"
            )
        if any(
            type(value) is not bool
            for value in (normalize, learnable_scale, learnable_bias)
        ):
            raise TypeError("Normalization and learnability flags must be bool")
        self.normalize = normalize
        self.max_logit_scale = max_logit_scale
        self.reduction = reduction
        self.pos_threshold = pos_threshold
        self.modality_pair_weights = (
            None if modality_pair_weights is None else dict(modality_pair_weights)
        )
        self.default_pair_weight = (
            (1.0 if modality_pair_weights is None else 0.0)
            if default_pair_weight is None
            else default_pair_weight
        )
        validate_modality_weights(modality_pair_weights, self.default_pair_weight)
        scale = torch.tensor(math.log(init_logit_scale), dtype=torch.float32)
        bias = torch.tensor(init_logit_bias, dtype=torch.float32)
        if learnable_scale and pair_calibration is None:
            self.logit_scale = nn.Parameter(scale)
        else:
            self.register_buffer("logit_scale", scale)
        if learnable_bias and pair_calibration is None:
            self.logit_bias = nn.Parameter(bias)
        else:
            self.register_buffer("logit_bias", bias)

        self.calibration_pairs = ()
        self.calibrations = nn.ModuleList()
        self.calibration_settings = []
        if pair_calibration is not None:
            if not isinstance(pair_calibration, Mapping) or not pair_calibration:
                raise ValueError("pair_calibration must map ordered pairs to settings")
            validate_modality_weights(dict.fromkeys(pair_calibration, 1.0), 0)
            self.calibration_pairs = tuple(sorted(pair_calibration))
            missing = {
                pair
                for pair, weight in (self.modality_pair_weights or {}).items()
                if weight > 0 and pair not in pair_calibration
            }
            if missing:
                raise ValueError(
                    f"Active modality pairs lack pair_calibration: {sorted(missing)}"
                )
            allowed = {
                "init_logit_scale",
                "init_logit_bias",
                "learnable_scale",
                "learnable_bias",
            }
            for pair in self.calibration_pairs:
                options = pair_calibration[pair]
                if not isinstance(options, Mapping) or set(options) - allowed:
                    raise ValueError("Invalid ordered-pair calibration settings")
                scale = options.get("init_logit_scale", init_logit_scale)
                bias = options.get("init_logit_bias", init_logit_bias)
                ls = options.get("learnable_scale", learnable_scale)
                lb = options.get("learnable_bias", learnable_bias)
                if (
                    not math.isfinite(scale)
                    or scale <= 0
                    or not math.isfinite(bias)
                    or type(ls) is not bool
                    or type(lb) is not bool
                ):
                    raise ValueError("Invalid ordered-pair scale, bias or learnability")
                self.calibrations.append(_PairCalibration(scale, bias, ls, lb))
                self.calibration_settings.append((pair, scale, bias, ls, lb))

    def extra_repr(self):
        return str(
            (
                self.normalize,
                self.max_logit_scale,
                self.reduction,
                self.pos_threshold,
                self.modality_pair_weights,
                self.default_pair_weight,
                tuple(self.calibration_settings),
            )
        )

    def forward(
        self,
        query,
        key,
        targets,
        known,
        *,
        pair_weights=None,
        modalities=None,
        modality_pair_matrix=None,
        ref_modalities=None,
    ):
        """Return scalar loss and detached similarities; matrices address [A,R]."""
        if (
            query.ndim != 2
            or key.ndim != 2
            or key.shape[1] != query.shape[1]
            or not query.is_floating_point()
            or not key.is_floating_point()
            or query.device != key.device
        ):
            raise ValueError("query and key must be aligned floating [M,D] streams")
        count = len(query)
        shape = (count, len(key))
        if known.shape != shape or known.dtype != torch.bool or targets.shape != shape:
            raise ValueError("targets and bool known must align [A,R]")
        if modalities is not None and (
            isinstance(modalities, (str, bytes))
            or len(modalities) != count
            or any(not isinstance(name, str) or not name for name in modalities)
        ):
            raise ValueError("modalities must contain M nonempty strings")
        if ref_modalities is None and modalities is not None:
            if len(key) != count:
                raise ValueError(
                    "Rectangular modality supervision requires ref_modalities"
                )
            ref_modalities = modalities
        if ref_modalities is not None and (
            isinstance(ref_modalities, (str, bytes))
            or len(ref_modalities) != len(key)
            or any(not isinstance(name, str) or not name for name in ref_modalities)
        ):
            raise ValueError("ref_modalities must contain R nonempty strings")
        if not torch.isfinite(query).all() or not torch.isfinite(key).all():
            raise ValueError("Descriptor streams must be finite")
        if (
            self.reduction in {"per_modality_pair", "per_modality_pair_row_sum"}
            and modalities is None
        ):
            raise ValueError(f"{self.reduction} requires modalities")
        with torch.autocast(query.device.type, enabled=False):
            q, k = query.float(), key.float()
            if self.normalize:
                q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
            similarities = q @ k.T
            scale = (
                self.logit_scale.float().clamp(max=math.log(self.max_logit_scale)).exp()
            )
            bias = self.logit_bias.float()
            calibration_mask = torch.ones(shape, device=query.device, dtype=torch.bool)
            pair_reports = {}
            parameter_zero = (scale + bias) * 0
            if self.calibration_pairs:
                if modalities is None or ref_modalities is None:
                    raise ValueError("Ordered-pair calibration requires modalities")
                calibration_mask = torch.zeros(
                    shape, device=query.device, dtype=torch.bool
                )
                scale = scale.expand(shape)
                bias = bias.expand(shape)
                for pair, calibration in zip(self.calibration_pairs, self.calibrations):
                    source, target = pair.split("->")
                    rows = torch.tensor(
                        [name == source for name in modalities],
                        device=query.device,
                        dtype=torch.bool,
                    )
                    cols = torch.tensor(
                        [name == target for name in ref_modalities],
                        device=query.device,
                        dtype=torch.bool,
                    )
                    mask = rows[:, None] & cols[None, :]
                    tau = (
                        calibration.logit_scale.float()
                        .clamp(max=math.log(self.max_logit_scale))
                        .exp()
                    )
                    offset = calibration.logit_bias.float()
                    scale, bias = (
                        torch.where(mask, tau, scale),
                        torch.where(mask, offset, bias),
                    )
                    calibration_mask |= mask
                    parameter_zero = parameter_zero + (tau + offset) * 0
                    pair_reports[f"logit_scale/{pair}"] = tau.detach()
                    pair_reports[f"logit_bias/{pair}"] = offset.detach()
            logits = scale * similarities + bias
            targets = targets.to(device=query.device, dtype=torch.float32)
            known = known.to(query.device)
            if (
                not torch.isfinite(targets[known]).all()
                or ((targets[known] < 0) | (targets[known] > 1)).any()
            ):
                raise ValueError("Known targets must be finite probabilities")
            weights = (
                torch.ones(shape, device=query.device)
                if pair_weights is None
                else pair_weights.to(query.device).float()
            )
            modal = modality_pair_matrix
            if modal is None:
                modal = modality_weights(
                    modalities,
                    self.modality_pair_weights,
                    self.default_pair_weight,
                    device=query.device,
                    ref_modalities=ref_modalities,
                )
            if modal is None:
                modal = torch.full_like(weights, self.default_pair_weight)
            else:
                modal = modal.to(device=query.device, dtype=torch.float32)
            for value in (weights, modal):
                if (
                    value.shape != shape
                    or not torch.isfinite(value).all()
                    or (value < 0).any()
                ):
                    raise ValueError("Pair weights must be finite nonnegative [A,R]")
            active = known & (weights > 0) & (modal > 0)
            if self.calibration_pairs and (active & ~calibration_mask).any():
                raise ValueError("Active modality pairs lack pair_calibration")
            # Unknown NaN targets must not contaminate even a masked BCE path.
            losses = F.binary_cross_entropy_with_logits(
                logits, targets.masked_fill(~active, 0), reduction="none"
            )
            zero = (q.sum() + k.sum()) * 0 + parameter_zero
            effective = (weights * modal).masked_fill(~active, 0)

            def mean(mask, weight=effective):
                selected = weight.masked_fill(~mask, 0)
                return (losses * selected).sum() / selected.sum().clamp_min(
                    torch.finfo(torch.float32).tiny
                )

            if not active.any():
                loss = zero
            elif self.reduction == "mean":
                loss = mean(active)
            elif self.reduction == "per_row":
                denominator = effective.sum(dim=1)
                rows = denominator > 0
                loss = (
                    (losses * effective).sum(dim=1)[rows] / denominator[rows]
                ).mean()
            elif self.reduction == "pos_neg_balanced":
                parts = [
                    mask
                    for mask in (
                        active & (targets > self.pos_threshold),
                        active & (targets <= self.pos_threshold),
                    )
                    if mask.any()
                ]
                loss = torch.stack([mean(mask) for mask in parts]).mean()
            else:
                means, group_weights = [], []
                for source in sorted(set(modalities)):
                    rows = torch.tensor(
                        [name == source for name in modalities],
                        device=query.device,
                        dtype=torch.bool,
                    )
                    for target in sorted(set(ref_modalities)):
                        cols = torch.tensor(
                            [name == target for name in ref_modalities],
                            device=query.device,
                        )
                        mask = active & rows[:, None] & cols[None, :]
                        if mask.any():
                            if self.reduction == "per_modality_pair_row_sum":
                                row_losses = (
                                    (losses * weights).masked_fill(~mask, 0).sum(dim=1)
                                )
                                means.append(row_losses[mask.any(dim=1)].mean())
                            else:
                                means.append(mean(mask, weights))
                            group_weights.append(modal[mask].mean())
                group_weights = torch.stack(group_weights)
                loss = (torch.stack(means) * group_weights).sum() / group_weights.sum()
            reports = {
                "logit_scale": (
                    scale[active].mean()
                    if self.calibration_pairs and active.any()
                    else scale.mean()
                    if scale.numel()
                    else zero
                ).detach(),
                "logit_bias": (
                    bias[active].mean()
                    if self.calibration_pairs and active.any()
                    else bias.mean()
                    if bias.numel()
                    else zero
                ).detach(),
                **pair_reports,
                "active_pairs": active.sum().to(torch.float32).detach(),
            }
            for name, mask in (
                ("pos_mean_sim", active & (targets > self.pos_threshold)),
                ("neg_mean_sim", active & (targets <= self.pos_threshold)),
            ):
                reports[name] = (
                    similarities[mask].mean() if mask.any() else zero
                ).detach()
            return {"loss": loss + zero, **reports}
