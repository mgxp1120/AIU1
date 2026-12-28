"""Online synthetic low-resolution generation using PyTorch only."""

from __future__ import annotations

import random

import torch
from torch import Tensor
from torch.nn import functional as F


TRAINING_SCALES: tuple[float, ...] = (1.5, 2.0, 1920.0 / 854.0)


def _gaussian_blur(batch: Tensor, sigma: float) -> Tensor:
    channels = batch.shape[1]
    coords = torch.arange(-2, 3, device=batch.device, dtype=batch.dtype)
    kernel_1d = torch.exp(-(coords**2) / (2.0 * sigma * sigma))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    weight = kernel_2d.expand(channels, 1, 5, 5).contiguous()
    return F.conv2d(batch, weight, padding=2, groups=channels)


def degrade_batch(hr: Tensor, scale: float | None = None) -> Tensor:
    """Create an aligned LR batch with randomized blur, resize and noise."""
    if hr.ndim != 4 or hr.shape[1] != 3:
        raise ValueError("Expected an NCHW RGB batch.")
    if not torch.is_floating_point(hr):
        raise TypeError("Input batch must be floating point.")
    if hr.shape[-2] < 8 or hr.shape[-1] < 8:
        raise ValueError("HR patches must be at least 8x8.")

    scale = scale or random.choice(TRAINING_SCALES)
    if scale <= 1.0:
        raise ValueError("Scale must be greater than 1.")
    x = hr.clamp(0.0, 1.0)
    if random.random() < 0.45:
        x = _gaussian_blur(x, random.uniform(0.35, 1.2))

    h, w = x.shape[-2:]
    low_size = (max(4, round(h / scale)), max(4, round(w / scale)))
    interpolation = random.choice(("area", "bilinear", "bicubic"))
    if interpolation == "area":
        low = F.interpolate(x, size=low_size, mode="area")
    else:
        low = F.interpolate(
            x, size=low_size, mode=interpolation,
            align_corners=False, antialias=True
        )

    gain = torch.empty(
        (low.shape[0], 3, 1, 1), device=low.device, dtype=low.dtype
    ).uniform_(0.96, 1.04)
    offset = torch.empty(
        (low.shape[0], 3, 1, 1), device=low.device, dtype=low.dtype
    ).uniform_(-0.015, 0.015)
    low = low * gain + offset
    if random.random() < 0.65:
        low = low + torch.randn_like(low) * random.uniform(0.0, 0.025)
    return low.clamp(0.0, 1.0)
