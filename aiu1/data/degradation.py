"""Online synthetic low-resolution generation using PyTorch only."""
from __future__ import annotations
import random
import torch
from torch import Tensor
from torch.nn import functional as F

TRAINING_SCALES: tuple[float, ...] = (1.5, 2.0, 1920.0 / 854.0, 3.0)

def _gaussian_blur(batch: Tensor, sigma: float) -> Tensor:
    channels = batch.shape[1]
    coords = torch.arange(-2, 3, device=batch.device, dtype=batch.dtype)
    kernel_1d = torch.exp(-(coords**2) / (2.0 * sigma * sigma))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    weight = kernel_2d.expand(channels, 1, 5, 5).contiguous()
    return F.conv2d(batch, weight, padding=2, groups=channels)

def degrade_batch(hr: Tensor, scale: float | None = None, randomize: bool = True) -> Tensor:
    """Create aligned low-quality input from a high-quality target.

    Training randomizes resampling, optical blur, quantization, noise and mild
    color changes. Validation deliberately uses a deterministic downsample.
    """
    if hr.ndim != 4 or hr.shape[1] != 3:
        raise ValueError("Expected an NCHW RGB batch.")
    if not torch.is_floating_point(hr):
        raise TypeError("Input batch must be floating point.")
    if hr.shape[-2] < 8 or hr.shape[-1] < 8:
        raise ValueError("HR patches must be at least 8x8.")
    if scale is None:
        scale = random.choice(TRAINING_SCALES) if randomize else 2.0
    if scale <= 1.0:
        raise ValueError("Scale must be greater than 1.")

    x = hr.clamp(0.0, 1.0)
    if randomize and random.random() < 0.45:
        x = _gaussian_blur(x, random.uniform(0.35, 1.2))
    h, w = x.shape[-2:]
    low_size = (max(4, round(h / scale)), max(4, round(w / scale)))
    interpolation = random.choice(("area", "bilinear", "bicubic")) if randomize else "bilinear"
    if interpolation == "area":
        low = F.interpolate(x, size=low_size, mode="area")
    else:
        low = F.interpolate(x, size=low_size, mode=interpolation, align_corners=False, antialias=True)

    if randomize:
        # Mild color response variation from different game render pipelines.
        gain = torch.empty((low.shape[0], 3, 1, 1), device=low.device, dtype=low.dtype).uniform_(0.96, 1.04)
        offset = torch.empty((low.shape[0], 3, 1, 1), device=low.device, dtype=low.dtype).uniform_(-0.015, 0.015)
        low = low * gain + offset
        # Quantization approximates low-bitrate color/detail loss without a slow
        # CPU PIL round-trip in the middle of GPU training.
        if random.random() < 0.45:
            levels = random.choice((32, 48, 64, 96, 128, 192))
            low = torch.round(low * levels) / levels
        if random.random() < 0.65:
            low = low + torch.randn_like(low) * random.uniform(0.0, 0.025)
    return low.clamp(0.0, 1.0)
