"""AIU1 SR network with learned 2x/3x sub-pixel reconstruction heads.

Most feature extraction happens at source resolution. Pixel-shuffle heads
synthesize high-frequency RGB detail before resizing to the exact target mode.
"""
from __future__ import annotations
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from aiu1.config import ACTIVE_BLOCKS, POWER_LEVELS


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.gate = nn.Sequential(
            nn.Conv2d(channels, hidden, 1), nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1), nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x * self.gate(self.pool(x))


class SpatialAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3), nn.Sigmoid()
        )

    def forward(self, x: Tensor) -> Tensor:
        mean = x.mean(dim=1, keepdim=True)
        maximum = x.amax(dim=1, keepdim=True)
        return x * self.gate(torch.cat((mean, maximum), dim=1))


class EfficientResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, groups=channels
        )
        self.expand = nn.Conv2d(channels, channels * 2, kernel_size=1)
        self.activation = nn.GELU()
        self.project = nn.Conv2d(channels * 2, channels, kernel_size=1)
        self.channel_attention = ChannelAttention(channels)
        self.spatial_attention = SpatialAttention()
        self.residual_scale = 0.2

    def forward(self, x: Tensor) -> Tensor:
        y = self.depthwise(x)
        y = self.project(self.activation(self.expand(y)))
        y = self.channel_attention(y)
        y = self.spatial_attention(y)
        return x + self.residual_scale * y


def _subpixel_head(channels: int, factor: int) -> nn.Sequential:
    """Predict factor² RGB subpixels per source pixel."""
    return nn.Sequential(
        nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
        nn.GELU(),
        nn.Conv2d(channels, 3 * factor * factor, kernel_size=1),
    )


def _refine_head(channels: int, subpixel_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(channels + subpixel_channels, channels, kernel_size=1),
        nn.GELU(),
        nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
        nn.GELU(),
        nn.Conv2d(channels, subpixel_channels, kernel_size=1),
    )


def _initialize_residual_projection(head: nn.Sequential) -> None:
    # Small but nonzero projections preserve a near-bicubic initial output
    # while allowing gradients to reach the feature trunk from the first step.
    final = head[-1]
    if isinstance(final, nn.Conv2d):
        nn.init.normal_(final.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(final.bias)


class AIU1Net(nn.Module):
    """Compact SR backbone with actual learned 2x and 3x pixel-shuffle detail."""

    def __init__(self, channels: int = 24, blocks: int = 6) -> None:
        super().__init__()
        if channels < 8 or blocks < 6:
            raise ValueError("AIU1Net requires channels >= 8 and at least 6 blocks.")
        self.stem = nn.Conv2d(3, channels, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList(
            EfficientResidualBlock(channels) for _ in range(blocks)
        )
        self.body_tail = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

        self.reconstruction2 = _subpixel_head(channels, 2)
        self.reconstruction3 = _subpixel_head(channels, 3)
        self.max_refine2 = _refine_head(channels, 12)
        self.max_refine3 = _refine_head(channels, 27)
        for head in (
            self.reconstruction2, self.reconstruction3,
            self.max_refine2, self.max_refine3,
        ):
            _initialize_residual_projection(head)

    def forward(
        self,
        x: Tensor,
        output_size: tuple[int, int],
        power: str = "Máxima",
    ) -> Tensor:
        if power not in POWER_LEVELS:
            raise ValueError(f"Unknown AIU1 power level: {power}")
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("Input must be NCHW RGB tensor.")
        if len(output_size) != 2 or min(output_size) <= 0:
            raise ValueError("output_size must be a positive (height, width) tuple.")

        base = F.interpolate(
            x, size=output_size, mode="bicubic", align_corners=False
        ).clamp(0.0, 1.0)
        if power == "Desativada":
            return base

        scale = max(output_size[0] / x.shape[-2], output_size[1] / x.shape[-1])
        factor = 2 if scale <= 2.0 else 3
        features = self.stem(x)
        for block in self.blocks[:ACTIVE_BLOCKS[power]]:
            features = block(features)
        features = features + self.body_tail(features) * 0.2

        if factor == 2:
            subpixels = self.reconstruction2(features)
            if power == "Máxima":
                subpixels = subpixels + 0.5 * self.max_refine2(
                    torch.cat((features, subpixels), dim=1)
                )
        else:
            subpixels = self.reconstruction3(features)
            if power == "Máxima":
                subpixels = subpixels + 0.5 * self.max_refine3(
                    torch.cat((features, subpixels), dim=1)
                )

        residual = F.pixel_shuffle(subpixels, factor)
        if residual.shape[-2:] != output_size:
            residual = F.interpolate(
                residual, size=output_size, mode="bilinear",
                align_corners=False, antialias=True,
            )
        return (base + residual).clamp(0.0, 1.0)
