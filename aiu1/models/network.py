"""AIU1 SR network with learned 2x/3x sub-pixel reconstruction heads.

Feature extraction remains at source resolution. ICNR-style phase initialization
reduces periodic PixelShuffle artifacts; only the final RGB residual is expanded.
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


def _initialize_residual_projection(head: nn.Sequential, factor: int) -> None:
    """ICNR phase tying: same small RGB projection for each shuffle phase."""
    final = head[-1]
    if not isinstance(final, nn.Conv2d):
        raise TypeError("Subpixel head must end with a Conv2d projection.")
    phase_count = factor * factor
    if final.out_channels != 3 * phase_count:
        raise ValueError("Subpixel projection channels do not match its PixelShuffle factor.")
    with torch.no_grad():
        base_weight = torch.empty_like(final.weight[:3])
        nn.init.normal_(base_weight, mean=0.0, std=1e-3)
        final.weight.copy_(base_weight.repeat_interleave(phase_count, dim=0))
        if final.bias is not None:
            base_bias = torch.zeros_like(final.bias[:3])
            final.bias.copy_(base_bias.repeat_interleave(phase_count, dim=0))


class AIU1Net(nn.Module):
    """Compact SR backbone with learned 2x/3x PixelShuffle residual branches."""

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
        _initialize_residual_projection(self.reconstruction2, 2)
        _initialize_residual_projection(self.max_refine2, 2)
        _initialize_residual_projection(self.reconstruction3, 3)
        _initialize_residual_projection(self.max_refine3, 3)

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
        # 854→1920 is ≈2.248x; using a 3x head there would create a
        # 1440p residual just to downsample it to 1080p.
        factor = 2 if scale <= 2.25 else 3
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
            # TorchScript ONNX export does not support interpolate(antialias=True).
            # A small depthwise box filter before a possible downscale reduces
            # aliasing using a standard Conv node supported by DirectML/ONNX.
            if residual.shape[-2] > output_size[0] or residual.shape[-1] > output_size[1]:
                channels = residual.shape[1]
                low_pass = residual.new_full((channels, 1, 3, 3), 1.0 / 9.0)
                residual = F.conv2d(residual, low_pass, padding=1, groups=channels)
            residual = F.interpolate(
                residual, size=output_size, mode="bilinear", align_corners=False
            )
        return (base + residual).clamp(0.0, 1.0)
