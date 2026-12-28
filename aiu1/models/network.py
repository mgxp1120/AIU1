"""AIU1 spatial SR model with a bicubic-preserving residual initialization."""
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
        self.gate = nn.Sequential(nn.Conv2d(2, 1, kernel_size=7, padding=3), nn.Sigmoid())
    def forward(self, x: Tensor) -> Tensor:
        mean = x.mean(dim=1, keepdim=True)
        maximum = x.amax(dim=1, keepdim=True)
        return x * self.gate(torch.cat((mean, maximum), dim=1))

class EfficientResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        expanded = channels * 2
        self.depthwise = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.expand = nn.Conv2d(channels, expanded, kernel_size=1)
        self.activation = nn.GELU()
        self.project = nn.Conv2d(expanded, channels, kernel_size=1)
        self.channel_attention = ChannelAttention(channels)
        self.spatial_attention = SpatialAttention()
        self.residual_scale = 0.2
    def forward(self, x: Tensor) -> Tensor:
        y = self.depthwise(x)
        y = self.project(self.activation(self.expand(y)))
        y = self.channel_attention(y)
        y = self.spatial_attention(y)
        return x + self.residual_scale * y

class AIU1Net(nn.Module):
    """Learned residual over bicubic, with no random untrained image corruption."""
    def __init__(self, channels: int = 24, blocks: int = 6) -> None:
        super().__init__()
        if channels < 8 or blocks < 6:
            raise ValueError("AIU1Net requires channels >= 8 and at least 6 blocks.")
        self.stem = nn.Conv2d(3, channels, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList(EfficientResidualBlock(channels) for _ in range(blocks))
        self.body_tail = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.reconstruction = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.GELU(),
            nn.Conv2d(channels, 3, kernel_size=1),
        )
        self.max_refine = nn.Sequential(
            nn.Conv2d(channels + 3, channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.GELU(),
            nn.Conv2d(channels, 3, kernel_size=1),
        )
        # Crucial stability property: before learning, every power level is
        # exactly bicubic. The network must earn every deviation from baseline.
        nn.init.zeros_(self.reconstruction[-1].weight)
        nn.init.zeros_(self.reconstruction[-1].bias)
        nn.init.zeros_(self.max_refine[-1].weight)
        nn.init.zeros_(self.max_refine[-1].bias)

    def forward(self, x: Tensor, output_size: tuple[int, int], power: str = "Máxima") -> Tensor:
        if power not in POWER_LEVELS:
            raise ValueError(f"Unknown AIU1 power level: {power}")
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("Input must be NCHW RGB tensor.")
        if len(output_size) != 2 or min(output_size) <= 0:
            raise ValueError("output_size must be a positive (height, width) tuple.")
        base = F.interpolate(x, size=output_size, mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        if power == "Desativada":
            return base
        features = self.stem(x)
        for block in self.blocks[:ACTIVE_BLOCKS[power]]:
            features = block(features)
        features = features + self.body_tail(features) * 0.2
        residual = self.reconstruction(features)
        if power == "Máxima":
            residual = residual + 0.5 * self.max_refine(torch.cat((features, residual), dim=1))
        residual = F.interpolate(residual, size=output_size, mode="bilinear", align_corners=False)
        return (base + residual).clamp(0.0, 1.0)
