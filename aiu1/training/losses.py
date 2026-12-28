"""Pixel, structural, gradient and Laplacian losses with optional HUD weighting."""
from __future__ import annotations
import torch
from torch import Tensor, nn
from torch.nn import functional as F


class AIU1Loss(nn.Module):
    def __init__(
        self,
        charbonnier_weight: float = 1.0,
        ssim_weight: float = 0.08,
        edge_weight: float = 0.05,
        laplacian_weight: float = 0.025,
        epsilon: float = 1e-3,
    ) -> None:
        super().__init__()
        self.charbonnier_weight = charbonnier_weight
        self.ssim_weight = ssim_weight
        self.edge_weight = edge_weight
        self.laplacian_weight = laplacian_weight
        self.epsilon = epsilon
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32) / 8.0
        sobel_y = sobel_x.t().contiguous()
        laplacian = torch.tensor([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=torch.float32) / 4.0
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))
        self.register_buffer("laplacian", laplacian.view(1, 1, 3, 3))

    @staticmethod
    def _weighted_mean(values: Tensor, weights: Tensor | None) -> Tensor:
        if weights is None:
            return values.mean()
        if weights.ndim != 4 or weights.shape[0] != values.shape[0] or weights.shape[-2:] != values.shape[-2:]:
            raise ValueError("pixel_weights must have shape [B, 1, H, W] or [B, C, H, W].")
        if weights.shape[1] not in {1, values.shape[1]}:
            raise ValueError("pixel_weights channel count must be 1 or match the loss map.")
        weights = weights.to(device=values.device, dtype=values.dtype)
        if not torch.isfinite(weights).all() or torch.any(weights < 0):
            raise ValueError("pixel_weights must be finite and non-negative.")
        expanded = weights.expand_as(values)
        return (values * expanded).sum() / expanded.sum().clamp_min(1e-8)

    def _ssim_loss_map(self, pred: Tensor, target: Tensor) -> Tensor:
        mu_x, mu_y = F.avg_pool2d(pred, 3, 1, 1), F.avg_pool2d(target, 3, 1, 1)
        sigma_x = F.avg_pool2d(pred * pred, 3, 1, 1) - mu_x.square()
        sigma_y = F.avg_pool2d(target * target, 3, 1, 1) - mu_y.square()
        sigma_xy = F.avg_pool2d(pred * target, 3, 1, 1) - mu_x * mu_y
        c1, c2 = 0.01**2, 0.03**2
        numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
        denominator = (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2)
        return 1.0 - (numerator / denominator.clamp_min(1e-8)).mean(dim=1, keepdim=True)

    def _edge_loss_map(self, pred: Tensor, target: Tensor) -> Tensor:
        pred_gray, target_gray = pred.mean(dim=1, keepdim=True), target.mean(dim=1, keepdim=True)
        px, py = F.conv2d(pred_gray, self.sobel_x, padding=1), F.conv2d(pred_gray, self.sobel_y, padding=1)
        tx, ty = F.conv2d(target_gray, self.sobel_x, padding=1), F.conv2d(target_gray, self.sobel_y, padding=1)
        return (px - tx).abs() + (py - ty).abs()

    def _laplacian_loss_map(self, pred: Tensor, target: Tensor) -> Tensor:
        channels = pred.shape[1]
        kernel = self.laplacian.expand(channels, 1, 3, 3).contiguous()
        pred_high = F.conv2d(pred, kernel, padding=1, groups=channels)
        target_high = F.conv2d(target, kernel, padding=1, groups=channels)
        return (pred_high - target_high).abs().mean(dim=1, keepdim=True)

    def forward(
        self,
        pred: Tensor,
        target: Tensor,
        pixel_weights: Tensor | None = None,
        hud_weight: float = 4.0,
    ) -> Tensor:
        if pred.shape != target.shape:
            raise ValueError("Prediction and target shapes must match.")
        if hud_weight < 1.0:
            raise ValueError("hud_weight must be >= 1.0.")
        if pixel_weights is not None:
            pixel_weights = pixel_weights * (hud_weight - 1.0) + 1.0
        charbonnier = self._weighted_mean(torch.sqrt((pred - target).square() + self.epsilon**2), pixel_weights)
        ssim = self._weighted_mean(self._ssim_loss_map(pred, target), pixel_weights)
        edge = self._weighted_mean(self._edge_loss_map(pred, target), pixel_weights)
        laplacian = self._weighted_mean(self._laplacian_loss_map(pred, target), pixel_weights)
        return (
            self.charbonnier_weight * charbonnier
            + self.ssim_weight * ssim
            + self.edge_weight * edge
            + self.laplacian_weight * laplacian
        )


@torch.no_grad()
def psnr(pred: Tensor, target: Tensor) -> float:
    mse = F.mse_loss(pred.float(), target.float()).item()
    if mse <= 1e-12:
        return float("inf")
    return 10.0 * torch.log10(torch.tensor(1.0 / mse)).item()


@torch.no_grad()
def ssim_score(pred: Tensor, target: Tensor) -> float:
    return float(1.0 - AIU1Loss()._ssim_loss_map(pred.float(), target.float()).mean().item())
