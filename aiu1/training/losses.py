"""Pixel, structural and gradient losses for spatial SR."""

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
        epsilon: float = 1e-3,
    ) -> None:
        super().__init__()
        self.charbonnier_weight = charbonnier_weight
        self.ssim_weight = ssim_weight
        self.edge_weight = edge_weight
        self.epsilon = epsilon
        sobel_x = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32
        ) / 8.0
        sobel_y = sobel_x.t().contiguous()
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))

    def _ssim_loss(self, pred: Tensor, target: Tensor) -> Tensor:
        mu_x = F.avg_pool2d(pred, 3, stride=1, padding=1)
        mu_y = F.avg_pool2d(target, 3, stride=1, padding=1)
        sigma_x = F.avg_pool2d(pred * pred, 3, 1, 1) - mu_x.square()
        sigma_y = F.avg_pool2d(target * target, 3, 1, 1) - mu_y.square()
        sigma_xy = F.avg_pool2d(pred * target, 3, 1, 1) - mu_x * mu_y
        c1, c2 = 0.01**2, 0.03**2
        numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
        denominator = (mu_x.square() + mu_y.square() + c1) * (
            sigma_x + sigma_y + c2
        )
        return 1.0 - (numerator / denominator.clamp_min(1e-8)).mean()

    def _edge_loss(self, pred: Tensor, target: Tensor) -> Tensor:
        pred_gray = pred.mean(dim=1, keepdim=True)
        target_gray = target.mean(dim=1, keepdim=True)
        px = F.conv2d(pred_gray, self.sobel_x, padding=1)
        py = F.conv2d(pred_gray, self.sobel_y, padding=1)
        tx = F.conv2d(target_gray, self.sobel_x, padding=1)
        ty = F.conv2d(target_gray, self.sobel_y, padding=1)
        return F.l1_loss(px, tx) + F.l1_loss(py, ty)

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        if pred.shape != target.shape:
            raise ValueError("Prediction and target shapes must match.")
        charbonnier = torch.sqrt((pred - target).square() + self.epsilon**2).mean()
        return (
            self.charbonnier_weight * charbonnier
            + self.ssim_weight * self._ssim_loss(pred, target)
            + self.edge_weight * self._edge_loss(pred, target)
        )


@torch.no_grad()
def psnr(pred: Tensor, target: Tensor) -> float:
    mse = F.mse_loss(pred.float(), target.float()).item()
    if mse <= 1e-12:
        return float("inf")
    return 10.0 * torch.log10(torch.tensor(1.0 / mse)).item()


@torch.no_grad()
def ssim_score(pred: Tensor, target: Tensor) -> float:
    return float(1.0 - AIU1Loss()._ssim_loss(pred.float(), target.float()).item())
