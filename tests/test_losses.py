import torch

from aiu1.training.losses import AIU1Loss, psnr, ssim_score


def test_loss_and_metrics_are_finite():
    target = torch.rand(2, 3, 32, 32)
    pred = (target + 0.02 * torch.randn_like(target)).clamp(0, 1)
    loss = AIU1Loss()(pred, target)
    assert torch.isfinite(loss)
    assert psnr(pred, target) > 0
    assert -1 <= ssim_score(pred, target) <= 1.001
