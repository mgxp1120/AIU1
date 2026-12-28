import torch
from aiu1.training.losses import AIU1Loss, psnr, ssim_score

def test_loss_and_metrics_are_finite():
    target = torch.rand(2, 3, 32, 32)
    pred = (target + 0.02 * torch.randn_like(target)).clamp(0, 1)
    loss = AIU1Loss()(pred, target)
    assert torch.isfinite(loss)
    assert psnr(pred, target) > 0
    assert -1 <= ssim_score(pred, target) <= 1.001

def test_laplacian_loss_matches_identical_images_and_backpropagates():
    target = torch.rand(2, 3, 32, 32)
    exact = AIU1Loss()._laplacian_loss_map(target, target)
    assert torch.allclose(exact, torch.zeros_like(exact))
    prediction = (target + 0.05 * torch.randn_like(target)).requires_grad_()
    loss = AIU1Loss()(prediction, target)
    loss.backward()
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()
    assert prediction.grad.abs().sum() > 0
