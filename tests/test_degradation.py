import torch

from aiu1.data.degradation import TRAINING_SCALES, degrade_batch


def test_degradation_generates_valid_lr_batch():
    torch.manual_seed(1)
    hr = torch.rand(2, 3, 96, 96)
    for scale in TRAINING_SCALES:
        lr = degrade_batch(hr, scale=scale)
        assert lr.shape[0] == hr.shape[0] and lr.shape[1] == 3
        assert lr.shape[-2] < hr.shape[-2] and lr.shape[-1] < hr.shape[-1]
        assert torch.isfinite(lr).all()
        assert float(lr.min()) >= 0.0 and float(lr.max()) <= 1.0


def test_fixed_validation_degradation_is_repeatable():
    hr = torch.rand(1, 3, 64, 64)
    first = degrade_batch(hr, scale=2.0, randomize=False)
    second = degrade_batch(hr, scale=2.0, randomize=False)
    assert torch.equal(first, second)


def test_degradation_rejects_invalid_channels():
    try:
        degrade_batch(torch.rand(1, 1, 32, 32))
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid channel count was accepted.")
