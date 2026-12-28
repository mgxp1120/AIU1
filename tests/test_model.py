import torch
import torch.nn.functional as F
from aiu1.config import POWER_LEVELS, RESOLUTION_MODES
from aiu1.models import AIU1Net

def test_profile_and_power_counts_are_exact():
    assert len(RESOLUTION_MODES) == 3
    assert len(POWER_LEVELS) == 5

def test_untrained_model_is_exactly_bicubic_at_every_power_level():
    torch.manual_seed(7)
    model = AIU1Net(channels=8).eval()
    source = torch.rand(1, 3, 24, 32)
    expected = (54, 72)
    baseline = F.interpolate(source, size=expected, mode="bicubic", align_corners=False).clamp(0, 1)
    with torch.inference_mode():
        for power in POWER_LEVELS:
            output = model(source, expected, power)
            assert tuple(output.shape) == (1, 3, *expected)
            torch.testing.assert_close(output, baseline, rtol=0, atol=0)

def test_power_paths_produce_distinct_learned_outputs():
    model = AIU1Net(channels=8).eval()
    # Simulate learned heads so this test verifies path selection, not random
    # initialization. Training starts from zero residual for baseline safety.
    with torch.no_grad():
        model.reconstruction[-1].weight.normal_(0.0, 0.02)
        model.reconstruction[-1].bias.zero_()
        model.max_refine[-1].weight.normal_(0.0, 0.02)
        model.max_refine[-1].bias.zero_()
    source = torch.rand(1, 3, 24, 32)
    with torch.inference_mode():
        outputs = {p: model(source, (54, 72), p) for p in POWER_LEVELS}
    assert not torch.allclose(outputs["Leve"], outputs["Equilibrada"])
    assert not torch.allclose(outputs["Alta"], outputs["Máxima"])

def test_reconstruction_heads_stay_at_input_resolution():
    model = AIU1Net(channels=8).eval()
    seen = {}
    def record_shape(key):
        def hook(_module, _inputs, output):
            seen[key] = tuple(output.shape)
            return None
        return hook
    with torch.no_grad():
        model.reconstruction[-1].weight.normal_(0.0, 0.02)
        model.max_refine[-1].weight.normal_(0.0, 0.02)
    model.reconstruction.register_forward_hook(record_shape("head"))
    model.max_refine.register_forward_hook(record_shape("refine"))
    source = torch.rand(1, 3, 24, 32)
    with torch.inference_mode():
        result = model(source, (1080, 1920), "Máxima")
    assert tuple(result.shape) == (1, 3, 1080, 1920)
    assert seen["head"] == (1, 3, 24, 32)
    assert seen["refine"] == (1, 3, 24, 32)

def test_model_backpropagates_from_bicubic_start():
    model = AIU1Net(channels=8)
    source = torch.rand(1, 3, 20, 20)
    target = torch.rand(1, 3, 40, 40)
    result = model(source, (40, 40), "Equilibrada")
    (result - target).abs().mean().backward()
    assert model.reconstruction[-1].weight.grad is not None
    assert torch.isfinite(model.reconstruction[-1].weight.grad).all()
