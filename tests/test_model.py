import torch
import torch.nn.functional as F
from aiu1.config import POWER_LEVELS, RESOLUTION_MODES
from aiu1.models import AIU1Net


def test_profile_and_power_counts_are_exact():
    assert len(RESOLUTION_MODES) == 3
    assert len(POWER_LEVELS) == 5


def test_model_supports_non_integer_output_and_all_power_paths():
    torch.manual_seed(7)
    model = AIU1Net(channels=8).eval()
    source = torch.rand(1, 3, 24, 32)
    expected = (54, 72)
    outputs = {}
    with torch.inference_mode():
        for power in POWER_LEVELS:
            outputs[power] = model(source, expected, power)
    assert all(tuple(t.shape) == (1, 3, *expected) for t in outputs.values())
    bicubic = F.interpolate(source, size=expected, mode="bicubic", align_corners=False)
    assert torch.allclose(outputs["Desativada"], bicubic.clamp(0, 1))
    assert not torch.allclose(outputs["Leve"], outputs["Equilibrada"])
    assert not torch.allclose(outputs["Alta"], outputs["Máxima"])


def test_reconstruction_heads_stay_at_input_resolution():
    model = AIU1Net(channels=8).eval()
    seen = {}

    def record_shape(key):
        def hook(_module, _inputs, output):
            seen[key] = tuple(output.shape)
            # Returning None is important: forward hooks must not replace
            # the module output with the metadata they record.
            return None
        return hook

    model.reconstruction.register_forward_hook(record_shape("head"))
    model.max_refine.register_forward_hook(record_shape("refine"))
    source = torch.rand(1, 3, 24, 32)
    with torch.inference_mode():
        result = model(source, (1080, 1920), "Máxima")
    assert tuple(result.shape) == (1, 3, 1080, 1920)
    assert seen["head"] == (1, 3, 24, 32)
    assert seen["refine"] == (1, 3, 24, 32)


def test_model_backpropagates():
    model = AIU1Net(channels=8)
    source = torch.rand(1, 3, 20, 20)
    target = torch.rand(1, 3, 40, 40)
    result = model(source, (40, 40), "Equilibrada")
    (result - target).abs().mean().backward()
    assert any(p.grad is not None for p in model.parameters())
