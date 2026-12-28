import torch
import torch.nn.functional as F
from aiu1.config import POWER_LEVELS, RESOLUTION_MODES
from aiu1.models import AIU1Net


def test_profile_and_power_counts_are_exact():
    assert len(RESOLUTION_MODES) == 4
    assert len(POWER_LEVELS) == 5


def test_model_supports_all_power_paths_and_fixed_profiles():
    torch.manual_seed(7)
    model = AIU1Net(channels=8).eval()
    source = torch.rand(1, 3, 24, 32)
    with torch.inference_mode():
        for power in POWER_LEVELS:
            output = model(source, (54, 72), power)
            assert tuple(output.shape) == (1, 3, 54, 72)
            assert torch.isfinite(output).all()
    bicubic = F.interpolate(source, size=(54, 72), mode="bicubic", align_corners=False)
    with torch.inference_mode():
        disabled = model(source, (54, 72), "Desativada")
    assert torch.allclose(disabled, bicubic.clamp(0, 1))
    with torch.inference_mode():
        assert not torch.allclose(model(source, (48, 64), "Leve"),
                                  model(source, (48, 64), "Equilibrada"))
        assert not torch.allclose(model(source, (48, 64), "Alta"),
                                  model(source, (48, 64), "Máxima"))


def test_subpixel_heads_create_high_resolution_samples():
    model = AIU1Net(channels=8).eval()
    seen = {}

    def record(key):
        def hook(_module, _inputs, output):
            seen[key] = tuple(output.shape)
            return None
        return hook

    model.reconstruction2.register_forward_hook(record("two"))
    model.reconstruction3.register_forward_hook(record("three"))
    model.max_refine3.register_forward_hook(record("refine"))
    source = torch.rand(1, 3, 24, 32)
    with torch.inference_mode():
        two = model(source, (48, 64), "Alta")
        three = model(source, (72, 96), "Máxima")
    assert tuple(two.shape) == (1, 3, 48, 64)
    assert tuple(three.shape) == (1, 3, 72, 96)
    assert seen["two"] == (1, 12, 24, 32)
    assert seen["three"] == (1, 27, 24, 32)
    assert seen["refine"] == (1, 27, 24, 32)


def test_854_profile_uses_3x_head_then_low_pass_resizes():
    model = AIU1Net(channels=8).eval()
    seen = {}

    def record(_module, _inputs, output):
        seen["three"] = tuple(output.shape)
        return None

    model.reconstruction3.register_forward_hook(record)
    source = torch.rand(1, 3, 480, 854)
    with torch.inference_mode():
        output = model(source, (1080, 1920), "Alta")
    assert tuple(output.shape) == (1, 3, 1080, 1920)
    assert seen["three"] == (1, 27, 480, 854)


def test_icnr_initialization_ties_subpixel_phases():
    model = AIU1Net(channels=8)
    for head, factor in (
        (model.reconstruction2, 2), (model.max_refine2, 2),
        (model.reconstruction3, 3), (model.max_refine3, 3),
    ):
        projection = head[-1]
        phase_count = factor * factor
        weights = projection.weight.detach().view(3, phase_count, *projection.weight.shape[1:])
        biases = projection.bias.detach().view(3, phase_count)
        assert torch.allclose(weights, weights[:, :1].expand_as(weights))
        assert torch.allclose(biases, biases[:, :1].expand_as(biases))


def test_four_real_resolution_profiles_produce_1080p():
    model = AIU1Net(channels=8).eval()
    examples = ((1280, 720), (960, 540), (854, 480), (640, 360))
    with torch.inference_mode():
        for width, height in examples:
            source = torch.rand(1, 3, height // 20, width // 20)
            output = model(source, (1080 // 20, 1920 // 20), "Máxima")
            assert tuple(output.shape) == (1, 3, 54, 96)


def test_ultra_performance_profile_is_exact_3x():
    profile = RESOLUTION_MODES["Ultra-desempenho"]
    assert (profile.input_width, profile.input_height) == (640, 360)
    assert (profile.output_width, profile.output_height) == (1920, 1080)
    assert profile.output_width / profile.input_width == 3.0
    assert profile.output_height / profile.input_height == 3.0


def test_first_step_backpropagates_to_feature_trunk():
    torch.manual_seed(12)
    model = AIU1Net(channels=8)
    source = torch.rand(1, 3, 24, 32)
    target = torch.rand(1, 3, 48, 64)
    prediction = model(source, (48, 64), "Equilibrada")
    (prediction - target).abs().mean().backward()
    assert model.stem.weight.grad is not None
    assert torch.isfinite(model.stem.weight.grad).all()
    assert model.stem.weight.grad.abs().sum() > 0


def test_model_backpropagates_for_non_integer_scale():
    model = AIU1Net(channels=8)
    source = torch.rand(1, 3, 20, 20)
    target = torch.rand(1, 3, 30, 30)
    result = model(source, (30, 30), "Máxima")
    (result - target).abs().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
