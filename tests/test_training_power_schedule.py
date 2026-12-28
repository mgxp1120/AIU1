from collections import Counter

from aiu1.training.train import TRAINABLE_POWERS, training_configuration_for_step
from aiu1.data.degradation import TRAINING_SCALES
from aiu1.config import POWER_LEVELS


def test_training_cycle_covers_every_active_power_and_scale_pair():
    combinations = [training_configuration_for_step(i) for i in range(
        len(TRAINABLE_POWERS) * len(TRAINING_SCALES)
    )]
    assert set(power for power, _ in combinations) == set(POWER_LEVELS[1:])
    assert set(scale for _, scale in combinations) == set(TRAINING_SCALES)
    assert len(set(combinations)) == len(TRAINABLE_POWERS) * len(TRAINING_SCALES)


def test_training_power_cycle_is_balanced_across_epochs():
    cycle = [training_configuration_for_step(i)[0] for i in range(16)]
    counts = Counter(cycle)
    assert set(counts.values()) == {4}



def test_validation_scores_every_scale_against_bicubic():
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from aiu1.data.degradation import TRAINING_SCALES
    from aiu1.models import AIU1Net
    from aiu1.training.losses import AIU1Loss
    from aiu1.training.train import validate

    torch.manual_seed(23)
    images = torch.rand(2, 3, 32, 32)
    masks = torch.zeros(2, 1, 32, 32)
    loader = DataLoader(TensorDataset(images, masks), batch_size=1)
    model = AIU1Net(channels=8)
    result = validate(model, loader, torch.device("cpu"), AIU1Loss(), 4.0)

    assert result is not None
    assert len(result["scales"]) == len(TRAINING_SCALES)
    assert set(result["powers"]) == set(POWER_LEVELS)
    assert "selection_score_db" in result
    assert result["selection_metric"].startswith("mean PSNR gain over bicubic")
    for scale_metrics in result["scales"].values():
        assert set(scale_metrics) == set(POWER_LEVELS)
        assert "psnr_delta_db" in scale_metrics["Máxima"]
        assert scale_metrics["Desativada"]["psnr_delta_db"] == 0.0
