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
