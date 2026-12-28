from pathlib import Path

import torch

from aiu1.data.degradation import degrade_batch
from aiu1.models import AIU1Net
from aiu1.training.losses import AIU1Loss


def test_one_real_optimizer_step_and_checkpoint_roundtrip(tmp_path: Path):
    torch.manual_seed(11)
    model = AIU1Net(channels=8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = AIU1Loss()

    hr = torch.rand(1, 3, 32, 32)
    lr = degrade_batch(hr, scale=2.0, randomize=False)
    prediction = model(lr, tuple(hr.shape[-2:]), "Equilibrada")
    loss = criterion(prediction, hr)
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()

    checkpoint_path = tmp_path / "smoke.pt"
    torch.save(model.state_dict(), checkpoint_path)

    restored = AIU1Net(channels=8)
    restored.load_state_dict(torch.load(checkpoint_path, weights_only=True))
    model.eval()
    restored.eval()
    with torch.inference_mode():
        expected = model(lr, tuple(hr.shape[-2:]), "Equilibrada")
        actual = restored(lr, tuple(hr.shape[-2:]), "Equilibrada")
    torch.testing.assert_close(actual, expected)
