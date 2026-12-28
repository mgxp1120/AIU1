import json
from pathlib import Path
import torch
from PIL import Image
from aiu1.data.dataset import ImageFolderDataset
from aiu1.training.losses import AIU1Loss

def _write_manifest(root: Path) -> None:
    (root / "images").mkdir()
    records = []
    for i in range(6):
        Image.new("RGB", (128, 128), (i * 20, 90, 140)).save(root / "images" / f"{i}.png")
        records.append({
            "path": f"images/{i}.png", "source_group": f"group-{i // 2}",
            "kind": "game_screenshot" if i < 4 else "material_albedo",
            "hud_regions": [[0.25, 0.25, 0.5, 0.5]] if i == 0 else [],
        })
    (root / "dataset_manifest.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )

def test_manifest_split_keeps_source_groups_together_and_masks_hud(tmp_path: Path):
    _write_manifest(tmp_path)
    train = ImageFolderDataset(tmp_path, patch_size=64, split="train", seed=19, return_metadata=True)
    val = ImageFolderDataset(tmp_path, patch_size=64, split="validation", seed=19, return_metadata=True)
    train_groups = {r["source_group"] for r in train.records}
    val_groups = {r["source_group"] for r in val.records}
    assert train_groups.isdisjoint(val_groups)
    assert train_groups | val_groups == {"group-0", "group-1", "group-2"}
    all_data = ImageFolderDataset(tmp_path, patch_size=64, split="all", augment=False, return_metadata=True)
    sample_index = next(i for i, r in enumerate(all_data.records) if r["hud_regions"])
    image, mask = all_data[sample_index]
    assert image.shape == (3, 64, 64)
    assert mask.shape == (1, 64, 64)
    assert mask.max() == 1 and mask.sum() > 0

def test_hud_weighted_loss_is_finite_and_differentiable():
    prediction = torch.rand(2, 3, 32, 32, requires_grad=True)
    target = torch.rand(2, 3, 32, 32)
    hud_mask = torch.zeros(2, 1, 32, 32)
    hud_mask[:, :, :8, :8] = 1
    loss = AIU1Loss()(prediction, target, hud_mask, hud_weight=5.0)
    assert torch.isfinite(loss)
    loss.backward()
    assert prediction.grad is not None and torch.isfinite(prediction.grad).all()
