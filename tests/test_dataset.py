from pathlib import Path

import torch
from PIL import Image

from aiu1.data.dataset import ImageFolderDataset


def test_dataset_reads_images_and_splits_stably(tmp_path: Path):
    for index in range(10):
        Image.new("RGB", (240, 220), (index * 10, 90, 160)).save(
            tmp_path / f"sample_{index}.jpg", quality=95
        )
    train_a = ImageFolderDataset(tmp_path, patch_size=64, split="train", seed=5)
    train_b = ImageFolderDataset(tmp_path, patch_size=64, split="train", seed=5)
    validation = ImageFolderDataset(tmp_path, patch_size=64, split="validation", seed=5)
    assert len(train_a) == len(train_b) == 9
    assert len(validation) == 1
    assert train_a.paths == train_b.paths
    assert tuple(train_a[0].shape) == (3, 64, 64)


def test_validation_patch_is_deterministic(tmp_path: Path):
    source = Image.new("RGB", (100, 90))
    pixels = source.load()
    for y in range(90):
        for x in range(100):
            pixels[x, y] = (x, y, (x + y) % 256)
    source.save(tmp_path / "sample.png")
    dataset = ImageFolderDataset(
        tmp_path, patch_size=64, split="all", validation_fraction=0.1,
        seed=1, augment=False
    )
    assert torch.equal(dataset[0], dataset[0])
