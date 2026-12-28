from pathlib import Path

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
