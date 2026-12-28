"""Image-folder HR dataset with deterministic train/validation split."""

from __future__ import annotations

import random
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import Tensor
from torch.utils.data import Dataset

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp"}


class ImageFolderDataset(Dataset[Tensor]):
    def __init__(
        self,
        root: str | Path,
        patch_size: int = 192,
        split: str = "train",
        validation_fraction: float = 0.1,
        seed: int = 2026,
        augment: bool | None = None,
    ) -> None:
        self.root = Path(root)
        self.patch_size = int(patch_size)
        self.augment = (split == "train") if augment is None else augment
        if self.patch_size < 32:
            raise ValueError("patch_size must be at least 32.")
        if split not in {"train", "validation", "all"}:
            raise ValueError("split must be train, validation, or all.")
        if not 0.0 <= validation_fraction < 0.5:
            raise ValueError("validation_fraction must be in [0, 0.5).")

        paths = sorted(
            p for p in self.root.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not paths:
            raise FileNotFoundError(f"No supported images found in {self.root}")
        rng = random.Random(seed)
        shuffled = paths.copy()
        rng.shuffle(shuffled)
        val_count = int(round(len(shuffled) * validation_fraction))
        if len(shuffled) > 1 and validation_fraction > 0:
            val_count = max(1, min(len(shuffled) - 1, val_count))
        else:
            val_count = 0
        validation = set(shuffled[:val_count])

        if split == "train":
            self.paths = [p for p in paths if p not in validation]
        elif split == "validation":
            self.paths = [p for p in paths if p in validation]
        else:
            self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> Tensor:
        path = self.paths[index]
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            if min(image.size) < self.patch_size:
                ratio = max(
                    self.patch_size / image.width,
                    self.patch_size / image.height,
                )
                new_size = (
                    max(self.patch_size, round(image.width * ratio)),
                    max(self.patch_size, round(image.height * ratio)),
                )
                image = image.resize(new_size, Image.Resampling.LANCZOS)

            max_left = image.width - self.patch_size
            max_top = image.height - self.patch_size
            if self.augment:
                left = random.randint(0, max_left)
                top = random.randint(0, max_top)
            else:
                # Stable center crop makes validation repeatable across epochs.
                left = max_left // 2
                top = max_top // 2
            image = image.crop(
                (left, top, left + self.patch_size, top + self.patch_size)
            )
            if self.augment and random.random() < 0.5:
                image = ImageOps.mirror(image)
            if self.augment and random.random() < 0.5:
                image = ImageOps.flip(image)

            data = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
            data = data.view(self.patch_size, self.patch_size, 3)
            return data.permute(2, 0, 1).contiguous().float().div_(255.0)
