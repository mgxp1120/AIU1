"""Image-folder HR dataset with group-safe splits and optional HUD masks."""
from __future__ import annotations
import hashlib
import json
import random
from pathlib import Path
from typing import Any
import torch
from PIL import Image, ImageOps, ImageDraw
from torch import Tensor
from torch.utils.data import Dataset

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp", ".tif", ".tiff"}

class ImageFolderDataset(Dataset):
    def __init__(self, root: str | Path, patch_size: int = 192, split: str = "train",
                 validation_fraction: float = 0.1, seed: int = 2026,
                 augment: bool | None = None, return_metadata: bool = False) -> None:
        self.root = Path(root)
        self.patch_size = int(patch_size)
        self.augment = (split == "train") if augment is None else augment
        self.return_metadata = return_metadata
        if self.patch_size < 32:
            raise ValueError("patch_size must be at least 32.")
        if split not in {"train", "validation", "all"}:
            raise ValueError("split must be train, validation, or all.")
        if not 0.0 <= validation_fraction < 0.5:
            raise ValueError("validation_fraction must be in [0, 0.5).")
        manifest_path = self.root / "dataset_manifest.jsonl"
        if manifest_path.is_file():
            records = self._read_manifest(manifest_path)
            self.records = self._split_records(records, split, validation_fraction, seed)
            self.paths = [self.root / record["path"] for record in self.records]
        else:
            paths = sorted(p for p in self.root.rglob("*")
                           if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
            if not paths:
                raise FileNotFoundError(f"No supported images or dataset_manifest.jsonl found in {self.root}")
            shuffled = paths.copy()
            random.Random(seed).shuffle(shuffled)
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
            self.records = [{"path": p.relative_to(self.root).as_posix(), "hud_regions": []} for p in self.paths]
        if split != "all" and not self.paths:
            raise ValueError(f"The {split} split is empty. Add more source groups or lower validation_fraction.")

    @staticmethod
    def _read_manifest(path: Path) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid manifest JSON at line {line_number}: {exc}") from exc
            relative = Path(str(record.get("path", "")))
            if not str(relative) or relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe or missing image path at manifest line {line_number}.")
            record["hud_regions"] = record.get("hud_regions") or []
            records.append(record)
        if not records:
            raise FileNotFoundError(f"No image records found in {path}")
        return records

    @staticmethod
    def _split_records(records: list[dict[str, Any]], split: str,
                       validation_fraction: float, seed: int) -> list[dict[str, Any]]:
        if split == "all" or validation_fraction == 0:
            return records
        groups = sorted({str(r.get("source_group") or r["path"]) for r in records})
        if len(groups) < 2:
            raise ValueError("A manifest needs at least two independent source groups for train/validation splitting.")
        ranked = sorted(groups, key=lambda group: hashlib.sha256(f"{seed}:{group}".encode("utf-8")).hexdigest())
        val_count = max(1, min(len(groups) - 1, round(len(groups) * validation_fraction)))
        validation_groups = set(ranked[:val_count])
        if split == "train":
            return [r for r in records if str(r.get("source_group") or r["path"]) not in validation_groups]
        return [r for r in records if str(r.get("source_group") or r["path"]) in validation_groups]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        record = self.records[index]
        with Image.open(path) as source:
            oriented = ImageOps.exif_transpose(source)
            original_width, original_height = oriented.size
            image = oriented.convert("RGB")
        if min(image.size) < self.patch_size:
            ratio = max(self.patch_size / image.width, self.patch_size / image.height)
            new_size = (max(self.patch_size, round(image.width * ratio)),
                        max(self.patch_size, round(image.height * ratio)))
            image = image.resize(new_size, Image.Resampling.LANCZOS)
        max_left, max_top = image.width - self.patch_size, image.height - self.patch_size
        if self.augment:
            left, top = random.randint(0, max_left), random.randint(0, max_top)
        else:
            left, top = max_left // 2, max_top // 2
        crop_box = (left, top, left + self.patch_size, top + self.patch_size)
        image = image.crop(crop_box)

        hud_mask = Image.new("L", image.size, 0)
        if record.get("hud_regions"):
            scale_x, scale_y = image.width / original_width, image.height / original_height
            draw = ImageDraw.Draw(hud_mask)
            for region in record["hud_regions"]:
                if not isinstance(region, (list, tuple)) or len(region) != 4:
                    raise ValueError(f"Invalid HUD rectangle in manifest record: {path}")
                x, y, width, height = (float(v) for v in region)
                if min(x, y, width, height) < 0 or x + width > 1.0001 or y + height > 1.0001:
                    raise ValueError(f"HUD rectangles must be normalized xywh values in [0,1]: {path}")
                x0, y0 = round(x * original_width * scale_x) - left, round(y * original_height * scale_y) - top
                x1, y1 = round((x + width) * original_width * scale_x) - left, round((y + height) * original_height * scale_y) - top
                draw.rectangle((max(0, x0), max(0, y0),
                                min(self.patch_size - 1, x1), min(self.patch_size - 1, y1)), fill=255)
        hud_mask = hud_mask.crop(crop_box)
        if self.augment and random.random() < 0.5:
            image, hud_mask = ImageOps.mirror(image), ImageOps.mirror(hud_mask)
        if self.augment and random.random() < 0.5:
            image, hud_mask = ImageOps.flip(image), ImageOps.flip(hud_mask)
        data = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        data = data.view(self.patch_size, self.patch_size, 3)
        tensor = data.permute(2, 0, 1).contiguous().float().div_(255.0)
        if not self.return_metadata:
            return tensor
        mask = torch.frombuffer(bytearray(hud_mask.tobytes()), dtype=torch.uint8)
        mask = mask.view(1, self.patch_size, self.patch_size).float().div_(255.0)
        return tensor, mask
