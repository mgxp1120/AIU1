"""Image-folder HR dataset with group-safe splits and optional HUD masks."""
from __future__ import annotations
import hashlib
import json
import random
from pathlib import Path
from typing import Any
import torch
from PIL import Image, ImageOps, ImageDraw
from torch.utils.data import Dataset

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp", ".tif", ".tiff"}
HUD_CROP_ANCHORS = (
    (0.0, 0.0), (0.5, 0.0), (1.0, 0.0),
    (0.0, 0.5), (0.5, 0.5), (1.0, 0.5),
    (0.0, 1.0), (0.5, 1.0), (1.0, 1.0),
)
HUD_TAG_MARKERS = {"crosshair", "inventory_ui", "small_text", "text", "instrument_panels"}

def weak_hud_regions(record: dict[str, Any]) -> list[tuple[float, float, float, float, int]]:
    """Return low-confidence layout priors, not claimed ground-truth boxes.

    Explicit user annotations always take precedence. Tag priors only nudge
    learning toward common UI zones; their grayscale mask keeps the weight
    below a manually annotated HUD region.
    """
    tags = {str(tag).lower() for tag in (record.get("visual_tags") or [])}
    regions: list[tuple[float, float, float, float, int]] = []
    if "crosshair" in tags:
        regions.append((0.44, 0.44, 0.12, 0.12, 128))
    if "minimap_hud" in tags:
        # Most minimaps sit in an upper corner; both candidates are weakly
        # weighted because the catalog has no exact screen coordinates.
        regions.extend(((0.0, 0.0, 0.24, 0.24, 64), (0.76, 0.0, 0.24, 0.24, 64)))
    if tags.intersection({"dashboard_hud", "cockpit", "instrument_panels"}):
        regions.append((0.0, 0.62, 1.0, 0.38, 96))
    if tags.intersection({"inventory_ui", "small_text"}):
        regions.append((0.18, 0.14, 0.64, 0.72, 48))
    if tags.intersection({"hud", "first_person_hud", "quest_hud", "text", "dashboard_hud"}):
        regions.extend((
            (0.0, 0.0, 1.0, 0.07, 48),
            (0.0, 0.93, 1.0, 0.07, 48),
            (0.0, 0.0, 0.07, 1.0, 48),
            (0.93, 0.0, 0.07, 1.0, 48),
        ))
    return regions

def is_hud_candidate(record: dict[str, Any]) -> bool:
    tags = record.get("visual_tags") or []
    return any(
        "hud" in str(tag).lower() or str(tag).lower() in HUD_TAG_MARKERS
        for tag in tags
    )

def choose_crop_origin(
    image_width: int,
    image_height: int,
    patch_size: int,
    augment: bool,
    hud_candidate: bool,
) -> tuple[int, int]:
    """Bias tagged HUD frames to nine screen anchors; never fabricates a mask."""
    max_left = image_width - patch_size
    max_top = image_height - patch_size
    if max_left < 0 or max_top < 0:
        raise ValueError("Image must be at least as large as the requested patch.")
    if not augment:
        return max_left // 2, max_top // 2
    if hud_candidate and random.random() < 0.75:
        anchor_x, anchor_y = random.choice(HUD_CROP_ANCHORS)
        return round(max_left * anchor_x), round(max_top * anchor_y)
    return random.randint(0, max_left), random.randint(0, max_top)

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
        resized_width, resized_height = image.size
        left, top = choose_crop_origin(
            resized_width, resized_height, self.patch_size,
            self.augment, is_hud_candidate(record),
        )
        crop_box = (left, top, left + self.patch_size, top + self.patch_size)
        hud_mask = Image.new("L", (resized_width, resized_height), 0)
        scale_x, scale_y = resized_width / original_width, resized_height / original_height
        draw = ImageDraw.Draw(hud_mask)
        explicit_regions = record.get("hud_regions") or []
        if explicit_regions:
            # Manually drawn boxes are treated as high-confidence labels.
            for region in explicit_regions:
                if not isinstance(region, (list, tuple)) or len(region) != 4:
                    raise ValueError(f"Invalid HUD rectangle in manifest record: {path}")
                x, y, width, height = (float(v) for v in region)
                if min(x, y, width, height) < 0 or x + width > 1.0001 or y + height > 1.0001:
                    raise ValueError(f"HUD rectangles must be normalized xywh values in [0,1]: {path}")
                intensity = 255
                x0, y0 = round(x * original_width * scale_x), round(y * original_height * scale_y)
                x1, y1 = round((x + width) * original_width * scale_x), round((y + height) * original_height * scale_y)
                draw.rectangle((x0, y0, x1, y1), fill=intensity)
        else:
            # Weak metadata priors are deliberately dimmer than hand labels;
            # they guide crops/HUD details without pretending coordinates are known.
            for x, y, width, height, intensity in weak_hud_regions(record):
                x0, y0 = round(x * resized_width), round(y * resized_height)
                x1, y1 = round((x + width) * resized_width), round((y + height) * resized_height)
                draw.rectangle((x0, y0, x1, y1), fill=intensity)
        image = image.crop(crop_box)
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
