"""Prepare a local AIU1 dataset from screenshots and PBR texture archives.

Only color/albedo/diffuse/emission maps are eligible from material ZIPs.
Normal, roughness, metallic, height, displacement, AO and packed utility maps
are not RGB targets for a color super-resolution model.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import re
import shutil
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp", ".tif", ".tiff"}
EXCLUDED_MAP = re.compile(
    r"(normal|normals|nrm|rough|roughness|metallic|metalness|displace|"
    r"displacement|height|ambient.?occlusion|(?:^|[-_.])ao(?:[-_.]|$)|"
    r"opacity|mask|orm|bump|depth|specular|gloss|"
    r"(?:^|[-_.])(?:n|r|m|h)(?:[-_.]|$))", re.IGNORECASE
)
COLOR_MAP = re.compile(
    r"(albedo|base.?color|diffuse|color|colour|emission|"
    r"(?:^|[-_.])alb(?:[-_.]|$)|(?:^|[-_.])diff(?:[-_.]|$)|"
    r"(?:^|[-_.])d(?:[-_.]|$))", re.IGNORECASE
)

def stable_id(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]

def safe_archive_name(name: str) -> bool:
    path = PurePosixPath(name.replace(chr(92), "/"))
    return not path.is_absolute() and ".." not in path.parts and not name.startswith(("/", chr(92)))

def is_color_map(name: str, include_ambiguous: bool, archive_name: str = "") -> bool:
    # Data maps always win the exclusion rule, even inside a whitelisted pack.
    if EXCLUDED_MAP.search(name):
        return False
    if COLOR_MAP.search(name):
        return True
    if archive_name == "SBS_-_Tiny_Texture_Pack_2_-_512x512.zip":
        parts = {part.lower() for part in PurePosixPath(name.replace(chr(92), "/")).parts}
        # This archive stores plain RGB surface textures without Color/Albedo
        # suffixes. Only the four material folders are allowed; the archive's
        # Elements/Metal/Plaster/Stone names are folder categories, not PBR
        # channel semantics such as Metalness or Roughness.
        if parts.intersection({"elements", "metal", "plaster", "stone"}):
            return True
    return include_ambiguous


# This particular pack contains plain RGB material swatches in category
# folders (Brick/Dirt/Tile/Wood) with no channel suffix in each filename.
# Keep the exception narrowly scoped to those folders in this exact archive.
AMBIGUOUS_COLOR_PACK = "SBS_-_Tiny_Texture_Pack_2_-_512x512.zip"
AMBIGUOUS_COLOR_FOLDERS = {"brick", "dirt", "tile", "wood"}


def is_known_color_swatch_pack(archive_name: str, member_name: str) -> bool:
    if archive_name != AMBIGUOUS_COLOR_PACK:
        return False
    if EXCLUDED_MAP.search(member_name):
        return False
    parts = PurePosixPath(member_name.replace(chr(92), "/")).parts
    return len(parts) >= 3 and parts[-2].lower() in AMBIGUOUS_COLOR_FOLDERS

def save_rgb(data: bytes, destination: Path) -> tuple[int, int]:
    with Image.open(io.BytesIO(data)) as source:
        image = ImageOps.exif_transpose(source)
        if "A" in image.getbands():
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (127, 127, 127, 255))
            image = Image.alpha_composite(background, rgba).convert("RGB")
        else:
            image = image.convert("RGB")
        if image.width < 64 or image.height < 64:
            raise ValueError("image smaller than 64x64")
        destination.parent.mkdir(parents=True, exist_ok=True)
        image.save(destination, format="JPEG", quality=96, subsampling=0, optimize=True)
        return image.size

def load_annotations(path: Path | None) -> dict[str, list[list[float]]]:
    if path is None or not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    annotations = data.get("annotations", data)
    if not isinstance(annotations, dict):
        raise ValueError("HUD annotation file must contain an 'annotations' object.")
    return annotations

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-root", type=Path, default=Path("Imagens e modelos pra IA"))
    parser.add_argument("--catalog", type=Path, default=Path("assets/catalog.json"))
    parser.add_argument("--output", type=Path, default=Path("datasets/aiu1"))
    parser.add_argument("--hud-annotations", type=Path, default=None)
    parser.add_argument("--include-ambiguous-textures", action="store_true")
    parser.add_argument("--max-image-mb", type=int, default=100)
    parser.add_argument("--external-assets-root", type=Path, default=None,
                        help="Optional folder of externally downloaded licensed RGB images.")
    parser.add_argument("--extra-images-root", type=Path, action="append", default=[], help="Additional image folders (repeatable), e.g. external/DIV2K/DIV2K_train_HR")
    args = parser.parse_args()
    if args.max_image_mb < 1:
        raise SystemExit("--max-image-mb must be at least 1.")
    # Read annotations before a previous generated dataset is cleared. This
    # allows editing the generated template and reusing it on the next run.
    annotations = load_annotations(args.hud_annotations)
    assets_root, output = args.assets_root.resolve(), args.output.resolve()
    if not assets_root.is_dir():
        raise SystemExit(f"Assets directory not found: {assets_root}")
    if output == assets_root or assets_root in output.parents:
        raise SystemExit("Output must be outside the original asset directory.")
    if output.exists():
        if not (output / ".aiu1-dataset").is_file():
            raise SystemExit(f"Refusing to overwrite an unmarked directory: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True)
    (output / ".aiu1-dataset").write_text("AIU1 generated dataset\n", encoding="utf-8")
    images_dir = output / "images"
    images_dir.mkdir()

    catalog: dict[str, Any] = {}
    if args.catalog.is_file():
        catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    screenshot_items = catalog.get("images", [])
    if not screenshot_items:
        screenshot_items = [
            {"path": p.relative_to(assets_root.parent).as_posix(),
             "kind": "game_screenshot_reference", "visual_tags": []}
            for p in assets_root.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and "materiais AIU1" not in p.parts
        ]
    records: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    screenshot_count = 0
    for item in screenshot_items:
        source = (assets_root.parent / item["path"]).resolve()
        try:
            if not source.is_file():
                raise FileNotFoundError(source)
            destination = images_dir / f"screenshot_{stable_id(str(source))}.jpg"
            width, height = save_rgb(source.read_bytes(), destination)
            source_key = str(item["path"])
            regions = annotations.get(source_key, annotations.get(source.name, []))
            records.append({
                "path": destination.relative_to(output).as_posix(),
                "source_group": f"screenshot:{stable_id(source_key)}",
                "kind": "game_screenshot", "source": source_key,
                "width": width, "height": height,
                "visual_tags": item.get("visual_tags", []), "hud_regions": regions,
            })
            screenshot_count += 1
        except Exception as exc:
            skipped.append({"source": str(item.get("path")), "reason": str(exc)})

    # Optional external HR datasets are ingested as independent source groups.
    # Each source image gets its own group so random crops from one image can
    # never leak between train and validation splits.
    external_image_count = 0
    for extra_root in args.extra_images_root:
        extra_root = extra_root.resolve()
        if not extra_root.is_dir():
            skipped.append({"source": str(extra_root), "reason": "extra image root does not exist"})
            continue
        for source in sorted(p for p in extra_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
            try:
                destination = images_dir / f"external_{stable_id(str(source))}.jpg"
                width, height = save_rgb(source.read_bytes(), destination)
                source_key = str(source)
                records.append({
                    "path": destination.relative_to(output).as_posix(),
                    "source_group": f"external:{stable_id(source_key)}",
                    "kind": "external_hr_image", "source": source_key,
                    "width": width, "height": height,
                    "visual_tags": ["external_dataset", "high_resolution"], "hud_regions": [],
                })
                external_image_count += 1
            except Exception as exc:
                skipped.append({"source": str(source), "reason": str(exc)})

    archive_count = texture_count = 0
    archive_root = assets_root / "materiais AIU1"
    archives = sorted(archive_root.rglob("*.zip")) if archive_root.exists() else []
    for archive in archives:
        archive_count += 1
        if ".blend" in archive.name.lower():
            skipped.append({"source": str(archive), "reason": "Blender scene archive is not a 2D color texture; render/export it separately."})
            continue
        group = f"material_archive:{stable_id(archive.name)}"
        try:
            with zipfile.ZipFile(archive) as zf:
                for info in zf.infolist():
                    if info.is_dir() or Path(info.filename).suffix.lower() not in IMAGE_EXTENSIONS:
                        continue
                    if not safe_archive_name(info.filename):
                        skipped.append({"source": f"{archive.name}:{info.filename}", "reason": "unsafe archive path"})
                        continue
                    if info.file_size > args.max_image_mb * 1024 * 1024:
                        skipped.append({"source": f"{archive.name}:{info.filename}", "reason": "image exceeds max-image-mb"})
                        continue
                    recognized_color = is_color_map(info.filename, args.include_ambiguous_textures)
                    known_color_swatch = is_known_color_swatch_pack(archive.name, info.filename)
                    if not (recognized_color or known_color_swatch):
                        skipped.append({"source": f"{archive.name}:{info.filename}", "reason": "not identified as an RGB color/albedo map"})
                        continue
                    if known_color_swatch and not recognized_color:
                        category = PurePosixPath(info.filename.replace(chr(92), "/")).parts[-2].lower()
                        source_group = f"material_archive:{stable_id(archive.name + ':' + category)}"
                    else:
                        source_group = group
                    try:
                        destination = images_dir / f"material_{stable_id(archive.name + ':' + info.filename)}.jpg"
                        width, height = save_rgb(zf.read(info), destination)
                        records.append({
                            "path": destination.relative_to(output).as_posix(),
                            "source_group": source_group, "kind": "material_albedo",
                            "source": f"{archive.name}:{info.filename}",
                            "width": width, "height": height,
                            "visual_tags": ["material", "albedo"], "hud_regions": [],
                        })
                        texture_count += 1
                    except Exception as exc:
                        skipped.append({"source": f"{archive.name}:{info.filename}", "reason": str(exc)})
        except (OSError, zipfile.BadZipFile) as exc:
            skipped.append({"source": str(archive), "reason": f"archive error: {exc}"})

    # Optional externally sourced RGB assets (Poly Haven CC0 diffuse/albedo).
    external_root = args.external_assets_root.resolve() if args.external_assets_root else None
    external_count = 0
    if external_root and external_root.is_dir():
        for source in sorted(p for p in external_root.rglob("*")
                             if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
            try:
                destination = images_dir / f"external_{stable_id(str(source))}.jpg"
                width, height = save_rgb(source.read_bytes(), destination)
                records.append({
                    "path": destination.relative_to(output).as_posix(),
                    "source_group": f"external:{stable_id(str(source))}",
                    "kind": "external_rgb_asset", "source": str(source.relative_to(external_root)),
                    "width": width, "height": height,
                    "visual_tags": ["material", "albedo", "external_cc0"], "hud_regions": [],
                })
                external_count += 1
            except Exception as exc:
                skipped.append({"source": str(source), "reason": str(exc)})

    if len({r["source_group"] for r in records}) < 2:
        raise SystemExit("Dataset has fewer than two independent source groups; cannot create a safe validation split.")
    (output / "dataset_manifest.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
    )
    template = {r["source"]: [] for r in records if r["kind"] == "game_screenshot"}
    (output / "hud_annotations.template.json").write_text(
        json.dumps({"annotations": template}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "images": len(records), "screenshots": screenshot_count, "external_hr_images": external_image_count,
        "material_albedo_maps": texture_count, "external_rgb_assets": external_count, "archives_seen": archive_count,
        "source_groups": len({r["source_group"] for r in records}),
        "hud_annotated_screenshots": sum(bool(r["hud_regions"]) for r in records if r["kind"] == "game_screenshot"),
        "skipped_items": len(skipped), "manifest": "dataset_manifest.jsonl",
        "note": "High-quality source images are converted into synthetic low-quality inputs during training; these are not paired captures from one game frame.",
    }
    (output / "prepare_report.json").write_text(
        json.dumps({"summary": summary, "skipped": skipped}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Dataset ready: {output}")
    print(f"Review HUD boxes in: {output / 'hud_annotations.template.json'}")
    print("After editing the HUD template, rerun with --hud-annotations <file> to include HUD priority masks.")

if __name__ == "__main__":
    main()
