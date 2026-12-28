"""Download the DIV2K high-resolution source images for optional AIU1 training.

DIV2K images are downloaded from the official ETH Zurich dataset host. The
dataset is provided for research use; review the dataset terms before any
redistribution or commercial use. Images are never committed to this repo.
"""
from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

BASE_URL = "https://data.vision.ee.ethz.ch/cvl/DIV2K/"
SPLITS = {
    "train": ("DIV2K_train_HR.zip", "DIV2K_train_HR"),
    "valid": ("DIV2K_valid_HR.zip", "DIV2K_valid_HR"),
}


def safe_member(name: str) -> bool:
    path = PurePosixPath(name.replace("\\", "/"))
    return not path.is_absolute() and ".." not in path.parts


def download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "AIU1-dataset-preparer/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as output:
            total = int(response.headers.get("Content-Length", "0"))
            received = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
                received += len(chunk)
                if total:
                    print(f"\rDownloading {target.name}: {received * 100 / total:5.1f}%", end="", flush=True)
        if total and received != total:
            raise IOError(f"Incomplete download: expected {total} bytes, received {received}")
        temporary.replace(target)
        print(f"\nSaved {target} ({received / (1024**3):.2f} GiB)")
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def extract(zip_path: Path, destination: Path, max_images: int = 256) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(zip_path) as archive:
        # Reading each member to EOF verifies its CRC; avoid testzip(), which
        # would decompress the entire multi-gigabyte archive twice.
        members = [
            info for info in archive.infolist()
            if not info.is_dir() and safe_member(info.filename)
            and PurePosixPath(info.filename.replace("\\", "/")).suffix.lower()
                in {".png", ".jpg", ".jpeg", ".webp"}
        ]
        members.sort(key=lambda info: PurePosixPath(info.filename.replace("\\", "/")).name)
        if max_images > 0 and len(members) > max_images:
            # Evenly sample the archive so the subset spans its full ordering.
            last = len(members) - 1
            indices = sorted({round(i * last / max(1, max_images - 1)) for i in range(max_images)})
            members = [members[index] for index in indices]
        for info in members:
            member = PurePosixPath(info.filename.replace("\\", "/"))
            # Flatten one archive root folder, retain only the image basename.
            target = destination / member.name
            if target.exists():
                continue
            with archive.open(info) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("external/DIV2K"))
    parser.add_argument("--split", choices=("train", "valid", "both"), default="train")
    parser.add_argument("--keep-archives", action="store_true")
    parser.add_argument("--max-images", type=int, default=256, help="Maximum evenly sampled images per split; 0 keeps all.")
    args = parser.parse_args()
    if args.max_images < 0:
        raise SystemExit("--max-images must be >= 0.")
    selected = ("train", "valid") if args.split == "both" else (args.split,)
    for split in selected:
        archive_name, folder_name = SPLITS[split]
        archive_path = args.output / "archives" / archive_name
        image_dir = args.output / folder_name
        marker = image_dir / ".aiu1-complete"
        if not marker.is_file():
            if not archive_path.is_file():
                download(BASE_URL + archive_name, archive_path)
            partial_dir = image_dir.with_name(image_dir.name + ".partial")
            if partial_dir.exists():
                shutil.rmtree(partial_dir)
            count = extract(archive_path, partial_dir, args.max_images)
            if count == 0:
                shutil.rmtree(partial_dir, ignore_errors=True)
                raise RuntimeError(f"No supported images extracted from {archive_name}")
            (partial_dir / ".aiu1-complete").write_text(
                f"{split}: {count} images\n", encoding="utf-8"
            )
            if image_dir.exists():
                shutil.rmtree(image_dir)
            partial_dir.replace(image_dir)
            print(f"Extracted {count} {split} images to {image_dir}")
        else:
            print(f"{split} already present: {image_dir}")
        if not args.keep_archives:
            archive_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
