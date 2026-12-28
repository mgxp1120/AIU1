"""Read-only inventory for AIU1's supplied development materials."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_image(path: Path, root: Path) -> dict:
    item = {
        "path": path.relative_to(root).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "kind": "image",
    }
    try:
        with Image.open(path) as image:
            item.update(
                width=image.width, height=image.height, format=image.format,
                mode=image.mode, readable=True,
            )
    except (UnidentifiedImageError, OSError) as exc:
        item.update(readable=False, error=str(exc))
    return item


def inspect_archive(path: Path, root: Path) -> dict:
    item = {
        "path": path.relative_to(root).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "kind": "archive",
        "members_extracted": False,
    }
    try:
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            item["zip_readable"] = True
            item["member_count"] = len(members)
            item["member_bytes_uncompressed"] = sum(m.file_size for m in members)
            item["member_extensions"] = dict(
                Counter(Path(m.filename).suffix.lower() or "(none)" for m in members)
            )
    except (zipfile.BadZipFile, OSError) as exc:
        item.update(zip_readable=False, error=str(exc))
    return item


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="Imagens e modelos pra IA")
    parser.add_argument("--output", default="assets/local-catalog.json")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if not root.is_dir():
        raise SystemExit(f"Asset root does not exist: {root}")

    entries = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in IMAGE_EXTENSIONS:
            entries.append(inspect_image(path, root))
        elif suffix == ".zip":
            entries.append(inspect_archive(path, root))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "asset_root": root.name,
        "files": entries,
        "summary": {
            "images": sum(x["kind"] == "image" for x in entries),
            "archives": sum(x["kind"] == "archive" for x in entries),
            "total_bytes": sum(x["bytes"] for x in entries),
        },
        "notes": [
            "Read-only inventory; source files are never modified.",
            "ZIP central directories are inspected; archive members are not extracted.",
            "A manifest does not prove an image is an aligned HR/LR training pair.",
        ],
    }
    output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
