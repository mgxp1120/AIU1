from __future__ import annotations

import zipfile
from pathlib import Path

from PIL import Image

from tools.download_div2k import extract, safe_member


def test_safe_member_rejects_traversal_and_accepts_normal_paths() -> None:
    assert safe_member("DIV2K_train_HR/0001.png")
    assert not safe_member("../outside.png")
    assert not safe_member("/absolute.png")


def test_extract_flattens_images_and_skips_unsafe_members(tmp_path: Path) -> None:
    source = tmp_path / "sample.zip"
    image_path = tmp_path / "tiny.png"
    Image.new("RGB", (64, 64), (40, 80, 120)).save(image_path)
    payload = image_path.read_bytes()
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("DIV2K_train_HR/0001.png", payload)
        archive.writestr("../escaped.png", payload)

    destination = tmp_path / "images"
    count = extract(source, destination)

    assert count == 1
    assert (destination / "0001.png").is_file()
    assert not (tmp_path / "escaped.png").exists()
