"""Download a bounded, reproducible set of Poly Haven CC0 diffuse textures."""
from __future__ import annotations
import argparse, hashlib, json, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path

API = "https://api.polyhaven.com"
USER_AGENT = "AIU1/0.1 (https://github.com/mgxp1120/AIU1; super-resolution training data)"
COLOR = ("diffuse", "albedo", "basecolor", "base_color", "color", "colour", "emission")
EXCLUDED = ("normal", "nor_gl", "rough", "metal", "displace", "height", "ambient", "ao", "opacity", "bump", "depth", "specular")

def request_json(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=45) as response:
        return json.loads(response.read().decode("utf-8"))

def walk_records(value, path=()):
    if isinstance(value, dict):
        if isinstance(value.get("url"), str):
            yield path, value
        else:
            for key, child in value.items():
                yield from walk_records(child, path + (str(key),))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from walk_records(child, path + (str(index),))

def choose_diffuse_file(file_tree, max_bytes=16 * 1024 * 1024):
    candidates = []
    for path, record in walk_records(file_tree):
        label = " ".join(path).lower().replace("-", "_")
        url = str(record.get("url", ""))
        suffix = Path(urllib.parse.urlparse(url).path).suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        if any(token in label for token in EXCLUDED) or not any(token in label for token in COLOR):
            continue
        size = int(record.get("size", 0) or 0)
        if size and size > max_bytes:
            continue
        resolution = 100 if "1k" in label else 50 if "2k" in label else 0
        color_score = 30 if any(token in label for token in ("diffuse", "albedo", "basecolor", "base_color")) else 10
        candidates.append((resolution + color_score, -(size or max_bytes), record))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]

def download_asset(asset_id, output, max_bytes):
    tree = request_json(f"{API}/files/{urllib.parse.quote(asset_id)}")
    record = choose_diffuse_file(tree, max_bytes)
    if record is None:
        return None
    url = str(record["url"])
    suffix = Path(urllib.parse.urlparse(url).path).suffix.lower()
    if suffix == ".jpeg":
        suffix = ".jpg"
    digest = hashlib.sha256(asset_id.encode("utf-8")).hexdigest()[:12]
    destination = output / f"polyhaven_{digest}_{asset_id}{suffix}"
    if destination.is_file() and destination.stat().st_size:
        return {"asset_id": asset_id, "path": destination.name, "bytes": destination.stat().st_size, "cached": True}
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=90) as response:
        payload = response.read(max_bytes + 1)
    if not payload or len(payload) > max_bytes:
        return None
    destination.write_bytes(payload)
    return {"asset_id": asset_id, "path": destination.name, "bytes": len(payload), "cached": False}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("datasets/polyhaven_cc0"))
    parser.add_argument("--max-assets", type=int, default=48)
    parser.add_argument("--max-file-mb", type=int, default=16)
    parser.add_argument("--delay", type=float, default=0.15)
    args = parser.parse_args()
    if not 1 <= args.max_assets <= 200 or args.max_file_mb < 1 or args.delay < 0:
        raise SystemExit("Invalid download limits.")
    args.output.mkdir(parents=True, exist_ok=True)
    max_bytes = args.max_file_mb * 1024 * 1024
    assets = request_json(f"{API}/assets?type=textures")
    if not isinstance(assets, dict):
        raise SystemExit("Poly Haven API returned an unexpected asset catalogue.")
    eligible = [(str(k), str(v.get("category", ""))) for k, v in assets.items()
                if isinstance(v, dict) and int(v.get("type", 1)) == 1]
    eligible.sort(key=lambda item: (item[1], item[0]))
    selected = [asset_id for asset_id, _ in eligible[:args.max_assets]]
    downloaded, skipped = [], []
    for asset_id in selected:
        try:
            item = download_asset(asset_id, args.output, max_bytes)
            if item:
                downloaded.append(item)
            else:
                skipped.append({"asset_id": asset_id, "reason": "no eligible color map within size limit"})
        except (urllib.error.URLError, TimeoutError, ValueError, OSError, json.JSONDecodeError) as exc:
            skipped.append({"asset_id": asset_id, "reason": str(exc)})
        time.sleep(args.delay)
    report = {
        "provider": "Poly Haven", "license": "CC0", "api": API,
        "assets_requested": len(selected), "images_downloaded_or_cached": len(downloaded),
        "total_bytes": sum(item["bytes"] for item in downloaded),
        "downloaded": downloaded, "skipped": skipped,
        "attribution": "Poly Haven (https://polyhaven.com), CC0 assets. API terms: https://polyhaven.com/our-api",
    }
    (args.output / "polyhaven_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in {"downloaded", "skipped"}}, indent=2))
    if not downloaded:
        raise SystemExit("No Poly Haven diffuse/albedo images were downloaded.")

if __name__ == "__main__":
    main()
