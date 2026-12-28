"""Run a trained AIU1 checkpoint on one still image."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from aiu1.config import POWER_LEVELS, RESOLUTION_MODES
from aiu1.models import AIU1Net


def load_model(checkpoint_path: str | Path, device: torch.device) -> AIU1Net:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = AIU1Net().to(device)
    weights = checkpoint.get("ema_state_dict") or checkpoint.get("model_state_dict")
    if weights is None:
        raise ValueError("Checkpoint must contain ema_state_dict or model_state_dict.")
    model.load_state_dict(weights)
    model.eval()
    return model


def upscale_image(
    model: AIU1Net,
    image: Image.Image,
    mode: str,
    power: str,
    device: torch.device,
) -> Image.Image:
    if mode not in RESOLUTION_MODES:
        raise ValueError(f"Mode must be one of: {', '.join(RESOLUTION_MODES)}")
    if power not in POWER_LEVELS:
        raise ValueError(f"Power must be one of: {', '.join(POWER_LEVELS)}")
    profile = RESOLUTION_MODES[mode]
    prepared = ImageOps.fit(
        image.convert("RGB"),
        (profile.input_width, profile.input_height),
        method=Image.Resampling.LANCZOS,
        centering=(0.5, 0.5),
    )
    array = np.asarray(prepared, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.inference_mode():
        result = model(tensor, (profile.output_height, profile.output_width), power)
    output = result[0].detach().clamp(0, 1).cpu().permute(1, 2, 0).numpy()
    output = (output * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(output, mode="RGB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=tuple(RESOLUTION_MODES), default="Qualidade")
    parser.add_argument("--power", choices=POWER_LEVELS, default="Alta")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available.")
    device = torch.device(
        "cuda" if args.device == "cuda" or (
            args.device == "auto" and torch.cuda.is_available()
        ) else "cpu"
    )
    model = load_model(args.checkpoint, device)
    with Image.open(args.input) as source:
        output = upscale_image(model, source, args.mode, args.power, device)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    output.save(target)
    print(f"Saved {target.resolve()} ({output.width}x{output.height})")


if __name__ == "__main__":
    main()
