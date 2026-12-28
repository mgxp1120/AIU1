"""Export fixed-shape ONNX graphs for the 4 x 5 AIU1 profiles."""
from __future__ import annotations
import argparse
from pathlib import Path
import torch
from torch import nn
from aiu1.config import POWER_LEVELS, RESOLUTION_MODES
from aiu1.inference.image import load_model
from aiu1.models import AIU1Net

class ExportWrapper(nn.Module):
    def __init__(self, model: AIU1Net, output_size: tuple[int, int], power: str):
        super().__init__()
        self.model = model
        self.output_size = output_size
        self.power = power
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.model(image, self.output_size, self.power)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="exported")
    parser.add_argument("--opset", type=int, default=18)
    args = parser.parse_args()
    if args.opset < 17:
        raise SystemExit("AIU1 export requires ONNX opset 17 or newer.")
    model = load_model(args.checkpoint, torch.device("cpu"))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for mode_name, profile in RESOLUTION_MODES.items():
        for power in POWER_LEVELS:
            wrapper = ExportWrapper(
                model, (profile.output_height, profile.output_width), power
            ).eval()
            sample = torch.rand(1, 3, profile.input_height, profile.input_width)
            destination = output_dir / f"aiu1_{mode_name}_{power}.onnx"
            # The pinned 2.16 toolchain's legacy exporter avoids onnxscript.
            torch.onnx.export(
                wrapper, (sample,), str(destination),
                input_names=["image"], output_names=["upscaled"],
                opset_version=args.opset, export_params=True,
                do_constant_folding=True, dynamo=False,
            )
            print(f"Exported {destination}")

if __name__ == "__main__":
    main()
