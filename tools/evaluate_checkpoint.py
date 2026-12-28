"""Compare AIU1 against bicubic on held-out groups for all resolution modes."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

# Python sets sys.path[0] to tools/ when this file is run by path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from aiu1.config import RESOLUTION_MODES
from aiu1.data.dataset import ImageFolderDataset
from aiu1.data.degradation import degrade_batch
from aiu1.inference.image import load_model
from aiu1.training.losses import psnr, ssim_score

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output", default="evaluation.json")
    parser.add_argument("--max-batches", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    args = parser.parse_args()
    if args.max_batches < 1 or args.batch_size < 1:
        raise SystemExit("max-batches and batch-size must be positive.")
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    model = load_model(args.checkpoint, torch.device("cpu"))
    dataset = ImageFolderDataset(
        args.data_dir, patch_size=128, split="validation",
        seed=2026, validation_fraction=args.validation_fraction,
        augment=False, return_metadata=False,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    report = {
        "checkpoint": str(Path(args.checkpoint)),
        "validation_images": len(dataset),
        "comparison": "AIU1 Máxima vs bicubic using the same synthetic LR input",
        "profiles": {},
        "note": "Small held-out material/screenshot split; diagnostic only, not a generalization benchmark.",
    }
    for name, profile in RESOLUTION_MODES.items():
        scale = profile.output_width / profile.input_width
        model_psnr, base_psnr, model_ssim, base_ssim = [], [], [], []
        for index, hr in enumerate(loader):
            if index >= args.max_batches:
                break
            lr = degrade_batch(hr, scale=scale, randomize=False)
            with torch.inference_mode():
                output = model(lr, tuple(hr.shape[-2:]), "Máxima")
                baseline = F.interpolate(lr, size=tuple(hr.shape[-2:]),
                    mode="bicubic", align_corners=False).clamp(0.0, 1.0)
            model_psnr.append(psnr(output, hr))
            base_psnr.append(psnr(baseline, hr))
            model_ssim.append(ssim_score(output, hr))
            base_ssim.append(ssim_score(baseline, hr))
        if not model_psnr:
            raise RuntimeError("Validation loader produced no batches.")
        report["profiles"][name] = {
            "scale": scale, "batches": len(model_psnr),
            "aiu1_psnr": sum(model_psnr) / len(model_psnr),
            "bicubic_psnr": sum(base_psnr) / len(base_psnr),
            "psnr_delta_db": (sum(model_psnr) - sum(base_psnr)) / len(model_psnr),
            "aiu1_ssim": sum(model_ssim) / len(model_ssim),
            "bicubic_ssim": sum(base_ssim) / len(base_ssim),
            "ssim_delta": (sum(model_ssim) - sum(base_ssim)) / len(model_ssim),
        }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
