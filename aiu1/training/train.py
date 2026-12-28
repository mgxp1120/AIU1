"""Train AIU1Net across every active power and each of the three degradation scales."""
from __future__ import annotations
import argparse
import copy
import json
import random
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from aiu1.config import POWER_LEVELS
from aiu1.data.dataset import ImageFolderDataset, is_hud_candidate, weak_hud_regions
from aiu1.data.degradation import TRAINING_SCALES, degrade_batch
from aiu1.models import AIU1Net
from aiu1.training.losses import AIU1Loss, psnr, ssim_score

TRAINABLE_POWERS = tuple(power for power in POWER_LEVELS if power != "Desativada")


def training_configuration_for_step(step: int) -> tuple[str, float]:
    """Deterministically cycle every active power × degradation-scale pair."""
    if step < 0:
        raise ValueError("Training step must be non-negative.")
    power = TRAINABLE_POWERS[step % len(TRAINABLE_POWERS)]
    scale = TRAINING_SCALES[(step // len(TRAINABLE_POWERS)) % len(TRAINING_SCALES)]
    return power, scale


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", default="runs/aiu1")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=192)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--hud-weight", type=float, default=4.0)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ModelEMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.98) -> None:
        self.model = copy.deepcopy(model).eval()
        self.decay = decay
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, source: torch.nn.Module) -> None:
        source_state = source.state_dict()
        for key, value in self.model.state_dict().items():
            incoming = source_state[key].detach()
            if value.is_floating_point():
                value.mul_(self.decay).add_(incoming, alpha=1.0 - self.decay)
            else:
                value.copy_(incoming)


def save_checkpoint(path: Path, epoch: int, model: torch.nn.Module, ema: ModelEMA,
                    optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler.LRScheduler,
                    best_psnr: float) -> None:
    torch.save({
        "format_version": 3, "architecture": "AIU1Net", "epoch": epoch,
        "model_state_dict": model.state_dict(), "ema_state_dict": ema.model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
        "best_psnr": best_psnr,
    }, path)


@torch.no_grad()
def validate(model: torch.nn.Module, loader: DataLoader, device: torch.device,
             criterion: AIU1Loss, hud_weight: float) -> dict | None:
    if len(loader.dataset) == 0:
        return None
    model.eval()
    values = {
        power: {"loss": [], "psnr": [], "ssim": []}
        for power in POWER_LEVELS
    }
    for step, (hr, hud_mask) in enumerate(loader):
        if step >= 20:
            break
        hr = hr.to(device, non_blocking=True)
        hud_mask = hud_mask.to(device, non_blocking=True)
        lr = degrade_batch(hr, scale=2.0, randomize=False)
        for power in POWER_LEVELS:
            prediction = model(lr, tuple(hr.shape[-2:]), power)
            values[power]["loss"].append(float(criterion(prediction, hr, hud_mask, hud_weight).item()))
            values[power]["psnr"].append(psnr(prediction, hr))
            values[power]["ssim"].append(ssim_score(prediction, hr))
    model.train()
    metrics = {
        power: {name: sum(items) / len(items) for name, items in fields.items()}
        for power, fields in values.items()
        if fields["loss"]
    }
    # Keep the original top-level fields for checkpoint selection and simple
    # consumers while preserving metrics for all five user-visible settings.
    metrics["powers"] = {
        power: metrics[power] for power in POWER_LEVELS if power in metrics
    }
    return {
        "loss": metrics["Máxima"]["loss"],
        "psnr": metrics["Máxima"]["psnr"],
        "ssim": metrics["Máxima"]["ssim"],
        "powers": metrics["powers"],
    }


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise SystemExit("epochs and batch-size must be positive.")
    if args.hud_weight < 1.0:
        raise SystemExit("hud-weight must be >= 1.0.")
    if not 0.0 < args.validation_fraction < 0.5:
        raise SystemExit("validation-fraction must be > 0 and < 0.5.")
    set_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available.")
    device = torch.device("cuda" if args.device == "cuda" or (
        args.device == "auto" and torch.cuda.is_available()) else "cpu")
    amp_enabled = device.type == "cuda" and not args.no_amp

    train_set = ImageFolderDataset(
        args.data_dir, patch_size=args.patch_size, split="train",
        validation_fraction=args.validation_fraction, seed=args.seed, return_metadata=True,
    )
    val_set = ImageFolderDataset(
        args.data_dir, patch_size=args.patch_size, split="validation",
        validation_fraction=args.validation_fraction, seed=args.seed,
        return_metadata=True, augment=False,
    )

    # Equalize total sampling weight per original source group. This prevents
    # one material archive with repeated surfaces from drowning out game screenshots.
    group_counts = Counter(str(r.get("source_group") or r["path"]) for r in train_set.records)
    sample_weights = torch.tensor(
        [1.0 / group_counts[str(r.get("source_group") or r["path"])] for r in train_set.records],
        dtype=torch.double,
    )
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_set), replacement=True)
    loader_options = {
        "batch_size": args.batch_size, "num_workers": max(0, args.workers),
        "pin_memory": device.type == "cuda", "drop_last": len(train_set) >= args.batch_size,
    }
    if args.workers > 0:
        loader_options["persistent_workers"] = True
        loader_options["prefetch_factor"] = 2
    train_loader = DataLoader(train_set, sampler=sampler, shuffle=False, **loader_options)
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=max(0, args.workers), pin_memory=device.type == "cuda",
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    core_model = AIU1Net().to(device)
    training_model: torch.nn.Module = core_model
    if args.compile and hasattr(torch, "compile"):
        try:
            training_model = torch.compile(core_model)
        except Exception as exc:
            print(f"[warning] torch.compile unavailable; eager mode retained: {exc}")

    optimizer = torch.optim.AdamW(training_model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    ema = ModelEMA(core_model)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    criterion = AIU1Loss().to(device)
    start_epoch, best_psnr = 0, float("-inf")

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        if "model_state_dict" not in checkpoint:
            raise ValueError("Checkpoint does not contain model_state_dict.")
        core_model.load_state_dict(checkpoint["model_state_dict"])
        if "ema_state_dict" in checkpoint:
            ema.model.load_state_dict(checkpoint["ema_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        best_psnr = float(checkpoint.get("best_psnr", best_psnr))

    for epoch in range(start_epoch, args.epochs):
        training_model.train()
        epoch_losses = []
        power_counts: Counter[str] = Counter()
        for batch_index, (hr, hud_mask) in enumerate(train_loader):
            hr = hr.to(device, non_blocking=True)
            hud_mask = hud_mask.to(device, non_blocking=True)
            global_step = epoch * len(train_loader) + batch_index
            power, scale = training_configuration_for_step(global_step)
            lr = degrade_batch(hr, scale=scale, randomize=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                prediction = training_model(lr, tuple(hr.shape[-2:]), power)
                loss = criterion(prediction.float(), hr.float(), hud_mask, args.hud_weight)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(training_model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            ema.update(core_model)
            epoch_losses.append(float(loss.detach().item()))
            power_counts[power] += 1

        scheduler.step()
        validation = validate(ema.model, val_loader, device, criterion, args.hud_weight)
        record = {
            "epoch": epoch + 1,
            "train_loss": sum(epoch_losses) / max(1, len(epoch_losses)),
            "validation": validation,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "device": str(device),
            "hud_weight": args.hud_weight,
            "train_images": len(train_set),
            "validation_images": len(val_set),
            "train_source_groups": len(group_counts),
            "training_power_batches": dict(power_counts),
            "training_scale_cycle": list(TRAINING_SCALES),
            "hud_annotated_train_images": sum(bool(r.get("hud_regions")) for r in train_set.records),
            "hud_tagged_train_images": sum(is_hud_candidate(r) for r in train_set.records),
            "hud_weak_prior_train_images": sum(
                bool(weak_hud_regions(r)) and not bool(r.get("hud_regions")) for r in train_set.records
            ),
        }
        with metrics_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps(record, ensure_ascii=False))
        save_checkpoint(output_dir / "latest.pt", epoch, core_model, ema, optimizer, scheduler, best_psnr)
        current_psnr = validation["powers"]["Máxima"]["psnr"] if validation else float("-inf")
        if best_psnr == float("-inf") or current_psnr > best_psnr:
            best_psnr = current_psnr
            save_checkpoint(output_dir / "best.pt", epoch, core_model, ema, optimizer, scheduler, best_psnr)

    print(f"Training finished. Checkpoints: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
