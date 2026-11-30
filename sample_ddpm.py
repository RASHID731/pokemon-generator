"""Generate images from a trained DDPM and time how long it takes.

    python sample_ddpm.py --n 64
"""
import argparse
import time
from pathlib import Path

import torch
from torch.optim.swa_utils import AveragedModel

from ddpm import DDPM
from model import UNet
from utils import get_device, save_grid, sync


def load_ema(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    ema = AveragedModel(UNet(base_channels=checkpoint["base_channels"]))
    ema.load_state_dict(checkpoint["ema"])
    return ema.module.to(device).eval(), checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/ddpm/latest.pt"))
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = get_device()
    model, checkpoint = load_ema(args.checkpoint, device)
    diffusion = DDPM(device=device, schedule=checkpoint.get("schedule", "linear"))
    capture = [999, 800, 600, 400, 300, 200, 100, 50, 0]

    sync(device)
    started = time.perf_counter()
    images, captured = diffusion.sample(model, (args.n, 3, 64, 64),
                                        torch.Generator().manual_seed(args.seed), capture)
    sync(device)
    seconds = time.perf_counter() - started
    print(f"Step {checkpoint['step']}: {args.n} images in {seconds:.1f} s ({seconds / args.n:.2f} s per image)")

    folder = args.checkpoint.parent
    save_grid(images, folder / "samples.png")
    # One row per image, left to right: noise turning into a Pokémon.
    strip = torch.cat([captured[t][:8] for t in capture])
    order = torch.arange(len(strip)).reshape(len(capture), -1).T.flatten()
    save_grid(strip[order], folder / "denoising.png", nrow=len(capture))
    print(f"Saved {folder / 'samples.png'} and {folder / 'denoising.png'}")


if __name__ == "__main__":
    main()
