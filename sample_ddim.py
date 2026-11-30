"""Generate images with the DDIM sampler from the network trained for DDPM, and time how long it takes.

    python sample_ddim.py --steps 50
"""
import argparse
import time
from pathlib import Path

import torch

from ddim import DDIM
from sample_ddpm import load_ema
from utils import get_device, save_grid, sync


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/ddpm/latest.pt"))
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--eta", type=float, default=0.0)
    args = parser.parse_args()

    device = get_device()
    model, checkpoint = load_ema(args.checkpoint, device)
    diffusion = DDIM(device=device, schedule=checkpoint.get("schedule", "linear"))
    visited = diffusion.visited_steps(args.steps)
    capture = sorted({visited[round(i * (args.steps - 1) / 8)] for i in range(9)}, reverse=True)

    sync(device)
    started = time.perf_counter()
    images, captured = diffusion.sample(model, (args.n, 3, 64, 64), torch.Generator().manual_seed(args.seed),
                                        capture, steps=args.steps, eta=args.eta)
    sync(device)
    seconds = time.perf_counter() - started
    print(f"Step {checkpoint['step']}: {args.n} images with {args.steps} DDIM steps in {seconds:.1f} s "
          f"({seconds / args.n:.3f} s per image)")

    folder = args.checkpoint.parent
    name = f"ddim_{args.steps}steps" + (f"_eta{args.eta:g}" if args.eta else "")
    save_grid(images, folder / f"samples_{name}.png")
    # One row per image, left to right: noise turning into a Pokémon.
    strip = torch.cat([captured[t][:8] for t in capture])
    order = torch.arange(len(strip)).reshape(len(capture), -1).T.flatten()
    save_grid(strip[order], folder / f"denoising_{name}.png", nrow=len(capture))
    print(f"Saved {folder / f'samples_{name}.png'} and {folder / f'denoising_{name}.png'}")


if __name__ == "__main__":
    main()
