"""Generate images with the trained flow matching model, and time how long it takes.

    python sample_flow.py --steps 50
"""
import argparse
import time
from pathlib import Path

import torch

from flow_matching import FlowMatching
from sample_ddpm import load_ema
from utils import get_device, save_grid, sync


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/flow/latest.pt"))
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()

    device = get_device()
    model, checkpoint = load_ema(args.checkpoint, device)
    flow = FlowMatching(device=device)
    capture = sorted({round(i * args.steps / 8) for i in range(9)})  # 9 evenly spaced moments, start to end

    sync(device)
    started = time.perf_counter()
    images, captured = flow.sample(model, (args.n, 3, 64, 64), torch.Generator().manual_seed(args.seed),
                                   capture, steps=args.steps)
    sync(device)
    seconds = time.perf_counter() - started
    print(f"Step {checkpoint['step']}: {args.n} images with {args.steps} Euler steps in {seconds:.1f} s "
          f"({seconds / args.n:.3f} s per image)")

    folder = args.checkpoint.parent
    name = f"flow_{args.steps}steps"
    save_grid(images, folder / f"samples_{name}.png")
    # One row per image, left to right: noise turning into a Pokémon.
    strip = torch.cat([captured[k][:8] for k in capture])
    order = torch.arange(len(strip)).reshape(len(capture), -1).T.flatten()
    save_grid(strip[order], folder / f"denoising_{name}.png", nrow=len(capture))
    print(f"Saved {folder / f'samples_{name}.png'} and {folder / f'denoising_{name}.png'}")


if __name__ == "__main__":
    main()
