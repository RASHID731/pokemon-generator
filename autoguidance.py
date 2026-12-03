"""Autoguidance (Karras et al., NeurIPS 2024): guide the trained model with a weaker version of itself.

At every step both models are asked, and the good model's answer is pushed away from the weak one's:

    answer = weak + w * (good - weak)        (paper, eq. 3, with D1 = good and D0 = weak)

w = 1 gives the good model alone; w > 1 exaggerates where the good model differs from the weak one. The weak
model makes the same kind of mistakes, only more strongly, so the difference points away from them.
The paper's best weak model was smaller and trained for about 1/16 as long, on the same data.

The paper combines clean-image guesses. Our network guesses the noise instead, but the clean-image guess is
(x - sqrt(1 - alpha_bar) * noise) / sqrt(alpha_bar), and the weights w and 1 - w add up to 1, so combining
the noise guesses gives exactly the same result. It therefore works with any sampler, unchanged.
The same holds for flow matching: the clean-image guess is x + (1 - t) * velocity, so velocities can be combined too.

    python autoguidance.py --guide outputs/pilots/C_cosine/latest.pt --guidance 2
    python autoguidance.py --checkpoint outputs/flow/latest.pt --guide outputs/pilots/flow_weak/latest.pt --guidance 2
"""
import argparse
import time
from pathlib import Path

import torch
from torch import nn

from ddim import DDIM
from flow_matching import FlowMatching
from sample_ddpm import load_ema
from utils import get_device, save_grid, sync


class Autoguided(nn.Module):
    """Looks like one network to the samplers, but asks both models and combines their answers."""

    def __init__(self, good, weak, weight):
        super().__init__()
        self.good, self.weak, self.weight = good, weak, weight

    def forward(self, x, t):
        weak = self.weak(x, t)
        return weak + self.weight * (self.good(x, t) - weak)


def load_guided(checkpoint_path, guide_path, weight, device):
    """The trained model from checkpoint_path, guided by the weak model from guide_path."""
    good, checkpoint = load_ema(checkpoint_path, device)
    weak, guide_checkpoint = load_ema(guide_path, device)
    for key, default in (("method", "ddpm"), ("schedule", "linear")):
        if checkpoint.get(key, default) != guide_checkpoint.get(key, default):
            raise ValueError(f"the two models differ in {key}, so their answers cannot be combined")
    return Autoguided(good, weak, weight), checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/ddpm_full_cosine/latest.pt"))
    parser.add_argument("--guide", type=Path, required=True, help="the weak model")
    parser.add_argument("--guidance", type=float, default=2.0, help="w; 1 means no guidance")
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--out", type=Path, default=None, help="default: next to the checkpoint")
    args = parser.parse_args()

    device = get_device()
    model, checkpoint = load_guided(args.checkpoint, args.guide, args.guidance, device)
    if checkpoint.get("method", "ddpm") == "flow":
        diffusion, sampler = FlowMatching(device=device), "Euler"
    else:
        diffusion, sampler = DDIM(device=device, schedule=checkpoint.get("schedule", "linear")), "DDIM"

    sync(device)
    started = time.perf_counter()
    images, _ = diffusion.sample(model, (args.n, 3, 64, 64), torch.Generator().manual_seed(args.seed),
                                 steps=args.steps)
    sync(device)
    seconds = time.perf_counter() - started
    print(f"{args.n} images, {sampler} {args.steps} steps, guided by {args.guide.parent.name} with w = {args.guidance:g}: "
          f"{seconds:.1f} s ({seconds / args.n:.3f} s per image)")
    out = args.out or args.checkpoint.parent / f"samples_guided_{args.guide.parent.name}_w{args.guidance:g}.png"
    save_grid(images, out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
