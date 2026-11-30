"""Score a trained checkpoint with KID: generate images, then compare them with the real images.

DDPM checkpoints generate with DDIM, flow matching checkpoints with Euler steps; both make one network call per step.

    python score_kid.py --checkpoint outputs/pilots/A_baseline/latest.pt
    python score_kid.py --checkpoint outputs/ddpm_full_cosine/latest.pt --steps 1000 --eta 1   # DDPM's own sampler
    python score_kid.py --checkpoint outputs/ddpm_full_cosine/latest.pt --guide outputs/pilots/C_cosine/latest.pt

KID (Binkowski et al., 2018) compares Inception features of the two image sets; lower is better.
FID (Heusel et al., 2017) is computed from the same features. It is biased upwards when few images are used, so
FID values are only comparable between runs with the same number of generated images.
The result goes to kid.json next to the checkpoint, with a grid of the first 64 generated images.
Other step counts or eta values get their own names (e.g. kid_1000steps_eta1.json), so nothing is overwritten.
With --guide, the model is guided by a weak model (autoguidance.py), e.g. kid_guided_C_cosine_w2.json.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch_fidelity
from torch.utils.data import Dataset

from autoguidance import load_guided
from data import CACHE_FILE
from ddim import DDIM
from flow_matching import FlowMatching
from sample_ddpm import load_ema
from utils import get_device, save_grid, sync


class Images(Dataset):
    """torch-fidelity wants a Dataset that returns uint8 tensors of shape (3, H, W)."""

    def __init__(self, images):
        self.images = images

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return self.images[index]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--n", type=int, default=1000, help="images to generate")
    parser.add_argument("--steps", type=int, default=50, help="sampling steps (network calls per image)")
    parser.add_argument("--eta", type=float, default=0.0,
                        help="DDPM checkpoints only: 0 adds no fresh noise; 1 with --steps 1000 is DDPM's own sampler")
    parser.add_argument("--guide", type=Path, default=None, help="autoguidance: the weak model's checkpoint")
    parser.add_argument("--guidance", type=float, default=2.0, help="autoguidance weight w; 1 means no guidance")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, default=100)
    parser.add_argument("--real", type=Path, default=CACHE_FILE, help="cached real images to compare against")
    args = parser.parse_args()

    device = get_device()
    if args.guide:
        model, checkpoint = load_guided(args.checkpoint, args.guide, args.guidance, device)
    else:
        model, checkpoint = load_ema(args.checkpoint, device)
    method = checkpoint.get("method", "ddpm")
    if method == "flow":
        if args.eta:
            parser.error("--eta is for DDPM checkpoints only")
        diffusion = FlowMatching(device=device)
        options = {"steps": args.steps}
    else:
        diffusion = DDIM(device=device, schedule=checkpoint.get("schedule", "linear"))
        options = {"steps": args.steps, "eta": args.eta}
    name = "kid" if (args.steps, args.eta) == (50, 0) else f"kid_{args.steps}steps" + (f"_eta{args.eta:g}" if args.eta else "")
    if args.guide:
        name += f"_guided_{args.guide.parent.name}_w{args.guidance:g}"

    # One generator for all batches, so the same seed always gives the same 1,000 images.
    generator = torch.Generator().manual_seed(args.seed)
    batches = []
    sync(device)
    started = time.perf_counter()
    for start in range(0, args.n, args.batch):
        size = min(args.batch, args.n - start)
        images, _ = diffusion.sample(model, (size, 3, 64, 64), generator, **options)
        batches.append(images.cpu())
    sync(device)
    generate_seconds = time.perf_counter() - started
    generated = torch.cat(batches)
    save_grid(generated[:64], args.checkpoint.parent / f"{name}_samples.png")

    to_uint8 = lambda x: ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    real = torch.load(args.real, weights_only=True)
    subset = min(1000, args.n // 2)  # KID averages over random subsets; each must fit inside both sets
    metrics = torch_fidelity.calculate_metrics(
        input1=Images(to_uint8(generated)), input2=Images(real),
        cuda=False, kid=True, fid=True, kid_subset_size=subset, kid_subsets=100,
        input2_cache_name=f"real_{args.real.stem}",  # the real images' features are computed once, then reused
        verbose=False,
    )
    result = {
        "checkpoint": str(args.checkpoint), "method": method, "training_step": checkpoint["step"],
        "schedule": checkpoint.get("schedule", "linear") if method == "ddpm" else None,
        "base_channels": checkpoint["base_channels"],
        "kid_mean": metrics["kernel_inception_distance_mean"], "kid_std": metrics["kernel_inception_distance_std"],
        "fid": metrics["frechet_inception_distance"],
        "generated": args.n, "sampling_steps": args.steps, "eta": args.eta if method == "ddpm" else None,
        "guide": str(args.guide) if args.guide else None, "guidance": args.guidance if args.guide else None,
        "seed": args.seed, "kid_subset_size": subset,
        "real": str(args.real), "generate_seconds": round(generate_seconds, 1),
    }
    (args.checkpoint.parent / f"{name}.json").write_text(json.dumps(result, indent=2))
    print(f"KID {result['kid_mean']:.4f} ± {result['kid_std']:.4f} | FID {result['fid']:.2f} | step {result['training_step']} | "
          f"{args.n} images, {args.steps} steps, eta {args.eta:g}, in {generate_seconds:.0f} s -> {name}.json")


if __name__ == "__main__":
    main()
