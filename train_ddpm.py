"""Train the DDPM or the flow matching model. Re-run the same command to resume from the last checkpoint.

    python train_ddpm.py --steps 40000
    python train_ddpm.py --steps 40000 --method flow

Both methods use this same loop, network and settings, so the only difference between them is the loss.
"""
import argparse
import csv
import os
import time
from pathlib import Path

import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from data import CACHE_FILE, get_loader
from ddpm import DDPM
from flow_matching import FlowMatching
from model import UNet
from utils import get_device, save_grid, sync


def save_checkpoint(path, **state):
    # Write then rename, so that a crash during saving cannot destroy the previous checkpoint.
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("ddpm", "flow"), default="ddpm")
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--schedule", choices=("linear", "cosine"), default="linear", help="DDPM only")
    parser.add_argument("--data", type=Path, default=CACHE_FILE, help="cached image tensor to train on")
    parser.add_argument("--ema-decay", type=float, default=0.9995)
    parser.add_argument("--save-every", type=int, default=2500)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None, help="default: outputs/<method>")
    args = parser.parse_args()
    args.out = args.out or Path("outputs") / args.method

    device = get_device()
    args.out.mkdir(parents=True, exist_ok=True)
    latest = args.out / "latest.pt"

    # Restore the network settings first, so a resumed run cannot build a different model.
    checkpoint = torch.load(latest, map_location=device, weights_only=True) if latest.exists() else None
    base_channels = checkpoint["base_channels"] if checkpoint else args.base_channels
    method = checkpoint.get("method", "ddpm") if checkpoint else args.method
    schedule = checkpoint.get("schedule", "linear") if checkpoint else args.schedule
    if method == "flow":
        schedule = None  # flow matching has no noise schedule

    model = UNet(base_channels=base_channels).to(device)
    # The EMA is a slow-moving average of the weights. It gives clearly better images than the
    # latest weights, which jump around from batch to batch. Sampling always uses the EMA.
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay)).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    diffusion = DDPM(device=device, schedule=schedule) if method == "ddpm" else FlowMatching(device=device)

    step, train_seconds = 0, 0.0
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        ema.load_state_dict(checkpoint["ema"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        step, train_seconds = checkpoint["step"], checkpoint["train_seconds"]
        print(f"Resumed from step {step}")

    torch.manual_seed(args.seed + step)  # different noise after a resume than before it
    loader = get_loader(args.batch_size, args.data)
    parameters = sum(p.numel() for p in model.parameters())
    name = f"DDPM, {schedule} schedule" if method == "ddpm" else "flow matching"
    print(f"{device} | {parameters / 1e6:.1f}M parameters | {len(loader.dataset)} images | {name}")

    log_path = args.out / "log.csv"
    if checkpoint and log_path.exists():
        # Steps after the last save were lost when the run stopped and are trained again, so drop their rows.
        with open(log_path, newline="") as f:
            rows = list(csv.reader(f))
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerows(rows[:1] + [row for row in rows[1:] if int(row[0]) <= step])
    log_file = open(log_path, "a", newline="")
    log = csv.writer(log_file)
    if not checkpoint:
        log.writerow(["step", "loss", "train_seconds"])

    running_loss, running_count = 0.0, 0
    sync(device)
    started = time.perf_counter()
    while step < args.steps:
        for x0 in loader:
            loss = diffusion.loss(model, x0.to(device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ema.update_parameters(model)
            step += 1
            running_loss += loss.item()
            running_count += 1

            if step % args.log_every == 0:
                elapsed = train_seconds + time.perf_counter() - started
                average = running_loss / running_count
                log.writerow([step, f"{average:.5f}", f"{elapsed:.1f}"])
                log_file.flush()
                remaining = (args.steps - step) * elapsed / step
                print(f"step {step:>6} | loss {average:.4f} | {elapsed / 60:6.1f} min | "
                      f"about {remaining / 60:.0f} min left", flush=True)
                running_loss, running_count = 0.0, 0

            if step % args.save_every == 0 or step == args.steps:
                # Stop the clock: previews and saving are not part of the training time we report.
                sync(device)
                train_seconds += time.perf_counter() - started
                save_checkpoint(latest, model=model.state_dict(), ema=ema.state_dict(),
                                optimizer=optimizer.state_dict(), step=step,
                                train_seconds=train_seconds, base_channels=base_channels, method=method,
                                schedule=schedule)
                # The same seed every time, so the previews show one set of images improving.
                images, _ = diffusion.sample(ema, (16, 3, 64, 64), torch.Generator().manual_seed(0))
                save_grid(images, args.out / f"samples_{step:06d}.png", nrow=4)
                started = time.perf_counter()

            if step >= args.steps:
                break

    log_file.close()
    print(f"Done: {step} steps in {train_seconds / 60:.1f} min of training time")


if __name__ == "__main__":
    main()
