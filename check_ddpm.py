"""Checks that do not need a trained model. Run these before spending hours on training.

    python check_ddpm.py
"""
import torch

from data import PokemonDataset
from ddpm import DDPM
from model import UNet
from utils import get_device


def check_schedule():
    """After 1000 steps almost nothing of the image may remain, or sampling starts from the wrong place."""
    diffusion = DDPM()
    assert diffusion.sqrt_alpha_bars[-1] < 0.01, diffusion.sqrt_alpha_bars[-1]
    assert (diffusion.sqrt_alpha_bars[1:] < diffusion.sqrt_alpha_bars[:-1]).all()
    assert torch.allclose(diffusion.sqrt_alpha_bars ** 2 + diffusion.sqrt_one_minus_alpha_bars ** 2,
                          torch.ones(1000), atol=1e-5)
    assert diffusion.posterior_std[0] == 0
    print("ok  schedule: signal left at the final step is", f"{diffusion.sqrt_alpha_bars[-1]:.4f}")


def check_sampler_gaussian():
    """Toy data with a known perfect denoiser. A correct sampler must reproduce the toy distribution.

    This tests the reverse-process maths on its own: no network and no training involved.
    """
    mean, std = 0.2, 0.1
    diffusion = DDPM()

    def perfect_model(x, t):
        root_bar = diffusion._at(diffusion.sqrt_alpha_bars, t)
        bar = root_bar ** 2
        x0 = mean + std ** 2 * root_bar / (bar * std ** 2 + 1 - bar) * (x - root_bar * mean)
        return (x - root_bar * x0) / (1 - bar).sqrt()

    samples, _ = diffusion.sample(perfect_model, (50_000, 1, 1, 1), torch.Generator().manual_seed(0), clip=False)
    assert abs(samples.mean() - mean) < 0.005, samples.mean()
    assert abs(samples.std() - std) < 0.005, samples.std()
    print(f"ok  sampler, Gaussian data: wanted mean {mean} std {std}, got {samples.mean():.4f} {samples.std():.4f}")


def check_sampler_two_points():
    """The same idea with data that is only ever -0.5 or +0.5: the sampler must find both, equally often."""
    a = 0.5
    diffusion = DDPM()

    def perfect_model(x, t):
        root_bar = diffusion._at(diffusion.sqrt_alpha_bars, t)
        bar = root_bar ** 2
        x0 = a * torch.tanh(a * root_bar * x / (1 - bar))
        return (x - root_bar * x0) / (1 - bar).sqrt()

    samples, _ = diffusion.sample(perfect_model, (50_000, 1, 1, 1), torch.Generator().manual_seed(0))
    assert ((samples.abs() - a).abs() < 0.03).float().mean() > 0.99
    positive = (samples > 0).float().mean()
    assert abs(positive - 0.5) < 0.02, positive
    print(f"ok  sampler, two-point data: {positive:.3f} of samples are positive, wanted 0.5")


def check_network_learns(device):
    """On a few fixed images the loss must fall far below 1.0, which is the loss of predicting zeros."""
    torch.manual_seed(0)
    dataset = PokemonDataset(flip=False)
    batch = torch.stack([dataset[i] for i in range(8)]).to(device)
    model = UNet(base_channels=32, dropout=0.0).to(device)
    assert model(batch, torch.zeros(8, dtype=torch.long, device=device)).shape == batch.shape

    diffusion = DDPM(device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(300):
        loss = diffusion.loss(model, batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    first, last = sum(losses[:10]) / 10, sum(losses[-50:]) / 50
    assert last < 0.1, last
    print(f"ok  network learns: loss went from {first:.3f} to {last:.3f}")


if __name__ == "__main__":
    check_schedule()
    check_sampler_gaussian()
    check_sampler_two_points()
    check_network_learns(get_device())
    print("All checks passed")
