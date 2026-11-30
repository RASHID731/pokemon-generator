"""Checks for the DDIM sampler. They need no trained model, because the toy data has a known perfect denoiser.

    python check_ddim.py
"""
import math

import torch

from ddim import DDIM
from ddpm import DDPM

MEAN, STD = 0.2, 0.1  # toy data that follows a bell curve
POINT = 0.5           # toy data that is only ever -0.5 or +0.5


def gaussian_denoiser(diffusion):
    def perfect_model(x, t):
        root_bar = diffusion._at(diffusion.sqrt_alpha_bars, t)
        bar = root_bar ** 2
        x0 = MEAN + STD ** 2 * root_bar / (bar * STD ** 2 + 1 - bar) * (x - root_bar * MEAN)
        return (x - root_bar * x0) / (1 - bar).sqrt()
    return perfect_model


def two_point_denoiser(diffusion):
    def perfect_model(x, t):
        root_bar = diffusion._at(diffusion.sqrt_alpha_bars, t)
        bar = root_bar ** 2
        x0 = POINT * torch.tanh(POINT * root_bar * x / (1 - bar))
        return (x - root_bar * x0) / (1 - bar).sqrt()
    return perfect_model


def check_visited_steps():
    """Every run must start at the last step and end at step 0, without repeating a step."""
    diffusion = DDIM()
    assert diffusion.visited_steps(1000) == list(range(1000))
    for steps in (2, 3, 10, 20, 50, 100, 999):
        visited = diffusion.visited_steps(steps)
        assert len(set(visited)) == steps and visited == sorted(visited)
        assert visited[0] == 0 and visited[-1] == 999
    print("ok  visited steps, for 10 steps:", diffusion.visited_steps(10))


def check_matches_ddpm():
    """The paper says eta = 1 is DDPM. With all 1000 steps and the same noise, the two samplers must agree."""
    ddpm, ddim = DDPM(), DDIM()
    for name, make_model, clip in (("Gaussian", gaussian_denoiser, False), ("two-point", two_point_denoiser, True)):
        shape = (2000, 1, 1, 1)
        a, _ = ddpm.sample(make_model(ddpm), shape, torch.Generator().manual_seed(0), clip=clip)
        b, _ = ddim.sample(make_model(ddim), shape, torch.Generator().manual_seed(0), clip=clip, steps=1000, eta=1.0)
        largest = (a - b).abs().max()
        assert largest < 1e-3, largest
        print(f"ok  eta = 1 matches DDPM, {name} data: largest difference {largest:.1e}")


def check_no_extra_noise():
    """With eta = 0 only the starting noise may be drawn. With eta = 1 more must be drawn."""
    diffusion = DDIM()
    model = gaussian_denoiser(diffusion)
    shape = (4, 1, 1, 1)
    one_draw = torch.Generator().manual_seed(0)
    torch.randn(shape, generator=one_draw)
    used = torch.Generator().manual_seed(0)
    diffusion.sample(model, shape, used, steps=20, eta=0.0)
    assert torch.equal(used.get_state(), one_draw.get_state())
    used = torch.Generator().manual_seed(0)
    diffusion.sample(model, shape, used, steps=20, eta=1.0)
    assert not torch.equal(used.get_state(), one_draw.get_state())
    print("ok  eta = 0 draws random numbers only once, for the starting noise")


def check_exact_path():
    """For bell-curve data each step multiplies the distance from the mean by a number we can work out
    by hand, so the sampler's output is known exactly for any number of steps. Bigger steps shrink it more."""
    diffusion = DDIM()
    model = gaussian_denoiser(diffusion)
    shape = (10_000, 1, 1, 1)
    for steps in (1000, 50, 10):
        start = torch.randn(shape, generator=torch.Generator().manual_seed(0)).double()
        bars = [1.0] + [diffusion.alpha_bars[step].item() for step in diffusion.visited_steps(steps)]
        scale = 1.0
        for bar_prev, bar in zip(bars[:-1], bars[1:]):
            scale *= (math.sqrt(bar * bar_prev) * STD ** 2 + math.sqrt((1 - bar) * (1 - bar_prev))) / (bar * STD ** 2 + 1 - bar)
        expected = MEAN + scale * (start - math.sqrt(bars[-1]) * MEAN)

        samples, _ = diffusion.sample(model, shape, torch.Generator().manual_seed(0), clip=False, steps=steps)
        largest = (samples - expected).abs().max()
        assert largest < 1e-4, (steps, largest)
        print(f"ok  exact path, {steps:>4} steps: largest difference {largest:.1e}, spread {scale:.4f} (toy data has {STD})")


def check_distributions():
    """With every step, eta = 0 must reproduce the toy data. The two-point data must also survive 50 steps."""
    diffusion = DDIM()
    shape = (50_000, 1, 1, 1)
    samples, _ = diffusion.sample(gaussian_denoiser(diffusion), shape, torch.Generator().manual_seed(0),
                                  clip=False, steps=1000)
    assert abs(samples.mean() - MEAN) < 0.005, samples.mean()
    assert abs(samples.std() - STD) < 0.005, samples.std()
    print(f"ok  Gaussian data, 1000 steps: wanted mean {MEAN} std {STD}, got {samples.mean():.4f} {samples.std():.4f}")
    for steps in (1000, 50):
        samples, _ = diffusion.sample(two_point_denoiser(diffusion), shape, torch.Generator().manual_seed(0), steps=steps)
        near = ((samples.abs() - POINT).abs() < 0.03).float().mean()
        positive = (samples > 0).float().mean()
        assert near > 0.99, (steps, near)
        assert abs(positive - 0.5) < 0.02, (steps, positive)
        print(f"ok  two-point data, {steps:>4} steps: {near:.3f} landed on a point, {positive:.3f} positive, wanted 0.5")


if __name__ == "__main__":
    check_visited_steps()
    check_matches_ddpm()
    check_no_extra_noise()
    check_exact_path()
    check_distributions()
    print("All checks passed")
