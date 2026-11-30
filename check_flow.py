"""Checks for flow matching. They need no trained model, because the toy data has a known perfect velocity.

    python check_flow.py
"""
import torch

from flow_matching import FlowMatching

MEAN, STD = 0.2, 0.1  # toy data that follows a bell curve


def gaussian_velocity(flow):
    """The exact average velocity at x and t when the data is a bell curve and sigma_min is 0.

    x_t = (1 - t) noise + t image has mean t MEAN and variance (1 - t)^2 + t^2 STD^2. The velocity
    image - noise has mean MEAN, and it shares (t STD^2 - (1 - t)) of variance with x_t. For two bell
    curves, the best guess is then a straight-line fit.
    """
    def perfect_model(x, scaled_t):
        t = (scaled_t / flow.time_scale)[:, None, None, None]
        slope = (t * STD ** 2 - (1 - t)) / ((1 - t) ** 2 + t ** 2 * STD ** 2)
        return MEAN + slope * (x - t * MEAN)
    return perfect_model


def check_path_ends():
    """The mix must be pure noise at t = 0 and the image at t = 1, and the velocity its slope in between."""
    flow = FlowMatching()
    images, noise = torch.randn(4, 3, 8, 8), torch.randn(4, 3, 8, 8)
    assert torch.allclose(flow.mix(images, noise, torch.zeros(4)), noise)
    assert torch.allclose(flow.mix(images, noise, torch.ones(4)), images)
    t, h = torch.rand(4), 1e-3
    slope = (flow.mix(images, noise, t + h) - flow.mix(images, noise, t - h)) / (2 * h)
    largest = (slope - flow.velocity(images, noise)).abs().max()
    assert largest < 1e-3, largest
    print(f"ok  mix runs from noise to image; velocity is its slope (largest difference {largest:.1e})")


def check_sampler_reaches_data():
    """For bell-curve data the exact path is known: noise z must end at MEAN + STD z.

    Each Euler step moves in a straight line while the path curves, so a small error remains. It must
    halve when the steps double, which shows the sampler follows the exact path. Fewer steps leave a
    larger error: the price of skipping steps, as with DDIM.
    """
    flow = FlowMatching()
    model = gaussian_velocity(flow)
    shape = (5000, 1, 1, 1)
    start = torch.randn(shape, generator=torch.Generator().manual_seed(0))
    errors = {}
    for steps in (4000, 2000, 1000, 100, 50, 20, 10):
        end, _ = flow.sample(model, shape, torch.Generator().manual_seed(0), steps=steps)
        errors[steps] = (end - (MEAN + STD * start)).abs().max().item()
        print(f"    {steps:>4} steps: largest distance from the exact end point {errors[steps]:.1e}")
    ratio = errors[4000] / errors[2000]
    assert errors[4000] < 1e-3 and 0.4 < ratio < 0.6, (errors[4000], ratio)
    print(f"ok  error shrinks with more steps (doubling the steps multiplies it by {ratio:.2f})")


def check_capture():
    """Captured states must be the starting noise, the states in between and the final result."""
    flow = FlowMatching()
    shape = (3, 1, 2, 2)
    end, captured = flow.sample(gaussian_velocity(flow), shape, torch.Generator().manual_seed(1),
                                capture_steps=(0, 5, 10), steps=10)
    start = torch.randn(shape, generator=torch.Generator().manual_seed(1))
    assert sorted(captured) == [0, 5, 10]
    assert torch.equal(captured[0], start) and torch.equal(captured[10], end)
    print("ok  capture keeps the start, the middle and the end")


if __name__ == "__main__":
    check_path_ends()
    check_sampler_reaches_data()
    check_capture()
