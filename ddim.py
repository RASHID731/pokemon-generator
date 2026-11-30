"""DDIM (Song et al., 2021): a faster way to generate images from a network trained for DDPM.

Training is exactly the same, so there is nothing new to train. Only the sampler changes:
    - it can skip steps, so 50 network calls can replace 1000 (paper, section 4.2)
    - with eta = 0 it adds no fresh noise, so the starting noise alone decides the image (section 4.1)

Careful: the DDIM paper writes alpha_t for what the DDPM paper and this code call alpha_bar_t.

Paper symbol -> name in this code:
    alpha_t        alpha_bar
    alpha_{t-1}    alpha_bar_prev (the value at the previous visited step, not the step just below)
    tau            visited_steps
    S              steps
    epsilon_theta  noise
    sigma          sigma
"""
import math

import torch

from ddpm import DDPM


class DDIM(DDPM):
    def visited_steps(self, steps):
        """The steps the sampler stops at, evenly spaced, from 0 up to the last step."""
        assert 2 <= steps <= self.timesteps, steps
        return torch.linspace(0, self.timesteps - 1, steps).round().long().tolist()

    @torch.no_grad()
    def sample(self, model, shape, generator=None, capture_steps=(), clip=True, steps=50, eta=0.0):
        """Reverse process over the visited steps only (paper, eq. 12, with sigma from eq. 16).

        eta = 0 is DDIM. eta = 1 with all 1000 steps is the same process as DDPM.sample.
        Returns the final images and a dict {t: x_t} holding the steps listed in capture_steps.
        """
        randn = lambda: torch.randn(shape, generator=generator).to(self.device)
        x = randn()
        captured = {}
        visited = self.visited_steps(steps)
        for i in reversed(range(steps)):
            step = visited[i]
            alpha_bar = self.alpha_bars[step].item()
            alpha_bar_prev = self.alpha_bars[visited[i - 1]].item() if i > 0 else 1.0  # paper: alpha_0 = 1

            t = torch.full((shape[0],), step, device=self.device, dtype=torch.long)
            noise = model(x, t)
            x0_hat = self.predict_x0(x, t, noise)
            if clip:  # as in DDPM, then make the noise agree with the clipped image
                x0_hat = x0_hat.clamp(-1, 1)
                noise = (x - math.sqrt(alpha_bar) * x0_hat) / math.sqrt(1 - alpha_bar)

            sigma = eta * math.sqrt((1 - alpha_bar_prev) / (1 - alpha_bar) * (1 - alpha_bar / alpha_bar_prev))
            x = math.sqrt(alpha_bar_prev) * x0_hat + math.sqrt(1 - alpha_bar_prev - sigma ** 2) * noise
            if eta > 0:
                x = x + sigma * randn()
            if step in capture_steps:
                captured[step] = x.cpu()
        return x, captured
