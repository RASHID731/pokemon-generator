"""DDPM (Ho et al., 2020): the noise schedule, the training loss and the sampler.

Names are based on the paper's symbols, so this can be read next to it:
    beta_t       how much noise step t adds
    alpha_t      1 - beta_t
    alpha_bar_t  alpha_1 * ... * alpha_t; its square root is how much of the image is left at step t
    x_0          a clean image;  x_t  the same image after t steps of noising

Plural names hold all 1000 values, so alpha_bars[t] is alpha_bar_t.

Paper symbol -> name in this code:
    epsilon        noise
    epsilon_theta  model(x, t), predicted_noise
    x_hat_0        x0_hat, the network's guess of the clean image
    mu_tilde       mean
    sigma_t        posterior_std

Steps count from 0 here and from 1 in the paper, so betas[0] is the paper's beta_1.
"""
import math

import torch
import torch.nn.functional as F


def make_betas(schedule, timesteps, beta_start, beta_end):
    """How much noise each step adds. Computed in double precision on the CPU, because Apple GPUs lack it."""
    if schedule == "linear":  # the DDPM paper's choice (section 4)
        return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)
    if schedule == "cosine":  # Nichol & Dhariwal 2021, section 3.2, eq. 17: destroys the image more gradually
        s = 0.008
        f = torch.cos((torch.arange(timesteps + 1, dtype=torch.float64) / timesteps + s) / (1 + s) * math.pi / 2) ** 2
        alpha_bars = f / f[0]
        # beta_t = 1 - alpha_bar_t / alpha_bar_{t-1}, capped at 0.999 as in the paper so the last steps stay finite
        return (1 - alpha_bars[1:] / alpha_bars[:-1]).clamp(max=0.999)
    raise ValueError(f"unknown schedule {schedule!r}")


class DDPM:
    def __init__(self, timesteps=1000, beta_start=1e-4, beta_end=0.02, device="cpu", schedule="linear"):
        self.timesteps = timesteps
        self.device = torch.device(device)
        self.schedule = schedule

        betas = make_betas(schedule, timesteps, beta_start, beta_end)
        alphas = 1 - betas
        alpha_bars = alphas.cumprod(0)
        alpha_bars_prev = torch.cat([torch.ones(1, dtype=torch.float64), alpha_bars[:-1]])
        self.alpha_bars = alpha_bars  # kept in double precision for the DDIM sampler

        to_device = lambda values: values.float().to(self.device)
        self.sqrt_alpha_bars = to_device(alpha_bars.sqrt())
        self.sqrt_one_minus_alpha_bars = to_device((1 - alpha_bars).sqrt())

        # The exact distribution of x_{t-1} given x_t and x_0 is a Gaussian (paper, eq. 6-7).
        self.posterior_x0_coef = to_device(alpha_bars_prev.sqrt() * betas / (1 - alpha_bars))
        self.posterior_xt_coef = to_device(alphas.sqrt() * (1 - alpha_bars_prev) / (1 - alpha_bars))
        self.posterior_std = to_device((betas * (1 - alpha_bars_prev) / (1 - alpha_bars)).sqrt())

    @staticmethod
    def _at(values, t):
        """Pick the value for each image's own t, shaped so it broadcasts over an image batch."""
        return values[t][:, None, None, None]

    def add_noise(self, x0, t, noise):
        """Forward process: jump straight to step t in one go (paper, eq. 4)."""
        return self._at(self.sqrt_alpha_bars, t) * x0 + self._at(self.sqrt_one_minus_alpha_bars, t) * noise

    def loss(self, model, x0):
        """Noise each image by a random amount and ask the model what noise was added (paper, Algorithm 1)."""
        t = torch.randint(0, self.timesteps, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        return F.mse_loss(model(self.add_noise(x0, t, noise), t), noise)

    def predict_x0(self, x_t, t, predicted_noise):
        """Rearrange the forward formula: if this is the noise, what was the clean image?"""
        return (x_t - self._at(self.sqrt_one_minus_alpha_bars, t) * predicted_noise) / self._at(self.sqrt_alpha_bars, t)

    @torch.no_grad()
    def sample(self, model, shape, generator=None, capture_steps=(), clip=True):
        """Reverse process: start from pure noise and denoise for every step (paper, Algorithm 2).

        Random numbers come from a CPU generator so that a seed gives the same images on any device.
        Returns the final images and a dict {t: x_t} holding the steps listed in capture_steps.
        """
        randn = lambda: torch.randn(shape, generator=generator).to(self.device)
        x = randn()
        captured = {}
        for step in reversed(range(self.timesteps)):
            t = torch.full((shape[0],), step, device=self.device, dtype=torch.long)
            x0_hat = self.predict_x0(x, t, model(x, t))
            if clip:  # real images live in [-1, 1], so anything outside is certainly a mistake
                x0_hat = x0_hat.clamp(-1, 1)
            mean = self._at(self.posterior_x0_coef, t) * x0_hat + self._at(self.posterior_xt_coef, t) * x
            x = mean + self._at(self.posterior_std, t) * randn()  # the std is exactly 0 at the last step
            if step in capture_steps:
                captured[step] = x.cpu()
        return x, captured
