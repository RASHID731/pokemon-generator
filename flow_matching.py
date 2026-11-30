"""Flow matching (Lipman et al., 2023): learn to move noise to images along straight lines.

Training: mix an image with noise at a random time t between 0 and 1, and ask the network in which
direction, and how fast, the mix moves from noise towards the image (its velocity).
Sampling: start from noise at t = 0 and follow the predicted velocity in small steps until t = 1.

There is no noise schedule: the straight line between noise and image replaces it.
Careful: here t = 0 is noise and t = 1 is an image, the opposite direction to DDPM.

Paper symbol -> name in this code (paper, section 4.1):
    x_1          images (a clean image; DDPM calls it x_0)
    x_0          noise
    psi_t(x_0)   x_t, the mix at time t (eq. 22)
    v_t          model(x_t, t), the predicted velocity
    u_t          velocity, the true velocity of the mix (eq. 23)
    sigma_min    sigma_min, how much noise is left at t = 1
"""
import torch
import torch.nn.functional as F


class FlowMatching:
    def __init__(self, device="cpu", sigma_min=0.0, time_scale=1000):
        self.device = torch.device(device)
        # The paper only says sigma_min should be "sufficiently small". Meta's flow_matching library uses 0
        # (CondOTProbPath: x_t = t x_1 + (1 - t) x_0), and so does this code.
        self.sigma_min = sigma_min
        # The U-Net was built for DDPM's whole steps 0-999, so time in [0, 1] is stretched to that range.
        # The paper does not say how it feeds t to its network; this is our choice.
        self.time_scale = time_scale

    @staticmethod
    def _at(values):
        """Shape one value per image so it broadcasts over an image batch."""
        return values[:, None, None, None]

    def mix(self, images, noise, t):
        """The point at time t on the straight line from noise to image (paper, eq. 22)."""
        t = self._at(t)
        return (1 - (1 - self.sigma_min) * t) * noise + t * images

    def velocity(self, images, noise):
        """How fast the mix moves: its change per unit of time. Constant, because the line is straight (eq. 23)."""
        return images - (1 - self.sigma_min) * noise

    def loss(self, model, images):
        """Mix each image with noise at a random time and ask the model for the velocity (paper, eq. 23)."""
        t = torch.rand(images.shape[0], device=images.device)  # uniform between 0 and 1 (paper, eq. 9)
        noise = torch.randn_like(images)
        x_t = self.mix(images, noise, t)
        return F.mse_loss(model(x_t, t * self.time_scale), self.velocity(images, noise))

    @torch.no_grad()
    def sample(self, model, shape, generator=None, capture_steps=(), steps=50):
        """Follow the predicted velocity from noise (t = 0) to an image (t = 1) in equal Euler steps.

        Each step moves x by (step length) x (velocity), with one network call per step, so step counts
        compare directly with DDIM's. The paper sampled with an adaptive solver (dopri5, section 6) and
        with the midpoint method for few steps (section 6.2), which needs two network calls per step.
        Random numbers come from a CPU generator so that a seed gives the same images on any device.
        Returns the final images and a dict {k: x after k steps} holding the k listed in capture_steps.
        """
        x = torch.randn(shape, generator=generator).to(self.device)
        captured = {0: x.cpu()} if 0 in capture_steps else {}
        dt = 1 / steps
        for k in range(steps):
            t = torch.full((shape[0],), k * dt, device=self.device)
            x = x + dt * model(x, t * self.time_scale)
            if k + 1 in capture_steps:
                captured[k + 1] = x.cpu()
        return x, captured
