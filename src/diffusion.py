"""DDPM written from scratch: noise schedules, forward process, loss, samplers (ancestral, DDIM).

Notation follows Ho et al. (2020):
  beta_t, alpha_t = 1 - beta_t, abar_t = prod_{s<=t} alpha_s
  q(x_t | x_0) = N(sqrt(abar_t) x_0, (1 - abar_t) I)
  loss = E || eps - eps_theta(x_t, t) ||^2
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------------- schedules
def linear_betas(T: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    """Linear schedule of Ho et al., rescaled so that it is comparable for any T (defined for T=1000)."""
    scale = 1000 / T
    return torch.linspace(beta_start * scale, beta_end * scale, T, dtype=torch.float64)


def cosine_betas(T: int, s: float = 0.008, max_beta: float = 0.999) -> torch.Tensor:
    """Cosine schedule of Nichol & Dhariwal (2021): abar_t = cos^2(((t/T)+s)/(1+s) * pi/2) / abar_0."""
    t = torch.linspace(0, T, T + 1, dtype=torch.float64)
    abar = torch.cos(((t / T) + s) / (1 + s) * math.pi / 2) ** 2
    abar = abar / abar[0]
    betas = 1 - abar[1:] / abar[:-1]
    return betas.clamp(max=max_beta)


def make_betas(schedule: str, T: int) -> torch.Tensor:
    if schedule == "linear":
        return linear_betas(T)
    if schedule == "cosine":
        return cosine_betas(T)
    raise ValueError(f"unknown schedule {schedule!r}")


def _extract(a: torch.Tensor, t: torch.Tensor, shape) -> torch.Tensor:
    out = a.gather(0, t)
    return out.reshape(-1, *([1] * (len(shape) - 1)))


# ----------------------------------------------------------------------------- diffusion
class GaussianDiffusion:
    def __init__(self, betas: torch.Tensor, device: str | torch.device = "cpu"):
        betas = betas.double()
        self.T = len(betas)
        alphas = 1.0 - betas
        abar = torch.cumprod(alphas, 0)
        abar_prev = torch.cat([torch.ones(1, dtype=torch.float64), abar[:-1]])
        post_var = betas * (1 - abar_prev) / (1 - abar)  # beta_tilde_t
        f = lambda x: x.float().to(device)
        self.betas, self.alphas, self.abar, self.abar_prev = map(f, (betas, alphas, abar, abar_prev))
        self.sqrt_abar = f(abar.sqrt())
        self.sqrt_one_minus_abar = f((1 - abar).sqrt())
        self.sqrt_recip_abar = f(1 / abar.sqrt())
        self.sqrt_recipm1_abar = f((1 / abar - 1).sqrt())
        self.post_var = f(post_var)
        self.post_logvar = f(torch.log(torch.cat([post_var[1:2], post_var[1:]]).clamp(min=1e-20)))
        self.post_coef1 = f(betas * abar_prev.sqrt() / (1 - abar))
        self.post_coef2 = f((1 - abar_prev) * alphas.sqrt() / (1 - abar))
        self.device = torch.device(device)

    # forward process, closed form
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x0)
        return _extract(self.sqrt_abar, t, x0.shape) * x0 + _extract(self.sqrt_one_minus_abar, t, x0.shape) * noise

    def loss(self, model, x0: torch.Tensor, t: torch.Tensor | None = None) -> torch.Tensor:
        b = x0.shape[0]
        if t is None:
            t = torch.randint(0, self.T, (b,), device=x0.device)
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        pred = model(x_t, t)
        return F.mse_loss(pred, noise)

    def predict_x0(self, x_t, t, eps):
        return _extract(self.sqrt_recip_abar, t, x_t.shape) * x_t - _extract(self.sqrt_recipm1_abar, t, x_t.shape) * eps

    # ancestral sampling (DDPM), all T steps
    @torch.no_grad()
    def sample_ddpm(self, model, shape, generator: torch.Generator | None = None, progress: bool = False):
        x = torch.randn(shape, device=self.device, generator=generator)
        for i in reversed(range(self.T)):
            t = torch.full((shape[0],), i, device=self.device, dtype=torch.long)
            eps = model(x, t)
            x0 = self.predict_x0(x, t, eps).clamp(-1, 1)
            mean = _extract(self.post_coef1, t, shape) * x0 + _extract(self.post_coef2, t, shape) * x
            if i > 0:
                noise = torch.randn(shape, device=self.device, generator=generator)
                x = mean + torch.exp(0.5 * _extract(self.post_logvar, t, shape)) * noise
            else:
                x = mean
        return x

    # deterministic DDIM (Song et al., 2021) with a sub-sequence of steps; eta=0 -> deterministic
    @torch.no_grad()
    def sample_ddim(self, model, shape, num_steps: int = 50, eta: float = 0.0,
                    generator: torch.Generator | None = None):
        steps = torch.linspace(0, self.T - 1, num_steps, device=self.device).round().long().unique()
        steps = steps.flip(0)  # high -> low
        x = torch.randn(shape, device=self.device, generator=generator)
        for j, i in enumerate(steps.tolist()):
            t = torch.full((shape[0],), i, device=self.device, dtype=torch.long)
            eps = model(x, t)
            x0 = self.predict_x0(x, t, eps).clamp(-1, 1)
            abar_t = self.abar[i]
            abar_prev = self.abar[steps[j + 1]] if j + 1 < len(steps) else torch.tensor(1.0, device=self.device)
            eps = (x - abar_t.sqrt() * x0) / (1 - abar_t).sqrt()  # eps consistent with clipped x0
            sigma = eta * torch.sqrt((1 - abar_prev) / (1 - abar_t) * (1 - abar_t / abar_prev))
            dir_xt = torch.sqrt((1 - abar_prev - sigma ** 2).clamp(min=0)) * eps
            x = abar_prev.sqrt() * x0 + dir_xt
            if eta > 0 and j + 1 < len(steps):
                x = x + sigma * torch.randn(shape, device=self.device, generator=generator)
        return x


# ----------------------------------------------------------------------------- flow matching
class FlowMatching:
    """Rectified-flow style conditional flow matching (Lipman et al., 2023) with a linear path.

    x_s = (1 - s) * noise + s * x_data, s in [0, 1];  target velocity v = x_data - noise.
    The same U-Net is used; the continuous time s is multiplied by `time_scale` inside the net.
    """

    def __init__(self, device: str | torch.device = "cpu", time_scale: float = 1000.0):
        self.device = torch.device(device)
        self.time_scale = time_scale

    def loss(self, model, x1: torch.Tensor) -> torch.Tensor:
        b = x1.shape[0]
        s = torch.rand(b, device=x1.device)
        x0 = torch.randn_like(x1)
        s_ = s.view(-1, 1, 1, 1)
        x_s = (1 - s_) * x0 + s_ * x1
        pred = model(x_s, s * self.time_scale)
        return F.mse_loss(pred, x1 - x0)

    @torch.no_grad()
    def sample_euler(self, model, shape, num_steps: int = 50, generator: torch.Generator | None = None):
        x = torch.randn(shape, device=self.device, generator=generator)
        dt = 1.0 / num_steps
        for k in range(num_steps):
            s = torch.full((shape[0],), k * dt, device=self.device)
            x = x + dt * model(x, s * self.time_scale)
        return x
