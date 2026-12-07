"""Conditional raster diffusion with separately predicted page placement."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .raster import Block, ReferenceEncoder, StyleBlock, ink_box, remap_box


def noise_weights(time: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    phase = (time*(1-2*.001)+.001)*math.pi/2
    return phase.cos(), phase.sin()


class InkDiffusion(nn.Module):
    """Raster geometry is sampled from a learned denoiser, conditioned on pixels only."""

    def __init__(self):
        super().__init__()
        # Share the reference representation with the deterministic raster experiment.
        self.style = ReferenceEncoder()
        self.time_embed = nn.Sequential(nn.Linear(32, 128), nn.SiLU(), nn.Linear(128, 96))
        self.content_start = Block(1, 24)
        self.start = Block(25, 32)
        self.down1 = Block(32, 48, 2)
        self.down2 = Block(48, 64, 2)
        self.down3 = Block(64, 96, 2)
        self.down4 = Block(96, 128, 2)
        self.mid1 = StyleBlock(128, 128, 96)
        self.mid2 = StyleBlock(128, 128, 96)
        self.up = nn.ModuleList([
            StyleBlock(128+96, 96, 96), StyleBlock(96+64, 64, 96),
            StyleBlock(64+48, 48, 96), StyleBlock(48+32+24, 32, 96),
        ])
        self.out = nn.Conv2d(32, 1, 3, padding=1)
        self.box_head = nn.Sequential(nn.Linear(96+4, 96), nn.SiLU(), nn.Linear(96, 4))

    def encode_style(self, reference: torch.Tensor) -> torch.Tensor:
        return self.style.encode_style(reference)

    def placement(self, original_content: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        raw = self.box_head(torch.cat((style, ink_box(original_content)), 1)).float()
        return torch.cat((.5*raw[:, :2].tanh(), .10+.85*raw[:, 2:].sigmoid()), 1)

    def denoise(self, noisy: torch.Tensor, content: torch.Tensor,
                style: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        frequencies = torch.arange(16, device=time.device, dtype=time.dtype)
        angle = time[:, None]*(2*math.pi*torch.exp(frequencies*math.log(100)/15))
        condition = self.time_embed(torch.cat((angle.sin(), angle.cos()), 1))+style
        canonical = self.content_start(content)
        x0 = self.start(torch.cat((noisy, canonical), 1))
        x1 = self.down1(x0)
        x2 = self.down2(x1)
        x3 = self.down3(x2)
        x4 = self.down4(x3)
        x = x4+self.mid2(self.mid1(x4, condition), condition)
        for layer, skip in zip(self.up, (x3, x2, x1, torch.cat((x0, canonical), 1))):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = layer(torch.cat((x, skip), dim=1), condition)
        return self.out(x)

    @torch.no_grad()
    def decode(self, content: torch.Tensor, style: torch.Tensor, steps: int = 24,
               seed: int = 12, guidance: float = 1.6, *,
               initial_ink: torch.Tensor | None = None, start_noise: float = .55) -> torch.Tensor:
        """Return logits in the predicted writer-specific page frame."""
        box = self.placement(content, style)
        forms = remap_box(content, ink_box(content))
        ink = self.sample_aligned(forms,style,steps,seed,guidance,initial_ink=initial_ink,start_noise=start_noise)
        return torch.logit(remap_box(ink,box,restore=True),eps=1e-5)

    @torch.no_grad()
    def sample_aligned(self, forms: torch.Tensor, style: torch.Tensor, steps: int, seed: int,
                       guidance: float, *, initial_ink: torch.Tensor | None = None,
                       start_noise: float = .55) -> torch.Tensor:
        """Sample ink in the fitted glyph box so a raster draft can retain its placement."""
        if steps < 2:
            raise ValueError("Diffusion needs at least two steps")
        device = forms.device
        rng = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn(forms.shape, device=device, generator=rng)
        start = 1.
        if initial_ink is not None:
            if initial_ink.shape != forms.shape or not 0 < start_noise < 1:
                raise ValueError("The learned draft needs the same shape and a noise level in (0, 1)")
            start = start_noise
            alpha, sigma = noise_weights(forms.new_tensor(start))
            x = alpha*(2*initial_ink-1)+sigma*x
        timesteps = torch.linspace(start, 0, steps+1, device=device)
        styles = torch.cat((style, torch.zeros_like(style)))
        forms = forms.repeat(2, 1, 1, 1)
        for k, (time, next_time) in enumerate(zip(timesteps[:-1], timesteps[1:])):
            velocity, unconditioned = self.denoise(x.repeat(2, 1, 1, 1), forms, styles,
                                                    time.expand(len(styles))).chunk(2)
            velocity = unconditioned+guidance*(velocity-unconditioned)
            alpha, sigma = noise_weights(time)
            x0 = (alpha*x-sigma*velocity).clamp(-1, 1)
            if k+1 == steps:
                break
            next_alpha, next_sigma = noise_weights(next_time)
            x = next_alpha*x0+next_sigma*(x-alpha*x0)/sigma
        return (x0+1)/2
