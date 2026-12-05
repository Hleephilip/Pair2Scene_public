"""Deterministic DDIM with the original 1000-step cosine schedule.

The arithmetic and float64 schedule follow OpenAI guided-diffusion.
Model queries use original, not respaced, timesteps.
"""

import math

import numpy as np
import torch


class DDIM:
    def __init__(self, steps=50):
        for stride in range(1, 1000):
            if len(range(0, 1000, stride)) == steps:
                self.timesteps = list(range(0, 1000, stride))
                break
        else:
            raise ValueError("Cannot construct integer-stride DDIM with {} steps".format(steps))
        alpha_bar = lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
        betas = np.array(
            [min(1 - alpha_bar((i + 1) / 1000) / alpha_bar(i / 1000), 0.999) for i in range(1000)],
            dtype=np.float64,
        )
        original_alphas = np.cumprod(1 - betas)
        previous, respaced = 1.0, []
        for step in self.timesteps:
            respaced.append(1 - original_alphas[step] / previous)
            previous = original_alphas[step]
        self.alphas = np.cumprod(1 - np.array(respaced))
        self.previous_alphas = np.append(1.0, self.alphas[:-1])
        self.recip = np.sqrt(1 / self.alphas)
        self.recipm1 = np.sqrt(1 / self.alphas - 1)

    @staticmethod
    def coefficient(values, step, x):
        # Match the original NumPy float64 -> torch float32 coefficient conversion.
        return torch.tensor([values[step]], dtype=torch.float32, device=x.device).view(1, 1, 1)

    def noise(self, x, clean, step):
        return (self.coefficient(self.recip, step, x) * x - clean) / self.coefficient(
            self.recipm1, step, x
        )

    def weight(self, step, x):
        return 1 - self.coefficient(self.alphas, step, x)

    def transition(self, x, clean, step):
        noise = self.noise(x, clean, step)
        previous = self.coefficient(self.previous_alphas, step, x)
        # The deterministic transition still consumes the original RNG draw.
        # Keeping this draw and initialization order preserves seeded runs.
        torch.randn_like(x)
        return clean * torch.sqrt(previous) + torch.sqrt(1 - previous) * noise
