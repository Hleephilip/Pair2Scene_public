"""Pair2Scene aggregation and simultaneous post-aggregation refinement."""

import numpy as np
import torch

from .diffusion import DDIM

# Preserve the original implementation's update magnitude (not a YAML option).
# This multiplier is not present in paper Eqs. (8)-(15); see the README.
PRIOR_STEP_SCALE = 0.001
BONES = [
    (0, 2),
    (2, 5),
    (5, 8),
    (8, 11),
    (0, 1),
    (1, 4),
    (4, 7),
    (7, 10),
    (0, 3),
    (3, 6),
    (6, 9),
    (9, 12),
    (12, 15),
    (9, 14),
    (14, 17),
    (17, 19),
    (19, 21),
    (9, 13),
    (13, 16),
    (16, 18),
    (18, 20),
]
BONE_WEIGHTS = [
    0.9,
    0.9,
    0.8,
    0.7,
    0.9,
    0.9,
    0.8,
    0.7,
    1.0,
    1.0,
    1.0,
    0.9,
    0.8,
    0.5,
    0.4,
    0.3,
    0.2,
    0.5,
    0.4,
    0.3,
    0.2,
]


class Normalizer:
    def __init__(self, directory):
        from pathlib import Path

        self.mean = np.load(Path(directory) / "global_mean.npy", allow_pickle=False).astype(
            np.float32
        )
        self.std = np.load(Path(directory) / "global_std.npy", allow_pickle=False).astype(
            np.float32
        )
        if self.mean.shape != (262,) or self.std.shape != (262,):
            raise ValueError("Normalization statistics must each have shape [262]")
        if (
            not np.isfinite(self.mean).all()
            or not np.isfinite(self.std).all()
            or (self.std <= 0).any()
        ):
            raise ValueError("Invalid normalization statistics")

    def decode(self, x):
        if isinstance(x, torch.Tensor):
            mean = torch.as_tensor(self.mean, device=x.device)
            std = torch.as_tensor(self.std, device=x.device)
            return x * std + mean
        return x * self.std + self.mean

    def joints(self, x):
        return self.decode(x)[..., :66].reshape(*x.shape[:-1], 22, 3)


def segment_distance(p1, q1, p2, q2):
    """Preserve the original clamped segment-distance calculation."""
    eps = 1e-8
    u, v, w = q1 - p1, q2 - p2, p1 - p2
    a, b, c = (u * u).sum(-1), (u * v).sum(-1), (v * v).sum(-1)
    d, e = (u * w).sum(-1), (v * w).sum(-1)
    denominator = (a * c - b * b).clamp_min(eps)
    s = ((b * e - c * d) / denominator).clamp(0, 1)
    t = ((b * s + e) / c.clamp_min(eps)).clamp(0, 1)
    s = ((b * t - d) / a.clamp_min(eps)).clamp(0, 1)
    delta = p1 + s.unsqueeze(-1) * u - (p2 + t.unsqueeze(-1) * v)
    return torch.sqrt((delta**2).sum(-1).clamp_min(1e-12))


class Pair2SceneSampler:
    def __init__(self, backend, normalizer, cfg):
        self.backend = backend
        self.normalizer = normalizer
        self.schedule = DDIM(cfg["SAMPLING"]["STEPS"])
        self.losses = cfg["LOSSES"]
        self.device = backend.device
        self.bones = torch.tensor(BONES, dtype=torch.long, device=self.device)
        weights = torch.tensor(BONE_WEIGHTS, dtype=torch.float32, device=self.device)
        self.bone_pair_weights = weights[:, None] * weights[None, :]

    def predict(self, x, other, condition, step):
        return self.backend.predict(x, other, condition, self.schedule.timesteps[step])

    @staticmethod
    def average(proposals):
        # Match multiply-then-sum aggregation rather than changing its rounding.
        stacked = torch.stack(proposals)
        weights = torch.ones(len(proposals), device=stacked.device, dtype=stacked.dtype)
        weights = weights / weights.sum()
        return (stacked * weights.view(-1, 1, 1, 1)).sum(0)

    @torch.no_grad()
    def aggregate(self, samples, graph, conditions, step):
        proposals, clean = [], []
        for target, neighbors in enumerate(graph.incoming):
            target_proposals, target_clean = [], []
            for source in neighbors:
                prediction = self.predict(
                    samples[target], samples[source], conditions[(target, source)], step
                )
                target_proposals.append(self.schedule.transition(samples[target], prediction, step))
                target_clean.append(prediction)
            proposals.append(self.average(target_proposals))
            clean.append(self.average(target_clean))
        return proposals, clean

    @torch.no_grad()
    def prior_gradient(self, target, proposals, clean, graph, conditions, step):
        x = proposals[target]
        gradient = torch.zeros_like(x)
        reference = self.schedule.noise(x, clean[target].detach(), step)
        for source in graph.incoming[target]:
            prediction = self.predict(x, proposals[source], conditions[(target, source)], step)
            gradient = gradient + (self.schedule.noise(x, prediction, step) - reference)
        gradient = gradient / len(graph.incoming[target])
        return PRIOR_STEP_SCALE * self.schedule.weight(step, x) * gradient

    def collision_loss(self, a, b, margin):
        a0, a1 = a[:, :, self.bones[:, 0]], a[:, :, self.bones[:, 1]]
        b0, b1 = b[:, :, self.bones[:, 0]], b[:, :, self.bones[:, 1]]
        distances = segment_distance(
            a0[:, :, :, None], a1[:, :, :, None], b0[:, :, None], b1[:, :, None]
        )
        penalties = torch.relu(float(margin) - distances).pow(2)
        weighted = penalties * self.bone_pair_weights.view(1, 1, *self.bone_pair_weights.shape)
        denominator = self.bone_pair_weights.sum().clamp_min(1e-8) * a.shape[0] * a.shape[1]
        return weighted.sum() / denominator

    def geometry_losses(self, target, prediction, clean, graph):
        cfg = self.losses
        zero = prediction.new_zeros(())
        col, coh, sep = zero, zero, zero
        joints = self.normalizer.joints(prediction)
        if cfg["COL_WEIGHT"] > 0:
            for other in range(graph.people):
                if other == target:
                    continue
                margin = (
                    cfg["RELATED_MARGIN"]
                    if graph.related(target, other)
                    else cfg["UNRELATED_MARGIN"]
                )
                fixed = self.normalizer.joints(clean[other].detach())
                col = col + cfg["COL_WEIGHT"] * self.collision_loss(joints, fixed, margin)
        group = next((g for g in graph.groups if target in g), None)
        if group is None:
            return col, coh, sep
        # Decode the group root independently of collision joints. This keeps
        # gradient accumulation/scaling in the same order as the research code.
        roots = {target: self.normalizer.joints(prediction)[..., 0, :][..., [0, 2]]}

        def root(person):
            if person not in roots:
                roots[person] = self.normalizer.joints(clean[person].detach())[..., 0, :][
                    ..., [0, 2]
                ]
            return roots[person]

        def centroid(members):
            return torch.stack([root(person) for person in members]).mean(0)

        if cfg["COH_WEIGHT"] > 0 and len(group) > 1:
            distance = torch.norm(root(target) - centroid(group), dim=-1)
            coh = cfg["COH_WEIGHT"] * torch.relu(distance - cfg["COH_RADIUS"]).pow(2).mean()
        if cfg["SEP_WEIGHT"] > 0 and len(graph.groups) > 1:
            center = centroid(group)
            for other_group in graph.groups:
                if other_group is group:
                    continue
                distance = torch.norm(center - centroid(other_group).detach(), dim=-1)
                sep = (
                    sep + cfg["SEP_WEIGHT"] * torch.relu(cfg["SEP_MARGIN"] - distance).pow(2).mean()
                )
        return col, coh, sep

    def geometry_gradient(self, target, proposals, clean, graph, conditions, step):
        x = proposals[target].detach().requires_grad_()
        source = graph.incoming[target][0]
        with torch.enable_grad():
            prediction = self.predict(
                x, proposals[source].detach(), conditions[(target, source)], step
            )
            col, coh, sep = self.geometry_losses(target, prediction, clean, graph)
            loss = col + coh + sep
            gradient = (
                torch.autograd.grad(loss, x)[0]
                if loss.requires_grad and loss.detach().item() != 0
                else torch.zeros_like(x)
            )
        return gradient.detach(), {
            "col": col.detach().item(),
            "coh": coh.detach().item(),
            "sep": sep.detach().item(),
        }

    def refine(self, proposals, clean, graph, conditions, step):
        refined, logs = [], []
        for target in range(graph.people):
            prior = self.prior_gradient(target, proposals, clean, graph, conditions, step)
            geometry, log = self.geometry_gradient(
                target, proposals, clean, graph, conditions, step
            )
            refined.append((proposals[target] - (prior + geometry)).detach())
            log["prior_grad"] = prior.norm().item()
            logs.append(log)
        return refined, {key: sum(log[key] for log in logs) / len(logs) for key in logs[0]}

    def sample(self, graph, conditions, frames, progress=True, initial_noises=None, callback=None):
        shape = (1, frames, 262)
        # Retain the original pre-initialization draws for seed compatibility.
        for _ in range(graph.people):
            torch.randn(*shape, device=self.device)
        if initial_noises is None:
            samples = [torch.randn(*shape, device=self.device) for _ in range(graph.people)]
        else:
            if len(initial_noises) != graph.people or any(
                tuple(x.shape) != shape for x in initial_noises
            ):
                raise ValueError("initial_noises must contain one [1,T,262] tensor per person")
            samples = [x.detach().to(self.device).clone() for x in initial_noises]
        steps = range(len(self.schedule.timesteps) - 1, -1, -1)
        if progress:
            from tqdm.auto import tqdm

            steps = tqdm(steps, desc="Pair2Scene")
        for step in steps:
            proposals, clean = self.aggregate(samples, graph, conditions, step)
            samples, log = self.refine(proposals, clean, graph, conditions, max(step - 1, 0))
            if any(not torch.isfinite(x).all() for x in samples):
                raise RuntimeError("Non-finite motion at DDIM step {}".format(step))
            if progress:
                steps.set_postfix({key: "{:.2e}".format(value) for key, value in log.items()})
            if callback is not None:
                callback(step, samples, log)
        return torch.cat(samples, dim=0)
