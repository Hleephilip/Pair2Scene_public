"""Frozen, pinned upstream priors behind a target-first prediction interface."""

import contextlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from .config import ROOT, resolve_path

REVISIONS = {
    "intergen": "b1750df4a859443b8a69329f759ce3a7503ae179",
    "in2in": "7185b30c79ce39e7fa2e4a776bd8e7cf22a72814",
    "smplh": "ef8edce6a53c6ab19e53b4d4dcf15bc0bc60a778",
}
MODEL = dict(
    NAME="InterGen",
    NUM_LAYERS=8,
    NUM_HEADS=8,
    DROPOUT=0.1,
    INPUT_DIM=262,
    LATENT_DIM=1024,
    FF_SIZE=2048,
    ACTIVATION="gelu",
    DIFFUSION_STEPS=1000,
    BETA_SCHEDULER="cosine",
    SAMPLER="uniform",
    MOTION_REP="global",
    STRATEGY="ddim50",
    CFG_WEIGHT=3.5,
    CFG_WEIGHT_INTERACTION=4.0,
    CFG_WEIGHT_INDIVIDUAL=0.0,
)


def source_root(kind):
    names = {"intergen": "InterGen", "in2in": "in2IN", "smplh": "motion-diffusion-model"}
    variable = {"intergen": "INTERGEN_ROOT", "in2in": "IN2IN_ROOT", "smplh": "MDM_ROOT"}[kind]
    return (
        Path(os.environ.get(variable, str(ROOT / ".external" / names[kind]))).expanduser().resolve()
    )


def revision(root):
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def check_source(kind):
    root = source_root(kind)
    try:
        actual = revision(root) if root.is_dir() else None
    except subprocess.CalledProcessError:
        actual = None
    if actual != REVISIONS[kind]:
        raise RuntimeError(
            "Missing or unpinned {} source; run python -m pair2scene.setup {}".format(kind, kind)
        )
    return root


@contextlib.contextmanager
def working_directory(path):
    previous = Path.cwd()
    os.chdir(str(path))
    try:
        yield
    finally:
        os.chdir(str(previous))


def contiguous_motion_input(module, inputs):
    """Match the original separate-target projection's contiguous linear input."""
    return (inputs[0].contiguous(),)


class PairwisePrior:
    def __init__(self, cfg, device):
        self.kind = cfg["PRIOR"]["TYPE"]
        self.device = torch.device(device)
        self.scale = float(cfg["SAMPLING"]["CFG_SCALE"])
        self.source = check_source(self.kind)
        self.checkpoint = resolve_path(cfg["PRIOR"]["CHECKPOINT"])
        if not self.checkpoint.is_file():
            raise FileNotFoundError("Missing checkpoint: {}".format(self.checkpoint))
        sys.path.insert(0, str(self.source))
        model_cfg = SimpleNamespace(**MODEL)
        if self.kind == "intergen":
            # Upstream uses top-level models/utils imports and relative statistics.
            import models

            if not str(Path(models.__file__).resolve()).startswith(str(self.source) + os.sep):
                raise RuntimeError("Another 'models' package shadows the pinned InterGen checkout")
            from models.intergen import InterGen

            with working_directory(self.source):
                self.model = InterGen(model_cfg)
            # Joint forward slices a strided [target, partner] tensor. Make the
            # shared motion projection see the original target-first layout.
            self.model.decoder.net.motion_embed.register_forward_pre_hook(contiguous_motion_input)
            checkpoint = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
            state = {
                (key[6:] if key.startswith("model.") else key): value
                for key, value in checkpoint["state_dict"].items()
            }
            self.model.load_state_dict(state, strict=True)
        else:
            import in2in

            if not str(Path(in2in.__file__).resolve()).startswith(str(self.source) + os.sep):
                raise RuntimeError("Another in2in package shadows the pinned checkout")
            from in2in.models.in2in import in2IN
            from in2in.models.utils.cfg_sampler import ClassifierFreeSampleModelMultiple

            self.model = in2IN(model_cfg, "interaction")
            state = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
            self.model.load_state_dict(state, strict=True)
            self.wrapper = ClassifierFreeSampleModelMultiple(
                self.model.decoder.net_interaction, 0.0, self.scale, 0.0
            )
        self.model.to(self.device).eval()
        self.model.requires_grad_(False)

    @torch.no_grad()
    def encode(self, text):
        if self.kind == "intergen":
            return self.model.text_process({"text": [text]})["cond"].detach()
        batch = {"text": [text], "text_individual1": [""], "text_individual2": [""]}
        for text_key, cond_key in (
            ("text", "cond_interaction"),
            ("text_individual1", "cond_individual1"),
            ("text_individual2", "cond_individual2"),
        ):
            batch = self.model.text_process(batch, "interaction", text_key, cond_key)
        return torch.cat(
            [batch["cond_interaction"], batch["cond_individual1"], batch["cond_individual2"]], dim=1
        ).detach()

    def conditions(self, graph):
        cache = {text: self.encode(text) for text in dict.fromkeys(graph.texts.values())}
        return {edge: cache[text] for edge, text in graph.texts.items()}

    def predict(self, x, other, condition, timestep):
        batch = x.shape[0]
        t = torch.full((batch,), timestep, device=x.device, dtype=torch.long)
        joint = torch.cat([x, other], dim=-1)
        if self.kind == "in2in":
            return self.wrapper(joint, t, cond=condition, mask=None)[..., :262]
        joint = torch.cat([joint, joint], dim=0)
        cond = torch.cat([condition, torch.zeros_like(condition)], dim=0)
        prediction = self.model.decoder.net(joint, torch.cat([t, t]), cond=cond, mask=None)[
            ..., :262
        ]
        return self.scale * prediction[:batch] + (1 - self.scale) * prediction[batch:]
