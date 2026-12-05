"""Generate motion without importing fitting or rendering dependencies."""

import json
import platform

import numpy as np
import torch

from .config import Graph, load_config, resolve_path, validate
from .motion import file_sha256, seed_everything
from .priors import PairwisePrior, REVISIONS
from .sampler import Normalizer, Pair2SceneSampler, PRIOR_STEP_SCALE


def run(args):
    cfg = load_config(args.config)
    for argument, section, key in (
        ("prompt", "SCENE", "PROMPT"),
        ("frames", "SCENE", "FRAMES"),
        ("seed", "SAMPLING", "SEED"),
        ("num_samples", "SAMPLING", "NUM_SAMPLES"),
    ):
        value = getattr(args, argument)
        if value is not None:
            cfg[section][key] = value
    if args.output_dir:
        cfg["OUTPUT_DIR"] = args.output_dir
    validate(cfg)
    graph = Graph(cfg["SCENE"])
    directory = resolve_path(cfg["OUTPUT_DIR"])
    count = cfg["SAMPLING"]["NUM_SAMPLES"]
    outputs = [directory / "sample_{:03d}".format(index) for index in range(count)]
    for output in outputs:
        if not args.overwrite and any(
            (output / name).exists() for name in ("motion.npz", "joints.npy", "metadata.json")
        ):
            raise FileExistsError("Output already exists: {}; use --overwrite".format(output))
    seed_everything(cfg["SAMPLING"]["SEED"])
    normalizer_dir = resolve_path(cfg["PRIOR"]["NORMALIZATION_DIR"])
    normalizer = Normalizer(normalizer_dir)
    backend = PairwisePrior(cfg, args.device)
    # Both backends must use the same training statistics as the public decoder.
    if backend.kind == "intergen":
        prior_stats = backend.source / "data"
        names = ("global_mean.npy", "global_std.npy")
    else:
        prior_stats = backend.source / "in2in" / "utils"
        names = ("interhuman_mean.npy", "interhuman_std.npy")
    for source_name, local_name in zip(names, ("global_mean.npy", "global_std.npy")):
        if not np.array_equal(
            np.load(prior_stats / source_name), np.load(normalizer_dir / local_name)
        ):
            raise ValueError("Normalization differs from the pinned {} prior".format(backend.kind))
    conditions = backend.conditions(graph)
    sampler = Pair2SceneSampler(backend, normalizer, cfg)
    asset_hashes = {"checkpoint": file_sha256(backend.checkpoint)}
    for name in ("global_mean.npy", "global_std.npy"):
        asset_hashes[name] = file_sha256(normalizer_dir / name)
    for index, output in enumerate(outputs):
        seed = cfg["SAMPLING"]["SEED"] + index
        seed_everything(seed)
        logs = []
        motion = sampler.sample(
            graph,
            conditions,
            cfg["SCENE"]["FRAMES"],
            progress=not args.no_progress,
            callback=lambda step, samples, loss: logs.append({"step": step, **loss}),
        )
        normalized = motion.detach().cpu().numpy()
        raw = normalizer.decode(normalized)
        joints = raw[..., :66].reshape(graph.people, cfg["SCENE"]["FRAMES"], 22, 3)
        metadata = {
            "format_version": 1,
            "config": cfg,
            "seed": seed,
            "fps": 30,
            "prior_revision": REVISIONS[backend.kind],
            "asset_sha256": asset_hashes,
            "prior_step_scale": PRIOR_STEP_SCALE,
            "timesteps": sampler.schedule.timesteps,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": str(backend.device),
            "losses": logs,
        }
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output / "motion.npz",
            normalized=normalized,
            raw=raw,
            joints=joints,
            fps=np.array(30),
            seed=np.array(seed),
            metadata=np.array(json.dumps(metadata)),
        )
        np.save(output / "joints.npy", joints)
        (output / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        print("Saved {} (seed={})".format(output / "motion.npz", seed), flush=True)
