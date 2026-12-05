"""Public generation and postprocessing commands."""

import argparse
import os
from pathlib import Path

from .config import ROOT


def main():
    parser = argparse.ArgumentParser(
        description="Pair2Scene motion generation and SMPL-H visualization"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Generate with InterGen or in2IN")
    generate.add_argument("--config", default=str(ROOT / "configs" / "intergen_3p.yaml"))
    generate.add_argument("--prompt")
    generate.add_argument("--frames", type=int)
    generate.add_argument("--seed", type=int)
    generate.add_argument("--num-samples", type=int)
    generate.add_argument("--output-dir")
    animate = commands.add_parser("animate", help="Animate raw joints")
    animate.add_argument(
        "--smooth-sigma", type=float, default=1.0, help="Render-only temporal smoothing"
    )
    fit = commands.add_parser("fit", help="Fit neutral SMPL-H parameters")
    fit.add_argument("--iterations", type=int, default=150)
    fit.add_argument("--frame-end", type=int, help="Optional frame limit for a fitting smoke run")
    fit.set_defaults(people=None, frame_start=0, frame_stride=1)
    fit.add_argument("--fps", type=float, default=30.0)
    fit.add_argument(
        "--smplify-root",
        default=os.environ.get(
            "SMPLIFY_ROOT",
            str(
                Path(os.environ.get("MDM_ROOT", str(ROOT / ".external/motion-diffusion-model")))
                / "visualize/joints2smpl"
            ),
        ),
    )
    export = commands.add_parser("export", help="Reconstruct SMPL-H vertices and faces")
    export.add_argument("--chunk-size", type=int, default=16)
    render = commands.add_parser("render", help="Render exported meshes")
    for subparser in (animate, fit, export, render):
        subparser.add_argument("input", help="Input NPY/NPZ")
        subparser.add_argument("--output", required=True)
    for subparser in (generate, fit, export):
        subparser.add_argument("--device", default=os.environ.get("DEVICE", "cuda:0"))
        subparser.add_argument("--no-progress", action="store_true")
    for subparser in (fit, export):
        subparser.add_argument(
            "--smplh-model",
            default=os.environ.get("SMPLH_MODEL", str(ROOT / "body_models/SMPLH_NEUTRAL.npz")),
        )
    for subparser in (animate, render):
        subparser.add_argument("--fps", type=float, help="Override archive fps (NPY default: 30)")
        subparser.add_argument("--title", default="Pair2Scene")
    for subparser in (generate, animate, fit, export, render):
        subparser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    for name in ("fps", "iterations", "chunk_size", "frame_end"):
        value = getattr(args, name, None)
        if value is not None and value <= 0:
            parser.error("--{} must be positive".format(name.replace("_", "-")))
    if getattr(args, "smooth_sigma", 0) < 0:
        parser.error("--smooth-sigma must be nonnegative")
    if args.command == "generate":
        from .generate import run

        run(args)
    elif args.command == "fit":
        from .fitting import export as fit_parameters

        fit_parameters(args)
    else:
        from .visualize import animate, export_meshes, render_meshes

        {"animate": animate, "export": export_meshes, "render": render_meshes}[args.command](args)


if __name__ == "__main__":
    main()
