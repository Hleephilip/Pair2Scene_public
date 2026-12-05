"""Prepare pinned external code and public pretrained assets on request."""

import argparse
import shutil
import subprocess
from pathlib import Path

from .config import ROOT
from .priors import REVISIONS, revision, source_root

REPOSITORIES = {
    "intergen": "https://github.com/tr3e/InterGen.git",
    "in2in": "https://github.com/pabloruizponce/in2IN.git",
    "smplh": "https://github.com/GuyTevet/motion-diffusion-model.git",
}


def checkout(kind):
    root = source_root(kind)
    if root.exists():
        if revision(root) != REVISIONS[kind]:
            raise RuntimeError(
                "{} exists at a different revision; choose a separate source directory".format(root)
            )
        return root
    root.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", REPOSITORIES[kind], str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "checkout", "--detach", REVISIONS[kind]], check=True)
    return root


def prepare(kind, code_only=False):
    root = checkout(kind)
    if kind == "smplh":
        for name in ("gmm_08.pkl", "neutral_smpl_mean_params.h5"):
            path = root / "visualize" / "joints2smpl" / "smpl_models" / name
            if not path.is_file():
                raise FileNotFoundError(path)
        print(
            "SMPLify code and pose-prior assets ready. Supply your licensed SMPLH_NEUTRAL.npz separately."
        )
        return
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    for destination, source_name in (
        ("global_mean.npy", "interhuman_mean.npy"),
        ("global_std.npy", "interhuman_std.npy"),
    ):
        source = (
            root / "data" / destination
            if kind == "intergen"
            else root / "in2in" / "utils" / source_name
        )
        target = data / destination
        if target.exists() and target.read_bytes() != source.read_bytes():
            # The two distributions can serialize equal arrays differently.
            import numpy as np

            if not np.array_equal(np.load(target), np.load(source)):
                raise RuntimeError("Existing normalization statistics differ: {}".format(target))
        elif not target.exists():
            shutil.copyfile(source, target)
    if code_only:
        return
    import clip
    import gdown

    checkpoints = ROOT / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    target = checkpoints / ("intergen.ckpt" if kind == "intergen" else "in2in.pt")
    if not target.exists():
        if kind == "intergen":
            temporary = str(target) + ".partial"
            if gdown.download(id="1sYOJEdbB8hDI5pY1-X960njdFD2WcwFq", output=temporary) is None:
                raise RuntimeError("InterGen checkpoint download failed")
            Path(temporary).replace(target)
        else:
            import zipfile

            archive = checkpoints / "in2in_download.zip"
            if (
                not archive.exists()
                and gdown.download(id="18vVtxyqsk04jJ9azQQZW6PHszsLA1OmS", output=str(archive))
                is None
            ):
                raise RuntimeError("in2IN checkpoint download failed")
            with zipfile.ZipFile(archive) as bundle:
                matches = [
                    name for name in bundle.namelist() if name.endswith("epoch=1999-step=352000.pt")
                ]
                if len(matches) != 1:
                    raise RuntimeError(
                        "Could not identify the interaction checkpoint in the official archive"
                    )
                temporary = target.with_suffix(".partial")
                with bundle.open(matches[0]) as source, temporary.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                temporary.replace(target)
    model, _ = clip.load("ViT-L/14@336px", device="cpu", jit=False)
    del model
    print("Ready: {}".format(target))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", choices=sorted(REPOSITORIES))
    parser.add_argument(
        "--code-only",
        action="store_true",
        help="Prepare code/statistics without downloading checkpoints or CLIP",
    )
    args = parser.parse_args()
    prepare(args.prior, args.code_only)


if __name__ == "__main__":
    main()
