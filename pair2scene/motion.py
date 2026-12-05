"""Shared motion I/O and reproducibility helpers."""

import hashlib
import os
import random

import numpy as np
import torch


def seed_everything(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # PyTorch 2.1 memory-efficient attention backward is nondeterministic.
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.use_deterministic_algorithms(True)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _features_to_joints(values, key):
    values = np.asarray(values)
    if values.ndim == 4 and values.shape[-2:] == (22, 3):
        return values.astype(np.float32)
    if values.ndim == 3 and values.shape[-1] >= 66:
        return values[..., :66].reshape(values.shape[0], values.shape[1], 22, 3).astype(np.float32)
    raise ValueError(
        "{} must have shape [N,T,22,3] or [N,T,D>=66], got {}".format(key, values.shape)
    )


def load_motion_joints(path):
    """Read motion archives and return `[N,T,22,3]`."""
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        try:
            for key in ("joints", "motion", "raw"):
                if key in loaded.files:
                    joints = _features_to_joints(loaded[key], key)
                    break
            else:
                raise ValueError(
                    "NPZ must contain one of joints, motion, or raw; found {}".format(loaded.files)
                )
        finally:
            loaded.close()
    else:
        joints = _features_to_joints(loaded, "array")
    if not np.isfinite(joints).all():
        raise ValueError("Input motion contains non-finite joint values")
    return joints


def parse_people(value, people):
    if value is None:
        return list(range(people))
    result = []
    for item in value.split(","):
        person = int(item.strip())
        if person < 0 or person >= people:
            raise ValueError("Person {} is outside [0,{})".format(person, people))
        if person not in result:
            result.append(person)
    if not result:
        raise ValueError("--people must select at least one person")
    return result


def select_joints(joints, people=None, frame_start=0, frame_end=None, frame_stride=1):
    if frame_stride < 1:
        raise ValueError("frame_stride must be at least 1")
    selected_people = parse_people(people, joints.shape[0])
    start = int(frame_start)
    end = joints.shape[1] if frame_end is None else int(frame_end)
    if start < 0 or end > joints.shape[1] or start >= end:
        raise ValueError(
            "Invalid frame range [{},{}) for {} frames".format(start, end, joints.shape[1])
        )
    indices = np.arange(start, end, frame_stride, dtype=np.int64)
    return joints[selected_people][:, indices], selected_people, indices


def source_key(path):
    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        try:
            for key in ("joints", "motion", "raw"):
                if key in loaded.files:
                    return key
        finally:
            loaded.close()
    return "array"
