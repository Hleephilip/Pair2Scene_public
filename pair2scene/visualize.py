"""Headless skeleton/mesh animation and neutral SMPL-H reconstruction."""

import json
from pathlib import Path

import numpy as np

from .motion import file_sha256, load_motion_joints

COLORS = ("#5373D4", "#E0A13C", "#73D255", "#C9483E", "#BFA9E2", "#806042", "#C8D36A", "#A0CDF5")
CHAINS = (
    [0, 2, 5, 8, 11],
    [0, 1, 4, 7, 10],
    [0, 3, 6, 9, 12, 15],
    [9, 14, 17, 19, 21],
    [9, 13, 16, 18, 20],
)


def prepare_output(path, overwrite):
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError("Output exists; pass --overwrite: {}".format(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def archive_fps(path, override=None):
    if override is not None:
        return override
    if Path(path).suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if "fps" in archive:
                return float(archive["fps"])
    return 30.0


def animate(args):
    joints = load_motion_joints(args.input)
    if args.smooth_sigma > 0:
        from scipy.ndimage import gaussian_filter1d

        joints = gaussian_filter1d(joints, args.smooth_sigma, axis=1, mode="nearest")
    render_sequence(joints, None, args, archive_fps(args.input, args.fps))


def export_meshes(args):
    import torch
    from .fitting import _create_smplh, _validate_smplh_archive

    output = prepare_output(args.output, args.overwrite)
    with np.load(args.input, allow_pickle=False) as archive:
        names = (
            "poses_root",
            "poses_body",
            "poses_left_hand",
            "poses_right_hand",
            "trans",
            "betas",
        )
        parameters = {key: np.asarray(archive[key], dtype=np.float32) for key in names}
        if str(archive["model_type"].item()) != "smplh":
            raise ValueError("Expected fitted SMPL-H parameters")
        fps = float(archive["fps"])
        people, frames = parameters["poses_root"].shape[:2]
        person_ids = archive["person_ids"].copy()
        frame_indices = archive["frame_indices"].copy()
    for name, dims in (
        ("poses_root", 3),
        ("poses_body", 63),
        ("poses_left_hand", 45),
        ("poses_right_hand", 45),
        ("trans", 3),
    ):
        if parameters[name].shape != (people, frames, dims):
            raise ValueError("Invalid {} dimensions".format(name))
    if people < 1 or frames < 1 or parameters["betas"].shape != (people, 10):
        raise ValueError("Invalid sequence or beta dimensions")
    if not all(np.isfinite(value).all() for value in parameters.values()):
        raise ValueError("Non-finite fitted parameters")
    details = _validate_smplh_archive(args.smplh_model)
    device = torch.device(args.device)
    model = _create_smplh(details["path"], people * min(args.chunk_size, frames), device)
    vertices = np.empty((people, frames, 6890, 3), dtype=np.float32)
    starts = range(0, frames, args.chunk_size)
    if not args.no_progress:
        from tqdm.auto import tqdm

        starts = tqdm(starts, desc="SMPL-H meshes")
    for start in starts:
        stop = min(start + args.chunk_size, frames)
        count = stop - start
        inputs = {}
        for key, name in (
            ("poses_root", "global_orient"),
            ("poses_body", "body_pose"),
            ("poses_left_hand", "left_hand_pose"),
            ("poses_right_hand", "right_hand_pose"),
        ):
            inputs[name] = torch.from_numpy(
                parameters[key][:, start:stop].reshape(people * count, -1)
            ).to(device)
        inputs["betas"] = torch.from_numpy(
            np.repeat(parameters["betas"][:, None], count, axis=1).reshape(-1, 10)
        ).to(device)
        translation = torch.from_numpy(parameters["trans"][:, start:stop].reshape(-1, 3)).to(device)
        with torch.no_grad():
            reconstructed = model(**inputs)
            world = reconstructed.vertices - reconstructed.joints[:, [0]] + translation[:, None]
        if not torch.isfinite(world).all():
            raise RuntimeError("Non-finite reconstructed mesh")
        vertices[:, start:stop] = world.reshape(people, count, 6890, 3).cpu().numpy()
    metadata = {
        "source_sha256": file_sha256(args.input),
        "model_sha256": details["sha256"],
        "translation_policy": "absolute_input_root",
    }
    with output.open("wb") as handle:
        np.savez_compressed(
            handle,
            vertices=vertices,
            faces=np.asarray(model.faces, dtype=np.int32),
            fps=np.array(fps),
            person_ids=person_ids,
            frame_indices=frame_indices,
            model_type=np.array("smplh"),
            metadata=np.array(json.dumps(metadata)),
        )
    print("Saved {}".format(output))


def render_meshes(args):
    with np.load(args.input, allow_pickle=False) as archive:
        vertices, faces = archive["vertices"], archive["faces"]
    if vertices.ndim != 4 or vertices.shape[-1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("Expected finite vertices [N,T,V,3]")
    if faces.ndim != 2 or faces.shape[-1] != 3 or not np.issubdtype(faces.dtype, np.integer):
        raise ValueError("Expected integer triangular faces [F,3]")
    if faces.size == 0 or faces.min() < 0 or faces.max() >= vertices.shape[2]:
        raise ValueError("Mesh face indices are outside the vertex array")
    render_sequence(vertices, faces, args, archive_fps(args.input, args.fps))


def render_sequence(points, faces, args, fps):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, writers
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    if not writers.is_available("ffmpeg"):
        raise RuntimeError("FFmpeg is required for animation; install ffmpeg and add it to PATH")
    output = prepare_output(args.output, args.overwrite)
    # InterHuman is Y-up; Matplotlib is Z-up. Preserve world coordinates.
    points = points[..., [0, 2, 1]]
    if not points.shape[0] or not points.shape[1] or not np.isfinite(points).all():
        raise ValueError("Animation requires a nonempty finite sequence")
    low, high = points.min(axis=(0, 1, 2)), points.max(axis=(0, 1, 2))
    center = (low + high) / 2
    half = max(float((high - low).max()) / 2, 0.5) * 1.08
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    ax.view_init(elev=18, azim=-70)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    ax.set_zlabel("y (m)")
    ax.set_title(args.title)
    artists = []
    for person in range(points.shape[0]):
        color = COLORS[person % len(COLORS)]
        if faces is None:
            artists.append([ax.plot([], [], [], color=color, linewidth=2.5)[0] for _ in CHAINS])
        else:
            artist = Poly3DCollection(
                points[person, 0][faces], facecolors=color, edgecolors="none", linewidths=0
            )
            ax.add_collection3d(artist)
            artists.append(artist)

    def update(frame):
        for person, artist in enumerate(artists):
            if faces is None:
                for line, chain in zip(artist, CHAINS):
                    joints = points[person, frame, chain]
                    line.set_data(joints[:, 0], joints[:, 1])
                    line.set_3d_properties(joints[:, 2])
            else:
                artist.set_verts(points[person, frame][faces])
        return []

    video = FuncAnimation(fig, update, frames=points.shape[1], interval=1000 / fps, blit=False)
    writer = FFMpegWriter(
        fps=fps, codec="libx264", bitrate=6000, extra_args=["-pix_fmt", "yuv420p", "-threads", "2"]
    )
    try:
        video.save(str(output), writer=writer)
    finally:
        plt.close(fig)
    print("Saved {} ({} frames, {} fps)".format(output, points.shape[1], fps), flush=True)
