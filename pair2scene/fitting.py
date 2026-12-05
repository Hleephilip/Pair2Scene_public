"""SMPL-H fitting with the original stable MDM pose prior and LBFGS solve."""

import importlib
import json
import os
import pickle
import sys

import h5py
import numpy as np
import torch
import torch.nn as nn

from .motion import file_sha256, load_motion_joints, select_joints, source_key
from .priors import REVISIONS, revision

MDM_COMMIT = REVISIONS["smplh"]
STABLE_GMM_VERSION = "mdm_gmm08_cholesky_solve_float64_v3"
FORMAT_VERSION = 1
FIT_PROFILE = "mdm_render_batch_smplh"
DEFAULT_ITERATIONS = 150
HAND_DIMS = 45
BODY_DIMS = 63
GMM_PADDING_DIMS = 6


class StableMaxMixturePrior(nn.Module):
    """MDM's merged max-mixture prior with stable log determinants."""

    def __init__(self, prior_path, dtype=torch.float64):
        super().__init__()
        with open(prior_path, "rb") as handle:
            gmm = pickle.load(handle, encoding="latin1")
        means64 = np.asarray(gmm["means"], dtype=np.float64)
        covs64 = np.asarray(gmm["covars"], dtype=np.float64)
        weights64 = np.asarray(gmm["weights"], dtype=np.float64)
        cholesky = np.linalg.cholesky(covs64)
        log_sqrt_dets = np.log(np.diagonal(cholesky, axis1=-2, axis2=-1)).sum(-1)
        log_const = 0.5 * means64.shape[1] * np.log(2.0 * np.pi)
        log_nll_weights = np.log(weights64) - log_const - (log_sqrt_dets - log_sqrt_dets.min())
        values = (means64, cholesky, log_nll_weights)
        if not all(np.isfinite(value).all() for value in values):
            raise RuntimeError("Non-finite values in stable MDM GMM prior")
        self.register_buffer("means", torch.tensor(means64, dtype=dtype))
        self.register_buffer("cholesky", torch.tensor(cholesky, dtype=dtype))
        self.register_buffer("log_nll_weights", torch.tensor(log_nll_weights, dtype=dtype))

    def forward(self, pose, betas):
        del betas
        # LBFGS line search can probe poses whose quadratic overflows float32.
        # Keep this surrogate in float64 while autograd maps gradients back to
        # the original float32 pose parameters.
        difference = pose.to(self.means.dtype).unsqueeze(1) - self.means
        whitened = torch.linalg.solve_triangular(
            self.cholesky.unsqueeze(0),
            difference.unsqueeze(-1),
            upper=False,
        )
        quadratic = whitened.square().sum(dim=(-2, -1))
        values = 0.5 * quadratic - self.log_nll_weights.unsqueeze(0)
        result = values.min(dim=1).values
        if not torch.isfinite(result).all():
            raise RuntimeError("Stable MDM GMM prior produced non-finite values")
        return result

    def mahalanobis(self, pose):
        """Return per-component squared Mahalanobis distances for validation."""
        difference = pose.to(self.means.dtype).unsqueeze(1) - self.means
        whitened = torch.linalg.solve_triangular(
            self.cholesky.unsqueeze(0), difference.unsqueeze(-1), upper=False
        )
        return whitened.square().sum(dim=(-2, -1))


class SMPLHBodyPosePrior(nn.Module):
    """Evaluate MDM's 69D SMPL GMM on a 63D SMPL-H body pose."""

    def __init__(self, prior):
        super().__init__()
        self.prior = prior

    def forward(self, body_pose, betas):
        if body_pose.ndim != 2 or body_pose.shape[1] != BODY_DIMS:
            raise ValueError(
                "SMPL-H body pose must have shape [B,{}], got {}".format(
                    BODY_DIMS, tuple(body_pose.shape)
                )
            )
        padding = body_pose.new_zeros((body_pose.shape[0], GMM_PADDING_DIMS))
        return self.prior(torch.cat((body_pose, padding), dim=-1), betas)


def _resolve_smplify(smplify_root):
    root = os.path.abspath(smplify_root)
    if not os.path.isdir(root):
        raise RuntimeError("Missing SMPLify root: {}".format(root))
    repository_root = os.path.dirname(os.path.dirname(root))
    source_revision = revision(repository_root)
    if source_revision != MDM_COMMIT:
        raise RuntimeError(
            "MDM checkout must be pinned to {}, found {}".format(MDM_COMMIT, source_revision)
        )
    src = os.path.join(root, "src")
    if not os.path.isdir(src):
        raise RuntimeError("Missing SMPLify source directory: {}".format(src))
    for path in (repository_root, src):
        if path not in sys.path:
            sys.path.insert(0, path)
    smplify_module = importlib.import_module("smplify")
    customloss = importlib.import_module("customloss")
    config = smplify_module.config
    config.GMM_MODEL_DIR = os.path.join(root, "smpl_models")
    config.SMPL_MEAN_FILE = os.path.join(config.GMM_MODEL_DIR, "neutral_smpl_mean_params.h5")
    required = (
        config.SMPL_MEAN_FILE,
        os.path.join(config.GMM_MODEL_DIR, "gmm_08.pkl"),
    )
    missing = [path for path in required if not os.path.isfile(path)]
    if missing:
        raise RuntimeError("Missing SMPLify assets: {}".format(", ".join(missing)))
    return {
        "root": root,
        "repository_root": repository_root,
        "revision": source_revision,
        "module": smplify_module,
        "customloss": customloss,
        "config": config,
    }


def _validate_smplh_archive(model_path):
    path = os.path.abspath(model_path)
    if not os.path.isfile(path):
        raise RuntimeError("Missing SMPL-H model: {}".format(path))
    expected = {
        "v_template": (6890, 3),
        "f": (13776, 3),
        "shapedirs": (6890, 3, 300),
        "posedirs": (6890, 3, 459),
        "J_regressor": (52, 6890),
        "kintree_table": (2, 52),
        "weights": (6890, 52),
        "hands_meanl": (HAND_DIMS,),
        "hands_meanr": (HAND_DIMS,),
    }
    with np.load(path, allow_pickle=False) as archive:
        missing = [key for key in expected if key not in archive.files]
        if missing:
            raise RuntimeError("SMPL-H archive is missing keys: {}".format(", ".join(missing)))
        for key, shape in expected.items():
            value = np.asarray(archive[key])
            if value.shape != shape:
                raise RuntimeError(
                    "SMPL-H {} has shape {}, expected {}".format(key, value.shape, shape)
                )
            if not np.isfinite(value).all():
                raise RuntimeError("SMPL-H {} contains non-finite values".format(key))
        left_mean = np.asarray(archive["hands_meanl"], dtype=np.float32).copy()
        right_mean = np.asarray(archive["hands_meanr"], dtype=np.float32).copy()
    return {
        "path": path,
        "sha256": file_sha256(path),
        "left_hand_mean": left_mean,
        "right_hand_mean": right_mean,
    }


def _create_smplh(model_path, batch_size, device):
    import smplx

    return smplx.SMPLH(
        model_path=model_path,
        ext="npz",
        gender="neutral",
        batch_size=batch_size,
        num_betas=10,
        use_pca=False,
        flat_hand_mean=True,
        create_betas=False,
        create_global_orient=False,
        create_body_pose=False,
        create_left_hand_pose=False,
        create_right_hand_pose=False,
        create_transl=False,
    ).to(device)


def _finite_or_fail(name, loss, parameters, check_gradients=False):
    if not torch.isfinite(loss).all():
        raise RuntimeError("{} produced a non-finite loss".format(name))
    for parameter in parameters:
        if not torch.isfinite(parameter).all():
            raise RuntimeError("{} produced non-finite parameters".format(name))
        if (
            check_gradients
            and parameter.requires_grad
            and parameter.grad is not None
            and not torch.isfinite(parameter.grad).all()
        ):
            raise RuntimeError("{} produced non-finite gradients".format(name))


def _validate_prior(prior, device):
    body_pose = torch.zeros((1, BODY_DIMS), device=device, requires_grad=True)
    betas = torch.zeros((1, 10), device=device)
    value = prior(body_pose, betas).sum()
    if not torch.isfinite(value):
        raise RuntimeError("SMPL-H pose-prior adapter produced a non-finite value")
    value.backward()
    if body_pose.grad is None or not torch.isfinite(body_pose.grad).all():
        raise RuntimeError("SMPL-H pose-prior adapter produced non-finite gradients")


def fit_smplh_group(
    joints,
    model_path,
    smplify_root,
    device,
    iterations=DEFAULT_ITERATIONS,
    progress=True,
    progress_description="SMPL-H fit",
):
    joints = np.asarray(joints, dtype=np.float32)
    if joints.ndim != 4 or joints.shape[-2:] != (22, 3):
        raise ValueError("Expected joints [N,T,22,3], got {}".format(joints.shape))
    if not np.isfinite(joints).all():
        raise ValueError("Input joints contain non-finite values")
    if int(iterations) < 1:
        raise ValueError("iterations must be at least 1")

    model_details = _validate_smplh_archive(model_path)
    smplify = _resolve_smplify(smplify_root)
    config = smplify["config"]
    customloss = smplify["customloss"]
    with h5py.File(config.SMPL_MEAN_FILE, "r") as handle:
        mean_pose = torch.from_numpy(handle["pose"][:]).float().reshape(1, 72)
        mean_shape = torch.from_numpy(handle["shape"][:]).float().reshape(1, 10)
    if mean_pose.shape != (1, 72) or mean_shape.shape != (1, 10):
        raise RuntimeError("Unexpected MDM mean-pose or mean-shape dimensions")

    people, frames = joints.shape[:2]
    batch_size = people * frames
    target = torch.from_numpy(joints.reshape(batch_size, 22, 3)).to(device)
    global_orient = mean_pose[:, :3].repeat(batch_size, 1).to(device)
    body_pose = mean_pose[:, 3:66].repeat(batch_size, 1).to(device)
    preserve_pose = body_pose.detach().clone()
    betas = mean_shape.repeat(batch_size, 1).to(device)
    left_hand = torch.from_numpy(model_details["left_hand_mean"]).reshape(1, HAND_DIMS)
    right_hand = torch.from_numpy(model_details["right_hand_mean"]).reshape(1, HAND_DIMS)
    left_hand = left_hand.repeat(batch_size, 1).to(device)
    right_hand = right_hand.repeat(batch_size, 1).to(device)
    model = _create_smplh(model_details["path"], batch_size, device)
    if tuple(model.parents.shape) != (52,):
        raise RuntimeError("SMPL-H model must have exactly 52 kinematic joints")
    if np.asarray(model.faces).shape != (13776, 3):
        raise RuntimeError("SMPL-H model has an unexpected face topology")

    confidence = torch.ones(22, device=device)
    prior_path = os.path.join(smplify["root"], "smpl_models", "gmm_08.pkl")
    pose_prior = SMPLHBodyPosePrior(StableMaxMixturePrior(prior_path)).to(device)
    _validate_prior(pose_prior, device)

    progress_bar = None
    if progress:
        from tqdm.auto import tqdm

        progress_bar = tqdm(
            total=4,
            desc=progress_description,
            unit="stage",
            dynamic_ncols=True,
        )

    def advance(stage):
        if progress_bar is not None:
            progress_bar.set_postfix(
                stage=stage,
                batch=batch_size,
                max_iter=int(iterations),
                refresh=True,
            )
            progress_bar.update(1)

    model_inputs = {
        "left_hand_pose": left_hand,
        "right_hand_pose": right_hand,
    }
    try:
        advance("initialize")
        with torch.no_grad():
            initial = model(
                global_orient=global_orient, body_pose=body_pose, betas=betas, **model_inputs
            )
            if initial.joints.shape[1] < 22:
                raise RuntimeError("SMPL-H forward pass returned fewer than 22 joints")
            initial_camera = (
                smplify["module"].guess_init_3d(initial.joints, target, "AMASS").unsqueeze(1)
            )
        camera_translation = initial_camera.detach().clone()

        body_pose.requires_grad_(False)
        betas.requires_grad_(False)
        global_orient.requires_grad_(True)
        camera_translation.requires_grad_(True)
        camera_parameters = [global_orient, camera_translation]
        camera_optimizer = torch.optim.LBFGS(
            camera_parameters,
            max_iter=int(iterations),
            lr=1e-2,
            line_search_fn="strong_wolfe",
        )

        def camera_closure():
            camera_optimizer.zero_grad()
            output = model(
                global_orient=global_orient, body_pose=body_pose, betas=betas, **model_inputs
            )
            loss = customloss.camera_fitting_loss_3d(
                output.joints,
                camera_translation,
                initial_camera,
                target,
                "AMASS",
            )
            _finite_or_fail("Camera LBFGS", loss, camera_parameters)
            loss.backward()
            _finite_or_fail("Camera LBFGS", loss, camera_parameters, check_gradients=True)
            return loss

        camera_optimizer.step(camera_closure)
        advance("camera LBFGS")

        body_pose.requires_grad_(True)
        betas.requires_grad_(True)
        global_orient.requires_grad_(True)
        camera_translation.requires_grad_(True)
        body_parameters = [body_pose, betas, global_orient, camera_translation]
        body_optimizer = torch.optim.LBFGS(
            body_parameters,
            max_iter=int(iterations),
            lr=1e-2,
            line_search_fn="strong_wolfe",
        )
        smpl_indices = config.amass_smpl_idx
        target_indices = config.amass_idx

        def body_closure():
            body_optimizer.zero_grad()
            output = model(
                global_orient=global_orient, body_pose=body_pose, betas=betas, **model_inputs
            )
            loss = customloss.body_fitting_loss_3d(
                body_pose,
                preserve_pose,
                betas,
                output.joints[:, smpl_indices],
                camera_translation,
                target[:, target_indices],
                pose_prior,
                joints3d_conf=confidence,
                joint_loss_weight=600.0,
                pose_preserve_weight=5.0,
                use_collision=False,
                model_vertices=output.vertices,
                model_faces=model.faces_tensor.view(-1),
            )
            _finite_or_fail("Body LBFGS", loss, body_parameters)
            loss.backward()
            _finite_or_fail("Body LBFGS", loss, body_parameters, check_gradients=True)
            return loss

        body_optimizer.step(body_closure)
        advance("body LBFGS")

        final_root = global_orient.detach()
        final_body = body_pose.detach()
        final_betas = torch.zeros((batch_size, 10), device=device)
        absolute_root = target[:, 0].detach()
        with torch.no_grad():
            reconstructed = model(
                global_orient=final_root, body_pose=final_body, betas=final_betas, **model_inputs
            )
            predicted_joints = (
                reconstructed.joints[:, smpl_indices]
                - reconstructed.joints[:, [0]]
                + absolute_root[:, None]
            )
            target_joints = target[:, target_indices]
            error = torch.linalg.vector_norm(predicted_joints - target_joints, dim=-1).mean(dim=-1)
        _finite_or_fail(
            "Zero-beta reconstruction",
            error,
            (final_root, final_body, absolute_root, predicted_joints),
        )
        advance("reconstruction")
    finally:
        if progress_bar is not None:
            progress_bar.close()

    errors = error.reshape(people, frames).cpu().numpy().astype(np.float32)
    return {
        "poses_root": final_root.reshape(people, frames, 3).cpu().numpy().astype(np.float32),
        "poses_body": final_body.reshape(people, frames, BODY_DIMS)
        .cpu()
        .numpy()
        .astype(np.float32),
        "poses_left_hand": left_hand.reshape(people, frames, HAND_DIMS)
        .cpu()
        .numpy()
        .astype(np.float32),
        "poses_right_hand": right_hand.reshape(people, frames, HAND_DIMS)
        .cpu()
        .numpy()
        .astype(np.float32),
        "trans": absolute_root.reshape(people, frames, 3).cpu().numpy().astype(np.float32),
        "betas": np.zeros((people, 10), dtype=np.float32),
        "joint_error_m": errors,
        "joint_error_mean_m": float(errors.mean()),
        "joint_error_p95_m": float(np.percentile(errors, 95)),
        "joint_error_max_m": float(errors.max()),
        "iterations": int(iterations),
        "model_details": model_details,
        "smplify_details": smplify,
    }


def _build_payload(fitted, args, person_ids, frame_indices):
    people, frames = fitted["poses_body"].shape[:2]
    effective_fps = float(args.fps) / float(args.frame_stride)
    metadata = {
        "format": "multi_person_smplh_parameters",
        "format_version": FORMAT_VERSION,
        "source_path": os.path.abspath(args.input),
        "source_sha256": file_sha256(args.input),
        "source_key": source_key(args.input),
        "people": int(people),
        "frames": int(frames),
        "person_ids": [int(value) for value in person_ids],
        "frame_start": int(frame_indices[0]),
        "frame_end_inclusive": int(frame_indices[-1]),
        "frame_stride": int(args.frame_stride),
        "fps": effective_fps,
        "fit_profile": FIT_PROFILE,
        "optimizer": "LBFGS_single_solve",
        "optimizer_step_calls": {"camera": 1, "body": 1},
        "iterations": int(fitted["iterations"]),
        "batch_scope": "whole_group_NxT",
        "pose_prior": STABLE_GMM_VERSION,
        "pose_prior_adapter": "pad_smplh_body_63d_with_zero_6d",
        "hand_pose_policy": "fixed_explicit_smplh_model_mean",
        "shape_policy": "zero_beta_final",
        "translation_policy": "absolute_input_root",
        "smplh_model_path": fitted["model_details"]["path"],
        "smplh_model_sha256": fitted["model_details"]["sha256"],
        "smplify_root": fitted["smplify_details"]["root"],
        "mdm_revision": fitted["smplify_details"]["revision"],
        "vertices_stored": False,
    }
    return {
        "format_version": np.array(FORMAT_VERSION, dtype=np.int32),
        "model_type": np.array("smplh"),
        "gender": np.array("neutral"),
        "fps": np.array(effective_fps, dtype=np.float32),
        "person_ids": np.asarray(person_ids, dtype=np.int32),
        "frame_indices": np.asarray(frame_indices, dtype=np.int32),
        "poses_root": fitted["poses_root"],
        "poses_body": fitted["poses_body"],
        "poses_left_hand": fitted["poses_left_hand"],
        "poses_right_hand": fitted["poses_right_hand"],
        "trans": fitted["trans"],
        "betas": fitted["betas"],
        "joint_error_m": fitted["joint_error_m"],
        "joint_error_mean_m": np.array(fitted["joint_error_mean_m"], dtype=np.float32),
        "joint_error_p95_m": np.array(fitted["joint_error_p95_m"], dtype=np.float32),
        "joint_error_max_m": np.array(fitted["joint_error_max_m"], dtype=np.float32),
        "fit_profile": np.array(FIT_PROFILE),
        "translation_policy": np.array("absolute_input_root"),
        "metadata": np.array(json.dumps(metadata, sort_keys=True)),
    }


def export(args):
    joints = load_motion_joints(args.input)
    joints, person_ids, frame_indices = select_joints(
        joints,
        people=args.people,
        frame_start=args.frame_start,
        frame_end=args.frame_end,
        frame_stride=args.frame_stride,
    )
    output = args.output
    if os.path.exists(output) and not args.overwrite:
        raise RuntimeError("Output exists; pass --overwrite: {}".format(output))
    fitted = fit_smplh_group(
        joints,
        args.smplh_model,
        args.smplify_root,
        torch.device(args.device),
        iterations=args.iterations,
        progress=not args.no_progress,
        progress_description="SMPL-H fit {}".format(os.path.basename(args.input)),
    )
    payload = _build_payload(fitted, args, person_ids, frame_indices)
    for key, value in payload.items():
        if np.issubdtype(np.asarray(value).dtype, np.number) and not np.isfinite(value).all():
            raise RuntimeError("Output field {} contains non-finite values".format(key))
    directory = os.path.dirname(os.path.abspath(output))
    os.makedirs(directory, exist_ok=True)
    temporary = output + ".tmp.npz"
    np.savez_compressed(temporary, **payload)
    os.replace(temporary, output)
    print("saved SMPL-H parameters: {}".format(output))
    print(
        "shape: people={}, frames={}, mean joint error={:.6f} m".format(
            payload["poses_body"].shape[0],
            payload["poses_body"].shape[1],
            float(payload["joint_error_mean_m"]),
        )
    )
    return output
