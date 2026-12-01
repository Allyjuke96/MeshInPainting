"""Frozen MeshAnything V2 point-cloud encoder for conditioning experiments."""
import os
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
VENDOR_DIR = ROOT_DIR / "third_party" / "MeshAnythingV2"
DEFAULT_WEIGHTS = ROOT_DIR / "external_weights" / "point_encoder_ma2.pth"


def load_point_encoder(weights=None):
    """It builds the encoder and loads us with the weights extracted from the public checkpoint.

    Returns a module withencode_latents(pc) -> [B, 257, 768]` e
    `to_shape_latents(x) -> [B, N, 768]`.
    """
    import sys
    if str(VENDOR_DIR) not in sys.path:
        sys.path.insert(0, str(VENDOR_DIR))
    from MeshAnything.miche.encode import load_model

    cwd = os.getcwd()
    try:
        os.chdir(VENDOR_DIR)
        enc = load_model(ckpt_path=None)
    finally:
        os.chdir(cwd)

    p = Path(weights) if weights else DEFAULT_WEIGHTS
    if not p.exists():
        raise FileNotFoundError(
            f"points encoder weights not found in {p}. They extract a "
            f"turned from the public checkpoint of MeshAnything V2."
        )
    sd = torch.load(p, map_location="cpu")
    # keys are saved with the full template prefix
    sd = {k[len("point_encoder."):]: v for k, v in sd.items()
          if k.startswith("point_encoder.")} or sd
    missing_keys_list, unexpected_keys = enc.load_state_dict(sd, strict=False)
    n_m = len([k for k in missing_keys_list]); n_i = len([k for k in unexpected_keys])
    print(f"[*] encoder of points: {sum(v.numel() for v in sd.values())/1e6:.1f} M parameters, "
          f"{n_m} missing, {n_i} unexpected_keys")
    if n_m:
        raise RuntimeError(
            f"{n_m} missing weights in the encoder of points: load it in half "
            f"It would make noise without error. {list(missing_keys_list)[:5]}"
        )
    enc.eval()
    for q in enc.parameters():
        q.requires_grad_(False)
    return enc


def point_cloud_from_mesh(mesh, num_points=8192, rng=None):
    """Cloud of 8192 points with normal, normalized as MeshAnything does.

    Sampled from the preprocessed mesh -- normalized and reordered -- that is,
    exactly what the model must reproduce: conditioning and
    target talk about the same geometry.
    """
    import numpy as np
    point_cloud, idx = mesh.sample(num_points, return_index=True)
    normals = mesh.face_normals[idx]
    b = np.array([point_cloud.min(0), point_cloud.max(0)])
    cen = (b[0] + b[1])[None, :] / 2
    point_cloud = (point_cloud - cen)
    point_cloud = point_cloud / (np.abs(point_cloud).max() + 1e-9) * 0.9995
    return np.concatenate([point_cloud, normals], axis=-1).astype(np.float32)
