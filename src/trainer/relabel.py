"""Re-label stabilizer output before the dynamic refiner (opt-in: relabel_after_stabilizer).

The stabilizer optimises and densifies static- and dynamic-labelled Gaussians together on
frame tidx, and children inherit the parent's label. On sparse wide-baseline rigs (THuman)
dynamic-labelled Gaussians end up spread over the background. This keeps a Gaussian dynamic
only if its centre projects inside the (dilated) classifier 2D dynamic mask in every input
view it is visible in, and in at least one. Everything else becomes static.
Writes a new PLY next to the stabilizer PLY; the original is left untouched.
"""
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
from scipy.ndimage import binary_dilation


def _read_cameras(sparse_dir: str):
    from scene.colmap_loader import (read_extrinsics_binary, read_intrinsics_binary,
                                     read_extrinsics_text, read_intrinsics_text, qvec2rotmat)
    if os.path.exists(os.path.join(sparse_dir, "images.bin")):
        ext = read_extrinsics_binary(os.path.join(sparse_dir, "images.bin"))
        intr = read_intrinsics_binary(os.path.join(sparse_dir, "cameras.bin"))
    else:
        ext = read_extrinsics_text(os.path.join(sparse_dir, "images.txt"))
        intr = read_intrinsics_text(os.path.join(sparse_dir, "cameras.txt"))
    cams = {}
    for e in ext.values():
        c = intr[e.camera_id]
        fx = c.params[0]; fy = c.params[1] if c.model == "PINHOLE" else c.params[0]
        cx, cy = (c.params[2], c.params[3]) if c.model == "PINHOLE" else (c.params[1], c.params[2])
        cams[Path(e.name).stem] = dict(R=qvec2rotmat(e.qvec), t=np.asarray(e.tvec), fx=fx, fy=fy,
                                       cx=cx, cy=cy, W=c.width, H=c.height)
    return cams


def _read_cameras_hypernerf(source_path: str, names: list):
    """HyperNeRF camera/<id>.json → same dict as _read_cameras (pixel units of the json image_size)."""
    import json
    cams = {}
    for n in names:
        c = json.load(open(os.path.join(source_path, "camera", f"{n}.json")))
        R = np.asarray(c["orientation"], dtype=np.float64)            # world -> camera
        t = -R @ np.asarray(c["position"], dtype=np.float64)
        W, H = c["image_size"]
        cams[n] = dict(R=R, t=t, fx=c["focal_length"], fy=c["focal_length"] * c.get("pixel_aspect_ratio", 1.0),
                       cx=c["principal_point"][0], cy=c["principal_point"][1], W=W, H=H)
    return cams


def relabel_dynamic(stab_ply: str, source_path: str, model_path: str, view_labels: list,
                    cam_names: list, dilate_frac: float = 0.01) -> str:
    """view_labels: suffixes of analysis/optical_flow_<label>.png (e.g. 'v1'); cam_names: matching camXX."""
    if os.path.exists(os.path.join(source_path, "dataset.json")):      # HyperNeRF
        cams = _read_cameras_hypernerf(source_path, cam_names)
    elif os.path.exists(os.path.join(source_path, "cameras_parameters.txt")):   # Technicolor (raw rig calibration)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "classifier"))
        from convert_technicolor import load_technicolor_cameras
        tc = load_technicolor_cameras(Path(source_path))
        cams = {f"cam{i:02d}": dict(R=c["R_w2c"], t=c["T_w2c"], fx=c["fx"], fy=c["fy"], cx=c["cx"], cy=c["cy"],
                                    W=c["width"], H=c["height"]) for i, c in tc.items()}
    else:
        cams = _read_cameras(os.path.join(source_path, "sparse", "0"))
    ply = PlyData.read(stab_ply)
    v = ply["vertex"].data
    typ = np.asarray(v["type"]).copy()
    dyn = typ == 1
    xyz = np.stack([v["x"], v["y"], v["z"]], 1)[dyn].astype(np.float64)

    inside_all = np.ones(len(xyz), bool)
    seen = np.zeros(len(xyz), bool)
    for lab, name in zip(view_labels, cam_names):
        m = np.asarray(Image.open(Path(model_path) / "analysis" / f"optical_flow_{lab}.png")) == 0  # black = dynamic
        Hm, Wm = m.shape
        m = binary_dilation(m, iterations=max(1, round(dilate_frac * Wm)))
        c = cams[name]
        pc = xyz @ c["R"].T + c["t"]
        z = pc[:, 2]
        u = (c["fx"] * pc[:, 0] / np.maximum(z, 1e-9) + c["cx"]) * Wm / c["W"]
        w = (c["fy"] * pc[:, 1] / np.maximum(z, 1e-9) + c["cy"]) * Hm / c["H"]
        vis = (z > 0) & (u >= 0) & (u < Wm) & (w >= 0) & (w < Hm)
        ins = np.zeros(len(xyz), bool)
        ins[vis] = m[w[vis].astype(int), u[vis].astype(int)]
        inside_all &= ~vis | ins
        seen |= vis
    keep = inside_all & seen

    idx = np.nonzero(dyn)[0]
    typ[idx[~keep]] = 0
    v = v.copy(); v["type"] = typ
    out = str(Path(stab_ply).with_name("point_cloud_relabel.ply"))
    PlyData([PlyElement.describe(v, "vertex")], text=False).write(out)
    print(f"[relabel] dynamic {int(dyn.sum())} -> {int(keep.sum())} "
          f"({int((~keep).sum())} moved to static; views {cam_names}, dilate {max(1, round(dilate_frac * Wm))}px) -> {out}")
    return out
