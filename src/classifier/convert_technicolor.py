"""
Convert Technicolor dataset camera calibration to per-camera intrinsics/extrinsics.

Input: <scene_dir>/cameras_parameters.txt
    Line 0: header comment ("# f cu cv ar sk  qw qx qy qz  tx ty tz")
    Line i (i=1..N): camera (i-1)'s parameters, one row per camera, in cam00..cam(N-1) order.
        f  cu cv ar sk   qw qx qy qz   tx ty tz
    - f:  shared focal length (fx == fy == f)
    - cu, cv: principal point
    - ar, sk: aspect ratio / skew (unused; assumed 1.0 / 0.0)
    - qw,qx,qy,qz, tx,ty,tz: world-to-camera rotation (quaternion) + translation,
      already in COLMAP convention (verified against thirdparty/SpacetimeGaussians's
      script/pre_technicolor.py, which writes these values directly into a COLMAP
      images.txt file without any conversion).

Technicolor images are already undistorted (filenames contain "_undist_"), and
image resolution is fixed at 2048x1088 for every scene.
"""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

TECHNICOLOR_WIDTH = 2048
TECHNICOLOR_HEIGHT = 1088


def load_technicolor_cameras(scene_dir: Path) -> dict:
    """Parse cameras_parameters.txt into per-camera intrinsics/extrinsics.

    Returns:
        {cam_idx: {
            "fx": float, "fy": float, "cx": float, "cy": float,
            "width": int, "height": int,
            "R_w2c": np.ndarray [3,3],   # world -> camera rotation
            "T_w2c": np.ndarray [3],     # world -> camera translation
            "qvec_w2c": np.ndarray [4],  # (qw, qx, qy, qz)
        }}
    """
    scene_dir = Path(scene_dir)
    params_path = scene_dir / "cameras_parameters.txt"
    with open(params_path) as f:
        lines = [ln for ln in f.read().splitlines() if ln.strip()]

    cameras = {}
    for cam_idx, line in enumerate(lines[1:]):  # skip header comment
        vals = [float(v) for v in line.split()]
        f, cu, cv, ar, sk = vals[0:5]
        qw, qx, qy, qz = vals[5:9]
        tx, ty, tz = vals[9:12]

        R_w2c = R.from_quat([qx, qy, qz, qw]).as_matrix()  # scipy expects (x,y,z,w)
        T_w2c = np.array([tx, ty, tz], dtype=np.float64)

        cameras[cam_idx] = {
            "fx": f, "fy": f, "cx": cu, "cy": cv,
            "width": TECHNICOLOR_WIDTH, "height": TECHNICOLOR_HEIGHT,
            "R_w2c": R_w2c,
            "T_w2c": T_w2c,
            "qvec_w2c": np.array([qw, qx, qy, qz], dtype=np.float64),
        }
    return cameras


def cam_center_world(cam: dict) -> np.ndarray:
    """World-space camera center from a cameras[i] dict (R_w2c, T_w2c)."""
    return -cam["R_w2c"].T @ cam["T_w2c"]


def image_path(scene_dir: Path, scene_name: str, frame_num: int, cam_idx: int) -> Path:
    """Build the flat Technicolor image path for a given absolute frame number."""
    return Path(scene_dir) / f"{scene_name}_undist_{frame_num:05d}_{cam_idx:02d}.png"
