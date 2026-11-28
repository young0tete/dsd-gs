"""
mf_init.py
==========
Dense feed-forward initialization without COLMAP.
DepthSplat is run for several camera groups x several frames; every prediction keeps its static points
(frame 0: all points), all predictions are pooled and fused on a voxel grid. A voxel is kept only if at least
`min_support` different predictions put a point in it (cross-view / cross-time agreement): a true static surface
is predicted again and again, a floater or a depth error of one prediction is not.
The fused points (mean position / colour per voxel) are turned into Gaussians by colmap_init.build, exactly like the
300-frame COLMAP init, so the two inits are compared under the same Gaussian construction and training.
"""
from pathlib import Path

import numpy as np
from plyfile import PlyData

SH_C0 = 0.28209479177387814


def camera_groups(cam_centers: dict, test_idx: int, group_size: int, n_groups: int) -> list:
    """Sort the train cameras along the rig (first principal axis of the centres) and take `n_groups`
    windows of `group_size` neighbouring cameras, evenly spaced over the rig."""
    train = sorted(k for k in cam_centers if k != test_idx)
    C = np.stack([cam_centers[k] for k in train])
    C0 = C - C.mean(0)
    axis = np.linalg.svd(C0, full_matrices=False)[2][0]
    order = [train[i] for i in np.argsort(C0 @ axis)]
    starts = np.unique(np.round(np.linspace(0, len(order) - group_size, n_groups)).astype(int))
    return [sorted(order[s:s + group_size]) for s in starts]


def read_prediction(ply, keep_dynamic: bool):
    """xyz, rgb (0-255) of one classifier PLY; drops type==1 (dynamic) points unless keep_dynamic."""
    v = PlyData.read(str(ply))["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
    rgb = np.clip((np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1) * SH_C0 + 0.5) * 255.0, 0, 255).astype(np.float32)
    if not keep_dynamic:
        keep = np.asarray(v["type"]) == 0
        xyz, rgb = xyz[keep], rgb[keep]
    return xyz, rgb


def fuse(preds: list, voxel_frac: float, min_support: int):
    """preds: list of (xyz, rgb). Returns fused xyz, rgb (one point per kept voxel) and a stats dict."""
    xyz = np.concatenate([p[0] for p in preds]).astype(np.float64)
    rgb = np.concatenate([p[1] for p in preds]).astype(np.float64)
    pid = np.concatenate([np.full(len(p[0]), i, np.int64) for i, p in enumerate(preds)])
    lo, hi = np.percentile(xyz, 1, 0), np.percentile(xyz, 99, 0)
    vs = voxel_frac * np.linalg.norm(hi - lo)
    g = np.floor((xyz - xyz.min(0)) / vs).astype(np.int64)
    dims = g.max(0) + 1
    key = (g[:, 0] * dims[1] + g[:, 1]) * dims[2] + g[:, 2]
    uk, inv = np.unique(key, return_inverse=True)
    # support = number of distinct predictions per voxel
    pair = np.unique(np.stack([inv, pid], 1), axis=0)
    support = np.bincount(pair[:, 0], minlength=len(uk))
    cnt = np.bincount(inv, minlength=len(uk)).astype(np.float64)
    mx = np.stack([np.bincount(inv, xyz[:, d], len(uk)) for d in range(3)], 1) / cnt[:, None]
    mc = np.stack([np.bincount(inv, rgb[:, d], len(uk)) for d in range(3)], 1) / cnt[:, None]
    keep = support >= min_support
    stats = dict(raw_points=int(len(xyz)), predictions=len(preds), voxel=float(vs), voxels=int(len(uk)),
                 kept=int(keep.sum()), min_support=int(min_support),
                 support_hist={int(k): int(v) for k, v in zip(*np.unique(np.minimum(support, 10), return_counts=True))})
    return mx[keep], mc[keep], stats
