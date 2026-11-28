"""
classifier.py
=============
Run DepthSplat + FlowFormer and save Gaussians with a "type" property (PLY).

Pipeline:
    Given view indices v1, v2 and time index t:
    1. Load v1@t, v2@t  →  DepthSplat context images
       Load v1@t, v1@t+1 and v2@t, v2@t+1  →  FlowFormer temporal pairs
    2. Run DepthSplat on [v1@t, v2@t]  →  Gaussians (one per pixel per view)
    3. Run FlowFormer on [v1@t → v1@t+1]  →  dynamic/static mask for v1's Gaussians
    4. Run FlowFormer on [v2@t → v2@t+1]  →  dynamic/static mask for v2's Gaussians
    5. Attach per-view masks as "type" to each Gaussian
    6. Save as <output_path>/<scene>/gaussians/point_cloud.ply

Import from optimization.py:
    from src.classifier import initial_classifier

    results = initial_classifier(
        cfg             = cfg,
        save_init       = True,
        input_type      = "dynerf",
        input_path      = Path("datasets/dynerf/coffee_martini"),
        output_path     = Path("outputs/my_run"),
        init_resolution = (508, 676),
        org_resolution  = (2028, 2704),
        tidx            = 0,
        vnum            = 2,
        vidx            = [0, 1],
        classifier_ths  = 0.5,
    )
"""

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as tf
from einops import rearrange, repeat
from PIL import Image
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation as R

# ── Path setup ────────────────────────────────────────────────────────────────
# src/classifier.py and src/classifier/ share the same name, so Python can't
# resolve `from classifier.xxx import`. Add src/classifier/ directly instead.
_CLASSIFIER_DIR = Path(__file__).resolve().parent / "classifier"
if str(_CLASSIFIER_DIR) not in sys.path:
    sys.path.insert(0, str(_CLASSIFIER_DIR))

from convert_dynerf import convert_llff_to_re10k_cameras
from convert_technicolor import load_technicolor_cameras, cam_center_world
from depthsplat_utils import _DEPTHSPLAT_ROOT, run_depthsplat, load_depthsplat_cfg
from flowformer_utils import load_flowformer, run_flowformer

# These resolve against thirdparty/depthsplat (added by depthsplat_utils)
from src.model.encoder import get_encoder

GAUSSIAN_TRIM = 8



from concurrent.futures import ThreadPoolExecutor as _TPE

def _quiet(*a, **k):   # messages not shown in the release
    pass

_POOL = _TPE(8)
_THS_TYPES = ("fixed", "clustering", "2order-kmeans")


# ──────────────────────────────────────────────────────────────────────────────
def _load_dynerf_batch(
    input_dir: Path,
    tidx: int,
    vidx: list,
    image_shape: tuple,
    device: str,
    classifier_interval: int = 1,
    duration: int = 300,
    compact_flowformer: bool = False,
) -> dict:
    """In-memory DyNeRF → depthsplat batch (no intermediate disk I/O).

    Replaces: convert_dynerf.py (file save) + DataModule (file load).
    """
    scene_name = input_dir.name
    poses_bounds = np.load(input_dir / "poses_bounds.npy")

    cam_dirs = sorted(
        d for d in input_dir.iterdir() if d.is_dir() and d.name.startswith("cam")
    )

    # Camera params: LLFF → RE10K 18-dim → extrinsics/intrinsics
    cameras_18 = convert_llff_to_re10k_cameras(poses_bounds)  # [N, 18]
    N = cameras_18.shape[0]

    intrinsics = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(N, 1, 1)
    fx, fy, cx, cy = cameras_18[:, :4].T
    intrinsics[:, 0, 0] = fx
    intrinsics[:, 1, 1] = fy
    intrinsics[:, 0, 2] = cx
    intrinsics[:, 1, 2] = cy

    w2c = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(N, 1, 1)
    w2c[:, :3] = rearrange(cameras_18[:, 6:], "b (h w) -> b h w", h=3, w=4)
    extrinsics = w2c.inverse()  # [N, 4, 4]

    # Use dl3dv training near/far — model was trained with these values (near=0.5, far=200)
    # and the depth hypotheses must match the training distribution for correct predictions.
    near_val = 0.5
    far_val  = 200.0

    # Load images: v@t for DepthSplat, [v@t, v@t+N, v@t+2N, ...] per view for FlowFormer
    to_tensor = tf.ToTensor()
    H, W = image_shape

    # Comparison frames: tidx+1 only (compact) or t+N, t+2N, ... up to duration
    if compact_flowformer:
        compare_frames = [tidx + 1]
    else:
        compare_frames = list(range(tidx + classifier_interval, duration, classifier_interval))

    imgs_t = []        # [v1@t, v2@t]                     → DepthSplat context
    flow_pairs = []    # [v1: [K,2,3,H,W], v2: [...], ...]  → FlowFormer per view

    def _load(cam_dir, frame_idx):
        p = cam_dir / f"{frame_idx}.png"
        if not p.exists():
            p = cam_dir / f"{frame_idx}.jpg"
        return to_tensor(Image.open(p).resize((W, H), Image.BILINEAR))
    _jobs = [(i, f) for i in vidx for f in [tidx] + compare_frames]
    _img = dict(zip(_jobs, _POOL.map(lambda a: _load(cam_dirs[a[0]], a[1]), _jobs)))

    for i in vidx:
        img_t = _img[(i, tidx)]
        imgs_t.append(img_t)

        pairs_for_view = []
        for t_k in compare_frames:
            img_tk = _img[(i, t_k)]
            pairs_for_view.append(torch.stack([img_t, img_tk]))  # [2, 3, H, W]
        flow_pairs.append(torch.stack(pairs_for_view))           # [K, 2, 3, H, W]

    images_t    = torch.stack(imgs_t)       # [V, 3, H, W]
    # flow_images: [V, K, 2, 3, H, W]
    flow_images = torch.stack(flow_pairs)

    ctx_idx = torch.tensor(vidx, dtype=torch.long)
    V = len(vidx)
    return {
        "context": {
            "image":      images_t.unsqueeze(0).to(device),
            "intrinsics": intrinsics[ctx_idx].unsqueeze(0).to(device),
            "extrinsics": extrinsics[ctx_idx].unsqueeze(0).to(device),
            "near":       torch.full((1, V), near_val, device=device),
            "far":        torch.full((1, V), far_val,  device=device),
            "index":      ctx_idx,
        },
        "scene": [scene_name],
        "flow_images": flow_images.unsqueeze(0).to(device),  # [1, V, K, 2, 3, H, W]
    }


# ──────────────────────────────────────────────────────────────────────────────
def _load_hypernerf_batch(
    input_dir: Path,
    selected_ids: list,
    image_shape: tuple,
    device: str,
    classifier_interval: int = 2,
) -> dict:
    """Load HyperNeRF stereo pair for DepthSplat + FlowFormer.

    selected_ids: [L_id, R_id]  e.g. ["left1_000042", "right1_000043"]
    image_shape:  (H, W) for resizing

    flow_images layout: [1, V=2, K=2, 2, 3, H, W]
        V=0 (L): K=0 → (L_t, L_{t+1}), K=1 → (L_t, L_{t-1})
        V=1 (R): K=0 → (R_t, R_{t+1}), K=1 → (R_t, R_{t-1})
    """
    scene_name = input_dir.name
    H, W = image_shape
    to_tensor = tf.ToTensor()

    def _load_img(fid):
        p = input_dir / "rgb" / "2x" / f"{fid}.png"
        return to_tensor(Image.open(p).resize((W, H), Image.BILINEAR))

    def _load_cam(fid):
        with open(input_dir / "camera" / f"{fid}.json") as f:
            return json.load(f)

    def _to_extrinsics(cam):
        R_mat = np.array(cam["orientation"])   # world-to-camera rotation
        pos   = np.array(cam["position"])      # camera center in world
        c2w   = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = R_mat.T
        c2w[:3, 3]  = pos
        return torch.from_numpy(c2w)

    def _to_intrinsics(cam):
        img_W, img_H = cam["image_size"]
        focal = cam["focal_length"]
        pa    = cam["pixel_aspect_ratio"]
        cx, cy = cam["principal_point"]
        K = torch.eye(3, dtype=torch.float32)
        K[0, 0] = focal / img_W
        K[1, 1] = focal * pa / img_H
        K[0, 2] = cx / img_W
        K[1, 2] = cy / img_H
        return K

    def _neighbor_id(fid, delta):
        base, idx_str = fid.rsplit("_", 1)
        neighbor = f"{base}_{int(idx_str) + delta:06d}"
        if not (input_dir / "rgb" / "2x" / f"{neighbor}.png").exists():
            # clamp: flip direction if neighbor is out of range
            neighbor = f"{base}_{int(idx_str) - delta:06d}"
        return neighbor

    L_id, R_id = selected_ids

    # DepthSplat context images and cameras
    imgs_ctx  = torch.stack([_load_img(L_id), _load_img(R_id)])  # [2, 3, H, W]
    cams_ctx  = [_load_cam(L_id), _load_cam(R_id)]
    intrinsics = torch.stack([_to_intrinsics(c) for c in cams_ctx])  # [2, 3, 3]
    extrinsics = torch.stack([_to_extrinsics(c) for c in cams_ctx])  # [2, 4, 4]

    # FlowFormer pairs: (ref, ref+interval) and (ref, ref-interval) per view
    # even interval keeps same-parity frame numbers → always stays within train split
    flow_pairs = []
    flow_frame_ids = []   # [V][K] = (ref_id, nei_id)  — for compensation
    for ref_id in [L_id, R_id]:
        ref_img = _load_img(ref_id)
        nei_fwd = _neighbor_id(ref_id, +classifier_interval)
        nei_bwd = _neighbor_id(ref_id, -classifier_interval)
        pairs = [
            torch.stack([ref_img, _load_img(nei_fwd)]),  # K=0: fwd  [2,3,H,W]
            torch.stack([ref_img, _load_img(nei_bwd)]),  # K=1: bwd  [2,3,H,W]
        ]
        flow_pairs.append(torch.stack(pairs))            # [K=2, 2, 3, H, W]
        flow_frame_ids.append([(ref_id, nei_fwd), (ref_id, nei_bwd)])
    flow_images = torch.stack(flow_pairs)                # [V=2, K=2, 2, 3, H, W]

    return {
        "context": {
            "image":      imgs_ctx.unsqueeze(0).to(device),    # [1, 2, 3, H, W]
            "intrinsics": intrinsics.unsqueeze(0).to(device),  # [1, 2, 3, 3]
            "extrinsics": extrinsics.unsqueeze(0).to(device),  # [1, 2, 4, 4]
            "near":       torch.full((1, 2), 0.5,   device=device),
            "far":        torch.full((1, 2), 200.0, device=device),
            "index":      torch.tensor([0, 1], dtype=torch.long),
        },
        "scene":        [scene_name],
        "flow_images":  flow_images.unsqueeze(0).to(device),  # [1, 2, 2, 2, 3, H, W]
        "flow_frame_ids": flow_frame_ids,                     # [V][K] tuples
    }


# ──────────────────────────────────────────────────────────────────────────────
def _load_technicolor_batch(
    input_dir: Path,
    tidx: int,
    vidx: list,
    image_shape: tuple,
    device: str,
    classifier_interval: int = 1,
    duration: int = 50,
    frame_offset: int = 0,
    compact_flowformer: bool = False,
) -> dict:
    """In-memory Technicolor → depthsplat batch.

    Technicolor cameras are static (single calibration file, no per-frame pose
    change) and images are flat files named
        <scene>_undist_<abs_frame:05d>_<cam:02d>.png
    `tidx`/`duration`/compare frames are all *local* window indices (0-based);
    the absolute file frame number is `frame_offset + local_idx`.
    """
    scene_name = input_dir.name
    cams = load_technicolor_cameras(input_dir)
    N = len(cams)

    intrinsics = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(N, 1, 1)
    w2c = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(N, 1, 1)
    for i in range(N):
        c = cams[i]
        intrinsics[i, 0, 0] = c["fx"] / c["width"]
        intrinsics[i, 1, 1] = c["fy"] / c["height"]
        intrinsics[i, 0, 2] = c["cx"] / c["width"]
        intrinsics[i, 1, 2] = c["cy"] / c["height"]
        w2c[i, :3, :3] = torch.from_numpy(c["R_w2c"]).float()
        w2c[i, :3, 3]  = torch.from_numpy(c["T_w2c"]).float()
    extrinsics = w2c.inverse()  # camera-to-world, [N, 4, 4]

    # Same near/far as dynerf/hypernerf: matches the dl3dv distribution DepthSplat was trained on.
    near_val = 0.5
    far_val  = 200.0

    to_tensor = tf.ToTensor()
    H, W = image_shape

    if compact_flowformer:
        compare_frames = [tidx + 1]
    else:
        compare_frames = list(range(tidx + classifier_interval, duration, classifier_interval))

    def _load(local_frame_idx, cam_idx):
        abs_frame = frame_offset + local_frame_idx
        p = input_dir / f"{scene_name}_undist_{abs_frame:05d}_{cam_idx:02d}.png"
        return to_tensor(Image.open(p).resize((W, H), Image.BILINEAR))

    imgs_t = []        # [v1@t, v2@t]                     → DepthSplat context
    flow_pairs = []    # [v1: [K,2,3,H,W], v2: [...], ...]  → FlowFormer per view

    _jobs = [(i, f) for i in vidx for f in [tidx] + compare_frames]
    _img = dict(zip(_jobs, _POOL.map(lambda a: _load(a[1], a[0]), _jobs)))

    for i in vidx:
        img_t = _img[(i, tidx)]
        imgs_t.append(img_t)

        pairs_for_view = []
        for t_k in compare_frames:
            img_tk = _img[(i, t_k)]
            pairs_for_view.append(torch.stack([img_t, img_tk]))  # [2, 3, H, W]
        flow_pairs.append(torch.stack(pairs_for_view))           # [K, 2, 3, H, W]

    images_t    = torch.stack(imgs_t)       # [V, 3, H, W]
    flow_images = torch.stack(flow_pairs)   # [V, K, 2, 3, H, W]

    ctx_idx = torch.tensor(vidx, dtype=torch.long)
    V = len(vidx)
    return {
        "context": {
            "image":      images_t.unsqueeze(0).to(device),
            "intrinsics": intrinsics[ctx_idx].unsqueeze(0).to(device),
            "extrinsics": extrinsics[ctx_idx].unsqueeze(0).to(device),
            "near":       torch.full((1, V), near_val, device=device),
            "far":        torch.full((1, V), far_val,  device=device),
            "index":      ctx_idx,
        },
        "scene": [scene_name],
        "flow_images": flow_images.unsqueeze(0).to(device),  # [1, V, K, 2, 3, H, W]
    }


# ── K-means threshold helper ──────────────────────────────────────────────────

def _kmeans_threshold_1d(mag_flat: np.ndarray, n_init: int = 5) -> float:
    """K-means (k=2) on 1-D magnitude array → midpoint of two cluster centers."""
    rng = np.random.default_rng(0)
    best = (np.inf, None)
    for _ in range(n_init):
        centers = rng.choice(mag_flat, 2, replace=False).astype(np.float64)
        for _ in range(200):
            labels  = (np.abs(mag_flat - centers[1]) <
                       np.abs(mag_flat - centers[0])).astype(int)
            new_c   = np.array([mag_flat[labels == i].mean() if (labels == i).any()
                                else centers[i] for i in range(2)])
            if np.allclose(centers, new_c):
                break
            centers = new_c
        inertia = sum(((mag_flat[labels == i] - centers[i])**2).sum() for i in range(2))
        if inertia < best[0]:
            best = (inertia, centers.copy())
    c0, c1 = best[1]
    thr = float((c0 + c1) / 2.0)
    print(f"[classifier] kmeans threshold: c_low={min(c0,c1):.2f}px  "
          f"c_high={max(c0,c1):.2f}px  thr={thr:.2f}px")
    return thr


def _kmeans2order_threshold_1d(mag_flat: np.ndarray, n_clusters: int = 8,
                               n_init: int = 5) -> float:
    """Two-stage K-means on 1-D magnitude array.

    Stage 1: K-means (k=n_clusters) over all pixels.
    Stage 2: K-means (k=2) over the stage-1 cluster centers (each center counts
             once, regardless of how many pixels it holds) → the high-motion
             group is dynamic, the low-motion group is static.

    A pixel follows its stage-1 cluster, so the result is the threshold halfway
    between the highest static center and the lowest dynamic center.
    """
    xs = np.sort(mag_flat.astype(np.float64))
    n = xs.shape[0]
    k = max(2, min(int(n_clusters), n))
    csum  = np.concatenate([[0.0], np.cumsum(xs)])
    csum2 = np.concatenate([[0.0], np.cumsum(xs * xs)])

    def _segments(centers):
        # 1-D clusters are contiguous runs of the sorted array, split at the
        # midpoints between neighbouring centers (ties go to the lower cluster).
        bounds = (centers[:-1] + centers[1:]) / 2.0
        idx = np.concatenate([[0], np.searchsorted(xs, bounds, side="right"), [n]])
        return idx, np.diff(idx), csum[idx[1:]] - csum[idx[:-1]]

    # ── Stage 1: k = n_clusters over pixels ──────────────────────────────────
    rng = np.random.default_rng(0)
    best = (np.inf, None, None)
    for _ in range(n_init):
        centers = np.sort(rng.choice(xs, k, replace=False))
        for _ in range(300):
            idx, cnt, sums = _segments(centers)
            new_c = np.sort(np.where(cnt > 0, sums / np.maximum(cnt, 1), centers))
            if np.allclose(centers, new_c):
                break
            centers = new_c
        idx, cnt, sums = _segments(centers)
        sq = csum2[idx[1:]] - csum2[idx[:-1]]
        inertia = float((sq - 2.0 * centers * sums + cnt * centers ** 2).sum())
        if inertia < best[0]:
            best = (inertia, centers.copy(), cnt.copy())
    centers = best[1][best[2] > 0]          # drop empty clusters
    centers = np.unique(centers)            # sorted, distinct

    if centers.shape[0] < 2:
        thr = float(xs[-1])                 # no separable motion → all static
        print(f"[classifier] 2order-kmeans: only one distinct cluster "
              f"({centers[0]:.2f}px) → all static")
        return thr

    # ── Stage 2: k = 2 over the cluster centers ──────────────────────────────
    # With sorted 1-D points the optimal 2-means partition is one of the
    # len-1 contiguous splits, so pick the split with the lowest inertia.
    best_split, best_sse = 1, np.inf
    for j in range(1, centers.shape[0]):
        lo, hi = centers[:j], centers[j:]
        sse = ((lo - lo.mean()) ** 2).sum() + ((hi - hi.mean()) ** 2).sum()
        if sse < best_sse:
            best_split, best_sse = j, sse
    thr = float((centers[best_split - 1] + centers[best_split]) / 2.0)
    print(f"[classifier] 2order-kmeans threshold (N={k}): "
          f"static centers={np.round(centers[:best_split], 2).tolist()}px  "
          f"dynamic centers={np.round(centers[best_split:], 2).tolist()}px  "
          f"thr={thr:.2f}px")
    return thr


# ── Camera-induced flow compensation helpers ──────────────────────────────────

def _load_cam_json(input_path: Path, fid: str) -> dict:
    with open(input_path / "camera" / f"{fid}.json") as f:
        return json.load(f)


def _compensate_cam(raw_flow: np.ndarray, depth_ref: np.ndarray,
                    cam_ref: dict, cam_nei: dict, H: int, W: int) -> np.ndarray:
    """Subtract camera-geometry expected flow (depth-based) from raw flow."""
    s = 0.5  # 1x → 2x
    fx_r = cam_ref["focal_length"] * s
    fy_r = cam_ref["focal_length"] * cam_ref["pixel_aspect_ratio"] * s
    cx_r = cam_ref["principal_point"][0] * s
    cy_r = cam_ref["principal_point"][1] * s
    fx_n = cam_nei["focal_length"] * s
    fy_n = cam_nei["focal_length"] * cam_nei["pixel_aspect_ratio"] * s
    cx_n = cam_nei["principal_point"][0] * s
    cy_n = cam_nei["principal_point"][1] * s

    R_r   = np.array(cam_ref["orientation"])
    pos_r = np.array(cam_ref["position"])
    R_n   = np.array(cam_nei["orientation"])
    pos_n = np.array(cam_nei["position"])

    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64),
                         np.arange(H, dtype=np.float64))
    d = depth_ref.astype(np.float64)
    P_cam = np.stack([(uu - cx_r) / fx_r * d,
                      (vv - cy_r) / fy_r * d, d], axis=-1)   # [H,W,3]
    N = H * W
    P_world  = (R_r.T @ P_cam.reshape(N, 3).T).T + pos_r     # [N,3]
    P_cam_n  = (R_n  @ (P_world - pos_n).T).T                # [N,3]

    z = P_cam_n[:, 2]
    u_proj = np.where(z > 1e-3, fx_n * P_cam_n[:, 0] / np.where(z > 1e-3, z, 1) + cx_n, np.nan)
    v_proj = np.where(z > 1e-3, fy_n * P_cam_n[:, 1] / np.where(z > 1e-3, z, 1) + cy_n, np.nan)

    cam_flow = np.stack([(u_proj - uu.flatten()).reshape(H, W),
                         (v_proj - vv.flatten()).reshape(H, W)], axis=-1)
    return raw_flow - np.where(np.isfinite(cam_flow), cam_flow, 0.0)


def _compensate_epipolar(raw_flow: np.ndarray, cam_ref: dict, cam_nei: dict,
                         H: int, W: int) -> np.ndarray:
    """Epipolar residual from known camera poses (no depth, no planar assumption).

    A static point p in the reference view must land on its epipolar line l = F p in the
    neighbour view, whatever its depth. The distance (px) from the flow-matched point
    q = p + flow to that line is therefore ~0 for static pixels and grows with object
    motion (motion exactly along the epipolar line is not detected).
    Returned as a 2-channel array [dist, 0] so the caller's magnitude equals the distance.
    """
    s = 0.5  # camera json is for 1x images; flow is on 2x
    def K(c):
        fx = c["focal_length"] * s
        fy = c["focal_length"] * c.get("pixel_aspect_ratio", 1.0) * s
        cx, cy = c["principal_point"][0] * s, c["principal_point"][1] * s
        return np.array([[fx, c.get("skew", 0.0) * s, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    R_r, R_n = np.array(cam_ref["orientation"]), np.array(cam_nei["orientation"])
    p_r, p_n = np.array(cam_ref["position"]), np.array(cam_nei["position"])
    R_rel = R_n @ R_r.T                     # x_n = R_rel x_r + t   (camera coords: x = R (X - pos))
    t = R_n @ (p_r - p_n)
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    F = np.linalg.inv(K(cam_nei)).T @ (tx @ R_rel) @ np.linalg.inv(K(cam_ref))

    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    P = np.stack([uu, vv, np.ones_like(uu)], -1).reshape(-1, 3)
    Q = np.stack([uu + raw_flow[..., 0], vv + raw_flow[..., 1], np.ones_like(uu)], -1).reshape(-1, 3)
    L = P @ F.T                              # epipolar lines in the neighbour view
    dist = np.abs((Q * L).sum(1)) / np.maximum(np.hypot(L[:, 0], L[:, 1]), 1e-12)
    out = np.zeros((H, W, 2), dtype=np.float32)
    out[..., 0] = dist.reshape(H, W)
    return out


def _compensate_ransac(raw_flow: np.ndarray,
                       img1_01: torch.Tensor, img2_01: torch.Tensor) -> np.ndarray:
    """Subtract RANSAC homography-predicted flow from raw flow."""
    import cv2 as _cv2
    H, W = raw_flow.shape[:2]

    def _to_gray_uint8(t):
        arr = (t.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        return _cv2.cvtColor(arr, _cv2.COLOR_RGB2GRAY)

    gray1 = _to_gray_uint8(img1_01)
    gray2 = _to_gray_uint8(img2_01)

    sift = _cv2.SIFT_create(nfeatures=5000)
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    if des1 is None or des2 is None or len(kp1) < 4:
        return raw_flow

    flann = _cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 50})
    raw_m = flann.knnMatch(des1, des2, k=2)
    good  = [m for m, n in raw_m if m.distance < 0.75 * n.distance]
    if len(good) < 4:
        return raw_flow

    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H_mat, _ = _cv2.findHomography(src, dst, _cv2.RANSAC, 3.0)
    if H_mat is None:
        return raw_flow

    uu, vv = np.meshgrid(np.arange(W, dtype=np.float32),
                         np.arange(H, dtype=np.float32))
    warped = _cv2.perspectiveTransform(
        np.stack([uu, vv], axis=-1).reshape(-1, 1, 2), H_mat
    ).reshape(H, W, 2)
    cam_flow = np.stack([warped[..., 0] - uu, warped[..., 1] - vv], axis=-1)
    return raw_flow - cam_flow

# ──────────────────────────────────────────────────────────────────────────────
def _load_init_data_batch(
    input_type: str,
    input_path: Path,
    tidx: int,
    vnum: int,
    vidx: list,
    image_shape: tuple,
    device: str,
    classifier_interval: int = 1,
    duration: int = 300,
    hypernerf_frame_ids: list = None,
    compact_flowformer: bool = False,
    frame_offset: int = 0,
) -> list:
    """Load initial data as a list of batch dicts for the classifier loop."""
    if input_type == "dynerf":
        assert len(vidx) == vnum, f"vnum={vnum} does not match len(vidx)={len(vidx)}"
        batch = _load_dynerf_batch(
            input_dir=Path(input_path),
            tidx=tidx,
            vidx=vidx,
            image_shape=image_shape,
            device=device,
            classifier_interval=classifier_interval,
            duration=duration,
            compact_flowformer=compact_flowformer,
        )
        return [batch]

    if input_type == "hypernerf":
        assert hypernerf_frame_ids is not None, "hypernerf_frame_ids required for hypernerf"
        batch = _load_hypernerf_batch(
            input_dir=Path(input_path),
            selected_ids=hypernerf_frame_ids,
            image_shape=image_shape,
            device=device,
            classifier_interval=classifier_interval,
        )
        return [batch]

    if input_type == "technicolor":
        assert len(vidx) == vnum, f"vnum={vnum} does not match len(vidx)={len(vidx)}"
        batch = _load_technicolor_batch(
            input_dir=Path(input_path),
            tidx=tidx,
            vidx=vidx,
            image_shape=image_shape,
            device=device,
            classifier_interval=classifier_interval,
            duration=duration,
            frame_offset=frame_offset,
            compact_flowformer=compact_flowformer,
        )
        return [batch]

    raise ValueError(f"Unsupported input_type: '{input_type}'. Supported: ['dynerf', 'hypernerf', 'technicolor']")


# ──────────────────────────────────────────────────────────────────────────────
def _build_depthsplat_encoder(cfg, device: str):
    """Build and load the DepthSplat encoder directly from cfg (no Hydra re-init)."""
    encoder, _ = get_encoder(cfg.model.encoder)

    ckpt_path = cfg.checkpointing.pretrained_model
    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = ckpt.get("state_dict", ckpt)
        encoder_sd = {
            k[len("encoder."):]: v
            for k, v in state_dict.items()
            if k.startswith("encoder.")
        }
        encoder.load_state_dict(encoder_sd if encoder_sd else state_dict, strict=False)
        print(f"[classifier] Loaded encoder from {ckpt_path}")

    return encoder.to(device).eval()


# ──────────────────────────────────────────────────────────────────────────────
def save_gaussians(
    gaussians,
    visualization_dump: dict,
    images: torch.Tensor,
    extrinsics: torch.Tensor,
    flow_mask: torch.Tensor,
    output_dir: Path,
    init_shape: tuple = None,
):
    """
    Save Gaussians as <output_dir>/gaussians/point_cloud.ply.

    Adds a per-Gaussian "type" property from FlowFormer's binary mask.
    Pixel (v, h, w) → Gaussian at index (v, h, w) → type = flow_mask[0, v, h, w].

    Args:
        init_shape: (H_init, W_init) from init_resolution in dynerf.json.
                    When images were padded to a multiple of 32 before depthsplat,
                    this caps the trim region to the original (unpadded) resolution
                    so no zero-padding Gaussians are included in the output.
    """
    save_path = output_dir / "point_cloud" / "_initial" / "point_cloud.ply"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    V = images.shape[1]
    H, W = images.shape[3], images.shape[4]
    G = gaussians.means.shape[1]
    spp = G // (V * H * W)

    # Effective crop bounds: cap at init_resolution to exclude padding-region Gaussians
    H_eff = init_shape[0] if init_shape is not None else H
    W_eff = init_shape[1] if init_shape is not None else W

    # Trim mask [H, W, spp, V]
    trim_mask = torch.zeros(H, W, spp, V, dtype=torch.bool,
                            device=gaussians.means.device)
    trim_mask[GAUSSIAN_TRIM:H_eff - GAUSSIAN_TRIM,
              GAUSSIAN_TRIM:W_eff - GAUSSIAN_TRIM, :, :] = True

    def trim(element):
        t = rearrange(element, "() (v h w spp) ... -> h w spp v ...", v=V, h=H, w=W)
        return t[trim_mask][None]

    trimmed_means     = trim(gaussians.means[0:1])[0]
    trimmed_harmonics = trim(gaussians.harmonics[0:1])[0]
    trimmed_opacities = trim(gaussians.opacities[0:1])[0]
    trimmed_scales    = trim(visualization_dump["scales"][0:1])[0]

    # Camera → world rotation
    cam_rotations = trim(visualization_dump["rotations"][0:1])[0]
    c2w_mat = repeat(extrinsics[0, :, :3, :3], "v a b -> h w spp v a b",
                     h=H, w=W, spp=spp)
    c2w_mat = c2w_mat[trim_mask]

    _cq = cam_rotations.detach().cpu().numpy(); _cm = c2w_mat.detach().cpu().numpy()
    def _wrot(s0):   
        return R.from_matrix(_cm[s0:s0 + 16384] @ R.from_quat(_cq[s0:s0 + 16384]).as_matrix()).as_quat()
    world_rot   = np.concatenate(list(_POOL.map(_wrot, range(0, len(_cq), 16384)))) if len(_cq) else R.from_matrix(_cm @ R.from_quat(_cq).as_matrix()).as_quat()
    world_rot_t = torch.from_numpy(world_rot).to(visualization_dump["scales"])

    # Per-Gaussian "type" from flow_mask
    fm = flow_mask[0].to(gaussians.means.device)          # [V, H, W]
    fm_4d = fm.permute(1, 2, 0).unsqueeze(2)              # [H, W, 1, V]
    if spp > 1:
        fm_4d = fm_4d.expand(H, W, spp, V)
    trimmed_type = fm_4d[trim_mask].float().cpu().numpy() # [N]

    # Means are already in world space (gaussian_adapter uses get_world_rays)
    means_world = trimmed_means

    # Gaussian orientations: already rotated to world space above (C2W @ cam_rot)
    rot_final = world_rot
    x, y, z, w_q = rot_final[:,0], rot_final[:,1], rot_final[:,2], rot_final[:,3]
    rot_wxyz  = np.stack((w_q, x, y, z), axis=-1)

    harmonics_dc = trimmed_harmonics[..., 0]

    dtype = [
        ("x","f4"),("y","f4"),("z","f4"),
        ("f_dc_0","f4"),("f_dc_1","f4"),("f_dc_2","f4"),
        ("opacity","f4"),
        ("scale_0","f4"),("scale_1","f4"),("scale_2","f4"),
        ("rot_0","f4"),("rot_1","f4"),("rot_2","f4"),("rot_3","f4"),
        ("type","u1"),
    ]

    N = means_world.shape[0]
    elements = np.empty(N, dtype=dtype)
    float_attrs = np.concatenate([
        means_world.detach().cpu().numpy(),
        harmonics_dc.detach().cpu().contiguous().numpy(),
        torch.logit(trimmed_opacities).unsqueeze(-1).detach().cpu().numpy(),
        trimmed_scales.log().detach().cpu().numpy(),
        rot_wxyz,
    ], axis=1)
    float_fields = ["x","y","z","f_dc_0","f_dc_1","f_dc_2","opacity",
                    "scale_0","scale_1","scale_2","rot_0","rot_1","rot_2","rot_3"]
    for i, name in enumerate(float_fields):
        elements[name] = float_attrs[:, i]
    elements["type"] = trimmed_type.astype(np.uint8)
    PlyData([PlyElement.describe(elements, "vertex")]).write(save_path)
    _quiet(f"[classifier] Saved {save_path}  ({N} Gaussians)")


def _pad_to_multiple(images: torch.Tensor, multiple: int = 8):
    """Pad H and W to the nearest multiple of `multiple` (bottom/right padding)."""
    H, W = images.shape[-2], images.shape[-1]
    pad_h = (multiple - H % multiple) % multiple
    pad_w = (multiple - W % multiple) % multiple
    if pad_h > 0 or pad_w > 0:
        images = torch.nn.functional.pad(images, (0, pad_w, 0, pad_h))
    return images


# ──────────────────────────────────────────────────────────────────────────────
def initial_classifier(
    cfg,
    save_init: bool,
    input_type: str,
    input_path: Path,
    output_path: Path,
    init_resolution: tuple,
    org_resolution: tuple,
    tidx: int,
    vnum: int,
    vidx: list,
    classifier_ths: float,
    classifier_interval: int = 1,
    duration: int = 300,
    flow_ckpt: str = None,
    device: str = None,
    hypernerf_frame_ids: list = None,
    classifier_type: str = "original",
    classifier_ths_type: str = "fixed",
    compact_flowformer: bool = False,
    frame_offset: int = 0,
    classifier_kmeans_n: int = 8,
    fix_pad_intrinsics: bool = False,
    depth_only: bool = False,
    encoder=None,
):
    """Run DepthSplat + FlowFormer to classify Gaussians as dynamic/static.

    Args:
        cfg:             DepthSplat typed config (from load_typed_root_config).
        save_init:       If True, save point_cloud.ply under output_path.
        input_type:      Dataset type string (e.g. "dynerf").
        input_path:      Path to the scene root directory.
        output_path:     Root output directory. PLY saved to
                         <output_path>/<scene>/gaussians/point_cloud.ply.
        init_resolution: (H, W) to resize images to for processing.
        org_resolution:  (oriH, oriW) original image resolution (for reference).
        tidx:            Time frame index t; t+1 is loaded automatically for flow.
        vnum:            Number of context views (must equal len(vidx)).
        vidx:            Camera indices to use as context views.
        classifier_ths:  Flow magnitude threshold for dynamic/static split.
        flow_ckpt:       Path to FlowFormer checkpoint. None → default sintel.pth.
        device:          torch device string. None → auto-detect CUDA.

    Returns:
        results: list of dicts, one per batch, each containing:
            "gaussians":          Gaussians dataclass
            "depth":              torch.Tensor [B, V, H, W]
            "visualization_dump": dict (scales, rotations, depth, ...)
            "flow_mask":          torch.Tensor [B, V, H, W] (1=dynamic, 0=static)
            "scene":              str
    """
    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision("high")

    if classifier_ths_type not in _THS_TYPES:
        raise ValueError(f"Unknown classifier_ths_type: '{classifier_ths_type}'. "
                         f"Choose from: {list(_THS_TYPES)}")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"[classifier] Output → {output_path}")

    # ── Build models ──────────────────────────────────────────────────────────
    
    if encoder is None:
        encoder = _build_depthsplat_encoder(cfg, device)
    ff_model = None if depth_only else load_flowformer(flow_ckpt, device=device)

    # ── Load data ─────────────────────────────────────────────────────────────
    batches = _load_init_data_batch(
        input_type=input_type,
        input_path=input_path,
        tidx=tidx,
        vnum=vnum,
        vidx=vidx,
        image_shape=tuple(init_resolution),
        device=device,
        classifier_interval=classifier_interval,
        duration=duration,
        hypernerf_frame_ids=hypernerf_frame_ids,
        compact_flowformer=compact_flowformer,
        frame_offset=frame_offset,
    )

    # ── Process each batch ────────────────────────────────────────────────────
    results = []
    for batch in batches:
        context    = batch["context"]
        images     = context["image"].to(device)
        intrinsics = context["intrinsics"].to(device)
        extrinsics = context["extrinsics"].to(device)
        near       = context["near"].to(device)
        far        = context["far"].to(device)
        scene      = batch["scene"][0]

        print(f"[classifier] Processing scene: {scene}")

        # Pad H, W to multiples of 32 (UNet 5-level downsampling requires dims divisible by 32)
        _H0, _W0 = images.shape[-2], images.shape[-1]
        images = _pad_to_multiple(images, multiple=32)
        if fix_pad_intrinsics:
            # Intrinsics are normalised by the unpadded size, but DepthSplat reads them relative to the
            # padded image. Bottom/right padding keeps the pixel grid, so rescale fx, cx by W0/Wp and
            # fy, cy by H0/Hp. Without this the geometry is squashed by H0/Hp (Technicolor 136 -> 160:
            # 15%; DyNeRF 254 -> 256: 0.8%; HyperNeRF 536 -> 544 in W: 1.5%). Opt-in to keep old results.
            _Hp, _Wp = images.shape[-2], images.shape[-1]
            intrinsics = intrinsics.clone()
            intrinsics[..., 0, 0] *= _W0 / _Wp; intrinsics[..., 0, 2] *= _W0 / _Wp
            intrinsics[..., 1, 1] *= _H0 / _Hp; intrinsics[..., 1, 2] *= _H0 / _Hp
            print(f"[classifier] fix_pad_intrinsics: {_H0}x{_W0} padded to {_Hp}x{_Wp}, intrinsics rescaled")

        import time
        torch.cuda.synchronize()
        _t_inference_start = time.time()

        # 1. DepthSplat
        gaussians, depth, visualization_dump = run_depthsplat(
            encoder, images, intrinsics, extrinsics, near, far
        )
        if os.environ.get("FF_DUMP_DEPTH"):   # dump DepthSplat per-view depth + cameras (MVSG-style pruning baseline)
            import numpy as _np; _d = os.environ["FF_DUMP_DEPTH"]; os.makedirs(_d, exist_ok=True)
            _np.savez(os.path.join(_d, f"ffdepth_{scene}.npz"), depth=depth[0, :, :_H0, :_W0].float().cpu().numpy(),
                      intrinsics=intrinsics[0].float().cpu().numpy(), extrinsics=extrinsics[0].float().cpu().numpy(),
                      H0=_H0, W0=_W0, Hp=images.shape[-2], Wp=images.shape[-1], vidx=_np.array(vidx if vidx is not None else []),
                      means=gaussians.means[0].float().cpu().numpy())
            print(f"[classifier] FF_DUMP_DEPTH → {_d}/ffdepth_{scene}.npz", flush=True)

        # 2. FlowFormer: temporal flow per view, multiple comparisons → [B, V, H, W]
        if depth_only:
            flow_mask = torch.zeros(images.shape[0], images.shape[1], images.shape[3], images.shape[4], dtype=torch.long, device=images.device)
        elif "flow_images" in batch:
            # flow_images: [B, V, K, 2, 3, H, W]  (K comparisons per view)
            flow_images_batch = batch["flow_images"]
            flow_frame_ids    = batch.get("flow_frame_ids", None)  # [V][K](ref,nei)
            B, V, K   = flow_images_batch.shape[:3]
            H_img     = flow_images_batch.shape[5]
            W_img     = flow_images_batch.shape[6]
            use_comp  = classifier_type in ("cam", "ransac", "epipolar") and flow_frame_ids is not None
            use_clust = classifier_ths_type in ("clustering", "2order-kmeans")

            # Fast path: original + fixed threshold (no per-pixel raw flow needed)
            fast_path = not use_comp and not use_clust

            
            
            
            _app_thr = float(os.environ["CLS_APP_THR"]) if os.environ.get("CLS_APP_THR") else None
            _app_cnt = int(os.environ.get("CLS_APP_CNT", 3))
            per_view_masks = []
            for v in range(V):
                static_mask = None
                app_count = None
                for k in range(K):
                    v_pair = flow_images_batch[:, v, k]    # [B, 2, 3, H, W]

                    if fast_path:
                        v_mask    = run_flowformer(ff_model, v_pair, dist_threshold=classifier_ths)
                        is_static = (v_mask[:, 0] == 0)   # [B, H, W]
                        if _app_thr is not None:
                            bwd_static = run_flowformer(ff_model, v_pair.flip(1), dist_threshold=classifier_ths)[:, 0] == 0
                            app = (v_pair[:, 1] - v_pair[:, 0]).abs().mean(1).cpu() > _app_thr
                            hit = (app & is_static.cpu() & bwd_static.cpu()).int()
                            app_count = hit if app_count is None else app_count + hit
                    else:
                        _, pair_flows = run_flowformer(
                            ff_model, v_pair, dist_threshold=classifier_ths, return_flows=True
                        )
                        per_b = []
                        for b in range(B):
                            raw = pair_flows[0][b]   # [H_img, W_img, 2] numpy

                            # ── compensation ─────────────────────────────────
                            if classifier_type == "cam":
                                ref_id, nei_id = flow_frame_ids[v][k]
                                cam_ref  = _load_cam_json(input_path, ref_id)
                                cam_nei  = _load_cam_json(input_path, nei_id)
                                dep      = depth[b, v, :H_img, :W_img].cpu().numpy()
                                flow_for_thr = _compensate_cam(raw, dep, cam_ref, cam_nei, H_img, W_img)
                            elif classifier_type == "epipolar":
                                ref_id, nei_id = flow_frame_ids[v][k]
                                flow_for_thr = _compensate_epipolar(
                                    raw, _load_cam_json(input_path, ref_id), _load_cam_json(input_path, nei_id),
                                    raw.shape[0], raw.shape[1])
                            elif classifier_type == "ransac":
                                flow_for_thr = _compensate_ransac(raw, v_pair[b, 0], v_pair[b, 1])
                            else:
                                flow_for_thr = raw

                            # ── threshold ─────────────────────────────────────
                            mag = np.sqrt(flow_for_thr[..., 0]**2 + flow_for_thr[..., 1]**2)
                            if classifier_ths_type == "2order-kmeans":
                                thr = _kmeans2order_threshold_1d(mag.flatten(), classifier_kmeans_n)
                            elif use_clust:
                                thr = _kmeans_threshold_1d(mag.flatten())
                            else:
                                thr = classifier_ths
                            per_b.append(torch.from_numpy(mag <= thr))
                        is_static = torch.stack(per_b, dim=0)  # [B, H, W]

                    static_mask = is_static if static_mask is None else (static_mask & is_static)
                if app_count is not None:
                    _n0 = int((~static_mask).sum())
                    static_mask = static_mask & (app_count < _app_cnt).to(static_mask.device)
                    print(f"[classifier] CLS_APP view {v}: dynamic px {_n0} -> {int((~static_mask).sum())}", flush=True)
                per_view_masks.append((~static_mask).long())
            flow_mask = torch.stack(per_view_masks, dim=1)     # [B, V, H, W]
        else:
            # Fallback: spatial flow between views
            flow_mask = run_flowformer(
                ff_model, images, dist_threshold=classifier_ths
            )

        torch.cuda.synchronize()
        _t_inference_elapsed = time.time() - _t_inference_start
        print(f"[classifier] Inference time (DepthSplat + FlowFormer): {_t_inference_elapsed:.3f}s")

        # Pad flow_mask to match padded image dimensions [B, V, pH, pW]
        pH, pW = images.shape[3], images.shape[4]
        fH, fW = flow_mask.shape[2], flow_mask.shape[3]
        if fH != pH or fW != pW:
            flow_mask = torch.nn.functional.pad(flow_mask, (0, pW - fW, 0, pH - fH))

        # 3. Optionally save PLY with "type" and flow visualizations
        if save_init:
            save_gaussians(
                gaussians, visualization_dump,
                images, extrinsics,
                flow_mask,
                output_path / scene,
                init_shape=init_resolution,
            )
            if "flow_images" in batch and not depth_only:
                analysis_dir = output_path / scene / "analysis"
                analysis_dir.mkdir(parents=True, exist_ok=True)
                for v, mask in enumerate(per_view_masks):
                    label = hypernerf_frame_ids[v] if hypernerf_frame_ids else f"v{vidx[v]}"
                    # dynamic=1 → black(0), static=0 → white(255)
                    binary = ((1 - mask[0].cpu().numpy()) * 255).astype(np.uint8)
                    save_path = analysis_dir / f"optical_flow_{label}.png"
                    Image.fromarray(binary, mode='L').save(save_path)
                    _quiet(f"[classifier] Saved optical flow → {save_path}")

                    # Overlay: dynamic pixels tinted red on top of the original context image.
                    # `images` was padded to a multiple of 32 for DepthSplat, but `mask` (from
                    # FlowFormer) is at the original init_resolution — crop back to match.
                    mask_np = mask[0].cpu().numpy().astype(bool)
                    mh, mw = mask_np.shape
                    img_np = (images[0, v, :, :mh, :mw].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                    overlay = img_np.copy()
                    red = np.array([255, 0, 0], dtype=np.float32)
                    alpha = 0.5
                    overlay[mask_np] = (overlay[mask_np].astype(np.float32) * (1 - alpha)
                                        + red * alpha).astype(np.uint8)
                    overlay_path = analysis_dir / f"overlay_{label}.png"
                    Image.fromarray(overlay, mode='RGB').save(overlay_path)
                    _quiet(f"[classifier] Saved overlay → {overlay_path}")

        results.append({
            "gaussians":          gaussians,
            "depth":              depth,
            "visualization_dump": visualization_dump,
            "flow_mask":          flow_mask,
            "scene":              scene,
            "classifier_time_s":  _t_inference_elapsed,
        })

    return results
