import argparse
import json
import math
import os
import sys
import time
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from tqdm import tqdm

# ── Path setup ─────────────────────────────────────────────────────────────────
_OUR_ROOT    = Path(__file__).resolve().parent
_STG_ROOT    = _OUR_ROOT / "thirdparty" / "SpacetimeGaussians"
_STG_GS_ROOT = _STG_ROOT / "thirdparty" / "gaussian_splatting"
sys.path.insert(0, str(_STG_GS_ROOT))
sys.path.insert(0, str(_STG_ROOT))
# ───────────────────────────────────────────────────────────────────────────────

import warnings
warnings.filterwarnings("ignore")

# ── imgBuffer hook for point_per_pixel profiling ──────────────────────────────
import forward_lite._C as _fwd_C
import forward_fast._C as _fwd_C_fast

_imgbuf_hook_data: dict = {}
_imgbuf_orig = _fwd_C.rasterize_gaussians

def _imgbuf_hook(*args):
    result = _imgbuf_orig(*args)
    if "n_contrib" not in _imgbuf_hook_data:   # capture first call only
        imgBuffer = result[5].clone().cpu()
        H = int(args[16]); W = int(args[17])
        n_pix = H * W
        def _align(n, a=128): return (n + a - 1) // a * a
        contrib_off = _align(n_pix * 4)        # skip accum_alpha section
        raw = imgBuffer.numpy().tobytes()
        n_contrib = np.frombuffer(raw, dtype=np.uint32,
                                  count=n_pix, offset=contrib_off)
        _imgbuf_hook_data["n_contrib"] = n_contrib.copy()
        _imgbuf_hook_data["H"] = H
        _imgbuf_hook_data["W"] = W
    return result

def _install_imgbuf_hook():
    _imgbuf_hook_data.clear()
    _fwd_C.rasterize_gaussians = _imgbuf_hook

def _remove_imgbuf_hook():
    _fwd_C.rasterize_gaussians = _imgbuf_orig

# ─────────────────────────────────────────────────────────────────────────────

from src.config_util import load_config
from src.trainer._stg_utils import StaticGaussians, CombinedGaussians

from helper_train import getrenderpip, getmodel, trbfunction
from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary, read_extrinsics_text, read_intrinsics_text, qvec2rotmat
from utils.graphics_utils import focal2fov
from utils.general_utils import PILtoTorch
from utils.loss_utils import ssim
from utils.image_utils import psnr
from thirdparty.gaussian_splatting.lpipsPyTorch import lpips as lpips_fn
from scene.cameras import Camera

def _quiet(*a, **k):   # messages not shown in the release
    pass



def _save_tensor_image(tensor: torch.Tensor, path: str):
    """Save a (3, H, W) float tensor in [0,1] as PNG."""
    img = tensor.clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    
    Image.fromarray(np.clip(np.rint(img * 255), 0, 255).astype(np.uint8)).save(path, compress_level=1)  


def _load_test_cameras(colmap0_path: str, test_cam_name: str, duration: int, resolution: int,
                       max_frames: int = None, frame_start: int = 0):
    """Load only the test camera's frames directly from COLMAP data.
    Much faster than Scene() which loads all 18 × duration cameras.
    """
    sparse_dir = os.path.join(colmap0_path, "sparse", "0")
    images_bin = os.path.join(sparse_dir, "images.bin")
    if os.path.exists(images_bin):
        cam_extrinsics = read_extrinsics_binary(images_bin)
        cam_intrinsics = read_intrinsics_binary(os.path.join(sparse_dir, "cameras.bin"))
    else:
        # sparse/0 binary reconstruction may have been cleaned up to save disk;
        # images.txt/cameras.txt (real calibrated poses) hold the same extrinsics.
        cam_extrinsics = read_extrinsics_text(os.path.join(sparse_dir, "images.txt"))
        cam_intrinsics = read_intrinsics_text(os.path.join(sparse_dir, "cameras.txt"))

    # near/far from poses_bounds.npy
    poses_bounds_path = os.path.join(os.path.dirname(colmap0_path), "poses_bounds.npy")
    with open(poses_bounds_path, 'rb') as f:
        poses_bounds = np.load(f)
    bounds = poses_bounds[:, -2:]
    near = float(bounds.min() * 0.95)
    far  = float(bounds.max() * 1.05)

    # Find the extrinsics entry for test_cam_name
    test_extr = None
    for key, extr in cam_extrinsics.items():
        name = os.path.basename(extr.name).split(".")[0]  # e.g. "cam00"
        if name == test_cam_name:
            test_extr = extr
            break
    if test_extr is None:
        raise RuntimeError(f"Camera '{test_cam_name}' not found in COLMAP extrinsics")

    intr   = cam_intrinsics[test_extr.camera_id]
    R      = np.transpose(qvec2rotmat(test_extr.qvec))
    T      = np.array(test_extr.tvec)
    width  = intr.width
    height = intr.height

    if intr.model == "SIMPLE_PINHOLE":
        FovX = FovY = focal2fov(intr.params[0], width)
        FovY = focal2fov(intr.params[0], height)
    elif intr.model == "PINHOLE":
        FovX = focal2fov(intr.params[0], width)
        FovY = focal2fov(intr.params[1], height)
    else:
        raise ValueError(f"Unsupported camera model: {intr.model}")

    # Resolution scaling  (resolution=2 → half size)
    if resolution in [1, 2, 4, 8]:
        target_w = round(width  / resolution)
        target_h = round(height / resolution)
    elif resolution == -1:
        if width > 1600:
            scale    = width / 1600
            target_w = int(width  / scale)
            target_h = int(height / scale)
        else:
            target_w, target_h = width, height
    else:
        target_w, target_h = width, height

    cameras = []
    img_basename = os.path.basename(test_extr.name)  # e.g. "cam00.png"

    n_load = duration if max_frames is None else min(max_frames, duration)
    for j in tqdm(range(n_load), desc=f"Loading {test_cam_name} frames"):
        img_path = os.path.join(
            colmap0_path.replace("colmap_0", f"colmap_{frame_start + j}", 1),
            "images", img_basename,
        )
        if not os.path.exists(img_path):
            continue

        pil_img = Image.open(img_path)
        img_tensor = PILtoTorch(pil_img, (target_w, target_h))[:3]  # (3, H, W)

        cam = Camera(
            colmap_id  = intr.id,
            R          = R,
            T          = T,
            FoVx       = FovX,
            FoVy       = FovY,
            image      = img_tensor,
            gt_alpha_mask = None,
            image_name = test_cam_name,
            uid        = j,
            data_device = "cpu",
            near       = near,
            far        = far,
            timestamp  = j / duration,
            rayo       = None,
            rayd       = True,
            cxr        = 0.0,
            cyr        = 0.0,
        )
        cam.rays = torch.cat([cam.rayo, cam.rayd], dim=1).cuda()
        cameras.append(cam)

    return cameras


def _load_test_cameras_hypernerf(input_path: str, duration: int, resolution: int,
                                 max_frames: int = None):
    """Load HyperNeRF val cameras from dataset.json + camera/*.json + rgb/2x/."""
    with open(os.path.join(input_path, "dataset.json")) as f:
        dataset = json.load(f)
    val_ids = dataset.get("val_ids", [])
    if max_frames is not None:
        val_ids = val_ids[:max_frames]

    cameras = []
    for uid, fid in enumerate(tqdm(val_ids, desc="Loading HyperNeRF val cameras")):
        with open(os.path.join(input_path, "camera", f"{fid}.json")) as f:
            cam_data = json.load(f)

        R_w2c  = np.array(cam_data["orientation"], dtype=np.float64)
        pos    = np.array(cam_data["position"],    dtype=np.float64)
        R      = R_w2c.T
        T      = -(R_w2c @ pos)

        img_W, img_H = cam_data["image_size"]
        focal  = cam_data["focal_length"]
        pa     = cam_data["pixel_aspect_ratio"]
        cx, cy = cam_data["principal_point"]
        FovX   = focal2fov(focal,      img_W)
        FovY   = focal2fov(focal * pa, img_H)
        cxr    = cx / img_W - 0.5
        cyr    = cy / img_H - 0.5

        # Resolution scaling from 2x base (536×960)
        base_w, base_h = img_W // 2, img_H // 2
        if resolution in [1, 2, 4, 8]:
            target_w = round(base_w / resolution)
            target_h = round(base_h / resolution)
        else:
            target_w, target_h = base_w, base_h

        img_path = os.path.join(input_path, "rgb", "2x", f"{fid}.png")
        pil_img  = Image.open(img_path)
        img_tensor = PILtoTorch(pil_img, (target_w, target_h))[:3]

        frame_idx = int(fid.rsplit("_", 1)[1])
        timestamp = frame_idx / max(duration, 1)

        cam = Camera(
            colmap_id  = uid,
            R          = R,
            T          = T,
            FoVx       = FovX,
            FoVy       = FovY,
            image      = img_tensor,
            gt_alpha_mask = None,
            image_name = fid,
            uid        = uid,
            data_device = "cpu",
            near       = 0.5,
            far        = 200.0,
            timestamp  = timestamp,
            rayo       = None,
            rayd       = True,
            cxr        = cxr,
            cyr        = cyr,
        )
        cam.rays = torch.cat([cam.rayo, cam.rayd], dim=1).cuda()
        cameras.append(cam)

    return cameras


def _load_test_cameras_technicolor(input_path: str, frame_offset: int, test_idx: int,
                                    duration: int, resolution: int, max_frames: int = None):
    """Load the held-out Technicolor test camera's frames from cameras_parameters.txt
    + flat <scene>_undist_<frame>_<cam>.png files (no COLMAP data needed).
    """
    scene_name = os.path.basename(os.path.normpath(input_path))
    with open(os.path.join(input_path, "cameras_parameters.txt")) as f:
        lines = [ln for ln in f.read().splitlines() if ln.strip()]

    vals = [float(v) for v in lines[1 + test_idx].split()]
    focal_length = vals[0]
    cu, cv = vals[1], vals[2]
    qvec = np.array(vals[5:9])
    tvec = np.array(vals[9:12])

    width, height = 2048, 1088
    R = np.transpose(qvec2rotmat(qvec))
    T = tvec
    FovX = focal2fov(focal_length, width)
    FovY = focal2fov(focal_length, height)
    cxr = cu / width  - 0.5
    cyr = cv / height - 0.5

    if resolution in [1, 2, 4, 8]:
        target_w = round(width  / resolution)
        target_h = round(height / resolution)
    else:
        target_w, target_h = width, height

    n_load = duration if max_frames is None else min(max_frames, duration)
    cameras = []
    for j in tqdm(range(n_load), desc=f"Loading cam{test_idx:02d} frames"):
        abs_frame = frame_offset + j
        img_path = os.path.join(input_path, f"{scene_name}_undist_{abs_frame:05d}_{test_idx:02d}.png")
        if not os.path.exists(img_path):
            continue

        pil_img = Image.open(img_path)
        img_tensor = PILtoTorch(pil_img, (target_w, target_h))[:3]

        cam = Camera(
            colmap_id  = test_idx,
            R          = R,
            T          = T,
            FoVx       = FovX,
            FoVy       = FovY,
            image      = img_tensor,
            gt_alpha_mask = None,
            image_name = f"cam{test_idx:02d}",
            uid        = j,
            data_device = "cpu",
            near       = 0.01,
            far        = 100.0,
            timestamp  = j / duration,
            rayo       = None,
            rayd       = None,      # lite renderer never reads rays; full-res × 300+ frames of rays OOMs GPU/RAM
            cxr        = cxr,
            cyr        = cyr,
        )
        cameras.append(cam)

    return cameras


def _run_analysis(
    model_path, test_cams, duration,
    gaussians, static_gs, render_target,
    render_fn, pipe, background, black_bg,
    rbfbasefunction, GRsetting, GRzer,
    n_dyn,
):
    ""
    static_dir  = model_path / "images" / "static"
    dynamic_dir = model_path / "images" / "dynamic"
    analysis_dir = model_path / "analysis"
    static_dir.mkdir(parents=True, exist_ok=True)
    dynamic_dir.mkdir(parents=True, exist_ok=True)
    analysis_dir.mkdir(parents=True, exist_ok=True)

    white_bg = torch.ones(3, dtype=torch.float32, device="cuda")

    
    BLOCK = 16
    _cap = {}
    _orig = _fwd_C.rasterize_gaussians

    def _tile_hook(*args):
        result = _orig(*args)
        if "done" not in _cap:
            num_rendered = int(result[0])
            H_ = int(args[16]); W_ = int(args[17])
            n_px = H_ * W_
            def al(n, a=128): return (n + a - 1) // a * a

            img_raw = result[5].clone().cpu().numpy().tobytes()
            n_tx_ = (W_ + BLOCK - 1) // BLOCK
            n_ty_ = (H_ + BLOCK - 1) // BLOCK
            n_t   = n_tx_ * n_ty_
            ranges_off = al(n_px * 4) + al(n_px * 4)
            ranges_arr = np.frombuffer(img_raw, dtype=np.uint32,
                                       count=n_t * 2, offset=ranges_off
                                       ).reshape(n_t, 2).copy()

            bin_raw = result[4].clone().cpu().numpy().tobytes()
            pl = np.frombuffer(bin_raw, dtype=np.uint32,
                               count=num_rendered, offset=0).copy()

            _cap["ranges"]       = ranges_arr
            _cap["point_list"]   = pl
            _cap["n_tx"]         = n_tx_
            _cap["n_ty"]         = n_ty_
            _cap["H"]            = H_
            _cap["W"]            = W_
            _cap["num_rendered"] = num_rendered
            _cap["done"]         = True
        return result

    _fwd_C.rasterize_gaussians = _tile_hook
    with torch.no_grad():
        render_fn(test_cams[0], render_target, pipe, background,
                  override_color=None, basicfunction=rbfbasefunction,
                  GRsetting=GRsetting, GRzer=GRzer)
    _fwd_C.rasterize_gaussians = _orig

    
    ranges     = _cap["ranges"]
    point_list = _cap["point_list"]
    n_tx = _cap["n_tx"]; n_ty = _cap["n_ty"]
    n_tiles = n_tx * n_ty
    H_img = _cap["H"]; W_img = _cap["W"]

    dyn_count = np.zeros(n_tiles, dtype=np.int32)
    for t in range(n_tiles):
        lo, hi = int(ranges[t, 0]), int(ranges[t, 1])
        if lo < hi:
            dyn_count[t] = int(np.sum(point_list[lo:hi] < n_dyn))

    dyn_grid = dyn_count.reshape(n_ty, n_tx)

    n_with_dyn = int((dyn_count > 0).sum())
    print(f"\n[analysis] dynamic Gaussians per tile:")
    print(f"  tiles                  : {n_tiles:,} ({n_ty}×{n_tx})")
    print(f"  tiles with dynamic     : {n_with_dyn:,} ({100*n_with_dyn/n_tiles:.1f}%)")
    print(f"  static-only tile       : {n_tiles - n_with_dyn:,} ({100*(n_tiles-n_with_dyn)/n_tiles:.1f}%)")
    print(f"  dynamic per tile       : min={dyn_count.min()}, "
          f"mean={dyn_count.mean():.1f}, max={dyn_count.max()}")

    
    
    
    dyn_render = render_fn(
        test_cams[0], gaussians, pipe, black_bg,
        override_color=None, basicfunction=rbfbasefunction,
        GRsetting=GRsetting, GRzer=GRzer,
    )["render"].clamp(0, 1)   # (3, H, W)

    # luminance = 0.2126R + 0.7152G + 0.0722B
    lum = (0.2126 * dyn_render[0] + 0.7152 * dyn_render[1]
           + 0.0722 * dyn_render[2]).detach().cpu().numpy()  # (H, W)

    
    dyn_lum_tile = np.zeros(n_tiles, dtype=np.float32)
    for ty in range(n_ty):
        for tx in range(n_tx):
            y0, y1 = ty * BLOCK, min((ty + 1) * BLOCK, H_img)
            x0, x1 = tx * BLOCK, min((tx + 1) * BLOCK, W_img)
            dyn_lum_tile[ty * n_tx + tx] = float(lum[y0:y1, x0:x1].mean())

    dyn_lum_grid = dyn_lum_tile.reshape(n_ty, n_tx)

    nonzero_lum = dyn_lum_tile[dyn_lum_tile > 0]
    print(f"\n[analysis] dynamic contribution per tile (luminance of the dynamic-only render):")
    print(f"  mean over all tiles    : {dyn_lum_tile.mean():.4f}")
    print(f"  mean over nonzero tiles: {nonzero_lum.mean():.4f}" if len(nonzero_lum) else "  no nonzero tile")
    print(f"  median                 : {np.median(dyn_lum_tile):.4f}")
    print(f"  max                    : {dyn_lum_tile.max():.4f}")
    for thr in [0.001, 0.005, 0.01, 0.05, 0.1]:
        n = int((dyn_lum_tile < thr).sum())
        print(f"  luminance < {thr:.3f}      : {n:>5,} tiles ({100*n/n_tiles:.1f}%)")

    
    tile_json = {
        "meta": {
            "n_dynamic":  int(n_dyn),
            "n_static":   int(static_gs.n),
            "image_H":    H_img, "image_W": W_img,
            "n_tiles_y":  n_ty,  "n_tiles_x": n_tx,
            "block_size": BLOCK,
            "luminance_note": "mean luminance of dynamic-only render (black bg) per tile",
        },
        "stats_count": {
            "tiles_total":        n_tiles,
            "tiles_with_dynamic": int(n_with_dyn),
            "tiles_static_only":  int(n_tiles - n_with_dyn),
            "dyn_count_min":  int(dyn_count.min()),
            "dyn_count_mean": round(float(dyn_count.mean()), 3),
            "dyn_count_max":  int(dyn_count.max()),
        },
        "stats_luminance": {
            "mean_all":    round(float(dyn_lum_tile.mean()), 6),
            "mean_nonzero": round(float(nonzero_lum.mean()), 6) if len(nonzero_lum) else 0,
            "median":      round(float(np.median(dyn_lum_tile)), 6),
            "max":         round(float(dyn_lum_tile.max()), 6),
        },
        "tile_dyn_count":     dyn_grid.tolist(),
        "tile_dyn_luminance": [[round(float(v), 6) for v in row]
                               for row in dyn_lum_grid],
    }
    json_path = analysis_dir / "tile_dynamic_count.json"
    with open(json_path, "w") as f:
        json.dump(tile_json, f)
    print(f"[analysis] saved → {json_path}")

    
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    from matplotlib.patches import Patch

    def _to_px(grid):
        px = np.repeat(np.repeat(grid, BLOCK, axis=0), BLOCK, axis=1)
        return px[:H_img, :W_img]

    fig, axes = plt.subplots(2, 2, figsize=(18, 12))

    
    im00 = axes[0, 0].imshow(_to_px(dyn_grid), cmap="hot", interpolation="nearest")
    axes[0, 0].set_title(f"Dynamic Gaussian count per tile\n"
                         f"(n_dynamic={n_dyn:,}, max={dyn_count.max()})", fontsize=11)
    axes[0, 0].axis("off")
    plt.colorbar(im00, ax=axes[0, 0], fraction=0.046, pad=0.04)

    
    cmap_bin = mcolors.ListedColormap(["#1a1a2e", "#e94560"])
    im01 = axes[0, 1].imshow(_to_px((dyn_grid > 0).astype(np.uint8)),
                              cmap=cmap_bin, vmin=0, vmax=1, interpolation="nearest")
    axes[0, 1].set_title(f"Tiles with dynamic Gaussians\n"
                         f"(red={n_with_dyn:,}/{n_tiles:,},  {100*n_with_dyn/n_tiles:.1f}%)", fontsize=11)
    axes[0, 1].axis("off")
    legend = [Patch(color="#e94560", label="with dynamic"),
              Patch(color="#1a1a2e", label="static-only")]
    axes[0, 1].legend(handles=legend, loc="lower right", fontsize=9)

    
    im10 = axes[1, 0].imshow(_to_px(dyn_lum_grid), cmap="viridis",
                              vmin=0, vmax=dyn_lum_tile.max(), interpolation="nearest")
    axes[1, 0].set_title(f"Dynamic contribution per tile (mean luminance)\n"
                         f"dynamic-only render, black bg  "
                         f"(mean={dyn_lum_tile.mean():.4f}, max={dyn_lum_tile.max():.4f})", fontsize=11)
    axes[1, 0].axis("off")
    plt.colorbar(im10, ax=axes[1, 0], fraction=0.046, pad=0.04)

    
    thresholds = [0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.3]
    skippable_pct = [100 * (dyn_lum_tile < thr).mean() for thr in thresholds]
    axes[1, 1].bar([str(t) for t in thresholds], skippable_pct, color="#4a90d9", edgecolor="white")
    axes[1, 1].set_xlabel("Luminance threshold", fontsize=10)
    axes[1, 1].set_ylabel("Skippable tiles (%)", fontsize=10)
    axes[1, 1].set_title("Tiles skippable if dynamic luminance < threshold\n"
                         "(by the actual dynamic contribution)", fontsize=11)
    axes[1, 1].set_ylim(0, 100)
    for i, v in enumerate(skippable_pct):
        axes[1, 1].text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9)

    plt.tight_layout()
    heatmap_path = analysis_dir / "tile_dynamic_heatmap.png"
    plt.savefig(str(heatmap_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[analysis] saved → {heatmap_path}")

    
    
    _png_executor = ThreadPoolExecutor(max_workers=4)

    print(f"[analysis] rendering {len(test_cams)} frames (static + dynamic)...")
    with torch.no_grad():
        for frame_idx, cam in enumerate(tqdm(test_cams, desc="Analysis render")):
            t     = round(cam.timestamp * duration)
            fname = f"frame_{t:04d}.png"

            
            static_rgb = render_fn(
                cam, static_gs, pipe, background,
                override_color=None, basicfunction=rbfbasefunction,
                GRsetting=GRsetting, GRzer=GRzer,
            )["render"].clamp(0, 1)

            
            if frame_idx == 0:
                dynamic_rgb = dyn_render
            else:
                dynamic_rgb = render_fn(
                    cam, gaussians, pipe, black_bg,
                    override_color=None, basicfunction=rbfbasefunction,
                    GRsetting=GRsetting, GRzer=GRzer,
                )["render"].clamp(0, 1)

            _png_executor.submit(_save_tensor_image,
                                 static_rgb.cpu(),  str(static_dir  / fname))
            _png_executor.submit(_save_tensor_image,
                                 dynamic_rgb.cpu(), str(dynamic_dir / fname))

    _png_executor.shutdown(wait=True)
    print(f"[analysis] static  → {static_dir}")
    print(f"[analysis] dynamic → {dynamic_dir}")
    print(f"[analysis] done.")


_SUBMODEL_TENSORS = ["_xyz", "_features_dc", "_opacity", "_scaling", "_rotation", "_trbf_center",
                     "_trbf_scale", "_motion", "_omega", "computedtrbfscale", "computedopacity",
                     "computedscales"]


def _build_cull_models(gaussians, duration: int, k: int, eps: float = 1.0 / 255.0) -> list:
    """One sub-model per block of k frames holding only the dynamic Gaussians that can
    contribute in that block: opacity * exp(-((t - center)/scale)^2) >= eps for some frame t
    of the block. The rasterizer discards alpha < 1/255, so the dropped ones are exactly the
    ones that would have been skipped per pixel anyway.
    """
    import copy
    names = list(_SUBMODEL_TENSORS)
    if gaussians._features_rest.numel() > 0:
        names += ["_features_rest", "_features_dc_sh"]
    center = gaussians._trbf_center.detach().squeeze(1)
    scale  = gaussians.computedtrbfscale.detach().squeeze(1)
    opac   = gaussians.computedopacity.detach().squeeze(1)
    models = []
    for start in range(0, duration, k):
        keep = torch.zeros_like(opac, dtype=torch.bool)
        for t in range(start, min(start + k, duration)):
            keep |= opac * torch.exp(-((t / duration - center) / scale) ** 2) >= eps
        idx = torch.nonzero(keep).squeeze(1)
        m = copy.copy(gaussians)
        for name in names:
            setattr(m, name, getattr(gaussians, name).detach()[idx].contiguous())
        models.append(m)
    return models


def _build_box_models(gaussians, duration: int, p: int) -> list:
    """Split a dynamic_window=box model into one sub-model per temporal segment.

    The segment of a Gaussian is read off its trbf_center (frozen at the segment
    midpoint during training). trbf_scale is set huge so the CUDA kernel's temporal
    falloff evaluates to 1, i.e. constant opacity inside the window.
    """
    import copy
    nseg = max(1, duration // p)
    frame = gaussians._trbf_center.detach().squeeze(1) * duration
    seg = torch.clamp(torch.floor((frame + 0.5) / p), 0, nseg - 1).long()
    names = ["_xyz", "_features_dc", "_opacity", "_scaling", "_rotation", "_trbf_center",
             "_trbf_scale", "_motion", "_omega", "computedtrbfscale", "computedopacity",
             "computedscales"]
    if gaussians._features_rest.numel() > 0:
        names += ["_features_rest", "_features_dc_sh"]
    models = []
    for k in range(nseg):
        idx = torch.nonzero(seg == k).squeeze(1)
        m = copy.copy(gaussians)
        for name in names:
            setattr(m, name, getattr(gaussians, name).detach()[idx].contiguous())
        models.append(m)
    return models



# RENDER_DEPTH_SCR=1 → per-pixel depth-centre test on top of SCR (render only).
# Depth centre = alpha-weighted mean camera-space depth, obtained by rendering [z, 1, 0] as colour on a black background.
def _static_like(pc, cam):
    # per-Gaussian 'static-like' weight for dynamic Gaussians: long-lived (temporal sigma > L) and nearly still over its lifetime (displacement / depth < D)
    D, L = [float(x) for x in os.environ["DEPTH_SCR_MOVEONLY"].split(",")]
    c = pc.get_trbfcenter; sig = torch.exp(pc.get_trbfscale); m = pc._motion
    def pos(t):
        tp = t - c
        return pc.get_xyz + m[:, 0:3] * tp + m[:, 3:6] * tp * tp + m[:, 6:9] * tp * tp * tp
    t0 = (c - sig).clamp(0, 1); t1 = (c + sig).clamp(0, 1)
    disp = (pos(t1) - pos(t0)).norm(dim=1, keepdim=True)
    z = (torch.cat([pc.get_xyz, torch.ones_like(c)], 1) @ cam.world_view_transform)[:, 2:3].abs().clamp_min(1e-3)
    return ((disp / z < D) & (sig > L)).float()

def _depth_center(render_fn, cam, pc, pipe, GRsetting, GRzer, rbf, dynamic, val=None):
    xyz = pc.get_xyz
    if dynamic:
        tp = cam.timestamp - pc.get_trbfcenter
        m = pc._motion
        xyz = xyz + m[:, 0:3] * tp + m[:, 3:6] * tp * tp + m[:, 6:9] * tp * tp * tp
    W = cam.world_view_transform
    z = (torch.cat([xyz, torch.ones_like(xyz[:, :1])], 1) @ W)[:, 2:3]
    feats = torch.cat([z if val is None else val, torch.ones_like(z), torch.zeros_like(z)], 1).contiguous()
    pc.get_features = lambda *a, **k: feats
    try:
        out = render_fn(cam, pc, pipe, torch.zeros(3, device="cuda"), override_color=None,
                        basicfunction=rbf, GRsetting=GRsetting, GRzer=GRzer)["render"]
    finally:
        del pc.get_features
    acc = out[1]
    return out[0] / acc.clamp_min(1e-6), acc


def _training_times(model_path, model_config):
    """Training times in seconds (snapshot, keyframe, dynamic, total) from model_config.json."""
    tt = model_config.get("training_time") or {}
    out = {"snapshot_training_time_s":  tt.get("snapshot_training_s"),
           "keyframe_training_time_s":  tt.get("keyframe_training_s"),
           "dynamic_training_time_s":   tt.get("dynamic_training_s")}
    out["total_training_time_s"] = round(sum(v for v in out.values() if v is not None), 1)
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model directory (e.g. outputs/.../coffee_martini)')
    parser.add_argument('--no_eval', action='store_true',
                        help='Skip metrics and PNG saving (render-only, for FPS profiling)')
    parser.add_argument('--fast_eval', action='store_true',
                        help='Compute PSNR and FPS only (skip SSIM, LPIPS, PNG saving)')
    parser.add_argument('--save_png', action='store_true',
                        help='With --fast_eval: still save render/GT PNGs (region analysis without SSIM/LPIPS)')
    parser.add_argument('--fast_luminance_threshold', type=float, default=None,
                        help='Override fast_luminance_threshold from config (used with render_mode=fast)')
    parser.add_argument('--temporal_cull', type=int, default=None, metavar='K',
                        help='RBF dynamic Gaussians only: per block of K frames, rasterize only the '
                             'Gaussians whose opacity x temporal weight can reach 1/255 somewhere in the '
                             'block (the rasterizer skips anything below that, so the image is unchanged)')
    parser.add_argument('--temporal_cull_eps', type=float, default=1.0 / 255.0,
                        help='--temporal_cull threshold on opacity x temporal weight. The default 1/255 is '
                             'the rasterizer\'s own cutoff (image unchanged); larger values drop more and are lossy')
    parser.add_argument('--static_cache_1pass', action=argparse.BooleanOptionalAction, default=None,
                        help='static_caching: render dynamic once with the cached static image as the '
                             'per-pixel background (forward_lite_bgimg) instead of twice (black/white bg)')
    parser.add_argument('--render_mode', type=str, default=None,
                        choices=["fine", "fast", "fast2", "filter", "static_caching", "caching_filtering", "analysis"],
                        help='Override render_mode from model_config / dynerf.json')
    parser.add_argument('--check_frame', type=int, default=None, metavar='N',
                        help='Render and evaluate only the first N frames (0 ~ N-1)')
    args = parser.parse_args()

    model_path   = Path(args.model_path)
    no_eval      = args.no_eval
    fast_eval    = args.fast_eval
    save_png     = args.save_png
    check_frame  = args.check_frame   # int or None

    # ── Load saved config ──────────────────────────────────────────────────────
    with open(model_path / "model_config.json") as f:
        model_config = json.load(f)

    input_type  = model_config["run_args"]["input_type"]
    input_path  = model_config["run_args"]["input_path"]
    _oa = model_config.get("optimization_args", {})   # layout of older runs
    _it = model_config.get("iterations", {})
    tidx        = model_config.get("depthsplat_args", {}).get("tidx", 0)
    stablizer_iter = _it.get("snapshot", _oa.get("snapshot_iter", _oa.get("stabilizer_iter", _oa.get("stablizer_iter"))))
    dynamic_iter   = _it.get("dynamic", _oa.get("dynamic_iter"))
    total_iter     = stablizer_iter + dynamic_iter

    config    = load_config(input_type)
    if os.environ.get("CFG_OVERRIDE"):   
        import json as _json; config.update(_json.loads(os.environ["CFG_OVERRIDE"]))
    test_idx  = config["test_idx"]
    duration  = model_config.get("frames", {}).get("duration") or _oa.get("duration") or config.get("duration", 300)
    # dynamic_start: the model covers frames [dynamic_start, dynamic_start + duration); PNGs use the global frame index
    frame_start = int(_oa.get("dynamic_start") or 0)
    sh_degree = _oa.get("SH_degree", config["SH_degree"])
    dynamic_refiner_type = _oa.get("dynamic_refiner_type") or config.get("dynamic_refiner_type", "stg_lite")
    # render_args: prefer model_config.json (saved at train time) over live dynerf.json
    _render_args      = model_config.get("render_args", {})
    render_resolution = model_config.get("resolution", {}).get("render_downscale", _render_args.get("render_resolution", config.get("render_resolution", -1)))
    render_mode       = args.render_mode or _render_args.get("render_mode", config.get("render_mode", "fine"))
    render_opacity_acc= _render_args.get("render_opacity_acc", config.get("render_opacity_acc", 0.9999))
    T_threshold = 1.0 - render_opacity_acc if render_mode == "fast" else 0.0001
    point_per_pixel   = os.environ.get("RENDER_POINT_PER_PIXEL", "") not in ("", "0")   # diagnostic, writes analysis/profile.json

    # ── Variant settings ───────────────────────────────────────────────────────
    _LITE_TYPES = {"stg_lite", "ours1"}
    variant     = "lite" if dynamic_refiner_type in _LITE_TYPES else "full"
    model_name  = "ours_lite"       if variant == "lite" else "ours_full"
    rgbfunction = "rgbv1"           if variant == "lite" else "sandwich"
    rdpip       = "test_ours_lite"  if variant == "lite" else "test_ours_full"

    # ── PLY paths ──────────────────────────────────────────────────────────────
    ply_dir     = model_path / "point_cloud" / "final"
    if not ply_dir.exists():   # models saved by earlier versions
        ply_dir = model_path / "point_cloud" / f"iteration_{total_iter}"
    dynamic_ply = ply_dir / "dynamic_point_cloud.ply"
    static_ply  = ply_dir / "static_point_cloud.ply"

    if not dynamic_ply.exists():
        raise FileNotFoundError(f"dynamic_point_cloud.ply not found: {dynamic_ply}")
    if not static_ply.exists():
        raise FileNotFoundError(f"static_point_cloud.ply not found: {static_ply}")

    # ── Render pipeline ────────────────────────────────────────────────────────
    render_fn, GRsetting, GRzer = getrenderpip(rdpip)
    # default: what the model was trained with (model_config.json), else the live config
    static_1pass = args.static_cache_1pass
    if static_1pass is None:
        static_1pass = _oa.get("static_cache_1pass", True)   # DSD-GS renders the dynamic Gaussians in one pass over the cache
    static_1pass = bool(static_1pass)
    if static_1pass and rdpip != "test_ours_lite":
        print("[render] static_cache_1pass: only implemented for the lite renderer → 2-pass")
        static_1pass = False
    if static_1pass:
        from forward_lite_bgimg import GaussianRasterizationSettings as GRsetting_1p
        from forward_lite_bgimg import GaussianRasterizer as GRzer_1p
        _quiet("[render] static_cache_1pass: dynamic rendered once over the cached static image")
    rbfbasefunction = trbfunction

    # ── Load dynamic GaussianModel from PLY ───────────────────────────────────
    GaussianModel = getmodel(model_name)
    gaussians = GaussianModel(sh_degree, rgbfunction)
    gaussians.load_ply(str(dynamic_ply))
    if gaussians.rgbdecoder is not None:
        gaussians.rgbdecoder.cuda()
    # ours1: opacity is static → make trbfscale huge so CUDA kernel gives trbfoutput ≈ 1
    if dynamic_refiner_type == "ours1":
        gaussians.static_opacity = True
        gaussians.computedtrbfscale = torch.full_like(gaussians.computedtrbfscale, 1e6)
    print(f"[render] Loaded dynamic Gaussians: {gaussians._xyz.shape[0]} pts")
    # dynamic_window=box: copy k of every dynamic Gaussian exists only in its own frame
    # window with constant opacity → one sub-model per segment, picked per frame below.
    _box_models = None
    _box_p = _oa.get("dynamic_copy")
    if _oa.get("dynamic_window") == "box" and _box_p:
        gaussians.computedtrbfscale = torch.full_like(gaussians.computedtrbfscale, 1e6)
        _box_models = _build_box_models(gaussians, duration, int(_box_p))
        print(f"[render] dynamic_window=box: {len(_box_models)} segments of {_box_p} frames, "
              f"{[m._xyz.shape[0] for m in _box_models]} pts each")
    elif args.temporal_cull and dynamic_refiner_type != "ours1":
        _box_p = int(args.temporal_cull)
        _box_models = _build_cull_models(gaussians, duration, _box_p, eps=args.temporal_cull_eps)
        _n = [m._xyz.shape[0] for m in _box_models]
        _quiet(f"[render] temporal_cull: {len(_box_models)} blocks of {_box_p} frames, "
              f"active dynamic per block mean={sum(_n)/len(_n):.0f} max={max(_n)} "
              f"(of {gaussians._xyz.shape[0]})")

    # ── Load static Gaussians ─────────────────────────────────────────────────
    static_gs = StaticGaussians(str(static_ply), sh_degree=sh_degree)
    print(f"[render] Loaded static Gaussians:  {static_gs.n} pts")

    # ── Load test cameras ──────────────────────────────────────────────────────
    if input_type == "hypernerf":
        test_cams = _load_test_cameras_hypernerf(
            input_path, duration, render_resolution, max_frames=check_frame)
        cam_label = "HyperNeRF val"
    elif input_type == "technicolor":
        scene_name   = Path(input_path).name
        # The run's own start frame: full-sequence runs use --frame_offset (e.g. Fabien 1), not the
        # 50-frame benchmark offset in config/technicolor.json. The trainer stores it as images='<offset>' in cfg_args.
        frame_offset = model_config.get("technicolor_frame_offset")
        if frame_offset is None and (model_path / "cfg_args").exists():
            import re as _re
            _m = _re.search(r"images='(\d+)'", (model_path / "cfg_args").read_text())
            frame_offset = int(_m.group(1)) if _m else None
        if frame_offset is None:
            frame_offset = config.get("frame_offsets", {}).get(scene_name)
        print(f"[render] technicolor frame_offset = {frame_offset}")
        if frame_offset is None:
            raise ValueError(f"No frame_offset found for scene '{scene_name}' in "
                             f"config/technicolor.json's 'frame_offsets'.")
        test_cams = _load_test_cameras_technicolor(
            input_path, frame_offset, test_idx, duration, render_resolution, max_frames=check_frame)
        cam_label = f"cam{test_idx:02d}"
    else:
        test_cam_name = f"cam{test_idx:02d}"
        colmap0_path  = str(Path(input_path) / f"colmap_{tidx}")
        test_cams     = _load_test_cameras(colmap0_path, test_cam_name, duration, render_resolution,
                                           max_frames=check_frame, frame_start=frame_start)
        cam_label = test_cam_name
    for cam in test_cams:
        cam.T_threshold = T_threshold

    if not test_cams:
        raise RuntimeError(f"No frames loaded for '{cam_label}'")
    if check_frame is not None:
        print(f"[render] Test camera: {cam_label}  ({len(test_cams)} frames, --check_frame {check_frame})")
    else:
        print(f"[render] Test camera: {cam_label}  ({len(test_cams)} frames)")

    
    _ref = test_cams[0].world_view_transform
    _cameras_fixed = all(
        torch.allclose(_ref, cam.world_view_transform, atol=1e-6)
        for cam in test_cams[1:]
    )
    _quiet(f"[render] cameras fixed: {_cameras_fixed}")
    if render_mode in ("fast", "fast2") and not _cameras_fixed:
        print(f"[render] WARNING: cameras not fixed → {render_mode} mode is not available, using fine")
        render_mode = "fine"

    # ── Pipeline params & background ──────────────────────────────────────────
    pipe = Namespace(
        convert_SHs_python   = False,
        compute_cov3D_python = False,
        debug                = False,
    )
    bg_color   = [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    # ── Output dirs ────────────────────────────────────────────────────────────
    gt_dir      = model_path / "images" / "gt"
    renders_dir = model_path / "images" / "renders"
    gt_dir.mkdir(parents=True, exist_ok=True)
    renders_dir.mkdir(parents=True, exist_ok=True)

    _quiet(f"[render] render_mode: {render_mode}")

    # ── Render + metric collection loop ───────────────────────────────────────
    render_target = CombinedGaussians(gaussians, static_gs)

    # ── Visibility check (first frame, camera-fixed → same for all 300 frames) ─
    with torch.no_grad():
        _vis_pkg = render_fn(test_cams[0], render_target, pipe, background,
                             override_color=None, basicfunction=rbfbasefunction,
                             GRsetting=GRsetting, GRzer=GRzer)
        _vis = _vis_pkg["visibility_filter"]          # (N_total,) bool
        n_dyn   = gaussians._xyz.shape[0]
        n_stat  = static_gs.n
        n_total = n_dyn + n_stat
        vis_dyn  = _vis[:n_dyn].sum().item()
        vis_stat = _vis[n_dyn:].sum().item()
        _quiet(f"[render] visibility (frame 0):")
        _quiet(f"[render]   dynamic : {vis_dyn:>7d} / {n_dyn:>7d}  ({100*vis_dyn/n_dyn:.1f}%)")
        _quiet(f"[render]   static  : {vis_stat:>7d} / {n_stat:>7d}  "
              f"({100*vis_stat/n_stat:.1f}%)" if n_stat > 0 else
              f"[render]   static  :       0 /       0  (n/a)")
        _quiet(f"[render]   total   : {vis_dyn+vis_stat:>7d} / {n_total:>7d}  "
              f"({100*(vis_dyn+vis_stat)/n_total:.1f}%)" if n_total > 0 else
              f"[render]   total   :       0 /       0  (n/a)")

    # ── filter: rebuild CombinedGaussians with only visible static Gaussians ──
    if render_mode == "filter":
        static_vis_mask = _vis[n_dyn:]                # (N_stat,) bool
        filtered_static = static_gs.filter(static_vis_mask)
        render_target = CombinedGaussians(gaussians, filtered_static)
        print(f"[render] filter: static {n_stat} → {filtered_static.n} "
              f"({100*filtered_static.n/n_stat:.1f}% kept), "
              f"total {n_total} → {n_dyn + filtered_static.n}")

    # ── static_caching / caching_filtering: pre-render static Gaussians once ──
    # Camera extrinsics are identical for all 300 frames → static render is constant.
    # Per frame: rasterize dynamic only (2× black/white bg), alpha-composite.
    # caching_filtering additionally pre-filters invisible static Gaussians first.
    static_rgb_cached = None
    _dscr = {"Ds": None, "As": None, "frac": []}
    white_bg = torch.ones(3, dtype=torch.float32, device="cuda")
    black_bg = torch.zeros(3, dtype=torch.float32, device="cuda")

    if render_mode == "static_caching":
        if input_type != "hypernerf":
            static_gs._view_cam_center = test_cams[0].camera_center
            with torch.no_grad():
                static_rgb_cached = render_fn(
                    test_cams[0], static_gs, pipe, background,
                    override_color=None, basicfunction=rbfbasefunction,
                    GRsetting=GRsetting, GRzer=GRzer,
                )["render"].clamp(0, 1)
            if os.environ.get("RENDER_SAVE_STATIC"):   # diag: save the cached static image of the test view
                import torchvision; torchvision.utils.save_image(static_rgb_cached, os.environ["RENDER_SAVE_STATIC"])
            _quiet(f"[render] static_caching: pre-rendered static ({static_gs.n} pts), "
                  f"per-frame only dynamic ({gaussians._xyz.shape[0]} pts × 2)")
        else:
            # HyperNeRF: cameras move per frame → render static per-frame
            print(f"[render] static_caching: HyperNeRF cameras move → static rendered per-frame")
        
        if os.environ.get("RENDER_STATIC_PERFRAME"):
            static_gs._view_cam_center = test_cams[0].camera_center
            static_rgb_cached = None
            print("[render] RENDER_STATIC_PERFRAME: static rendered every frame (no SCR cache), dynamic composited once over it")

    elif render_mode == "caching_filtering":
        # Filter invisible static Gaussians, then pre-render the reduced set once
        static_vis_mask = _vis[n_dyn:]
        filtered_static = static_gs.filter(static_vis_mask)
        filtered_static._view_cam_center = test_cams[0].camera_center
        print(f"[render] caching_filtering: static {static_gs.n} → {filtered_static.n} "
              f"({100*filtered_static.n/static_gs.n:.1f}% kept)")
        with torch.no_grad():
            static_rgb_cached = render_fn(
                test_cams[0], filtered_static, pipe, background,
                override_color=None, basicfunction=rbfbasefunction,
                GRsetting=GRsetting, GRzer=GRzer,
            )["render"].clamp(0, 1)
        print(f"[render] caching_filtering: pre-rendered filtered static, "
              f"per-frame only dynamic ({gaussians._xyz.shape[0]} pts × 2)")

    # ── point_per_pixel profiling (frame 0 only, before FPS loop) ────────────
    avg_ppp = None
    if point_per_pixel:
        _install_imgbuf_hook()
        with torch.no_grad():
            render_fn(test_cams[0], render_target, pipe, background,
                      override_color=None, basicfunction=rbfbasefunction,
                      GRsetting=GRsetting, GRzer=GRzer)
        _remove_imgbuf_hook()

        if _imgbuf_hook_data:
            n_contrib = _imgbuf_hook_data["n_contrib"]   # uint32 array, len=H*W
            avg_ppp = float(n_contrib.mean())
            print(f"[render] point_per_pixel: avg={avg_ppp:.2f}  "
                  f"(frame 0, {_imgbuf_hook_data['H']}×{_imgbuf_hook_data['W']})")

            analysis_dir = model_path / "analysis"
            analysis_dir.mkdir(parents=True, exist_ok=True)
            profile_path = analysis_dir / "profile.json"
            profile = {}
            if profile_path.exists():
                with open(profile_path) as f:
                    profile = json.load(f)
            profile["point_per_pixel"] = {
                "avg":    round(avg_ppp, 4),
                "frame":  0,
                "image_HW": [_imgbuf_hook_data["H"], _imgbuf_hook_data["W"]],
            }
            with open(profile_path, "w") as f:
                json.dump(profile, f, indent=2)
            print(f"[render] profile saved → {profile_path}")
        else:
            print("[render] point_per_pixel: hook never fired, skipping")

    # ── Pre-initialize LPIPS models once (avoid re-loading weights every frame) ─
    lpips_alex_model = None
    lpips_vgg_model  = None
    if not no_eval and not fast_eval:
        try:
            from thirdparty.gaussian_splatting.lpipsPyTorch.modules.lpips import LPIPS
            lpips_alex_model = LPIPS('alex', '0.1').cuda().eval()
            lpips_vgg_model  = LPIPS('vgg',  '0.1').cuda().eval()
        except Exception:
            # fallback: use functional API (slower, re-inits each frame)
            lpips_alex_model = None
            lpips_vgg_model  = None

    
    
    
    _fast_state = {"prev_frame": None, "skip_mask": torch.Tensor()}

    def _compute_skip_mask(dyn_render, lum_thr, n_ty, n_tx, H, W, block=16):
        lum = (0.2126 * dyn_render[0] + 0.7152 * dyn_render[1]
               + 0.0722 * dyn_render[2])
        tile_lum = torch.zeros(n_ty, n_tx, device="cuda")
        for ty in range(n_ty):
            for tx in range(n_tx):
                y0, y1 = ty * block, min((ty + 1) * block, H)
                x0, x1 = tx * block, min((tx + 1) * block, W)
                tile_lum[ty, tx] = lum[y0:y1, x0:x1].mean()
        return (tile_lum < lum_thr).flatten().contiguous()

    if render_mode in ("fast", "fast2"):
        fast_lum_thr = args.fast_luminance_threshold if args.fast_luminance_threshold is not None else _render_args.get("fast_luminance_threshold", config.get("fast_luminance_threshold", 0.02))

        
        with torch.no_grad():
            _dyn_render0 = render_fn(
                test_cams[0], gaussians, pipe, black_bg,
                override_color=None, basicfunction=rbfbasefunction,
                GRsetting=GRsetting, GRzer=GRzer,
            )["render"].clamp(0, 1)

        _H, _W = _dyn_render0.shape[1], _dyn_render0.shape[2]
        _BLOCK = 16
        _n_ty = (_H + _BLOCK - 1) // _BLOCK
        _n_tx = (_W + _BLOCK - 1) // _BLOCK
        _n_tiles = _n_ty * _n_tx

        
        if render_mode == "fast":
            _fast_state["skip_mask"] = _compute_skip_mask(
                _dyn_render0, fast_lum_thr, _n_ty, _n_tx, _H, _W, _BLOCK)
            _n_skip = _fast_state["skip_mask"].sum().item()
            print(f"[render] fast mode: lum_threshold={fast_lum_thr}, "
                  f"skip {_n_skip}/{_n_tiles} tiles ({100*_n_skip/_n_tiles:.1f}%) [fixed]")
        else:  
            _fast_state["skip_mask"] = _compute_skip_mask(
                _dyn_render0, fast_lum_thr, _n_ty, _n_tx, _H, _W, _BLOCK)
            print(f"[render] fast2 mode: lum_threshold={fast_lum_thr}, "
                  f"skip mask recomputed every frame")

        def _fast_rasterize_gaussians(*args):
            prev = _fast_state["prev_frame"]
            mask = _fast_state["skip_mask"]
            result = _fwd_C_fast.rasterize_gaussians(
                *args,
                skip_tile_mask=mask if prev is not None else torch.Tensor(),
                prev_frame=prev if prev is not None else torch.Tensor(),
            )
            _fast_state["prev_frame"] = result[1].detach().clone()
            return result

        _fwd_C.rasterize_gaussians = _fast_rasterize_gaussians
        print(f"[render] {render_mode} mode: using forward_fast rasterizer")

    
    if render_mode == "analysis":
        _run_analysis(
            model_path, test_cams, duration,
            gaussians, static_gs, render_target,
            render_fn, pipe, background, black_bg,
            rbfbasefunction, GRsetting, GRzer,
            n_dyn,
        )
        return

    _box_targets = None
    if _box_models is not None:
        _box_targets = [CombinedGaussians(m, render_target._stat) for m in _box_models]

    render_times = []
    ssims, psnrs, lpipss_alex, lpipss_vgg, fnames = [], [], [], [], []
    # rendered/gt pairs collected during loop, heavy metrics computed after
    _deferred_pairs: list[tuple] = []  # (rendered_cpu, gt_cpu, fname)
    _png_executor = ThreadPoolExecutor(max_workers=8)  

    _prof_render  = []
    _prof_gt_load = []

    # ── render_fn sub-phase profiling ─────────────────────────────────────────
    _PROF_N = 100  # profile first N frames
    _sub = {k: [] for k in ["zeros_like", "raster_setup", "tforpoly", "rotation", "features",
                             "prop_gather", "rasterizer"]}
    # static_caching sub-phases
    _sc_sub = {"dyn_black": [], "dyn_white": [], "composite": []}

    def _sync_t():
        torch.cuda.synchronize()
        return time.perf_counter()

    def _render_fn_profiled(cam, pc, bg):
        """Replicate test_ours_lite logic with per-step timing."""
        t0 = _sync_t()
        screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype,
                                               requires_grad=False, device="cuda")
        t1 = _sync_t(); _sub["zeros_like"].append(t1 - t0)

        tanfovx = math.tan(cam.FoVx * 0.5)
        tanfovy = math.tan(cam.FoVy * 0.5)
        raster_settings = GRsetting(
            image_height=int(cam.image_height), image_width=int(cam.image_width),
            tanfovx=tanfovx, tanfovy=tanfovy, bg=bg,
            scale_modifier=1.0,
            viewmatrix=cam.world_view_transform, projmatrix=cam.full_proj_transform,
            sh_degree=pc.active_sh_degree, campos=cam.camera_center,
            prefiltered=False, debug=False)
        rasterizer = GRzer(raster_settings=raster_settings)
        t2 = _sync_t(); _sub["raster_setup"].append(t2 - t1)

        tforpoly = cam.timestamp - pc.get_trbfcenter
        t3 = _sync_t(); _sub["tforpoly"].append(t3 - t2)

        rotations = pc.get_rotation(tforpoly)
        t4 = _sync_t(); _sub["rotation"].append(t4 - t3)

        colors_precomp = pc.get_features(tforpoly)
        t5 = _sync_t(); _sub["features"].append(t5 - t4)

        # Gather remaining properties (each triggers torch.cat in CombinedGaussians)
        trbfcenter     = pc.get_trbfcenter
        trbfscale      = pc.computedtrbfscale
        motion         = pc._motion
        means3D        = pc.get_xyz
        opacities      = pc.computedopacity
        scales         = pc.computedscales
        t6 = _sync_t(); _sub["prop_gather"].append(t6 - t5)

        rendered_image, radii = rasterizer(
            timestamp=cam.timestamp, trbfcenter=trbfcenter, trbfscale=trbfscale,
            motion=motion, means3D=means3D, means2D=screenspace_points,
            shs=None, colors_precomp=colors_precomp, opacities=opacities,
            scales=scales, rotations=rotations, cov3D_precomp=None)
        t7 = _sync_t(); _sub["rasterizer"].append(t7 - t6)

        return {"render": rendered_image, "viewspace_points": screenspace_points,
                "visibility_filter": radii > 0, "radii": radii, "duration": t7 - t0}

    
    import gc as _gc_fps; _gc_fps.collect(); _gc_fps.freeze()
    with torch.no_grad():
        for frame_idx, cam in enumerate(tqdm(test_cams, desc="Rendering")):
            t     = round(cam.timestamp * duration)
            fname = f"frame_{frame_start + t:04d}.png"
            if _box_models is not None:
                _seg = min(t // _box_p, len(_box_models) - 1)
                _g, _rt = _box_models[_seg], _box_targets[_seg]
            else:
                _g, _rt = gaussians, render_target

            # ── render_fn ─────────────────────────────────────────────────────
            
            if render_mode == "fast2":
                _fwd_C.rasterize_gaussians = _imgbuf_orig  
                with torch.no_grad():
                    _dyn_cur = render_fn(
                        cam, _g, pipe, black_bg,
                        override_color=None, basicfunction=rbfbasefunction,
                        GRsetting=GRsetting, GRzer=GRzer,
                    )["render"].clamp(0, 1)
                _fast_state["skip_mask"] = _compute_skip_mask(
                    _dyn_cur, fast_lum_thr, _n_ty, _n_tx, _H, _W, _BLOCK)
                _fwd_C.rasterize_gaussians = _fast_rasterize_gaussians  

            torch.cuda.synchronize()
            t0 = time.perf_counter()

            if render_mode in ("static_caching", "caching_filtering") and static_1pass:
                # 1 pass: the cached static image is the rasterizer's per-pixel background,
                # so the output is C + T * static directly (forward_lite_bgimg).
                t_a = _sync_t() if frame_idx < _PROF_N else None
                static_rgb = static_rgb_cached if static_rgb_cached is not None else\
                    render_fn(cam, static_gs, pipe, background,
                              override_color=None, basicfunction=rbfbasefunction,
                              GRsetting=GRsetting, GRzer=GRzer)["render"].clamp(0, 1).contiguous()
                if os.environ.get("RENDER_DEPTH_SCR_DZ"):   # single pass, depth test + composite fused in the lite CUDA kernel
                    if _dscr.get("bg5") is None:
                        _Ds, _As = _depth_center(render_fn, cam, static_gs, pipe, GRsetting, GRzer, rbfbasefunction, False)
                        from forward_lite_bgimg_dz import GaussianRasterizationSettings as _Sdz, GaussianRasterizer as _Rdz
                        _dscr["S"], _dscr["R"] = _Sdz, _Rdz
                        _gate = _As > float(os.environ.get("DEPTH_SCR_AS", "0.5"))
                        if os.environ.get("DEPTH_SCR_F0GATE"):   # no depth test where dynamic already covers the pixel at frame 0 (static there was never seen)
                            import copy as _cp
                            _c0 = _cp.copy(cam); _c0.timestamp = float(os.environ.get("DEPTH_SCR_F0T", "0.0"))
                            _D0, _A0 = _depth_center(render_fn, _c0, _g, pipe, GRsetting, GRzer, rbfbasefunction, True)
                            _cov = (_A0 > float(os.environ["DEPTH_SCR_F0GATE"])).float()
                            if os.environ.get("DEPTH_SCR_F0FRONT"):   # gate only where the frame-0 dynamic content lies IN FRONT of the static surface (static behind it was never seen); dynamic content behind a static occluder keeps the test
                                _cov = _cov * (_D0 < _Ds * (1 + float(os.environ["DEPTH_SCR_F0FRONT"]))).float()
                            _dl = int(os.environ.get("DEPTH_SCR_F0DIL", "0"))
                            if _dl > 0:
                                _cov = torch.nn.functional.max_pool2d(_cov[None, None], 2 * _dl + 1, 1, _dl)[0, 0]
                            _gate = _gate & (_cov < 0.5)
                            if os.environ.get("RENDER_SAVE_GATES"): import torchvision as _tv; _tv.utils.save_image(_cov.float()[None], os.path.join(os.environ["RENDER_SAVE_GATES"], "f0cov.png"))   # diag
                            print(f"[depth_scr] F0GATE: depth test off on {float(_cov.mean())*100:.1f}% of pixels", flush=True)
                        if os.environ.get("DEPTH_SCR_CV"):   # depth test only where the static surface is sharp (static depth std/mean < CV)
                            _zs = (torch.cat([static_gs.get_xyz, torch.ones_like(static_gs.get_xyz[:, :1])], 1) @ cam.world_view_transform)[:, 2:3]
                            _Dsq = _depth_center(render_fn, cam, static_gs, pipe, GRsetting, GRzer, rbfbasefunction, False, val=_zs * _zs)[0]
                            _cv = (_Dsq - _Ds * _Ds).clamp_min(0).sqrt() / _Ds.clamp_min(1e-6)
                            _cvt = float(os.environ["DEPTH_SCR_CV"]); _cdl = int(os.environ.get("DEPTH_SCR_CV_DIL", "0"))
                            if _cdl > 0:   # edge fix — pixels next to a sharp static surface take its (front-most) depth and keep the test
                                _mp = lambda x: torch.nn.functional.max_pool2d(x[None, None], 2 * _cdl + 1, 1, _cdl)[0, 0]
                                _sharp = _cv < _cvt
                                _edge = ~_sharp & (_mp(_sharp.float()) > 0.5)
                                _Dmin = -_mp(-torch.where(_sharp, _Ds, torch.full_like(_Ds, 1e9)))
                                _Ds = torch.where(_edge, _Dmin, _Ds)
                                _gate = _gate & (_sharp | _edge)
                                print(f"[depth_scr] CV edge dil {_cdl}: +{float(_edge.float().mean())*100:.1f}% pixels", flush=True)
                            else:
                                _gate = _gate & (_cv < _cvt)
                                if os.environ.get("RENDER_SAVE_GATES"): import torchvision as _tv; _tv.utils.save_image((_cv < _cvt).float()[None], os.path.join(os.environ["RENDER_SAVE_GATES"], "cvsharp.png"))   # diag
                            print(f"[depth_scr] CV gate: depth test kept on {float((_gate).float().mean())*100:.1f}% of pixels", flush=True)
                        if os.environ.get("DEPTH_SCR_FG"):   # only a static surface standing in front of the local static background (Ds < maxpool_k(Ds)/(1+FG)) is an occluder
                            _fk = int(round(float(os.environ.get("DEPTH_SCR_FG_K", "0.19")) * _Ds.shape[1])) // 2 * 2 + 1
                            _Db = torch.nn.functional.max_pool2d(torch.nn.functional.max_pool2d(_Ds[None, None], (1, _fk), 1, (0, _fk // 2)), (_fk, 1), 1, (_fk // 2, 0))[0, 0]   # separable = same square max, much cheaper
                            _fg = _Ds < _Db / (1 + float(os.environ["DEPTH_SCR_FG"]))
                            _gate = _gate & _fg
                            if os.environ.get("RENDER_SAVE_GATES"): import torchvision as _tv; _tv.utils.save_image(_fg.float()[None], os.path.join(os.environ["RENDER_SAVE_GATES"], "fg.png"))   # diag
                            print(f"[depth_scr] FG gate k={_fk}: foreground static on {float(_fg.float().mean())*100:.1f}%, depth test kept on {float(_gate.float().mean())*100:.1f}%", flush=True)
                        if os.environ.get("DEPTH_SCR_PGATE"):   # same persistent-coverage gate as training
                            import copy as _cp
                            _K = int(os.environ["DEPTH_SCR_PGATE"]); _pc = torch.zeros_like(_Ds)
                            for _k in range(_K):
                                _ck = _cp.copy(cam); _ck.timestamp = _k / _K
                                _pc += (_depth_center(render_fn, _ck, _g, pipe, GRsetting, GRzer, rbfbasefunction, True)[1] > float(os.environ.get("DEPTH_SCR_PGATE_THR", "0.5"))).float()
                            _pg = _pc / _K >= float(os.environ.get("DEPTH_SCR_PGATE_FRAC", "0.5"))
                            _gate = _gate & ~_pg
                            print(f"[depth_scr] PGATE: depth test off on {float(_pg.float().mean())*100:.1f}% of pixels", flush=True)
                        _thr = _Ds * (1 + float(os.environ.get("DEPTH_SCR_EPS", "0.03")))
                        if os.environ.get("RENDER_SAVE_GATES"): import torchvision as _tv; _tv.utils.save_image(_gate.float()[None], os.path.join(os.environ["RENDER_SAVE_GATES"], "gate_final.png"))   # diag
                        if os.environ.get("RENDER_SAVE_GATES"): import torchvision as _tv; _tv.utils.save_image((_As > 0.5).float()[None], os.path.join(os.environ["RENDER_SAVE_GATES"], "As.png"))   # diag
                        _inv = torch.where(_gate, 1.0 / (float(os.environ.get("DEPTH_SCR_TAU", "0.02")) * _Ds.clamp_min(1e-6)), torch.zeros_like(_Ds))
                        _dscr["bg5"] = torch.cat([static_rgb, _thr[None], _inv[None]], 0).contiguous()
                        torch.cuda.synchronize(); t0 = time.perf_counter()   # the per-camera depth cache is built once like the static cache (outside the timed loop), so it is not counted in FPS
                    result = render_fn(cam, _g, pipe, _dscr["bg5"], override_color=None, basicfunction=rbfbasefunction,
                                       GRsetting=_dscr["S"], GRzer=_dscr["R"])["render"]
                elif not os.environ.get("RENDER_DEPTH_SCR_1P"):
                    result = render_fn(cam, _g, pipe, static_rgb,
                                       override_color=None, basicfunction=rbfbasefunction,
                                       GRsetting=GRsetting_1p, GRzer=GRzer_1p)["render"]
                if os.environ.get("RENDER_DEPTH_SCR_1P"):   # single ch9 pass, same as TRAIN_DEPTH_SCR_1P
                    if _dscr.get("Ds") is None:
                        _dscr["Ds"], _dscr["As"] = _depth_center(render_fn, cam, static_gs, pipe, GRsetting, GRzer, rbfbasefunction, False)
                    _tol = getrenderpip("train_ours_lite")[0]
                    from src.trainer._stg_utils import _scr_depth_1pass
                    _pkg = _scr_depth_1pass(_tol, cam, _g, pipe, rbfbasefunction, static_rgb, _dscr["Ds"], _dscr["As"])
                    result = _pkg["render"]
                    _dscr["frac"].append(float((_pkg["_w"] > 0.5).float().mean()))
                elif os.environ.get("RENDER_DEPTH_SCR"):
                    if _dscr.get("Ds") is None:
                        _dscr["Ds"], _dscr["As"] = _depth_center(render_fn, cam, static_gs, pipe, GRsetting, GRzer, rbfbasefunction, False)
                    _Dd, _Ad = _depth_center(render_fn, cam, _g, pipe, GRsetting, GRzer, rbfbasefunction, True)
                    _eps = float(os.environ.get("DEPTH_SCR_EPS", "0.03"))
                    _gate = (_dscr["As"] > float(os.environ.get("DEPTH_SCR_AS", "0.5"))) & (_Ad > 1e-3)
                    if os.environ.get("RENDER_DEPTH_DUMP") and frame_idx % 30 == 0:   # diag: dump depth centres for analysis
                        import numpy as _np
                        os.makedirs(os.environ["RENDER_DEPTH_DUMP"], exist_ok=True)
                        _np.savez_compressed(f'{os.environ["RENDER_DEPTH_DUMP"]}/f{frame_idx:04d}.npz', Dd=_Dd.cpu().numpy(), Ad=_Ad.cpu().numpy(),
                                             Ds=_dscr["Ds"].cpu().numpy(), As=_dscr["As"].cpu().numpy(), dyn=result.cpu().numpy(), st=static_rgb.cpu().numpy())
                    if os.environ.get("DEPTH_SCR_TAU"):   # soft, same as TRAIN_DEPTH_SCR
                        _w = torch.sigmoid((_Dd - _dscr["Ds"] * (1 + _eps)) / (float(os.environ["DEPTH_SCR_TAU"]) * _dscr["Ds"].clamp_min(1e-6))) * _gate.float()
                        if os.environ.get("DEPTH_SCR_CV"):
                            if _dscr.get("cv") is None:
                                _zs = (torch.cat([static_gs.get_xyz, torch.ones_like(static_gs.get_xyz[:, :1])], 1) @ cam.world_view_transform)[:, 2:3]
                                _Dsq = _depth_center(render_fn, cam, static_gs, pipe, GRsetting, GRzer, rbfbasefunction, False, val=_zs * _zs)[0]
                                _dscr["cv"] = ((_Dsq - _dscr["Ds"] ** 2).clamp_min(0).sqrt() / _dscr["Ds"].clamp_min(1e-6)) < float(os.environ["DEPTH_SCR_CV"])
                            _w = _w * _dscr["cv"].float()
                        if os.environ.get("DEPTH_SCR_FAR"):   # band-limited test: dynamic far behind the static depth (> (1+FAR)·Ds) means the static depth is unreliable there → keep SCR
                            _w = _w * torch.sigmoid((_dscr["Ds"] * (1 + float(os.environ["DEPTH_SCR_FAR"])) - _Dd) / (float(os.environ["DEPTH_SCR_TAU"]) * _dscr["Ds"].clamp_min(1e-6)))
                        if os.environ.get("DEPTH_SCR_F0GATE"):   # torch path gets the same frame-0 gate as the fused path
                            if _dscr.get("f0") is None:
                                import copy as _cp
                                _c0 = _cp.copy(cam); _c0.timestamp = 0.0
                                _dscr["f0"] = _depth_center(render_fn, _c0, _g, pipe, GRsetting, GRzer, rbfbasefunction, True)[1] <= float(os.environ["DEPTH_SCR_F0GATE"])
                            _w = _w * _dscr["f0"].float()
                        if os.environ.get("RENDER_ATTR_DUMP") and frame_idx % 30 == 0:   # diag: per-pixel alpha-weighted means of Gaussian attributes
                            import numpy as _np
                            _c = _g.get_trbfcenter; _sig = torch.exp(_g.get_trbfscale); _m = _g._motion
                            def _pos(t):
                                tp = t - _c; return _g.get_xyz + _m[:, 0:3] * tp + _m[:, 3:6] * tp * tp + _m[:, 6:9] * tp * tp * tp
                            _dz = (_pos((_c + _sig).clamp(0, 1)) - _pos((_c - _sig).clamp(0, 1))).norm(dim=1, keepdim=True) /\
                                  (torch.cat([_g.get_xyz, torch.ones_like(_c)], 1) @ cam.world_view_transform)[:, 2:3].abs().clamp_min(1e-3)
                            _op = _g.get_opacity if _g.get_opacity.dim() == 2 else _g.get_opacity[:, None]
                            _maps = {k: _depth_center(render_fn, cam, _g, pipe, GRsetting, GRzer, rbfbasefunction, True, val=v)[0].cpu().numpy()
                                     for k, v in (("sig", _sig.clamp(max=5)), ("disp", _dz.clamp(max=1)), ("op", _op), ("tc", _c))}
                            _zs = (torch.cat([static_gs.get_xyz, torch.ones_like(static_gs.get_xyz[:, :1])], 1) @ cam.world_view_transform)[:, 2:3]
                            _maps["Ds2"] = _depth_center(render_fn, cam, static_gs, pipe, GRsetting, GRzer, rbfbasefunction, False, val=_zs * _zs)[0].cpu().numpy()
                            os.makedirs(os.environ["RENDER_ATTR_DUMP"], exist_ok=True)
                            _np.savez_compressed(f'{os.environ["RENDER_ATTR_DUMP"]}/f{frame_idx:04d}.npz', Dd=_Dd.cpu().numpy(), Ad=_Ad.cpu().numpy(),
                                                 Ds=_dscr["Ds"].cpu().numpy(), As=_dscr["As"].cpu().numpy(), **_maps)
                        if os.environ.get("DEPTH_SCR_MOVEONLY"):   # depth test only for moving dynamic content (static-like dynamics always composited as SCR)
                            _B = _depth_center(render_fn, cam, _g, pipe, GRsetting, GRzer, rbfbasefunction, True, val=_static_like(_g, cam))[0]
                            _w = _w * (1 - _B.clamp(0, 1))
                            if frame_idx == 0: print(f"[depth_scr] MOVEONLY: static-like share {float((_B*(_Ad>0.05)).sum()/(_Ad>0.05).sum().clamp_min(1)):.2f}", flush=True)
                        result = (1 - _w[None]) * result + _w[None] * static_rgb
                        _dscr["frac"].append(float((_w > 0.5).float().mean()))
                    else:
                        _m = (_Dd > _dscr["Ds"] * (1 + _eps)) & _gate
                        result = torch.where(_m[None], static_rgb, result)
                        _dscr["frac"].append(float(_m.float().mean()))
                if frame_idx < _PROF_N:
                    _sc_sub["dyn_black"].append(_sync_t() - t_a)
                    _sc_sub["dyn_white"].append(0.0)
                    _sc_sub["composite"].append(0.0)
                render_pkg = {"render": result}
            elif render_mode in ("static_caching", "caching_filtering"):
                # Rasterize dynamic Gaussians only (2× with black/white bg)
                if frame_idx < _PROF_N:
                    t_a = _sync_t()
                    dyn_b = render_fn(cam, _g, pipe, black_bg,
                                      override_color=None, basicfunction=rbfbasefunction,
                                      GRsetting=GRsetting, GRzer=GRzer)["render"]
                    t_b = _sync_t(); _sc_sub["dyn_black"].append(t_b - t_a)
                    dyn_w = render_fn(cam, _g, pipe, white_bg,
                                      override_color=None, basicfunction=rbfbasefunction,
                                      GRsetting=GRsetting, GRzer=GRzer)["render"]
                    t_c = _sync_t(); _sc_sub["dyn_white"].append(t_c - t_b)
                    transmittance = (dyn_w - dyn_b).clamp(0, 1)
                    static_rgb = static_rgb_cached if static_rgb_cached is not None else\
                        render_fn(cam, static_gs, pipe, background,
                                  override_color=None, basicfunction=rbfbasefunction,
                                  GRsetting=GRsetting, GRzer=GRzer)["render"].clamp(0, 1)
                    result = dyn_b + transmittance * static_rgb
                    torch.cuda.synchronize()
                    _sc_sub["composite"].append(time.perf_counter() - t_c)
                else:
                    dyn_b = render_fn(cam, _g, pipe, black_bg,
                                      override_color=None, basicfunction=rbfbasefunction,
                                      GRsetting=GRsetting, GRzer=GRzer)["render"]
                    dyn_w = render_fn(cam, _g, pipe, white_bg,
                                      override_color=None, basicfunction=rbfbasefunction,
                                      GRsetting=GRsetting, GRzer=GRzer)["render"]
                    transmittance = (dyn_w - dyn_b).clamp(0, 1)
                    static_rgb = static_rgb_cached if static_rgb_cached is not None else\
                        render_fn(cam, static_gs, pipe, background,
                                  override_color=None, basicfunction=rbfbasefunction,
                                  GRsetting=GRsetting, GRzer=GRzer)["render"].clamp(0, 1)
                    result = dyn_b + transmittance * static_rgb
                render_pkg = {"render": result}
            elif frame_idx < _PROF_N:
                render_pkg = _render_fn_profiled(cam, _rt, background)
            else:
                render_pkg = render_fn(
                    cam, _rt, pipe, background,
                    override_color=None, basicfunction=rbfbasefunction,
                    GRsetting=GRsetting, GRzer=GRzer,
                )

            torch.cuda.synchronize()
            _t_render = time.perf_counter() - t0
            render_times.append(_t_render)
            _prof_render.append(_t_render)

            rendered = render_pkg["render"].clamp(0, 1)  # (3, H, W)

            if not no_eval:
                if cam.original_image is not None:
                    gt = cam.original_image.float().cuda()
                    if gt.max() > 1.0:
                        gt = gt / 255.0

                    # CPU transfer — reused for PNG save + all deferred metrics
                    t0 = time.perf_counter()
                    rendered_cpu = rendered.cpu()
                    gt_cpu       = gt.cpu()
                    _prof_gt_load.append(time.perf_counter() - t0)

                    fnames.append(fname)

                    # ── defer metrics + PNG to after render loop ──────────────
                    _deferred_pairs.append((rendered_cpu, gt_cpu, fname))

    # ── PNG save (after render loop — no memory bandwidth contention) ────────
    if (not fast_eval or save_png) and check_frame is None and not os.environ.get("RENDER_NO_PNG"):   
        for rendered_cpu, gt_cpu, fname in _deferred_pairs:
            _png_executor.submit(_save_tensor_image, rendered_cpu, str(renders_dir / fname))
            _png_executor.submit(_save_tensor_image, gt_cpu,       str(gt_dir      / fname))
    _png_executor.shutdown(wait=True)

    # ── Deferred metrics (all computed after render loop) ────────────────────
    # Keeps render timing clean: no GPU cache pollution from metric models.
    if _deferred_pairs:
        desc = "Metrics (PSNR)" if fast_eval else "Metrics (PSNR/SSIM/LPIPS)"
        print(f"[eval] Computing {desc} for {len(_deferred_pairs)} frames...")
        for rendered_cpu, gt_cpu, _fname in tqdm(_deferred_pairs, desc="Metrics"):
            r_gpu = rendered_cpu.unsqueeze(0).cuda()
            g_gpu = gt_cpu.unsqueeze(0).cuda()
            psnrs.append(psnr(r_gpu, g_gpu).item())
            if not fast_eval:
                ssims.append(ssim(r_gpu, g_gpu).item())
                if lpips_alex_model is not None:
                    lpipss_alex.append(lpips_alex_model(r_gpu, g_gpu).item())
                    lpipss_vgg.append(lpips_vgg_model(r_gpu, g_gpu).item())
                else:
                    lpipss_alex.append(lpips_fn(r_gpu, g_gpu, net_type='alex').item())
                    lpipss_vgg.append(lpips_fn(r_gpu, g_gpu, net_type='vgg').item())

    
    if render_mode in ("fast", "fast2"):
        _fwd_C.rasterize_gaussians = _imgbuf_orig
        _fast_state["prev_frame"] = None

    def _ms(lst): return sum(lst) / len(lst) * 1000 if lst else 0.0

    # ── render_fn sub-phase breakdown ─────────────────────────────────────────
    if render_mode in ("static_caching", "caching_filtering"):
        _sc_total_ms = sum(_ms(_sc_sub[k]) for k in _sc_sub)
        _quiet(f"\n[render profile] ── static_caching internals (mean over {_PROF_N} frames) ──")
        for k in ["dyn_black", "dyn_white", "composite"]:
            v = _ms(_sc_sub[k])
            pct = v / _sc_total_ms * 100 if _sc_total_ms > 0 else 0
            _quiet(f"[render profile]  {k:<14s}  {v:6.3f} ms  ({pct:5.1f}%)")
        _quiet(f"[render profile]  {'TOTAL':<14s}  {_sc_total_ms:6.3f} ms")
        _quiet("[render profile] ──────────────────────────────────────────────────\n")
    else:
        _sub_total_ms = sum(_ms(_sub[k]) for k in _sub)
        _quiet(f"\n[render profile] ── render_fn internals (mean over {_PROF_N} frames) ──")
        for k in ["zeros_like", "raster_setup", "tforpoly", "rotation", "features",
                  "prop_gather", "rasterizer"]:
            v = _ms(_sub[k])
            pct = v / _sub_total_ms * 100 if _sub_total_ms > 0 else 0
            _quiet(f"[render profile]  {k:<14s}  {v:6.3f} ms  ({pct:5.1f}%)")
        _quiet(f"[render profile]  {'TOTAL':<14s}  {_sub_total_ms:6.3f} ms")
        _quiet("[render profile] ──────────────────────────────────────────────────\n")

    # ── outer loop breakdown ──────────────────────────────────────────────────
    _breakdown = {
        "render_fn": _ms(_prof_render),
        "gt_load":   _ms(_prof_gt_load),
    }
    _total_ms = sum(_breakdown.values())
    _quiet("[render profile] ── Per-frame outer breakdown ───────────────────")
    for k, v in _breakdown.items():
        pct = v / _total_ms * 100 if _total_ms > 0 else 0
        _quiet(f"[render profile]  {k:<12s}  {v:7.3f} ms  ({pct:5.1f}%)")
    _quiet(f"[render profile]  {'TOTAL':<12s}  {_total_ms:7.3f} ms  → {1000/_total_ms:.1f} FPS (if sequential)")
    _quiet("[render profile] ─────────────────────────────────────────────\n")

    total_time = sum(render_times)
    fps        = len(render_times) / total_time if total_time > 0 else 0
    print(f"\n[render] Frames: {len(render_times)}  |  Total: {total_time:.2f}s  |  FPS: {fps:.2f}")
    if len(render_times) > 1:   # steady state (frame 0 builds the per-camera depth cache of the optional depth test, like the static cache built before the loop)
        _quiet(f"[render] FPS excl. frame 0: {(len(render_times) - 1) / sum(render_times[1:]):.2f}  |  frame 0: {render_times[0]*1000:.1f} ms")
    print(f"[render] GT      → {gt_dir}")
    print(f"[render] Renders → {renders_dir}")

    # ── Evaluation ─────────────────────────────────────────────────────────────
    if psnrs:
        fps = len(render_times) / total_time if total_time > 0 else 0
        if _dscr["frac"]:
            print(f"[depth_scr] mean fraction of pixels where static wins: {float(np.mean(_dscr['frac'])):.4f}")

        if fast_eval:
            print(f"\n[eval] PSNR={float(np.mean(psnrs)):.4f}  FPS={fps:.2f}  "
                  f"(fast_eval: SSIM/LPIPS skipped)")
            n_dynamic = gaussians._xyz.shape[0]
            n_static  = static_gs.n
            n_total   = n_dynamic + n_static
            dyn_ratio = n_dynamic / n_total if n_total > 0 else 0.0
            dyn_ply_mb  = dynamic_ply.stat().st_size / 1024 / 1024
            stat_ply_mb = static_ply.stat().st_size  / 1024 / 1024

            results = {
                        "scene": model_path.name,
                        "SSIM":     None,
                        "PSNR":     float(np.mean(psnrs)),
                        "LPIPSalex": None,
                        "LPIPSVGG": None,
                        "FPS":      round(fps, 2),
                        **_training_times(model_path, model_config),
                        "total_storage_mb": round((dynamic_ply.stat().st_size + static_ply.stat().st_size) / 1e6, 2),
            }
            if check_frame is None:
                eval_path = model_path / "eval_results.json"
                with open(eval_path, 'w') as f:
                    json.dump(results, f, indent=2)
                print(f"[eval] Saved → {eval_path}")
        else:
            # Gaussian counts & storage
            n_dynamic = gaussians._xyz.shape[0]
            n_static  = static_gs.n
            n_total   = n_dynamic + n_static
            dyn_ratio = n_dynamic / n_total if n_total > 0 else 0.0
            dyn_ply_mb  = dynamic_ply.stat().st_size / 1024 / 1024
            stat_ply_mb = static_ply.stat().st_size  / 1024 / 1024

            results = {
                        "scene": model_path.name,
                        "SSIM":     float(np.mean(ssims)),
                        "PSNR":     float(np.mean(psnrs)),
                        "LPIPSalex": float(np.mean(lpipss_alex)),
                        "LPIPSVGG": float(np.mean(lpipss_vgg)),
                        "FPS":      round(fps, 2),
                        **_training_times(model_path, model_config),
                        "total_storage_mb": round((dynamic_ply.stat().st_size + static_ply.stat().st_size) / 1e6, 2),
            }
            print(f"\n[eval] PSNR={results['PSNR']:.4f}  "
                  f"SSIM={results['SSIM']:.4f}  "
                  f"LPIPSalex={results['LPIPSalex']:.4f}  "
                  f"FPS={fps:.2f}")

            if check_frame is None:
                eval_path = model_path / "eval_results.json"
                with open(eval_path, 'w') as f:
                    json.dump(results, f, indent=2)
                print(f"[eval] Saved → {eval_path}")

                per_frame = {
                            "scene": model_path.name,
                            "SSIM":     {n: v for n, v in zip(fnames, ssims)},
                            "PSNR":     {n: v for n, v in zip(fnames, psnrs)},
                            "LPIPSalex": {n: v for n, v in zip(fnames, lpipss_alex)},
                            "LPIPSVGG": {n: v for n, v in zip(fnames, lpipss_vgg)},
                }
                per_frame_path = model_path / "eval_per_frames.json"
                with open(per_frame_path, 'w') as f:
                    json.dump(per_frame, f, indent=2)
                print(f"[eval] Saved → {per_frame_path}")


if __name__ == '__main__':
    main()
