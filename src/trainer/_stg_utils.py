import math
# MIT License

# Copyright (c) 2023 OPPO

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import os
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from random import randint
import random
import sys
import uuid
import time
import json
from pathlib import Path

import torchvision
import numpy as np
import torch.nn.functional as F
import cv2
from tqdm import tqdm

# ── Path setup ─────────────────────────────────────────────────────────────────
# This file lives at  code/src/trainer/_stg_utils.py
# SpacetimeGaussians repo is at  code/thirdparty/SpacetimeGaussians/
# Adding it to sys.path makes  helper_train, thirdparty.gaussian_splatting.*
# resolve correctly regardless of the working directory.
_STG_ROOT = Path(__file__).resolve().parent.parent.parent / "thirdparty" / "SpacetimeGaussians"
_STG_GS_ROOT = _STG_ROOT / "thirdparty" / "gaussian_splatting"
sys.path.insert(0, str(_STG_GS_ROOT))
sys.path.insert(0, str(_STG_ROOT))
# ───────────────────────────────────────────────────────────────────────────────

from thirdparty.gaussian_splatting.utils.loss_utils import l1_loss, ssim, l2_loss, rel_loss
from helper_train import getrenderpip, getmodel, getloss, controlgaussians, reloadhelper, trbfunction, setgtisint8, getgtisint8
from thirdparty.gaussian_splatting.scene import Scene
from argparse import Namespace
from thirdparty.gaussian_splatting.helper3dg import getparser, getrenderparts

def _quiet(*a, **k):   # messages not shown in the release
    pass



def _strip_normals_from_ply(path: str):
    """Rewrite a PLY file in-place removing nx, ny, nz properties."""
    from plyfile import PlyData, PlyElement
    plydata = PlyData.read(path)
    vertex = plydata['vertex']
    keep = [p for p in vertex.properties if p.name not in ('nx', 'ny', 'nz')]
    new_dt = np.dtype([(p.name, vertex.data.dtype[p.name]) for p in keep])
    new_data = np.empty(len(vertex.data), dtype=new_dt)
    for p in keep:
        new_data[p.name] = vertex[p.name]
    new_el = PlyElement.describe(new_data, 'vertex')
    PlyData([new_el]).write(path)


def _save_static_ply(stab_ply_path: str, output_dir: str, keep_idx=None):
    """Read type==0 Gaussians from stabilizer PLY and save as static_point_cloud.ply.
    keep_idx: indices (into the type==0 rows) still static after static->dynamic switches."""
    from plyfile import PlyData, PlyElement
    if not stab_ply_path or not os.path.exists(stab_ply_path):
        return
    plydata = PlyData.read(stab_ply_path)
    vertex = plydata['vertex']
    prop_names = [p.name for p in vertex.properties]
    if 'type' in prop_names:
        mask = np.asarray(vertex['type']) == 0
    else:
        mask = np.ones(len(vertex.data), dtype=bool)
    if keep_idx is not None:
        rows = np.nonzero(mask)[0][np.asarray(keep_idx)]
        mask = np.zeros_like(mask); mask[rows] = True
    keep_props = [p for p in vertex.properties if p.name != 'type']
    new_dt = np.dtype([(p.name, vertex.data.dtype[p.name]) for p in keep_props])
    new_data = np.empty(int(mask.sum()), dtype=new_dt)
    for p in keep_props:
        new_data[p.name] = np.asarray(vertex[p.name])[mask]
    new_el = PlyElement.describe(new_data, 'vertex')
    out_path = os.path.join(output_dir, 'static_point_cloud.ply')
    PlyData([new_el]).write(out_path)
    print(f"[dynamic training] Saved static Gaussians ({int(mask.sum())} pts) → {out_path}")


class StaticGaussians:
    """Frozen static Gaussians (type==0) from stabilizer PLY.
    Provides STG-renderer-compatible property access with no temporal dynamics.
    """
    def __init__(self, ply_path: str, type_val: int = 0, dc_channels: int = 3, sh_degree: int = 0):
        from plyfile import PlyData
        plydata = PlyData.read(ply_path)
        v = plydata['vertex']
        prop_names = [p.name for p in v.properties]

        if 'type' in prop_names:
            mask = np.asarray(v['type']) == type_val
        else:
            mask = np.ones(len(np.asarray(v['x'])), dtype=bool)

        def _arr(name):
            return np.asarray(v[name])[mask]

        N = int(mask.sum())
        xyz = np.stack([_arr('x'), _arr('y'), _arr('z')], axis=1)
        f_dc_names = sorted([p for p in prop_names if p.startswith('f_dc_')])
        f_dc = np.stack([_arr(n) for n in f_dc_names], axis=1)
        opacity_raw = _arr('opacity').reshape(-1, 1)
        scale_names = sorted([p for p in prop_names if p.startswith('scale_')])
        scale_raw = np.stack([_arr(n) for n in scale_names], axis=1)
        rot_names = sorted([p for p in prop_names if p.startswith('rot')])
        rot_raw = np.stack([_arr(n) for n in rot_names], axis=1)

        # 3DGS stores f_dc as SH coefficients: color = SH_C0 * f_dc + 0.5
        # STG lite (rgbv1) uses f_dc directly as colors_precomp → convert to RGB
        SH_C0 = 0.28209479177387814
        f_dc_rgb = f_dc * SH_C0 + 0.5
        # stg_full uses features9channel = cat(f_dc_rgb, f_dc_rgb) → dc_channels=6
        if dc_channels > f_dc_rgb.shape[1]:
            repeats = dc_channels // f_dc_rgb.shape[1]
            f_dc_rgb = np.concatenate([f_dc_rgb] * repeats, axis=1)

        # ── Optional full-SH color (view-dependent), used only when sh_degree>0.
        # Falls back to the flat f_dc_rgb above whenever no view direction is set
        # (e.g. sh_degree==0, or any call site that doesn't know the camera).
        self._sh_degree = sh_degree
        self._view_cam_center = None
        if sh_degree > 0:
            n_rest = 3 * ((sh_degree + 1) ** 2 - 1)
            f_rest_names = sorted([p for p in prop_names if p.startswith('f_rest_')],
                                   key=lambda x: int(x.split('_')[-1]))
            if len(f_rest_names) == n_rest:
                f_rest = np.stack([_arr(n) for n in f_rest_names], axis=1)
                f_rest = f_rest.reshape(N, 3, (sh_degree + 1) ** 2 - 1)
            else:
                f_rest = np.zeros((N, 3, (sh_degree + 1) ** 2 - 1), dtype=np.float32)
            self._features_dc_sh = torch.tensor(f_dc[:, :, None], dtype=torch.float32, device='cuda')
            self._features_rest = torch.tensor(f_rest, dtype=torch.float32, device='cuda')
        else:
            self._features_dc_sh = None
            self._features_rest = None

        self._xyz = torch.tensor(xyz, dtype=torch.float32, device='cuda')
        self._features_dc = torch.tensor(f_dc_rgb, dtype=torch.float32, device='cuda')
        self._opacity_raw = torch.tensor(opacity_raw, dtype=torch.float32, device='cuda')
        self._scaling_raw = torch.tensor(scale_raw, dtype=torch.float32, device='cuda')
        self._rotation_raw = torch.tensor(rot_raw, dtype=torch.float32, device='cuda')
        # Large trbf_scale → exp(10) ≈ 22026 → trbfdistance ≈ 0 → trbfoutput ≈ 1 always
        self._trbf_center = torch.full((N, 1), 0.5, device='cuda')
        self._trbf_scale = torch.full((N, 1), 10.0, device='cuda')
        self._motion = torch.zeros((N, 9), device='cuda')
        self._omega = torch.zeros((N, 4), device='cuda')
        self.n = N

    @property
    def xyz(self):
        return self._xyz

    @property
    def opacity(self):
        return torch.sigmoid(self._opacity_raw)

    @property
    def scaling(self):
        return torch.exp(self._scaling_raw)

    @property
    def rotation(self):
        return F.normalize(self._rotation_raw, dim=-1)

    @property
    def features(self):
        return self._features_dc

    @property
    def trbf_center(self):
        return self._trbf_center

    @property
    def trbf_scale(self):
        return self._trbf_scale

    @property
    def motion(self):
        return self._motion

    def filter(self, mask: torch.Tensor) -> "StaticGaussians":
        """Return a new StaticGaussians containing only the masked entries."""
        obj = object.__new__(StaticGaussians)
        obj._xyz          = self._xyz[mask]
        obj._features_dc  = self._features_dc[mask]
        obj._opacity_raw  = self._opacity_raw[mask]
        obj._scaling_raw  = self._scaling_raw[mask]
        obj._rotation_raw = self._rotation_raw[mask]
        obj._trbf_center  = self._trbf_center[mask]
        obj._trbf_scale   = self._trbf_scale[mask]
        obj._motion       = self._motion[mask]
        obj._omega        = self._omega[mask]
        obj._sh_degree       = self._sh_degree
        obj._view_cam_center = self._view_cam_center
        obj._features_dc_sh = None if self._features_dc_sh is None else self._features_dc_sh[mask]
        obj._features_rest  = None if self._features_rest  is None else self._features_rest[mask]
        obj.n             = int(mask.sum().item())
        return obj

    # ── STG renderer-compatible interface ─────────────────────────────────────
    # train_ours_lite / test_ours_lite call these; StaticGaussians uses fixed values.

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_opacity(self):
        """Raw logit form expected by train_ours_lite (applies sigmoid internally)."""
        return self.opacity  # already sigmoid'd; opacity is used as-is in rasterizer

    @property
    def get_trbfcenter(self):
        return self._trbf_center

    @property
    def get_trbfscale(self):
        """Raw log-scale expected by train_ours_lite (uses torch.exp internally)."""
        return self._trbf_scale

    @property
    def get_scaling(self):
        """Activated (exp'd) scaling expected by train_ours_lite."""
        return self.scaling  # already exp'd via scaling property

    @property
    def computedtrbfscale(self):
        return torch.exp(self._trbf_scale)

    @property
    def computedopacity(self):
        return self.opacity

    @property
    def computedscales(self):
        return self.scaling

    def get_rotation(self, tforpoly):
        # Static Gaussians don't rotate over time
        return self.rotation

    def get_features(self, tforpoly, campos=None):
        # Static Gaussians don't change color over time, but color CAN be
        # view-dependent (full SH) — evaluated once per camera when
        # _view_cam_center is set (see the static-caching loop in train()).
        # Falls back to the flat DC-only color otherwise (sh_degree==0, or any
        # call site that never sets a camera). `campos` is accepted for call-site
        # compatibility with the dynamic model but ignored — this class uses its
        # own _view_cam_center (set once per camera in the caching loop) instead.
        if self._features_rest is not None and self._view_cam_center is not None:
            from utils.sh_utils import eval_sh
            dirs = self._xyz - self._view_cam_center
            dirs = dirs / dirs.norm(dim=-1, keepdim=True)
            shs = torch.cat([self._features_dc_sh, self._features_rest], dim=2)  # (N,3,(deg+1)^2)
            rgb = eval_sh(self._sh_degree, shs, dirs) + 0.5
            return torch.clamp_min(rgb, 0.0)
        return self._features_dc

    active_sh_degree = 0
    rgbdecoder = None


class CombinedGaussians:
    """Presents concatenated (dynamic || static) Gaussians to the STG renderer.
    Dynamic Gaussians appear FIRST so [:n_dyn] slicing works for densification/gradient.

    Static tensors are evaluated once at construction and cached to avoid
    repeated attribute lookups and padding checks every frame.
    """
    def __init__(self, dynamic_gs, static_gs: StaticGaussians):
        self._dyn  = dynamic_gs
        self._stat = static_gs
        self.active_sh_degree = dynamic_gs.active_sh_degree
        self.rgbdecoder = dynamic_gs.rgbdecoder

        # ── Pre-cache static tensors (evaluated once, never change) ───────────
        self._s_xyz        = static_gs.xyz
        self._s_opacity    = static_gs.opacity
        self._s_trbfc      = static_gs.trbf_center
        self._s_trbfs      = static_gs.trbf_scale
        self._s_scaling    = static_gs.scaling
        self._s_rotation   = static_gs.rotation
        self._s_motion     = static_gs.motion

        # Pre-compute padded static features (padding shape depends on dyn_feat channels)
        # We compute this lazily on first get_features call and cache the result.
        self._s_features   = static_gs.features
        self._s_features_padded = None   # set on first get_features call

    @property
    def static_opacity(self):
        return getattr(self._dyn, 'static_opacity', False)

    @property
    def box_window(self):
        return getattr(self._dyn, 'box_window', False)

    # forward the dynamic temporal cull to combined (dynamic || static) renders. Without it the initial
    # EMS depth render and other combined renders rasterize every dyncopy / keyframe copy at once; at full
    # resolution the tile-instance count then overflows the rasterizer's int32 binning buffer size
    # ("numel: integer multiplication overflow" or an illegal memory access). Lossless: the rasterizer already
    # skips Gaussians whose opacity x temporal weight is below 1/255 (same rule as training culling).
    @property
    def rbf_cull(self):
        return getattr(self._dyn, 'rbf_cull', False)

    @property
    def rbf_cull_eps(self):
        return getattr(self._dyn, 'rbf_cull_eps', 1.0 / 255.0)

    @property
    def get_xyz(self):
        return torch.cat([self._dyn.get_xyz, self._s_xyz], dim=0)

    @property
    def get_opacity(self):
        return torch.cat([self._dyn.get_opacity, self._s_opacity], dim=0)

    @property
    def get_trbfcenter(self):
        return torch.cat([self._dyn.get_trbfcenter, self._s_trbfc], dim=0)

    @property
    def get_trbfscale(self):
        return torch.cat([self._dyn.get_trbfscale, self._s_trbfs], dim=0)

    @property
    def _motion(self):
        return torch.cat([self._dyn._motion, self._s_motion], dim=0)

    @property
    def get_scaling(self):
        return torch.cat([self._dyn.get_scaling, self._s_scaling], dim=0)

    def get_rotation(self, tforpoly):
        n_dyn = self._dyn.get_xyz.shape[0]
        return torch.cat([self._dyn.get_rotation(tforpoly[:n_dyn]), self._s_rotation], dim=0)

    def get_features(self, tforpoly, campos=None):
        n_dyn    = self._dyn.get_xyz.shape[0]
        dyn_feat = self._dyn.get_features(tforpoly[:n_dyn], campos=campos)
        if self._s_features_padded is None:
            stat_feat = self._s_features
            if stat_feat.shape[1] < dyn_feat.shape[1]:
                pad = torch.zeros(stat_feat.shape[0], dyn_feat.shape[1] - stat_feat.shape[1],
                                  device=stat_feat.device)
                stat_feat = torch.cat([stat_feat, pad], dim=1)
            self._s_features_padded = stat_feat
        return torch.cat([dyn_feat, self._s_features_padded], dim=0)

    @property
    def computedtrbfscale(self):
        return torch.cat([self._dyn.computedtrbfscale, torch.exp(self._stat._trbf_scale)], dim=0)

    @property
    def computedopacity(self):
        return torch.cat([self._dyn.computedopacity, self._stat.opacity], dim=0)

    @property
    def computedscales(self):
        return torch.cat([self._dyn.computedscales, self._stat.scaling], dim=0)

    @property
    def trbfoutput(self):
        return getattr(self._dyn, 'trbfoutput', None)

    @trbfoutput.setter
    def trbfoutput(self, v):
        if v is not None:
            n_dyn = self._dyn.get_xyz.shape[0]
            self._dyn.trbfoutput = v[:n_dyn]
        else:
            self._dyn.trbfoutput = v


def _load_static_and_reinit_dynamic(gaussians, stab_ply_path: str, opt, duration: int = 300, dynamic_copy: int = None, trbf_scale_init: float = None, box_window: bool = False, copy_center: str = "start", kf_frames: list = None, kf_vel_path: str = None) -> StaticGaussians:
    """Reinitialize STG GaussianModel with only dynamic (type==1) Gaussians.
    Returns StaticGaussians holding frozen static (type==0) Gaussians.
    """
    import torch.nn as nn
    from plyfile import PlyData

    plydata = PlyData.read(stab_ply_path)
    v = plydata['vertex']
    prop_names = [p.name for p in v.properties]

    kf_of = None
    if 'type' in prop_names and kf_frames:
        # --kf_stab: type 1 + j = dynamic copy of keyframe j, already placed and trained at that keyframe
        dyn_mask = np.asarray(v['type']) >= 1
        kf_of = np.asarray(v['type'])[dyn_mask].astype(np.int64) - 1
    elif 'type' in prop_names:
        dyn_mask = np.asarray(v['type']) == 1
    else:
        dyn_mask = np.ones(len(np.asarray(v['x'])), dtype=bool)

    N_dyn = int(dyn_mask.sum())
    print(f"[dynamic training] Reinit from stabilizer PLY → {N_dyn} dynamic Gaussians (type==1)")

    def _arr(name):
        return np.asarray(v[name])[dyn_mask]

    xyz = np.stack([_arr('x'), _arr('y'), _arr('z')], axis=1)
    f_dc_names = sorted([p for p in prop_names if p.startswith('f_dc_')])
    f_dc_sh = np.stack([_arr(n) for n in f_dc_names], axis=1)
    # 3DGS stores f_dc as SH coefficients; STG lite uses f_dc directly as RGB colors
    SH_C0 = 0.28209479177387814
    f_dc = f_dc_sh * SH_C0 + 0.5
    # stg_full expects _features_dc with more channels (e.g. cat(rgb, rgb) → 6ch)
    expected_dc_ch = gaussians._features_dc.shape[1]
    if f_dc.shape[1] < expected_dc_ch:
        repeats = expected_dc_ch // f_dc.shape[1]
        f_dc = np.concatenate([f_dc] * repeats, axis=1)
    opacity = _arr('opacity').reshape(-1, 1)
    scale_names = sorted([p for p in prop_names if p.startswith('scale_')])
    scales = np.stack([_arr(n) for n in scale_names], axis=1)
    rot_names = sorted([p for p in prop_names if p.startswith('rot')])
    rots = np.stack([_arr(n) for n in rot_names], axis=1)

    # Optional full-SH color (view-dependent), used only when max_sh_degree>0.
    # f_dc_sh is already the raw (pre f_dc*SH_C0+0.5) SH-space DC read above.
    sh_degree = gaussians.max_sh_degree
    if sh_degree > 0:
        n_rest = 3 * ((sh_degree + 1) ** 2 - 1)
        f_rest_names = sorted([p for p in prop_names if p.startswith('f_rest_')],
                               key=lambda x: int(x.split('_')[-1]))
        if len(f_rest_names) == n_rest:
            f_rest = np.stack([_arr(n) for n in f_rest_names], axis=1).reshape(-1, 3, (sh_degree + 1) ** 2 - 1)
        else:
            f_rest = np.zeros((f_dc_sh.shape[0], 3, (sh_degree + 1) ** 2 - 1), dtype=np.float32)
        dc_sh = f_dc_sh[:, :, None]  # (N,3,1)
    else:
        f_rest = None
        dc_sh = None

    # STG temporal init: random trbf_center, zero motion/omega
    if kf_of is not None and os.environ.get("KF_SINGLE", "") not in ("", "0"):
        
        
        times = np.random.uniform(0, 1, (N_dyn, 1)).astype(np.float32)
        _sd = kf_of > 0
        times[_sd, 0] = np.asarray(kf_frames, dtype=np.float32)[kf_of[_sd]] / duration
        trbf_scale_init_val = -1.0 * opt.trbfslinit if opt.trbfslinit != 0 else 0.0
        gaussians.copy_trbf_scale = trbf_scale_init_val
        print(f"[dynamic training] KF_SINGLE: {N_dyn} dynamic Gaussians = {int((~_sd).sum())} single set (random t) + "
              f"{int(_sd.sum())} keyframe seeds (t_k) {np.bincount(kf_of, minlength=len(kf_frames)).tolist()}, "
              f"trbf_scale exp={np.exp(trbf_scale_init_val):.4f}")
    elif kf_of is not None:
        times = (np.asarray(kf_frames, dtype=np.float32)[kf_of] / duration).reshape(-1, 1)
        trbf_scale_init_val = float(np.log(dynamic_copy / duration * 0.5))
        gaussians.copy_trbf_scale = trbf_scale_init_val
        print(f"[dynamic training] kf_stab: {N_dyn} dynamic Gaussians in {len(kf_frames)} keyframe copies "
              f"{np.bincount(kf_of, minlength=len(kf_frames)).tolist()}, trbf_scale exp={np.exp(trbf_scale_init_val):.4f}")
    elif dynamic_copy is not None and dynamic_copy > 1:
        n_copies = max(1, duration // dynamic_copy)
        xyz     = np.tile(xyz,     (n_copies, 1))
        f_dc    = np.tile(f_dc,    (n_copies, 1))
        opacity = np.tile(opacity, (n_copies, 1))
        scales  = np.tile(scales,  (n_copies, 1))
        rots    = np.tile(rots,    (n_copies, 1))
        if sh_degree > 0:
            f_rest = np.tile(f_rest, (n_copies, 1, 1))
            dc_sh  = np.tile(dc_sh,  (n_copies, 1, 1))
        # block i (rows i*N_dyn : (i+1)*N_dyn) all get trbf_center = i*dynamic_copy/duration,
        # matching np.tile's block order above (0, X, 2X, ... spaced every dynamic_copy frames)
        times = np.repeat(np.arange(n_copies, dtype=np.float32) * dynamic_copy / duration, N_dyn).reshape(-1, 1)
        if box_window or copy_center == "mid":
            # box window: copy i owns frames [i*X, (i+1)*X) (the last copy also takes the
            # remainder up to duration-1); its trbf_center is the midpoint of those frames
            # so the motion polynomial extrapolates equally far to both ends.
            first = np.arange(n_copies, dtype=np.float32) * dynamic_copy
            last  = first + dynamic_copy - 1
            last[-1] = duration - 1
            times = np.repeat((first + last) * 0.5 / duration, N_dyn).reshape(-1, 1).astype(np.float32)
        # copy structure for --copy_flow_pos / --copy_flow_vel (block k = rows k*n0 : (k+1)*n0)
        gaussians.copy_meta = {"n0": N_dyn, "n_copies": n_copies,
                               "centers_frame": (times[::N_dyn, 0] * duration).tolist()}
        N_dyn = N_dyn * n_copies
        # Narrow the temporal Gaussian to match the copy spacing. trbf_scale=0 (the
        # default init) → exp(trbf_scale)=1, i.e. a window as wide as the whole
        # video — fine for the original random-center scheme (each point is
        # spatially distinct), but here every copy of the same point starts at the
        # *same* xyz, so a full-width window keeps hundreds of duplicates all
        # visible at once → ghosting/blur instead of one crisp copy per frame slot.
        spacing = dynamic_copy / duration
        trbf_scale_init_val = float(np.log(spacing * 0.5))
        gaussians.copy_trbf_scale = trbf_scale_init_val   # used by inherit_tcenter for EMS-added points
        print(f"[dynamic training] dynamic_copy={dynamic_copy}: {n_copies} copies/primitive, "
              f"trbf spaced every {dynamic_copy} frames, trbf_scale narrowed to "
              f"exp({trbf_scale_init_val:.3f})={np.exp(trbf_scale_init_val):.5f} "
              f"→ {N_dyn} total dynamic Gaussians")
    else:
        times = np.random.uniform(0, 1, (N_dyn, 1)).astype(np.float32)
        trbf_scale_init_val = -1.0 * opt.trbfslinit if opt.trbfslinit != 0 else 0.0

    if trbf_scale_init is not None:
        trbf_scale_init_val = float(trbf_scale_init)
        print(f"[dynamic training] trbf_scale_init override: raw={trbf_scale_init_val:.3f} "
              f"(exp={np.exp(trbf_scale_init_val):.5f}), replacing the value computed above")

    trbf_scale_arr = np.full((N_dyn, 1), trbf_scale_init_val, dtype=np.float32)
    motion = np.zeros((N_dyn, 9), dtype=np.float32)
    omega = np.zeros((N_dyn, 4), dtype=np.float32)
    if kf_of is not None and kf_vel_path:
        # --kf_flow_vel: velocity of the nearest pre-stabilizer Gaussian of the same keyframe copy
        vz = np.load(kf_vel_path)
        for j in range(len(kf_frames)):
            mi = np.nonzero(kf_of == j)[0]; ri = np.nonzero(vz["type"] == 1 + j)[0]
            if len(mi) == 0 or len(ri) == 0:
                continue
            src = torch.from_numpy(vz["xyz"][ri]).float().cuda()
            dst = torch.from_numpy(xyz[mi]).float().cuda()
            nn_i = torch.cat([torch.cdist(dst[k:k + 4096], src).argmin(1) for k in range(0, len(mi), 4096)]).cpu().numpy()
            motion[mi, 0:3] = vz["vel"][ri][nn_i]
        print(f"[dynamic training] kf_flow_vel: velocity from {kf_vel_path}, |v| median {np.median(np.linalg.norm(motion[:, :3], axis=1)):.4f}")

    def _param(arr):
        return nn.Parameter(torch.tensor(arr, dtype=torch.float32, device='cuda').requires_grad_(True))

    gaussians._xyz         = _param(xyz)
    gaussians._features_dc = _param(f_dc)
    gaussians._opacity     = _param(opacity)
    gaussians._scaling     = _param(scales)
    gaussians._rotation    = _param(rots)
    gaussians._trbf_center = _param(times)
    gaussians._trbf_scale  = _param(trbf_scale_arr)
    gaussians._motion      = _param(motion)
    gaussians._omega       = _param(omega)
    # Full-SH color, seeded from stage1 and trained further in stage2 (training_setup
    # registers these as real optimizer param groups "f_rest"/"f_dc_sh" whenever
    # non-empty). Empty tensors when sh_degree==0 keep get_features() on its
    # original flat-DC path (see the sh_degree>0 check there).
    if sh_degree > 0:
        gaussians._features_dc_sh = _param(dc_sh)
        gaussians._features_rest  = _param(f_rest)
    else:
        gaussians._features_dc_sh = torch.empty(0, device='cuda')
        gaussians._features_rest  = torch.empty(0, device='cuda')
    # stg_full has _features_t (temporal color, shape (N, C)); reinit to zeros
    if hasattr(gaussians, '_features_t'):
        ft_ch = gaussians._features_t.shape[1]
        gaussians._features_t = _param(np.zeros((N_dyn, ft_ch), dtype=np.float32))

    gaussians.max_radii2D     = torch.zeros(N_dyn, device='cuda')
    gaussians.active_sh_degree = gaussians.max_sh_degree
    gaussians.computedtrbfscale = torch.exp(gaussians._trbf_scale)
    gaussians.computedopacity   = gaussians.opacity_activation(gaussians._opacity)
    gaussians.computedscales    = torch.exp(gaussians._scaling)
    gaussians.rgb_grd = {}
    if gaussians.rgbdecoder is not None:
        for name, W in gaussians.rgbdecoder.named_parameters():
            if 'weight' in name:
                gaussians.rgb_grd[name] = torch.zeros_like(W, requires_grad=False).cuda()

    gaussians.maxz = min(float(torch.amax(gaussians._xyz[:, 2]).item()), 200.0)
    gaussians.minz = float(torch.amin(gaussians._xyz[:, 2]).item())
    gaussians.maxy = float(torch.amax(gaussians._xyz[:, 1]).item())
    gaussians.miny = float(torch.amin(gaussians._xyz[:, 1]).item())
    gaussians.maxx = float(torch.amax(gaussians._xyz[:, 0]).item())
    gaussians.minx = float(torch.amin(gaussians._xyz[:, 0]).item())

    static_gs = StaticGaussians(stab_ply_path, type_val=0, dc_channels=expected_dc_ch,
                                 sh_degree=gaussians.max_sh_degree)
    print(f"[dynamic training] Static Gaussians (type==0): {static_gs.n}")
    return static_gs


class CameraDataset(Dataset):
    """Pre-loads all GT images as uint8 tensors in RAM at construction time.

    uint8 uses half the memory of float16, making it feasible to cache all
    images in RAM (600 images × ~4 MB ≈ 2.4 GB) while avoiding repeated
    JPEG decode + resize overhead every iteration.

    On Linux, DataLoader workers inherit this RAM cache via CoW fork — no
    pickling or data duplication occurs.
    """

    def __init__(self, cameras: list, gtisint8: bool, preloaded_images: dict = None):
        from PIL import Image as PILImage
        from concurrent.futures import ThreadPoolExecutor
        self.gtisint8 = gtisint8
        self._images: list[torch.Tensor] = [None] * len(cameras)

        if preloaded_images is not None:
            # Background pre-loading already done — just assign from dict.
            # Pre-loaded tensors are always uint8; convert to float32 if needed.
            n_hit, n_miss = 0, 0

            def _assign(args):
                i, cam = args
                t = preloaded_images.get(cam.image_path)
                if t is not None:
                    if gtisint8:
                        self._images[i] = t
                    else:
                        self._images[i] = t.float() / 255.0
                    return True
                return False

            with ThreadPoolExecutor(max_workers=min(16, len(cameras))) as ex:
                results = list(ex.map(_assign, enumerate(cameras)))
            n_hit  = sum(results)
            n_miss = len(cameras) - n_hit

            # Fallback: load any missing images from disk
            if n_miss > 0:
                print(f"[CameraDataset] {n_hit} pre-loaded, {n_miss} loading from disk …")
                miss_args = [(i, cam) for i, (cam, hit) in enumerate(zip(cameras, results)) if not hit]

                def _load(args):
                    i, cam = args
                    img = PILImage.open(cam.image_path).convert("RGB")
                    W, H = cam.image_resolution
                    img = img.resize((W, H), PILImage.BILINEAR)
                    if gtisint8:
                        self._images[i] = torch.from_numpy(np.array(img, dtype=np.uint8)).permute(2, 0, 1)
                    else:
                        self._images[i] = torch.from_numpy(np.array(img, dtype=np.float32) / 255.0).permute(2, 0, 1)

                with ThreadPoolExecutor(max_workers=min(16, n_miss)) as ex:
                    list(ex.map(_load, miss_args))
            else:
                mode = "uint8" if gtisint8 else "float32"
                print(f"[CameraDataset] All {n_hit} images assigned from pre-load cache ({mode}).")
        else:
            mode = "uint8" if gtisint8 else "float32"
            print(f"[CameraDataset] Pre-loading {len(cameras)} images as {mode} into RAM …")

            def _load(args):
                i, cam = args
                img = PILImage.open(cam.image_path).convert("RGB")
                W, H = cam.image_resolution
                img = img.resize((W, H), PILImage.BILINEAR)
                if gtisint8:
                    arr = np.array(img, dtype=np.uint8)
                    self._images[i] = torch.from_numpy(arr).permute(2, 0, 1)
                else:
                    arr = np.array(img, dtype=np.float32) / 255.0
                    self._images[i] = torch.from_numpy(arr).permute(2, 0, 1)

            with ThreadPoolExecutor(max_workers=min(16, len(cameras))) as ex:
                list(ex.map(_load, enumerate(cameras)))
            print(f"[CameraDataset] Done.")

    def __len__(self):
        return len(self._images)

    def __getitem__(self, idx: int):
        return self._images[idx], idx          # (uint8 [3,H,W], flat_camera_index)


class TemporalBatchSampler(Sampler):
    """Yields batches of flat camera indices sampled from a random time step.

    Each call to __iter__ produces exactly `num_iters` batches of `batch_size`
    indices. Within each batch every index belongs to the same time step so
    that the renderer receives temporally consistent camera pairs.
    """

    def __init__(self, camdict_idx: dict, batch_size: int, num_iters: int, duration: int, windows: list = None):
        self.camdict_idx = camdict_idx   # {timeindex: [flat_camera_indices]}
        self.batch_size  = batch_size
        self.num_iters   = num_iters
        self.duration    = duration
        self.windows     = windows       # [(lo, hi), ...] frame windows, each for an equal share of iterations

    def __iter__(self):
        valid_times = [t for t, pool in self.camdict_idx.items() if pool]
        if self.windows:
            win_times = [[t for t in valid_times if lo <= t < hi] for lo, hi in self.windows]
        for i in range(self.num_iters):
            if self.windows:
                t = random.choice(win_times[min(i * len(self.windows) // self.num_iters, len(self.windows) - 1)])
            else:
                t = random.choice(valid_times)
            pool = self.camdict_idx[t]
            yield random.sample(pool, min(self.batch_size, len(pool)))

    def __len__(self):
        return self.num_iters


# TRAIN_DEPTH_SCR=1 → SCR with a soft per-pixel depth-centre test during dynamic training.
# Depth centre = alpha-weighted mean camera-space depth, rendered as colour [z, 1, 0] on a black background (differentiable).
def _depth_center_train(render, cam, pc, pipe, GRsetting, GRzer, rbf, black_bg, dynamic, sq=False):
    xyz = pc.get_xyz
    if dynamic:
        tp = (cam.timestamp - pc.get_trbfcenter).detach()
        m = pc._motion
        xyz = xyz + m[:, 0:3] * tp + m[:, 3:6] * tp * tp + m[:, 6:9] * tp * tp * tp
    W = cam.world_view_transform
    z = (torch.cat([xyz, torch.ones_like(xyz[:, :1])], 1) @ W)[:, 2:3]
    feats = torch.cat([z * z if sq else z, torch.ones_like(z), torch.zeros_like(z)], 1)
    old_dc = pc._features_dc
    pc._features_dc = feats
    pc.get_features = lambda *a, **k: feats
    try:
        out = render(cam, pc, pipe, black_bg, override_color=None, basicfunction=rbf,
                     GRsetting=GRsetting, GRzer=GRzer)["render"]
    finally:
        del pc.get_features
        pc._features_dc = old_dc
    acc = out[1]
    return out[0] / acc.clamp_min(1e-6), acc

# single-pass depth-centre SCR. One ch9 rasterization renders [rgb, z, 1, 0...]
# → colour, depth sum and accumulated alpha together (all differentiable); SCR composite C + (1-A)·static in torch.
def _scr_depth_1pass(render, cam, pc, pipe, rbf, static_rgb, Ds, As):
    from diff_gaussian_rasterization_ch9 import GaussianRasterizationSettings as _S9, GaussianRasterizer as _R9
    tp = (cam.timestamp - pc.get_trbfcenter).detach()
    m = pc._motion
    xyz = pc.get_xyz + m[:, 0:3] * tp + m[:, 3:6] * tp * tp + m[:, 6:9] * tp * tp * tp
    z = (torch.cat([xyz, torch.ones_like(xyz[:, :1])], 1) @ cam.world_view_transform)[:, 2:3]
    base = pc.get_features(tp, campos=cam.camera_center)
    feats = torch.cat([base, z, torch.ones_like(z), torch.zeros(z.shape[0], 4, device=z.device)], 1)
    old_dc = pc._features_dc
    pc._features_dc = feats
    pc.get_features = lambda *a, **k: feats
    try:
        pkg = render(cam, pc, pipe, torch.zeros(9, device="cuda"), override_color=None, basicfunction=rbf,
                     GRsetting=_S9, GRzer=_R9)
    finally:
        del pc.get_features
        pc._features_dc = old_dc
    out = pkg["render"]
    A = out[4].clamp(0, 1)
    img = out[0:3] + (1 - A)[None] * static_rgb
    Dd = out[3] / A.clamp_min(1e-6)
    eps = float(os.environ.get("DEPTH_SCR_EPS", "0.03")); tau = float(os.environ.get("DEPTH_SCR_TAU", "0.02"))
    w = torch.sigmoid((Dd - Ds * (1 + eps)) / (tau * Ds.clamp_min(1e-6)))
    w = w * (As > float(os.environ.get("DEPTH_SCR_AS", "0.5"))).float() * (A.detach() > 1e-3).float()
    pkg["render"] = (1 - w[None]) * img + w[None] * static_rgb
    pkg["_w"] = w.detach()
    return pkg

# fused depth-SCR blend with a hand-written backward. Depth gradients are passed only where the sigmoid
# is not saturated (w(1-w) >= 1e-3), so the rasterizer skips its per-Gaussian depth atomics everywhere else.
class _DepthBlend(torch.autograd.Function):
    @staticmethod
    def forward(ctx, c, dz, st, thr, inv):
        A = dz[1].clamp(0, 1)
        Zs = dz[0]
        Ac = A.clamp_min(1e-6)
        w = torch.sigmoid((Zs / Ac - thr) * inv) * ((A > 1e-3) & (inv > 0))   # gate fail (inv=0) → w=0, as in the render kernel
        ctx.save_for_backward(c, st, Zs, Ac, w, inv)
        return c + w[None] * (st - c)
    @staticmethod
    def backward(ctx, g):
        c, st, Zs, Ac, w, inv = ctx.saved_tensors
        gc = (1 - w)[None] * g
        dLdw = (g * (st - c)).sum(0)
        k = w * (1 - w)
        k = torch.where(k >= 1e-3, k, torch.zeros_like(k)) * inv * dLdw
        gdz = torch.stack([k / Ac, -k * Zs / (Ac * Ac)], 0)
        return gc, gdz, None, None, None

def train(dataset, opt, pipe, saving_iterations, debug_from, densify=0, duration=50, rgbfunction="rgbv1", rdpip="v2", preloaded_images=None, T_threshold=0.0001, static_opacity=False, dynamic_copy=None, trbf_scale_init=None, dynamic_window=None, dynamic_window_margin=0, dynamic_window_cont=0.0, dynamic_cull=False, static_cache_1pass=False, dynamic_cull_fast=False, dynamic_cull_eps=None, dynamic_cull_grace=500, s2d=None, dynamic_frame_schedule=None, dynamic_copy_center="start", inherit_tcenter=False, copy_flow=None, kf_frames=None, kf_vel_path=None):
    with open(os.path.join(dataset.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(dataset))))

    first_iter = 0
    render, GRsetting, GRzer = getrenderpip(rdpip)
    static_1pass = bool(static_cache_1pass)
    if static_1pass and rdpip != "train_ours_lite":
        print("[dynamic training] static_cache_1pass: only implemented for the lite trainer → 2-pass")
        static_1pass = False
    if static_1pass:
        from diff_gaussian_rasterization_ch3_bgimg import GaussianRasterizationSettings as GRsetting_1p
        from diff_gaussian_rasterization_ch3_bgimg import GaussianRasterizer as GRzer_1p
        print("[dynamic training] static_cache_1pass: dynamic rendered once over the cached static image")
    _dr = os.environ.get("STG_DENSIFY_RULE")   
    _dracc = None
    if _dr:
        assert _dr == "noC" and static_1pass, "STG_DENSIFY_RULE: noC, static_cache_1pass only"
        import diff_gaussian_rasterization_ch3_bgimg_diag as _drR
        from .densify_rule_stg import Acc as _DRAcc
        GRsetting_1p, GRzer_1p = _drR.GaussianRasterizationSettings, _drR.GaussianRasterizer
        _dracc = _DRAcc()
        print("[dynamic training] STG_DENSIFY_RULE=noC: densify candidates that are in-view coherent & cross-image conflicting are skipped")
    
    
    
    
    _cr = os.environ.get("STG_COSTREG"); _cr0 = None
    if _cr:
        _cr = _cr.split(","); _cr_lam, _cr_start = float(_cr[0]), int(_cr[1]) if len(_cr) > 1 else 3000
        _cr_flags = _cr[2] if len(_cr) > 2 else ""   
        print(f"[dynamic training] render-cost regularization: lambda {_cr_lam} from iter {_cr_start}")
    
    
    
    _tp = os.environ.get("STG_TPRUNE"); _tpacc = None
    if _tp:
        _tp = _tp.split(","); _tp_mode, _tp_thr = _tp[0], float(_tp[1]); _tp_its = [int(x) for x in _tp[2].split("+")]; _tp_it = _tp_its[-1]   
        _tp_pool = float(_tp[3]) if len(_tp) > 3 else 0.1
        _tp_win = int(_tp[4]) if len(_tp) > 4 else 1000; _tp_on_thr = float(_tp[5]) if len(_tp) > 5 else 1.0
        if _tp_mode == "sigl":                                          
            from .densify_rule_stg import Acc as _DRAcc
            _tpacc = _DRAcc(_tp_on_thr)
        elif _tp_mode != "op":
            assert static_1pass, "STG_TPRUNE sig: static_cache_1pass only"
            import diff_gaussian_rasterization_ch3_bgimg_diag as _drR
            from .densify_rule_stg import Acc as _DRAcc
            GRsetting_1p, GRzer_1p = _drR.GaussianRasterizationSettings, _drR.GaussianRasterizer
            _tpacc = _DRAcc(_tp_on_thr)
        print(f"[dynamic training] STG_TPRUNE {_tp_mode}: opacity < {_tp_thr} count at iter {_tp_its}" + (f", pool opacity < {_tp_pool}, window {_tp_win}, on αT ≥ {_tp_on_thr}" if _tpacc else ""))

    stab_ply_path = getattr(dataset, 'stab_ply_path', '')

    _quiet("use model {}".format(dataset.model))
    GaussianModel = getmodel(dataset.model) # gmodel, gmodelrgbonly

    gaussians = GaussianModel(dataset.sh_degree, rgbfunction)
    if _tpacc is not None:   
        _pp_orig = gaussians.prune_points
        def _pp_hook(mask, _o=_pp_orig):
            _tpacc.on_prune(mask)
            return _o(mask)
        gaussians.prune_points = _pp_hook
    gaussians.static_opacity = static_opacity   # ours1: skip trbf opacity modulation
    gaussians.inherit_tcenter = bool(inherit_tcenter)   # split/clone keep the parent's trbf_center, EMS uses the frame time
    if gaussians.inherit_tcenter:
        print("[dynamic training] inherit_tcenter: densified Gaussians keep the parent's time centre (EMS: the camera's frame)")
    gaussians.rbf_cull = bool(dynamic_cull) and dynamic_window != "box" and not static_opacity
    if gaussians.rbf_cull:
        print("[dynamic training] dynamic_cull: rasterizing only Gaussians with opacity x temporal weight >= 1/255")
    # --dynamic_cull_fast: compute motion/rotation/colour only for the Gaussians that pass the cull.
    # --dynamic_cull_eps: lossy cull threshold, dropped back to 1/255 right after opacity resets
    #   (reset_opacity caps opacity at 0.01; a larger threshold would cull every dynamic Gaussian
    #   and none could recover, since culled ones get no gradient).
    gaussians.rbf_cull_fast = gaussians.rbf_cull and bool(dynamic_cull_fast)
    _cull_eps = float(dynamic_cull_eps) if (gaussians.rbf_cull and dynamic_cull_eps) else 1.0 / 255.0
    gaussians.rbf_cull_eps = _cull_eps
    if gaussians.rbf_cull and (dynamic_cull_fast or dynamic_cull_eps):
        print(f"[dynamic training] dynamic_cull: fast={gaussians.rbf_cull_fast} eps={_cull_eps:.4f} "
              f"(1/255 for {dynamic_cull_grace} iters after each opacity reset)")
    gaussians.trbfslinit = -1*opt.trbfslinit #
    gaussians.preprocesspoints = opt.preprocesspoints
    gaussians.addsphpointsscale = opt.addsphpointsscale
    gaussians.raystart = opt.raystart





    rbfbasefunction = trbfunction
    # Tell Scene to skip PILtoTorch for train cameras; DataLoader loads them on-the-fly.
    dataset.deferred_train_images = True
    scene = Scene(dataset, gaussians, duration=duration, loader=dataset.loader)

    box_window = (dynamic_window == "box")
    if box_window and not (dynamic_copy is not None and dynamic_copy > 1
                           and stab_ply_path and os.path.exists(stab_ply_path)):
        raise ValueError("dynamic_window=box needs dynamic_copy > 1 and a stabilizer PLY")

    # Initialize static/dynamic split from stabilizer PLY
    static_gs = None
    if stab_ply_path and os.path.exists(stab_ply_path):
        static_gs = _load_static_and_reinit_dynamic(gaussians, stab_ply_path, opt,
                                                     duration=duration, dynamic_copy=dynamic_copy,
                                                     trbf_scale_init=trbf_scale_init,
                                                     box_window=box_window, copy_center=dynamic_copy_center,
                                                     kf_frames=kf_frames, kf_vel_path=kf_vel_path)
        if copy_flow and (copy_flow.get("pos") or copy_flow.get("vel")):
            if getattr(gaussians, "copy_meta", None) is None:
                raise ValueError("--copy_flow_pos / --copy_flow_vel need --dynamic_copy > 1")
            from .copy_flow import apply as _copy_flow_apply
            _views = set(copy_flow["views"])
            _cams = [c for c in scene.getTrainCameras() if c.image_name in _views and c.timestamp == 0]
            assert len(_cams) == len(_views), (copy_flow["views"], [c.image_name for c in _cams])
            _copy_flow_apply(gaussians, static_gs, _cams, copy_flow["tracks"], duration,
                             use_pos=bool(copy_flow.get("pos")), use_vel=bool(copy_flow.get("vel")))
    if box_window:
        gaussians.box_window    = True
        gaussians.box_p         = int(dynamic_copy)
        gaussians.box_duration  = int(duration)
        gaussians.box_nseg      = max(1, duration // dynamic_copy)
        gaussians.box_train_seg = None   # None → the segment owning the frame
        print(f"[dynamic training] dynamic_window=box: {gaussians.box_nseg} segments of {dynamic_copy} frames, "
              f"train margin={dynamic_window_margin}, continuity weight={dynamic_window_cont}")

    currentxyz = gaussians._xyz
    maxx, maxy, maxz = torch.amax(currentxyz[:,0]), torch.amax(currentxyz[:,1]), torch.amax(currentxyz[:,2])# z wrong...
    minx, miny, minz = torch.amin(currentxyz[:,0]), torch.amin(currentxyz[:,1]), torch.amin(currentxyz[:,2])


    if os.path.exists(opt.prevpath):
        print("load from " + opt.prevpath)
        reloadhelper(gaussians, opt, maxx, maxy, maxz,  minx, miny, minz)


    maxbounds = [maxx, maxy, maxz]
    minbounds = [minx, miny, minz]


    gaussians.training_setup(opt)
    if box_window:
        # trbf_center encodes the segment a Gaussian belongs to and trbf_scale is unused → freeze both
        for param_group in gaussians.optimizer.param_groups:
            if param_group["name"] in ("trbf_center", "trbf_scale"):
                param_group["lr"] = 0.0
    
    numchannel = 9 

    bg_color = [1, 1, 1] if dataset.white_background else [0 for i in range(numchannel)]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    #if freeze != 1:
    first_iter = 0
    first_iter += 1

    flag = 0
    flagtwo = 0
    depthdict = {}

    if opt.batch > 1:
        traincameralist = scene.getTrainCameras().copy()
        test_idx = getattr(dataset, 'test_idx', None)
        if test_idx is not None:
            test_cam_name = f"cam{test_idx:02d}"
            traincameralist = [c for c in traincameralist if c.image_name != test_cam_name]
        traincamdict = {}
        for i in range(duration): # 0 to 4, -> (0.0, to 0.8)
            traincamdict[i] = [cam for cam in traincameralist if cam.timestamp == i/duration]
    
    
    if gaussians.ts is None :
        H,W = traincameralist[0].image_height, traincameralist[0].image_width
        gaussians.ts = torch.ones(1,1,H,W).cuda()

    # ── caching_filtering: pre-render filtered static per camera ─────────────
    dynamic_refiner_render_mode = getattr(opt, "dynamic_refiner_render_mode", "fine")
    _rm = getattr(opt, "render_mode", "fine")
    # render_mode "fast" → tile-skip cannot flow gradients; fall back to static_caching in training
    # render_mode "static_caching" → explicitly uses static_caching in both training and rendering
    # render_mode "fast2" → training uses per-iteration tile-skip (forward_fast hook)
    if dynamic_refiner_render_mode == "fine" and _rm == "fast":
        dynamic_refiner_render_mode = "caching"
        print(f"[dynamic training] render_mode='fast' → training uses static_caching (tile-skip replaced by per-camera precomputed)")
    elif dynamic_refiner_render_mode == "fine" and _rm == "static_caching":
        dynamic_refiner_render_mode = "caching"
        print(f"[dynamic training] render_mode='static_caching' → training uses static_caching (per-camera precomputed)")
    _train_fast2 = (dynamic_refiner_render_mode == "fine" and _rm == "fast2")
    if _train_fast2:
        print(f"[dynamic training] render_mode='fast2' → training uses per-iteration tile-skip (forward_fast)")
    static_rgb_cache = None   # {image_name: (3,H,W) CUDA tensor}
    black_bg_3ch = torch.zeros(3, dtype=torch.float32, device="cuda")
    white_bg_3ch = torch.ones(3,  dtype=torch.float32, device="cuda")

    
    _fast2_fwd_C      = None
    _fast2_fwd_C_fast = None
    _fast2_orig_fn    = None
    _fast2_lum_thr    = None
    _fast2_H = _fast2_W = _fast2_n_ty = _fast2_n_tx = _fast2_block = None
    _fast2_train_state = {"skip_mask": torch.Tensor(), "prev_frames": {}}  # prev_frames: {image_name: tensor}

    def _fast2_compute_skip_mask(dyn_render):
        lum = (0.2126 * dyn_render[0] + 0.7152 * dyn_render[1]
               + 0.0722 * dyn_render[2])
        tile_lum = torch.zeros(_fast2_n_ty, _fast2_n_tx, device="cuda")
        for ty in range(_fast2_n_ty):
            for tx in range(_fast2_n_tx):
                y0, y1 = ty * _fast2_block, min((ty + 1) * _fast2_block, _fast2_H)
                x0, x1 = tx * _fast2_block, min((tx + 1) * _fast2_block, _fast2_W)
                tile_lum[ty, tx] = lum[y0:y1, x0:x1].mean()
        return (tile_lum < _fast2_lum_thr).flatten().contiguous()

    def _fast2_hook(*args):
        prev = _fast2_train_state.get("_cur_prev")
        mask = _fast2_train_state["skip_mask"]
        result = _fast2_fwd_C_fast.rasterize_gaussians(
            *args,
            skip_tile_mask=mask if prev is not None else torch.Tensor(),
            prev_frame=prev if prev is not None else torch.Tensor(),
        )
        return result

    if _train_fast2:
        import forward_lite._C as _fast2_fwd_C
        import forward_fast._C as _fast2_fwd_C_fast
        _fast2_orig_fn = _fast2_fwd_C.rasterize_gaussians
        _fast2_lum_thr = getattr(opt, "fast_luminance_threshold",
                                 getattr(opt, "fast_luminance_threshold", 0.02))
        
        _fast2_H   = traincameralist[0].image_height
        _fast2_W   = traincameralist[0].image_width
        _fast2_block = 16
        _fast2_n_ty  = (_fast2_H + _fast2_block - 1) // _fast2_block
        _fast2_n_tx  = (_fast2_W + _fast2_block - 1) // _fast2_block
        print(f"[dynamic training] fast2: tile grid={_fast2_n_ty}×{_fast2_n_tx}, "
              f"lum_thr={_fast2_lum_thr}, H={_fast2_H} W={_fast2_W}")

    if dynamic_refiner_render_mode in ("caching", "caching_filtering") and static_gs is not None:
        mode_label = dynamic_refiner_render_mode
        with torch.no_grad():
            render_static = static_gs  # default: no filtering

            if dynamic_refiner_render_mode == "caching_filtering":
                # Visibility union across all unique cameras at t=0, then filter
                unique_cams = {c.image_name: c for c in traincamdict[0]}.values()
                vis_union = None
                n_dyn = gaussians.get_xyz.shape[0]
                for cam in unique_cams:
                    _rt = CombinedGaussians(gaussians, static_gs)
                    _vis = render(cam, _rt, pipe, background,
                                  override_color=None, basicfunction=rbfbasefunction,
                                  GRsetting=GRsetting, GRzer=GRzer)["visibility_filter"]
                    stat_vis = _vis[n_dyn:]
                    vis_union = stat_vis if vis_union is None else (vis_union | stat_vis)
                render_static = static_gs.filter(vis_union)
                print(f"[dynamic training] {mode_label}: static {static_gs.n} → {render_static.n} "
                      f"({100*render_static.n/static_gs.n:.1f}% kept)")

            # Pre-render static for every unique camera (extrinsics fixed per camera name)
            # Use black 3-channel bg: ch3 rasterizer expects 3-ch, and we'll composite later
            print(f"[dynamic training] {mode_label}: building static RGB cache...")
            static_rgb_cache = {}
            seen = set()
            for cam in traincameralist:
                if cam.image_name in seen:
                    continue
                seen.add(cam.image_name)
                render_static._view_cam_center = cam.camera_center
                static_rgb_cache[cam.image_name] = render(
                    cam, render_static, pipe, black_bg_3ch,
                    override_color=None, basicfunction=rbfbasefunction,
                    GRsetting=GRsetting, GRzer=GRzer,
                )["render"].clamp(0, 1).detach()
        print(f"[dynamic training] {mode_label}: cached static RGB for {len(static_rgb_cache)} cameras")
        static_depth_cache = None
        _dscr_par = {}
        if os.environ.get("TRAIN_DEPTH_SCR") or os.environ.get("TRAIN_DEPTH_SCR_1P") or os.environ.get("TRAIN_DEPTH_SCR_DZ"):
            static_depth_cache = {}; static_depth_cv = {}
            with torch.no_grad():
                for cam in traincameralist:
                    if cam.image_name in static_depth_cache:
                        continue
                    render_static._view_cam_center = cam.camera_center
                    static_depth_cache[cam.image_name] = _depth_center_train(
                        render, cam, render_static, pipe, GRsetting, GRzer, rbfbasefunction, black_bg_3ch, False)
                    if os.environ.get("DEPTH_SCR_CV"):   # static depth spread along the ray (std/mean); depth test only where the static surface is sharp
                        _Dsq = _depth_center_train(render, cam, render_static, pipe, GRsetting, GRzer, rbfbasefunction, black_bg_3ch, False, sq=True)[0]
                        _D0 = static_depth_cache[cam.image_name][0]
                        static_depth_cv[cam.image_name] = (_Dsq - _D0 * _D0).clamp_min(0).sqrt() / _D0.clamp_min(1e-6)
            print(f"[dynamic training] TRAIN_DEPTH_SCR: cached static depth centre for {len(static_depth_cache)} cameras")

    scene.recordpoints(0, "start training")

    # ── STATIC_TRAIN=1 → static Gaussians also optimized in dynamic training (w/o SCR variant).
    # Params xyz / rgb / opacity / scale / rotation get Adam steps every iteration at the LR of the end of the
    # snapshot stage (kf_after_stab 3DGS run: xyz = position_lr_final × extent, f_dc 0.0025 in SH units → ×SH_C0
    # in RGB units, opacity 0.025, scaling 0.005, rotation 0.001). No densify/prune, no temporal params. Default off.
    static_opt = None
    if os.environ.get("STATIC_TRAIN") == "1" and static_gs is not None:
        assert static_rgb_cache is None and not (s2d or {}).get("s2d_iters"), "STATIC_TRAIN: joint (fine) rendering only, no s2d"
        _ext = float(os.environ.get("STATIC_EXTENT") or getattr(gaussians, "spatial_lr_scale", 0) or 0)
        assert _ext > 0, "STATIC_TRAIN: extent unknown (set STATIC_EXTENT)"
        for _n in ("_xyz", "_features_dc", "_opacity_raw", "_scaling_raw", "_rotation_raw"):
            setattr(static_gs, _n, torch.nn.Parameter(getattr(static_gs, _n).detach().clone().requires_grad_(True)))
        _lr = {"xyz": 0.0000016 * _ext, "f_dc": 0.0025 * 0.28209479177387814, "opacity": 0.025, "scaling": 0.005, "rotation": 0.001}
        static_opt = torch.optim.Adam([
            {"params": [static_gs._xyz], "lr": _lr["xyz"]}, {"params": [static_gs._features_dc], "lr": _lr["f_dc"]},
            {"params": [static_gs._opacity_raw], "lr": _lr["opacity"]}, {"params": [static_gs._scaling_raw], "lr": _lr["scaling"]},
            {"params": [static_gs._rotation_raw], "lr": _lr["rotation"]}], lr=0.0, eps=1e-15)
        print(f"[dynamic training] STATIC_TRAIN: {static_gs.n} static Gaussians optimized every iteration, extent {_ext:.4f}, lr {_lr}", flush=True)

    # ── static -> dynamic switch ──────────────────────
    s2d = s2d or {}
    s2d_iters = sorted(int(x) for x in str(s2d.get("s2d_iters") or "").split(",") if x.strip())
    s2d_ratio = float(s2d.get("s2d_ratio") or 0.01)
    s2d_score = s2d.get("s2d_score") or "incons"
    s2d_views = int(s2d.get("s2d_views") or 64)
    static_keep_idx = None
    if s2d_iters and static_gs is not None:
        static_keep_idx = torch.arange(static_gs.n, device="cuda")
        print(f"[s2d] static->dynamic switch at dynamic iters {s2d_iters}, ratio {s2d_ratio}, "
              f"score {s2d_score}, {s2d_views} views")

    def _s2d_switch(it):
        """Move the static Gaussians that the images pull in time-inconsistent ways to the dynamic set."""
        nonlocal static_gs, static_rgb_cache, static_keep_idx
        n_s = static_gs.n
        st = static_gs.filter(torch.ones(n_s, dtype=torch.bool, device="cuda"))
        st._xyz = static_gs._xyz.detach().clone().requires_grad_(True)
        g_sum = torch.zeros((n_s, 3), device="cuda"); g_norm = torch.zeros(n_s, device="cuda")
        seen = torch.zeros(n_s, device="cuda")
        cams = [all_cameras_flat[i] for i in np.linspace(0, len(all_cameras_flat) - 1,
                                                          min(s2d_views, len(all_cameras_flat))).astype(int)]
        cam_idx = {id(c): i for i, c in enumerate(all_cameras_flat)}
        n_dyn = gaussians.get_xyz.shape[0]
        for cam in cams:
            gt = _cam_dataset._images[cam_idx[id(cam)]].cuda().float()
            gt = gt / 255.0 if gt.max() > 1.0 else gt
            st._xyz.grad = None
            pkg = render(cam, CombinedGaussians(gaussians, st), pipe, background,
                         override_color=None, basicfunction=rbfbasefunction, GRsetting=GRsetting, GRzer=GRzer)
            l1_loss(pkg["render"], gt).backward()
            vis = (pkg["radii"][n_dyn:] > 0).float()
            g = st._xyz.grad.detach()
            g_sum += g; g_norm += g.norm(dim=1); seen += vis
        gaussians.optimizer.zero_grad(set_to_none=True)
        if s2d_score == "norm":
            score = g_norm / seen.clamp(min=1)
        else:   # incons: pull that cancels out over time
            score = (g_norm - g_sum.norm(dim=1)) / seen.clamp(min=1)
        score[seen < 3] = -1
        k = int(n_s * s2d_ratio)
        move = torch.zeros(n_s, dtype=torch.bool, device="cuda")
        move[torch.topk(score, k).indices] = True
        with torch.no_grad():
            src = static_gs.filter(move)
            N = src.n
            tsl = -1.0 * opt.trbfslinit if opt.trbfslinit != 0 else 0.0
            gaussians.densification_postfix(
                src._xyz.clone(), src._features_dc.clone(), src._opacity_raw.clone(), src._scaling_raw.clone(),
                src._rotation_raw.clone(),
                torch.rand((N, 1), device="cuda"), torch.full((N, 1), tsl, device="cuda"),
                torch.zeros((N, 9), device="cuda"), torch.zeros((N, 4), device="cuda"))
            gaussians.zero_gradient_cache()
            static_gs = static_gs.filter(~move)
            static_keep_idx = static_keep_idx[~move]
            if static_rgb_cache is not None:
                for cam in traincameralist:
                    if cam.image_name in static_rgb_cache:
                        static_gs._view_cam_center = cam.camera_center
                        static_rgb_cache[cam.image_name] = render(
                            cam, static_gs, pipe, black_bg_3ch, override_color=None, basicfunction=rbfbasefunction,
                            GRsetting=GRsetting, GRzer=GRzer)["render"].clamp(0, 1).detach()
        print(f"[s2d] iter {it}: moved {N} static -> dynamic (score min {score[move].min().item():.3e}); "
              f"static {n_s} -> {static_gs.n}, dynamic {n_dyn} -> {gaussians.get_xyz.shape[0]}", flush=True)
        scene.recordpoints(it, f"s2d moved {N}")

                                                            
    flagems = 0  
    emscnt = 0
    lossdiect = {}
    ssimdict = {}
    depthdict = {}
    validdepthdict = {}
    emsstartfromiterations = opt.emsstart   

    with torch.no_grad():
        timeindex = 0 # 0 to 49
        viewpointset = traincamdict[timeindex]
        for viewpoint_cam in viewpointset:
            render_target = CombinedGaussians(gaussians, static_gs) if static_gs is not None else gaussians
            if os.environ.get("STG_DEBUG_DUMP"):   # diagnosis: dump what the initial EMS render rasterizes
                _t = viewpoint_cam.timestamp
                _tp = (_t - gaussians.get_trbfcenter).detach()
                _m = gaussians._motion.detach()
                _xyz = (gaussians.get_xyz + _m[:, 0:3] * _tp + _m[:, 3:6] * _tp ** 2 + _m[:, 6:9] * _tp ** 3).detach()
                np.savez(os.environ["STG_DEBUG_DUMP"], xyz=_xyz.cpu().numpy(), scale=gaussians.get_scaling.detach().cpu().numpy(),
                         rot=gaussians.get_rotation(_tp).detach().cpu().numpy(), opa=gaussians.get_opacity.detach().cpu().numpy(),
                         motion=_m.cpu().numpy(), tcenter=gaussians.get_trbfcenter.detach().cpu().numpy(),
                         static_xyz=(static_gs.get_xyz.detach().cpu().numpy() if static_gs is not None else np.zeros((0, 3))),
                         static_scale=(static_gs.get_scaling.detach().cpu().numpy() if static_gs is not None else np.zeros((0, 3))),
                         cam=viewpoint_cam.image_name, t=_t, W=viewpoint_cam.image_width, H=viewpoint_cam.image_height,
                         wvt=viewpoint_cam.world_view_transform.cpu().numpy(), fpt=viewpoint_cam.full_proj_transform.cpu().numpy())
                print(f"[debug] dumped initial EMS render inputs → {os.environ['STG_DEBUG_DUMP']}", flush=True)
            render_pkg = render(viewpoint_cam, render_target, pipe, background,  override_color=None,  basicfunction=rbfbasefunction, GRsetting=GRsetting, GRzer=GRzer)
            
            _, depthH, depthW = render_pkg["depth"].shape
            borderH = int(depthH/2)
            borderW = int(depthW/2)

            midh =  int(viewpoint_cam.image_height/2)
            midw =  int(viewpoint_cam.image_width/2)
            
            depth = render_pkg["depth"]
            slectemask = (depth != 15.0) & torch.isfinite(depth)   # non-finite depth made depthmax inf → EMS points at NaN (Technicolor)
            _nonfinite = int((~torch.isfinite(depth)).sum().item())
            if _nonfinite:
                print(f"[ems_depth] {viewpoint_cam.image_name}: {_nonfinite} non-finite depth pixels ignored", flush=True)

            valid_depth = depth[slectemask]
            if valid_depth.numel() > 0:
                validdepthdict[viewpoint_cam.image_name] = torch.median(valid_depth).item()
                depthdict[viewpoint_cam.image_name] = torch.amax(valid_depth).item()
            else:
                validdepthdict[viewpoint_cam.image_name] = 1.0
                depthdict[viewpoint_cam.image_name] = 15.0
    
    if densify == 1 or  densify == 2: 
        zmask = gaussians._xyz[:,2] < 4.5  
        gaussians.prune_points(zmask) 
        torch.cuda.empty_cache()


    selectedlength = 2
    lasterems = 0
    gtisint8 = getgtisint8()

    # ── DataLoader setup ──────────────────────────────────────────────────────
    # Build a flat camera list and per-time index maps for the sampler.
    all_cameras_flat = traincameralist
    cam_to_flat_idx  = {id(cam): i for i, cam in enumerate(all_cameras_flat)}
    traincamdict_idx = {
        t: [cam_to_flat_idx[id(cam)] for cam in cams]
        for t, cams in traincamdict.items()
    }
    _cam_dataset = CameraDataset(all_cameras_flat, gtisint8=(gtisint8 == 1), preloaded_images=preloaded_images)
    # dynamic_frame_schedule "0-50,25-100,...": iteration share k samples only frames [lo, hi) of window k
    _windows = None
    if dynamic_frame_schedule:
        _windows = [tuple(int(x) for x in w.split("-")) for w in dynamic_frame_schedule.split(",")]
        print(f"[dynamic training] dynamic_frame_schedule: {len(_windows)} windows {_windows}, "
              f"{opt.iterations // len(_windows)} iterations each")
    _cam_sampler = TemporalBatchSampler(
        traincamdict_idx, opt.batch, opt.iterations, duration, windows=_windows
    )
    _num_workers = getattr(opt, "num_workers", 4)
    loader = DataLoader(
        _cam_dataset,
        batch_sampler=_cam_sampler,
        num_workers=_num_workers,
        pin_memory=(_num_workers > 0),
        persistent_workers=(_num_workers > 0),
        prefetch_factor=4 if _num_workers > 0 else None,
    )
    # Free pre-loaded tensors — DataLoader workers read from disk on demand.
    # Also set T_threshold on every training camera.
    for cam in all_cameras_flat:
        cam.original_image = None
        cam.T_threshold = T_threshold
    torch.cuda.empty_cache()
    # ─────────────────────────────────────────────────────────────────────────

    # ── Profiling setup ───────────────────────────────────────────────────────
    _PROFILE_ITERS  = 100   # measure these many iterations then print & stop
    _PROFILE_WARMUP = 10    # skip first N iters (CUDA JIT warmup)
    _prof_enabled = getattr(opt, "profile", False)
    _prof_times   = {"dataload": [], "gt_transfer": [], "render": [], "loss": [], "backward": [], "grad_misc": []}
    _prof_iter_start = None
    # ─────────────────────────────────────────────────────────────────────────

    # progress_bar starts here so pre-loading time is excluded from elapsed
    progress_bar = tqdm(range(0, opt.iterations), desc="Training progress")

    _loader_iter = iter(loader)
    for iteration in range(1, opt.iterations + 1):
        _hidpen = None
        if iteration in s2d_iters and static_gs is not None:
            _s2d_switch(iteration)
        # ── Dataload timing ───────────────────────────────────────────────────
        if _prof_enabled:
            torch.cuda.synchronize()
            _t0 = time.time()
        gt_images_batch, cam_indices_batch = next(_loader_iter)
        if _prof_enabled and iteration > _PROFILE_WARMUP:
            torch.cuda.synchronize()
            _prof_times["dataload"].append(time.time() - _t0)

        if iteration == opt.emsstart:
            flagems = 1  # start ems

        iter_start.record()
        gaussians.update_learning_rate(iteration)
        if _cull_eps > 1.0 / 255.0:
            _R = getattr(opt, 'dyn_opacity_reset_interval', 3000)
            _in_grace = (_R and iteration < opt.densify_until_iter + dynamic_cull_grace
                         and iteration >= _R and (iteration % _R) < dynamic_cull_grace)
            gaussians.rbf_cull_eps = 1.0 / 255.0 if _in_grace else _cull_eps

        if (iteration - 1) == debug_from:
            pipe.debug = True
        if gaussians.rgbdecoder is not None:
            gaussians.rgbdecoder.train()

        gaussians.zero_gradient_cache()
        # Recover viewpointset for EMS tracking from the cameras' timestamps.
        cur_t = round(all_cameras_flat[cam_indices_batch[0].item()].timestamp * duration)
        viewpointset = traincamdict[cur_t]
        if box_window:
            # one segment per iteration: the owner of cur_t, or (with margin) a neighbour
            # whose extended training range also covers cur_t.
            _p, _nseg = gaussians.box_p, gaussians.box_nseg
            _owner = min(cur_t // _p, _nseg - 1)
            _cands = [_owner]
            for _k in (_owner - 1, _owner + 1):
                if 0 <= _k < _nseg:
                    _end = (_k + 1) * _p - 1 if _k < _nseg - 1 else duration - 1
                    if _k * _p - dynamic_window_margin <= cur_t <= _end + dynamic_window_margin:
                        _cands.append(_k)
            gaussians.box_train_seg = random.choice(_cands)

        for i in range(len(cam_indices_batch)):
            viewpoint_cam = all_cameras_flat[cam_indices_batch[i].item()]

            # ── GT transfer timing ────────────────────────────────────────────
            if _prof_enabled and iteration > _PROFILE_WARMUP:
                torch.cuda.synchronize()
                _t0 = time.time()
            if gtisint8 == 1:
                gt_image = gt_images_batch[i].cuda(non_blocking=True).float() / 255.0
            else:
                gt_image = gt_images_batch[i].cuda(non_blocking=True)
            if _prof_enabled and iteration > _PROFILE_WARMUP:
                torch.cuda.synchronize()
                _prof_times["gt_transfer"].append(time.time() - _t0)

            # ── Render timing ─────────────────────────────────────────────────
            if _prof_enabled and iteration > _PROFILE_WARMUP:
                torch.cuda.synchronize()
                _t0 = time.time()

            n_dyn = gaussians.get_xyz.shape[0]
            if _train_fast2:
                
                # 1) dynamic-only render (original rasterizer) → skip_mask
                with torch.no_grad():
                    _dyn_cur = render(viewpoint_cam, gaussians, pipe, black_bg_3ch,
                                      override_color=None, basicfunction=rbfbasefunction,
                                      GRsetting=GRsetting, GRzer=GRzer)["render"].clamp(0, 1)
                _fast2_train_state["skip_mask"] = _fast2_compute_skip_mask(_dyn_cur)
                _fast2_train_state["_cur_prev"] = _fast2_train_state["prev_frames"].get(
                    viewpoint_cam.image_name)

                
                _fast2_fwd_C.rasterize_gaussians = _fast2_hook
                render_target = CombinedGaussians(gaussians, static_gs) if static_gs is not None else gaussians
                render_pkg = render(viewpoint_cam, render_target, pipe, background,
                                    override_color=None, basicfunction=rbfbasefunction,
                                    GRsetting=GRsetting, GRzer=GRzer)
                _fast2_fwd_C.rasterize_gaussians = _fast2_orig_fn

                
                _fast2_train_state["prev_frames"][viewpoint_cam.image_name] =\
                    render_pkg["render"].detach().clone()

                image, viewspace_point_tensor, visibility_filter, radii = getrenderparts(render_pkg)
                viewspace_point_tensor_full = viewspace_point_tensor
                if static_gs is not None:
                    visibility_filter = visibility_filter[:n_dyn]
                    radii             = radii[:n_dyn]

            elif static_1pass and static_rgb_cache is not None and viewpoint_cam.image_name in static_rgb_cache:
                # caching, 1 pass: cached static image is the per-pixel background of the
                # rasterizer (diff_gaussian_rasterization_ch3_bgimg) → C + T * static directly.
                if os.environ.get("TRAIN_DEPTH_SCR_DZ"):   # single pass, CUDA rasterizer outputs depth sum + alpha
                    from diff_gaussian_rasterization_ch3_bgimg_dz import GaussianRasterizationSettings as _Sdz, GaussianRasterizer as _Rdz
                    _Ds, _As = static_depth_cache[viewpoint_cam.image_name]
                    _st = static_rgb_cache[viewpoint_cam.image_name]
                    render_pkg_b = render(viewpoint_cam, gaussians, pipe, _st, override_color=None,
                                          basicfunction=rbfbasefunction, GRsetting=_Sdz, GRzer=_Rdz)
                    _key = viewpoint_cam.image_name
                    if os.environ.get("DEPTH_SCR_GATE_REFRESH") and iteration % int(os.environ["DEPTH_SCR_GATE_REFRESH"]) == 0:
                        _dscr_par.clear()   # recompute per-camera gates as the dynamic model changes
                    if _key not in _dscr_par:   # per-camera constants: threshold and 1/(tau*Ds), 0 where the static gate fails
                        _gate = _As > float(os.environ.get("DEPTH_SCR_AS", "0.5"))
                        if os.environ.get("DEPTH_SCR_F0GATE"):   # no depth test where dynamic covers the pixel at frame 0 (same as render.py)
                            import copy as _cp
                            _c0 = _cp.copy(viewpoint_cam); _c0.timestamp = float(os.environ.get("DEPTH_SCR_F0T", "0.0"))
                            with torch.no_grad():
                                _A0 = _depth_center_train(render, _c0, gaussians, pipe, GRsetting, GRzer, rbfbasefunction, black_bg_3ch, True)[1]
                            _cov = (_A0 > float(os.environ["DEPTH_SCR_F0GATE"])).float()
                            _dl = int(os.environ.get("DEPTH_SCR_F0DIL", "0"))
                            if _dl > 0:
                                _cov = torch.nn.functional.max_pool2d(_cov[None, None], 2 * _dl + 1, 1, _dl)[0, 0]
                            _gate = _gate & (_cov < 0.5)
                        if os.environ.get("DEPTH_SCR_CV"):
                            _gate = _gate & (static_depth_cv[_key] < float(os.environ["DEPTH_SCR_CV"]))
                        if os.environ.get("DEPTH_SCR_PGATE"):   # no depth test where dynamic covers the pixel persistently over time (static-compensating dynamics, not a moving object)
                            import copy as _cp
                            _K = int(os.environ["DEPTH_SCR_PGATE"]); _pc = torch.zeros_like(_Ds)
                            for _k in range(_K):
                                _ck = _cp.copy(viewpoint_cam); _ck.timestamp = _k / _K
                                with torch.no_grad():
                                    _pc += (_depth_center_train(render, _ck, gaussians, pipe, GRsetting, GRzer, rbfbasefunction, black_bg_3ch, True)[1]
                                            > float(os.environ.get("DEPTH_SCR_PGATE_THR", "0.5"))).float()
                            _gate = _gate & (_pc / _K < float(os.environ.get("DEPTH_SCR_PGATE_FRAC", "0.5")))
                        _dscr_par[_key] = (_Ds * (1 + float(os.environ.get("DEPTH_SCR_EPS", "0.03"))),
                                           torch.where(_gate, 1.0 / (float(os.environ.get("DEPTH_SCR_TAU", "0.02")) * _Ds.clamp_min(1e-6)), torch.zeros_like(_Ds)))
                    if os.environ.get("DEPTH_SCR_COMPARE") and (iteration % 500 == 1):   # debug: dz path vs 2-pass path on the same camera
                        _thr, _inv = _dscr_par[_key]
                        _dz = render_pkg_b["depth"]; _A = _dz[1].clamp(0, 1)
                        _w1 = torch.sigmoid((_dz[0] / _A.clamp_min(1e-6) - _thr) * _inv) * (_A > 1e-3)
                        _img1 = render_pkg_b["render"] + _w1[None] * (_st - render_pkg_b["render"])
                        _pk2 = render(viewpoint_cam, gaussians, pipe, _st, override_color=None, basicfunction=rbfbasefunction, GRsetting=GRsetting_1p, GRzer=GRzer_1p)
                        _Dd2, _Ad2 = _depth_center_train(render, viewpoint_cam, gaussians, pipe, GRsetting, GRzer, rbfbasefunction, black_bg_3ch, True)
                        _w2 = torch.sigmoid((_Dd2 - _thr) * _inv) * (_Ad2.detach() > 1e-3)
                        _img2 = _pk2["render"] + _w2[None] * (_st - _pk2["render"])
                        _gt = torch.rand(_img1.shape, device=_img1.device, generator=torch.Generator(device=_img1.device).manual_seed(0))
                        _ps = [p for p in (gaussians._xyz, gaussians._features_dc, gaussians._opacity) if p.requires_grad]
                        _g1 = torch.autograd.grad((_img1 * _gt).mean(), _ps, retain_graph=True, allow_unused=True)
                        _g2 = torch.autograd.grad((_img2 * _gt).mean(), _ps, retain_graph=True, allow_unused=True)
                        _rel = [float(((a - b).norm() / (b.norm() + 1e-12)).item()) if (a is not None and b is not None) else -1 for a, b in zip(_g1, _g2)]
                        print(f"\n[dscr_cmp] it{iteration} img maxdiff {float((_img1 - _img2).abs().max()):.2e} mean {float((_img1 - _img2).abs().mean()):.2e} "
                              f"Zs/Dd2 {float((_dz[0] / _A.clamp_min(1e-6) - _Dd2).abs().mean()):.2e} A {float((_A - _Ad2).abs().max()):.2e} "
                              f"w {float((_w1 - _w2).abs().max()):.2e} grad rel xyz/fdc/op {_rel}", flush=True)
                    if os.environ.get("DEPTH_BLEND_PLAIN"):   # debug: same blend with plain autograd ops
                        _thr, _inv = _dscr_par[_key]; _dz = render_pkg_b["depth"]; _A = _dz[1].clamp(0, 1)
                        _w = torch.sigmoid((_dz[0] / _A.clamp_min(1e-6) - _thr) * _inv) * ((_A > 1e-3) & (_inv > 0))
                        render_pkg_b["render"] = render_pkg_b["render"] + _w[None] * (_st - render_pkg_b["render"])
                    else:
                        _thr_c, _inv_c = _dscr_par[_key]
                        if os.environ.get("DEPTH_SCR_TAU_START"):   # tau annealing (wide sigmoid early so dynamic Gaussians far behind the static depth still get a depth gradient and can move in front)
                            _t0 = float(os.environ["DEPTH_SCR_TAU_START"]); _t1 = float(os.environ.get("DEPTH_SCR_TAU", "0.02"))
                            _pr = min(1.0, iteration / max(1.0, float(os.environ.get("DEPTH_SCR_TAU_ANNEAL", "0.5")) * opt.iterations))
                            _inv_c = _inv_c * (_t1 / (_t0 * (_t1 / _t0) ** _pr))
                        render_pkg_b["render"] = _DepthBlend.apply(render_pkg_b["render"], render_pkg_b["depth"], _st, _thr_c, _inv_c)
                        if os.environ.get("DEPTH_SCR_HIDPEN"):   # penalise dynamic alpha where the depth test hides it (hidden content gets no colour gradient and would otherwise linger as junk visible from other views)
                            _dzv = render_pkg_b["depth"]; _Ah = _dzv[1].clamp(0, 1)
                            with torch.no_grad():
                                _wh = torch.sigmoid((_dzv[0] / _Ah.clamp_min(1e-6) - _thr_c) * _inv_c) * ((_Ah > 1e-3) & (_inv_c > 0)).float()
                            _hidpen = (_wh * _Ah).mean()
                elif os.environ.get("TRAIN_DEPTH_SCR_1P"):
                    _Ds, _As = static_depth_cache[viewpoint_cam.image_name]
                    render_pkg_b = _scr_depth_1pass(render, viewpoint_cam, gaussians, pipe, rbfbasefunction,
                                                    static_rgb_cache[viewpoint_cam.image_name], _Ds, _As)
                else:
                    render_pkg_b = render(viewpoint_cam, gaussians, pipe, static_rgb_cache[viewpoint_cam.image_name],
                                          override_color=None, basicfunction=rbfbasefunction,
                                          GRsetting=GRsetting_1p, GRzer=GRzer_1p)
                image = render_pkg_b["render"]
                if os.environ.get("TRAIN_DEPTH_SCR"):
                    _Ds, _As = static_depth_cache[viewpoint_cam.image_name]
                    _Dd, _Ad = _depth_center_train(render, viewpoint_cam, gaussians, pipe, GRsetting, GRzer,
                                                   rbfbasefunction, black_bg_3ch, True)
                    _eps = float(os.environ.get("DEPTH_SCR_EPS", "0.03")); _tau = float(os.environ.get("DEPTH_SCR_TAU", "0.02"))
                    _w = torch.sigmoid((_Dd - _Ds * (1 + _eps)) / (_tau * _Ds.clamp_min(1e-6)))
                    _w = _w * (_As > float(os.environ.get("DEPTH_SCR_AS", "0.5"))).float() * (_Ad.detach() > 1e-3).float()
                    image = (1 - _w[None]) * image + _w[None] * static_rgb_cache[viewpoint_cam.image_name]
                viewspace_point_tensor      = render_pkg_b["viewspace_points"]
                viewspace_point_tensor_full = viewspace_point_tensor
                visibility_filter           = render_pkg_b["visibility_filter"]
                radii                       = render_pkg_b["radii"]
            elif static_rgb_cache is not None and viewpoint_cam.image_name in static_rgb_cache:
                # caching: render dynamic only (2×), composite with cached static
                render_pkg_b = render(viewpoint_cam, gaussians, pipe, black_bg_3ch,
                                      override_color=None, basicfunction=rbfbasefunction,
                                      GRsetting=GRsetting, GRzer=GRzer)
                render_pkg_w = render(viewpoint_cam, gaussians, pipe, white_bg_3ch,
                                      override_color=None, basicfunction=rbfbasefunction,
                                      GRsetting=GRsetting, GRzer=GRzer)
                dyn_b = render_pkg_b["render"]
                transmittance = (render_pkg_w["render"] - dyn_b).clamp(0, 1)
                image = dyn_b + transmittance * static_rgb_cache[viewpoint_cam.image_name]
                viewspace_point_tensor      = render_pkg_b["viewspace_points"]
                viewspace_point_tensor_full = viewspace_point_tensor
                visibility_filter           = render_pkg_b["visibility_filter"]
                radii                       = render_pkg_b["radii"]
            else:
                render_target = CombinedGaussians(gaussians, static_gs) if static_gs is not None else gaussians
                render_pkg = render(viewpoint_cam, render_target, pipe, background,
                                    override_color=None, basicfunction=rbfbasefunction,
                                    GRsetting=GRsetting, GRzer=GRzer)
                image, viewspace_point_tensor, visibility_filter, radii = getrenderparts(render_pkg)
                viewspace_point_tensor_full = viewspace_point_tensor
                if static_gs is not None:
                    visibility_filter = visibility_filter[:n_dyn]
                    radii             = radii[:n_dyn]

            if _prof_enabled and iteration > _PROFILE_WARMUP:
                torch.cuda.synchronize()
                _prof_times["render"].append(time.time() - _t0)

            if opt.gtmask:
                mask = torch.sum(gt_image, dim=0) == 0
                mask = mask.float()
                image = image * (1 - mask) + gt_image * (mask)

            # ── Loss timing ───────────────────────────────────────────────────
            if _prof_enabled and iteration > _PROFILE_WARMUP:
                torch.cuda.synchronize()
                _t0 = time.time()
            if opt.reg == 2:
                Ll1 = l2_loss(image, gt_image)
                loss = Ll1
            elif opt.reg == 3:
                Ll1 = rel_loss(image, gt_image)
                loss = Ll1
            else:
                Ll1 = l1_loss(image, gt_image)
                loss = getloss(opt, Ll1, ssim, image, gt_image, gaussians, radii)
            if _prof_enabled and iteration > _PROFILE_WARMUP:
                torch.cuda.synchronize()
                _prof_times["loss"].append(time.time() - _t0)

            if _hidpen is not None:
                loss = loss + float(os.environ["DEPTH_SCR_HIDPEN"]) * _hidpen
            _cr_R = getattr(opt, 'dyn_opacity_reset_interval', 3000)
            if _cr and iteration >= _cr_start and not ("g" in _cr_flags and _cr_R and iteration < opt.densify_until_iter and iteration % _cr_R < 500):
                _x = gaussians.get_xyz; _P = _x.shape[0]
                _h = torch.cat([_x, torch.ones(_P, 1, device=_x.device)], 1)
                _zc = (_h @ viewpoint_cam.world_view_transform)[:, 2]
                _cl = _h @ viewpoint_cam.full_proj_transform; _nd = _cl[:, :2] / _cl[:, 3:4].clamp(min=1e-6)
                _on = (_zc > 0.2) & (_nd.abs() < 1.3).all(1)
                _f = viewpoint_cam.image_width / (2 * math.tan(viewpoint_cam.FoVx / 2))
                _A = math.pi * (3 * _f * gaussians.get_scaling.max(dim=1).values / _zc.clamp(min=0.2)) ** 2 / 256
                _L = (2 * torch.exp(gaussians._trbf_scale[:, 0]) * torch.sqrt(torch.log(255 * (gaussians.get_opacity[:, 0].detach() if "d" in _cr_flags else gaussians.get_opacity[:, 0])).clamp(min=1e-6)) * duration).clamp(max=duration)
                _nt = math.ceil(viewpoint_cam.image_width / 16) * math.ceil(viewpoint_cam.image_height / 16)
                if "a" in _cr_flags:   
                    _L = torch.full_like(_L, float(duration))
                _cost = (_A * _L)[_on].sum() / (_nt * duration)
                if "s" in _cr_flags:   
                    _cost = gaussians.get_scaling.sum()
                if _cr0 is None:
                    _cr0 = _cost.detach().clamp(min=1e-6); print(f"\n[dynamic training] render-cost regularization starts at iter {iteration} (initial cost {_cr0.item():.2f})", flush=True)
                loss = loss + _cr_lam * _cost / _cr0
                if iteration % 1000 == 0 and i == 0:   # once per iteration (first camera of the batch)
                    print(f"\n[dynamic training] render cost at iter {iteration}: {_cost.item() / _cr0.item():.2f}× initial, {_P:,} dynamic Gaussians", flush=True)
            if box_window and dynamic_window_cont > 0 and len(_cands) > 1:
                # boundary frame shared by two segments: also render the other segment and tie
                # the two renders together, so the switch between them does not pop.
                _sel = gaussians.box_train_seg
                gaussians.box_train_seg = next(k for k in _cands if k != _sel)
                if static_rgb_cache is not None and viewpoint_cam.image_name in static_rgb_cache:
                    _ob = render(viewpoint_cam, gaussians, pipe, black_bg_3ch,
                                 override_color=None, basicfunction=rbfbasefunction,
                                 GRsetting=GRsetting, GRzer=GRzer)["render"]
                    _ow = render(viewpoint_cam, gaussians, pipe, white_bg_3ch,
                                 override_color=None, basicfunction=rbfbasefunction,
                                 GRsetting=GRsetting, GRzer=GRzer)["render"]
                    _other_image = _ob + (_ow - _ob).clamp(0, 1) * static_rgb_cache[viewpoint_cam.image_name]
                else:
                    _other_image = render(viewpoint_cam,
                                          CombinedGaussians(gaussians, static_gs) if static_gs is not None else gaussians,
                                          pipe, background, override_color=None, basicfunction=rbfbasefunction,
                                          GRsetting=GRsetting, GRzer=GRzer)["render"]
                gaussians.box_train_seg = _sel
                loss = loss + dynamic_window_cont * l1_loss(image, _other_image)

            if flagems == 1:
                if viewpoint_cam.image_name not in lossdiect:
                    lossdiect[viewpoint_cam.image_name] = loss.item()
                    ssimdict[viewpoint_cam.image_name] = ssim(image.clone().detach(), gt_image.clone().detach()).item()

            # ── Backward timing ───────────────────────────────────────────────
            if _prof_enabled and iteration > _PROFILE_WARMUP:
                torch.cuda.synchronize()
                _t0 = time.time()
            _dr_on = (_dracc is not None and iteration < opt.densify_until_iter and flag < opt.desicnt
                      and static_rgb_cache is not None and viewpoint_cam.image_name in static_rgb_cache)
            _tp_on = (_tpacc is not None and any(_it - _tp_win <= iteration < _it for _it in _tp_its)
                      and static_rgb_cache is not None and viewpoint_cam.image_name in static_rgb_cache)
            _tp_light = _tp_on and _tp_mode == "sigl"
            _dr_on = _dr_on or (_tp_on and not _tp_light)
            if _dr_on:
                if getattr(gaussians, 'rbf_cull', False):
                    _dr_idx = torch.nonzero((gaussians.get_opacity * gaussians.trbfoutput).detach().squeeze(1)
                                            >= getattr(gaussians, 'rbf_cull_eps', 1.0 / 255.0)).squeeze(1)
                else:
                    _dr_idx = torch.arange(gaussians.get_xyz.shape[0], device="cuda")
                _dr_buf = torch.zeros(len(_dr_idx), 2, device="cuda"); _drR.set_diag(_dr_buf)
            loss.backward()
            if _prof_enabled and iteration > _PROFILE_WARMUP:
                torch.cuda.synchronize()
                _prof_times["backward"].append(time.time() - _t0)
            if _dr_on:
                _drR.set_diag(None)
                (_tpacc if _tp_on else _dracc).add(gaussians, _dr_idx, _dr_buf, viewspace_point_tensor.grad, radii=radii if _tp_on else None)
            if _tp_light:
                _tpacc.add_light(gaussians, radii)

            # ── Grad misc timing ──────────────────────────────────────────────
            if _prof_enabled and iteration > _PROFILE_WARMUP:
                torch.cuda.synchronize()
                _t0 = time.time()
            gaussians.cache_gradient()
            gaussians.optimizer.zero_grad(set_to_none=True)
            if _prof_enabled and iteration > _PROFILE_WARMUP:
                torch.cuda.synchronize()
                _prof_times["grad_misc"].append(time.time() - _t0)

        # ── Print profile results after _PROFILE_ITERS iters ─────────────────
        if _prof_enabled and iteration == _PROFILE_WARMUP + _PROFILE_ITERS:
            print("\n[profile] ── Timing breakdown (mean over {} iters) ──────────".format(_PROFILE_ITERS))
            total_mean = 0.0
            per_batch = opt.batch
            rows = []
            for k, vals in _prof_times.items():
                if not vals:
                    continue
                m = sum(vals) / len(vals) * 1000  # ms
                total_mean += m
                rows.append((k, m))
            for k, m in rows:
                pct = m / total_mean * 100 if total_mean > 0 else 0
                print(f"[profile]  {k:<15s}  {m:7.3f} ms  ({pct:5.1f}%)")
            print(f"[profile]  {'TOTAL':<15s}  {total_mean:7.3f} ms")
            print(f"[profile]  (batch={per_batch}, N_gauss≈{gaussians.get_xyz.shape[0] + (static_gs.n if static_gs else 0)})")
            print("[profile] ─────────────────────────────────────────────────────\n")
            _prof_enabled = False  # stop profiling after first report

        if flagems == 1 and len(lossdiect.keys()) == len(viewpointset):
                # sort dict by value
                orderedlossdiect = sorted(ssimdict.items(), key=lambda item: item[1], reverse=False) # ssimdict lossdiect
                flagems = 2
                selectviewslist = []
                selectviews = {}
                for idx, pair in enumerate(orderedlossdiect):
                    viewname, lossscore = pair
                    ssimscore = ssimdict[viewname]
                    if ssimscore < 0.91: # avoid large ssim
                        selectviewslist.append((viewname, "rk"+ str(idx) + "_ssim" + str(ssimscore)[0:4]))
                if len(selectviewslist) < 2 :
                    selectviews = []
                else:
                    selectviewslist = selectviewslist[:2]
                    for v in selectviewslist:
                        selectviews[v[0]] = v[1]

                selectedlength = len(selectviews)

        iter_end.record()
        gaussians.set_batch_gradient(opt.batch)

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                progress_bar.update(10)
            if os.environ.get("DYN_EXIT_AFTER") and iteration > int(os.environ["DYN_EXIT_AFTER"]):   # diag: stop once the extra checkpoint is saved
                print(f"[dynamic training] DYN_EXIT_AFTER: stop at iteration {iteration}", flush=True); os._exit(0)
            if iteration == opt.iterations:
                progress_bar.close()
                _training_elapsed = progress_bar.format_dict.get('elapsed', 0.0)

            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                iter_dir = os.path.join(dataset.model_path, f"point_cloud/iteration_{iteration}")
                os.makedirs(iter_dir, exist_ok=True)
                # Save static BEFORE scene.save() — scene.save() may overwrite stab_ply_path
                # when stablizer_iter == dynamic_iter (same iteration directory)
                _save_static_ply(stab_ply_path, iter_dir,
                                 keep_idx=None if static_keep_idx is None else static_keep_idx.cpu().numpy())
                if static_opt is not None:   # STATIC_TRAIN: overwrite with the optimized static params
                    from plyfile import PlyData, PlyElement
                    _sp = os.path.join(iter_dir, 'static_point_cloud.ply')
                    _d = PlyData.read(_sp)['vertex'].data.copy()
                    assert len(_d) == static_gs.n
                    _c = lambda t: t.detach().cpu().numpy()
                    _x = _c(static_gs._xyz); _f = (_c(static_gs._features_dc)[:, :3] - 0.5) / 0.28209479177387814
                    for i, a in enumerate('xyz'): _d[a] = _x[:, i]
                    for i in range(3):
                        _d[f'f_dc_{i}'] = _f[:, i]; _d[f'scale_{i}'] = _c(static_gs._scaling_raw)[:, i]
                    for i in range(4): _d[f'rot_{i}'] = _c(static_gs._rotation_raw)[:, i]
                    _d['opacity'] = _c(static_gs._opacity_raw)[:, 0]
                    PlyData([PlyElement.describe(_d, 'vertex')]).write(_sp)
                    print(f"[dynamic training] STATIC_TRAIN: saved optimized static → {_sp}", flush=True)
                scene.save(iteration)
                ply_path = os.path.join(iter_dir, "point_cloud.ply")
                if os.path.exists(ply_path):
                    _strip_normals_from_ply(ply_path)
                    os.rename(ply_path, os.path.join(iter_dir, "dynamic_point_cloud.ply"))
                pt_path = os.path.join(iter_dir, "point_cloud.pt")
                if os.path.exists(pt_path):
                    os.rename(pt_path, os.path.join(iter_dir, "dynamic_point_cloud.pt"))




            # Densification and pruning here

            # viewspace_point_tensor_full is the leaf tensor .retain_grad() was
            # called on; a plain slice ([:n_dyn]) taken *after* backward has no
            # .grad of its own, so densify==3 ("techni"), which reads .grad
            # directly inside controlgaussians, needs .grad sliced from the
            # full tensor instead. Build one grad-safe stand-in and reuse it
            # for both the pre-accumulation call below and controlgaussians.
            if static_gs is not None:
                class _GradProxy:
                    pass
                _vst_for_densify = _GradProxy()
                _vst_for_densify.grad = (viewspace_point_tensor_full.grad[:n_dyn]
                                         if viewspace_point_tensor_full.grad is not None else None)
            else:
                _vst_for_densify = viewspace_point_tensor

            if iteration < opt.densify_until_iter :
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(_vst_for_densify, visibility_filter)
            if (_dracc is not None and iteration < opt.densify_until_iter and iteration > opt.densify_from_iter
                    and iteration % opt.densification_interval == 0 and flag < opt.desicnt):
                print(f"[dynamic training] densify noC it{iteration}: {_dracc.apply(gaussians, opt.densify_grad_threshold)}")
            flag = controlgaussians(opt, gaussians, densify, iteration, scene,  visibility_filter, radii, _vst_for_densify, flag,  traincamerawithdistance=None, maxbounds=maxbounds,minbounds=minbounds)
           
            # guided sampling step
            if iteration > emsstartfromiterations and flagems == 2 and emscnt < selectedlength and viewpoint_cam.image_name in selectviews and (iteration - lasterems > 100): #["camera_0002"] :#selectviews :  #["camera_0002"]:
                selectviews.pop(viewpoint_cam.image_name) # remove sampled cameras
                emscnt += 1
                lasterems = iteration
                ssimcurrent = ssim(image.detach(), gt_image.detach()).item()
                scene.recordpoints(iteration, "ssim_" + str(ssimcurrent))
                # some scenes' strcture is already good, no need to add more points
                if ssimcurrent < 0.88:
                    imageadjust = image /(torch.mean(image)+0.01) # 
                    gtadjust = gt_image / (torch.mean(gt_image)+0.01)
                    diff = torch.abs(imageadjust   - gtadjust)
                    diff = torch.sum(diff,        dim=0) # h, w
                    diff_sorted, _ = torch.sort(diff.reshape(-1)) 
                    numpixels = diff.shape[0] * diff.shape[1]
                    threshold = diff_sorted[int(numpixels*opt.emsthr)].item()
                    outmask = diff > threshold#  
                    kh, kw = 16, 16 # kernel size
                    dh, dw = 16, 16 # stride
                    idealh, idealw = int(image.shape[1] / dh  + 1) * kw, int(image.shape[2] / dw + 1) * kw # compute padding  
                    outmask = torch.nn.functional.pad(outmask, (0, idealw - outmask.shape[1], 0, idealh - outmask.shape[0]), mode='constant', value=0)
                    patches = outmask.unfold(0, kh, dh).unfold(1, kw, dw)
                    dummypatch = torch.ones_like(patches)
                    patchessum = patches.sum(dim=(2,3)) 
                    patchesmusk = patchessum  >  kh * kh * 0.85
                    patchesmusk = patchesmusk.unsqueeze(2).unsqueeze(3).repeat(1,1,kh,kh).float()
                    patches = dummypatch * patchesmusk

                    depth = render_pkg["depth"]
                    depth = depth.squeeze(0)
                    idealdepthh, idealdepthw = int(depth.shape[0] / dh  + 1) * kw, int(depth.shape[1] / dw + 1) * kw # compute padding for depth

                    depth = torch.nn.functional.pad(depth, (0, idealdepthw - depth.shape[1], 0, idealdepthh - depth.shape[0]), mode='constant', value=0)

                    depthpaches = depth.unfold(0, kh, dh).unfold(1, kw, dw)
                    dummydepthpatches =  torch.ones_like(depthpaches)
                    a,b,c,d = depthpaches.shape
                    depthpaches = depthpaches.reshape(a,b,c*d)
                    mediandepthpatch = torch.median(depthpaches, dim=(2))[0]
                    depthpaches = dummydepthpatches * (mediandepthpatch.unsqueeze(2).unsqueeze(3))
                    unfold_depth_shape = dummydepthpatches.size()
                    output_depth_h = unfold_depth_shape[0] * unfold_depth_shape[2]
                    output_depth_w = unfold_depth_shape[1] * unfold_depth_shape[3]

                    patches_depth_orig = depthpaches.view(unfold_depth_shape)
                    patches_depth_orig = patches_depth_orig.permute(0, 2, 1, 3).contiguous()
                    patches_depth = patches_depth_orig.view(output_depth_h, output_depth_w).float() # 1 for error, 0 for no error

                    depth = patches_depth[:render_pkg["depth"].shape[1], :render_pkg["depth"].shape[2]]
                    depth = depth.unsqueeze(0)


                    midpatch = torch.ones_like(patches)
      

                    for i in range(0, kh,  2):
                        for j in range(0, kw, 2):
                            midpatch[:,:, i, j] = 0.0  
   
                    centerpatches = patches * midpatch

                    unfold_shape = patches.size()
                    patches_orig = patches.view(unfold_shape)
                    centerpatches_orig = centerpatches.view(unfold_shape)

                    output_h = unfold_shape[0] * unfold_shape[2]
                    output_w = unfold_shape[1] * unfold_shape[3]
                    patches_orig = patches_orig.permute(0, 2, 1, 3).contiguous()
                    centerpatches_orig = centerpatches_orig.permute(0, 2, 1, 3).contiguous()
                    centermask = centerpatches_orig.view(output_h, output_w).float() # H * W  mask, # 1 for error, 0 for no error
                    centermask = centermask[:image.shape[1], :image.shape[2]] # reverse back
                    
                    errormask = patches_orig.view(output_h, output_w).float() # H * W  mask, # 1 for error, 0 for no error
                    errormask = errormask[:image.shape[1], :image.shape[2]] # reverse back

                    H, W = centermask.shape

                    offsetH = int(H/10)
                    offsetW = int(W/10)

                    centermask[0:offsetH, :] = 0.0
                    centermask[:, 0:offsetW] = 0.0

                    centermask[-offsetH:, :] = 0.0
                    centermask[:, -offsetW:] = 0.0


                    depth = render_pkg["depth"]
                    depthmap = torch.cat((depth, depth, depth), dim=0)
                    invaliddepthmask = depth == 15.0

                    pathdir = scene.model_path + "/ems_" + str(emscnt-1)
                    if not os.path.exists(pathdir): 
                        os.makedirs(pathdir)
                    
                    depthmap = depthmap / torch.amax(depthmap)
                    invalideptmap = torch.cat((invaliddepthmask, invaliddepthmask, invaliddepthmask), dim=0).float()  


                    torchvision.utils.save_image(gt_image, os.path.join(pathdir,  "gt" + str(iteration) + ".png"))
                    torchvision.utils.save_image(image, os.path.join(pathdir,  "render" + str(iteration) + ".png"))
                    torchvision.utils.save_image(depthmap, os.path.join(pathdir,  "depth" + str(iteration) + ".png"))
                    torchvision.utils.save_image(invalideptmap, os.path.join(pathdir,  "indepth" + str(iteration) + ".png"))
                    

                    badindices = centermask.nonzero()
                    diff_sorted , _ = torch.sort(depth.reshape(-1)) 
                    N = diff_sorted.shape[0]
                    mediandepth = int(0.7 * N)
                    mediandepth = diff_sorted[mediandepth]

                    depth = torch.where(depth>mediandepth, depth,mediandepth )

                  
                    totalNnewpoints = gaussians.addgaussians(badindices, viewpoint_cam, depth, gt_image, numperay=opt.farray,ratioend=opt.rayends,  depthmax=depthdict[viewpoint_cam.image_name], shuffle=(opt.shuffleems != 0))

                    gt_image = gt_image * errormask
                    image = render_pkg["render"] * errormask

                    scene.recordpoints(iteration, "after addpointsbyuv")

                    torchvision.utils.save_image(gt_image, os.path.join(pathdir,  "maskedudgt" + str(iteration) + ".png"))
                    torchvision.utils.save_image(image, os.path.join(pathdir,  "maskedrender" + str(iteration) + ".png"))
                    visibility_filter = torch.cat((visibility_filter, torch.zeros(totalNnewpoints).cuda(0)), dim=0)
                    visibility_filter = visibility_filter.bool()
                    radii = torch.cat((radii, torch.zeros(totalNnewpoints).cuda(0)), dim=0)
                    viewspace_point_tensor = torch.cat((viewspace_point_tensor, torch.zeros(totalNnewpoints, 3).cuda(0)), dim=0)


                
            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()

                gaussians.optimizer.zero_grad(set_to_none = True)
                if static_opt is not None:
                    static_opt.step(); static_opt.zero_grad(set_to_none=True)

            if _tp and iteration in _tp_its:
                _op = gaussians.get_opacity.detach().squeeze(1); _low = _op < _tp_thr; K = int(_low.sum())
                if _tpacc is None:
                    _drop = _low
                else:
                    P = _op.shape[0]
                    if _tpacc.P == P:
                        cxu = _tpacc.U.norm(dim=1) / _tpacc.nv.clamp(min=1)
                        if _tp_mode in ("sig", "sigl"):
                            cxu = torch.where(_tpacc.nv < 2, 2.0 + _op, cxu)   
                        elif _tp_mode == "sigz":
                            cxu = torch.where(_tpacc.nv < 2, torch.zeros_like(cxu), cxu)   
                        elif _tp_mode == "opc":                                 
                            cxu = torch.where(_tpacc.nv < 2, 2.0 + _op, _tpacc.Uo.abs() / _tpacc.nv.clamp(min=1))
                        elif _tp_mode == "cost":                                
                            cxu = -_tpacc.Cst
                        elif _tp_mode == "ratio":                               
                            cxu = -_tpacc.Cst / (_tpacc.W + 1e-6)
                        if _tp_mode in ("cost", "ratio"):
                            print(f"[dynamic training] STG_TPRUNE {_tp_mode}: Cst > 0 {float((_tpacc.Cst > 0).float().mean()):.3f}, Cst median {float(_tpacc.Cst[_tpacc.Cst > 0].median()) if (_tpacc.Cst > 0).any() else 0:.1f}, W {float(_tpacc.W.median()):.3f}")
                        else:                                                   
                            cxu = _tpacc.W.clone()
                    else:
                        print("[dynamic training] STG_TPRUNE sig: accumulator size mismatch → no signal"); cxu = torch.zeros(P, device="cuda")
                    sc = torch.where(_op < _tp_pool, cxu, torch.full_like(cxu, 1e9))
                    _drop = torch.zeros(P, dtype=torch.bool, device="cuda"); _drop[torch.argsort(sc)[:K]] = True
                    print(f"[dynamic training] STG_TPRUNE sig: pool {int((_op < _tp_pool).sum())}, no-signal(nv<2) in pool {int(((_tpacc.nv < 2) & (_op < _tp_pool)).sum()) if _tpacc.P == P else -1}, "
                          f"overlap with opacity<{_tp_thr} {int((_drop & _low).sum())}")
                print(f"\n[dynamic training] STG_TPRUNE {_tp_mode} @ {iteration}: {int(_op.shape[0])} dynamic, removing {int(_drop.sum())}", flush=True)
                gaussians.prune_points(_drop); torch.cuda.empty_cache()
                if _tpacc is not None:
                    _tpacc.P = -1   
            # One-shot random pruning of low-opacity dynamic Gaussians (blur experiment)
            if (getattr(opt, 'lowopa_prune_ths', None) is not None
                    and getattr(opt, 'lowopa_prune_ratio', None) is not None
                    and iteration == getattr(opt, 'lowopa_prune_iter', 15000)):
                _op = gaussians.get_opacity.squeeze(1)
                _cand = _op < opt.lowopa_prune_ths
                _gen = torch.Generator(device=_op.device).manual_seed(0)
                _drop = _cand & (torch.rand(_op.shape[0], generator=_gen, device=_op.device) < opt.lowopa_prune_ratio)
                print(f"\n[dynamic training] lowopa prune @ {iteration}: {int(_op.shape[0])} dynamic, "
                      f"{int(_cand.sum())} below opacity {opt.lowopa_prune_ths}, removing {int(_drop.sum())}")
                gaussians.prune_points(_drop)
                torch.cuda.empty_cache()
                scene.recordpoints(iteration, "lowopa random prune")

    
    if _train_fast2 and _fast2_orig_fn is not None:
        _fast2_fwd_C.rasterize_gaussians = _fast2_orig_fn

    return _training_elapsed



if __name__ == "__main__":
    

    args, lp_extract, op_extract, pp_extract = getparser()
    setgtisint8(op_extract.gtisint8)
    train(lp_extract, op_extract, pp_extract, args.save_iterations, args.debug_from, densify=args.densify, duration=args.duration, rgbfunction=args.rgbfunction, rdpip=args.rdpip)

    # All done
    print("\nTraining complete.")