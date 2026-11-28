#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import json
import os
import random
import sys
from pathlib import Path

# ── Path setup ─────────────────────────────────────────────────────────────────
# This file lives at  code/src/trainer/3dgs_utils.py
# gaussian-splatting repo is at  code/thirdparty/gaussian-splatting/
# Adding it to sys.path makes  utils.*, gaussian_renderer, scene, arguments
# resolve against thirdparty/gaussian-splatting/, exactly as in train.py.
_3DGS_ROOT = Path(__file__).resolve().parent.parent.parent / "thirdparty" / "gaussian-splatting"
sys.path.insert(0, str(_3DGS_ROOT))
# ───────────────────────────────────────────────────────────────────────────────

import torch
import numpy as np
from random import randint
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, network_gui
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state, get_expon_lr_func
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams

def _quiet(*a, **k):   # messages not shown in the release
    pass

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

try:
    from fused_ssim import fused_ssim
    FUSED_SSIM_AVAILABLE = True
except:
    FUSED_SSIM_AVAILABLE = False

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False

def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from, init_ply_path=None, test_idx=None, show_denom=False, track_densification=False, frame_window=None, frame_center=None, stab_s2d=None, stab_reloc=None, stab_gradcons=None, kf_stab=None, exclude_test_strict=False):

    if not SPARSE_ADAM_AVAILABLE and opt.optimizer_type == "sparse_adam":
        sys.exit(f"Trying to use sparse adam but it is not installed, please install the correct rasterizer using pip install [3dgs_accel].")

    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene = Scene(dataset, gaussians)

    if init_ply_path is not None and os.path.exists(init_ply_path):
        gaussians.load_ply(init_ply_path)
        gaussians.max_radii2D = torch.zeros((gaussians.get_xyz.shape[0]), device="cuda")
        _quiet(f"[3dgs] Overriding with init PLY: {gaussians.get_xyz.shape[0]} Gaussians from {init_ply_path}")

    if test_idx is not None:
        test_cam_name = f"cam{test_idx:02d}"
        for scale in scene.train_cameras:
            all_cams = scene.train_cameras[scale]
            # --stab_exclude_test: compare without the extension (DyNeRF COLMAP names are "cam00.png", which the
            # plain comparison never matches, so by default the test camera stays in the stabilizer as in earlier runs)
            _nm = (lambda c: os.path.splitext(c.image_name)[0]) if exclude_test_strict else (lambda c: c.image_name)
            scene.test_cameras[scale]  = [c for c in all_cams if _nm(c) == test_cam_name]
            scene.train_cameras[scale] = [c for c in all_cams if _nm(c) != test_cam_name]
        if exclude_test_strict:
            _quiet(f"[3dgs] stab_exclude_test: {len(scene.getTrainCameras())} train cameras, test camera {test_cam_name} excluded")
    
    if os.environ.get("STAB_HOLDOUT"):
        _hold = {f"cam{int(c):02d}" for c in os.environ["STAB_HOLDOUT"].split(",")}
        _hn = lambda c: os.path.splitext(c.image_name)[0]
        for scale in scene.train_cameras:
            scene.holdout_cameras = [c for c in scene.train_cameras[scale] if _hn(c) in _hold]
            scene.train_cameras[scale] = [c for c in scene.train_cameras[scale] if _hn(c) not in _hold]
        print(f"[3dgs] holdout: {[c.image_name for c in scene.holdout_cameras]} excluded from training, {len(scene.getTrainCameras())} train cameras")

    all_train_cams = list(scene.getTrainCameras())   # before any frame window: used by stab_s2d
    if frame_window is not None and frame_center is not None:
        # HyperNeRF: train the stabilizer only on frames near the initialization frame
        # (image_name like "left1_000214" → frame 214), so moving content is not baked into static.
        for scale in scene.train_cameras:
            all_cams = scene.train_cameras[scale]
            keep = [c for c in all_cams if abs(int(c.image_name.rsplit("_", 1)[1]) - frame_center) <= frame_window]
            scene.train_cameras[scale] = keep
            print(f"[3dgs] stablizer_frame_window={frame_window} around frame {frame_center}: "
                  f"{len(keep)} of {len(all_cams)} train cameras")

    # --kf_stab: train on frame 0 + every keyframe; keyframe j shows static + its own dynamic copies (src/trainer/kf_stab.py)
    kf_cams = None
    if kf_stab:
        from . import kf_stab as _kf
        # keyframe cameras = the same camera list as frame 0 (on DyNeRF this includes the test camera, like the
        # existing stabilizer, for comparability with earlier runs; pass test_cam to exclude it)
        kf_cams = _kf.build_cameras(list(scene.getTrainCameras()), kf_stab["frames"], kf_stab["input_path"],
                                    img_tmpl=kf_stab.get("img_tmpl"), img_offset=kf_stab.get("img_offset", 0))
        _kf.install(gaussians)
        kf_masks = kf_stab.get("masks")
        kf_p0 = kf_stab.get("frame0_prob")
        kf_static_f0 = bool(kf_stab.get("static_frame0"))
        kf_f0 = [x for x in kf_cams if x[1] == 0]
        kf_rest = [x for x in kf_cams if x[1] > 0]
        print(f"[kf_stab] frame-0 sampling probability: {kf_p0 if kf_p0 is not None else 'uniform'}; "
              f"static trained on frame 0 only: {kf_static_f0}")
        print(f"[kf_stab] {len(kf_cams)} training views: frame 0 × {len(scene.getTrainCameras())} cameras + "
              f"{len(kf_stab['frames']) - 1} keyframes × {(len(kf_cams) - len(scene.getTrainCameras())) // max(1, len(kf_stab['frames']) - 1)} "
              f"cameras {kf_stab['frames']}; static-exclusion masks: {kf_masks is not None}")

    gaussians.training_setup(opt)
    # STAB_F0_MASK=1 → in snapshot training on frame 0, static Gaussians receive no gradient on pixels
    # covered by the initially dynamic (flow-labelled) Gaussians, so they do not grow into and absorb moving objects.
    f0_masks = None
    if os.environ.get("STAB_F0_MASK") and kf_cams is None and getattr(gaussians, "_type", None) is not None:
        from . import kf_stab as _kfm
        _kfm.install(gaussians)
        _dil = int(os.environ.get("STAB_F0_MASK_DIL", "4"))
        f0_masks = {}
        with torch.no_grad():
            # mask = projected centres of the initially dynamic Gaussians, dilated (FF opacities are near zero at init,
            # so a rendered coverage map misses them)
            _P = gaussians.get_xyz[gaussians._type.view(-1) == 1]
            _Ph = torch.cat([_P, torch.ones_like(_P[:, :1])], 1)
            for _c in scene.getTrainCameras():
                if _c.image_name in f0_masks:
                    continue
                H, W = int(_c.image_height), int(_c.image_width)
                _q = _Ph @ _c.full_proj_transform
                _w = _q[:, 3:4].clamp_min(1e-6); _ndc = _q[:, :2] / _w
                _x = ((_ndc[:, 0] + 1) * W - 1) * 0.5; _y = ((_ndc[:, 1] + 1) * H - 1) * 0.5
                _ok = (_q[:, 3] > 0) & (_x >= 0) & (_x < W) & (_y >= 0) & (_y < H)
                _m = torch.zeros(H * W, device="cuda")
                _m[(_y[_ok].long() * W + _x[_ok].long())] = 1.0
                _m = torch.nn.functional.max_pool2d(_m.view(1, 1, H, W), 2 * _dil + 1, 1, _dil)[0]
                f0_masks[_c.image_name] = _m
        print(f"[stab_f0_mask] dynamic-pixel masks for {len(f0_masks)} cameras, mean ratio "
              f"{float(torch.stack([m.mean() for m in f0_masks.values()]).mean()):.3f}", flush=True)
    # STG-style position prune (diagnostics): STAB_NEAR_PRUNE=<z> removes Gaussians with z < <z> (the band in front of the
    # camera rig, STG uses 4.5 on N3D) or outside the initial point bounds, before training and every 1000 iterations (at 500).
    _near_z = float(os.environ["STAB_NEAR_PRUNE"]) if os.environ.get("STAB_NEAR_PRUNE") else None
    def _pos_prune(tag):
        P = gaussians.get_xyz.detach()
        m = (P[:, 2] < _near_z) | (P < _bmin).any(1) | (P > _bmax).any(1)
        if m.any():
            gaussians.tmp_radii = torch.zeros(P.shape[0], device=P.device)
            gaussians.prune_points(m)
            gaussians.tmp_radii = None
        print(f"[near_prune] {tag}: removed {int(m.sum())}, now {gaussians.get_xyz.shape[0]}", flush=True)
    if _near_z is not None:
        _bmin, _bmax = gaussians.get_xyz.detach().min(0).values, gaussians.get_xyz.detach().max(0).values
        _pos_prune("init")
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    use_sparse_adam = opt.optimizer_type == "sparse_adam" and SPARSE_ADAM_AVAILABLE 
    depth_l1_weight = get_expon_lr_func(opt.depth_l1_weight_init, opt.depth_l1_weight_final, max_steps=opt.iterations)

    viewpoint_stack = scene.getTrainCameras().copy()
    viewpoint_indices = list(range(len(viewpoint_stack)))
    ema_loss_for_log = 0.0
    ema_Ll1depth_for_log = 0.0

    _training_elapsed = 0.0
    _denom_stat = {}  # {iteration: {"denom_zero": int, "total": int, "ratio": float}}
    _denom_stat_path = os.path.join(dataset.model_path, "analysis", "denom_stat.json") if show_denom else None
    if _denom_stat_path:
        os.makedirs(os.path.dirname(_denom_stat_path), exist_ok=True)

    _densify_flag = 0   # counts how many densify ops have occurred (for desicnt limit)
    _densify_log = []  # [{iteration, clone, split, pruned, total}] when track_densification=True
    _densify_log_path = os.path.join(dataset.model_path, "analysis", "track_densification.json") if track_densification else None
    if _densify_log_path:
        os.makedirs(os.path.dirname(_densify_log_path), exist_ok=True)

    _curve_every = int(os.environ.get("STAB_CURVE_EVERY", "0") or 0)
    _stab_batch = int(os.environ.get("STAB_BATCH", "1") or 1)
    if _stab_batch > 1:
        print(f"[3dgs] STAB_BATCH={_stab_batch}: loss averaged over {_stab_batch} training cameras per step")
    _curve = []
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    # ── static -> dynamic switch during the stabilizer ─────────
    # A static Gaussian whose own colour matches the GT pixel it projects to in only a small
    # fraction of the (time-spread) training views where it is visible is a moving object baked
    # into static → relabel it dynamic (type 1). Occasionally occluded background still matches
    # in most views and stays static.
    stab_s2d = stab_s2d or {}
    s2d_iters = sorted(int(x) for x in str(stab_s2d.get("stab_s2d_iters") or "").split(",") if x.strip())
    s2d_thr = float(stab_s2d.get("stab_s2d_thr") or 0.3)
    s2d_views = int(stab_s2d.get("stab_s2d_views") or 32)
    s2d_ctol = float(stab_s2d.get("stab_s2d_ctol") or 0.1)
    if s2d_iters:
        print(f"[stab_s2d] at stabilizer iters {s2d_iters}: match-ratio < {s2d_thr} → dynamic "
              f"({s2d_views} views, colour tol {s2d_ctol})")

    @torch.no_grad()
    def _stab_s2d(it):
        N = gaussians.get_xyz.shape[0]
        xyz_h = torch.cat([gaussians.get_xyz, torch.ones((N, 1), device="cuda")], 1)
        col = torch.clamp(gaussians._features_dc[:, 0, :] * 0.28209479177387814 + 0.5, 0, 1)   # DC colour
        opa = gaussians.get_opacity.squeeze(1)
        match = torch.zeros(N, device="cuda"); seen = torch.zeros(N, device="cuda")
        idx = np.linspace(0, len(all_train_cams) - 1, min(s2d_views, len(all_train_cams))).astype(int)
        for i in idx:
            cam = all_train_cams[i]
            invd = render(cam, gaussians, pipe, background, separate_sh=SPARSE_ADAM_AVAILABLE)["depth"].squeeze(0)
            H, W = invd.shape
            z = (xyz_h @ cam.world_view_transform)[:, 2]
            p = xyz_h @ cam.full_proj_transform
            ndc = p[:, :2] / p[:, 3:4].clamp(min=1e-8)
            u = ((ndc[:, 0] + 1) * W - 1) * 0.5; v = ((ndc[:, 1] + 1) * H - 1) * 0.5
            ui, vi = u.round().long(), v.round().long()
            ok = (z > 0.01) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
            ui, vi = ui.clamp(0, W - 1), vi.clamp(0, H - 1)
            zr = 1.0 / invd[vi, ui].clamp(min=1e-8)
            vis = ok & ((z - zr).abs() < 0.1 * zr)                       # not hidden behind other Gaussians
            gt = cam.original_image.cuda().float()
            gt = gt / 255.0 if gt.max() > 1.0 else gt
            c = gt[:, vi, ui].T
            m = vis & ((c - col).abs().mean(1) < s2d_ctol)
            seen += vis.float(); match += m.float()
        ratio = match / seen.clamp(min=1)
        cand = (gaussians._type == 0) & (seen >= 4) & (opa > 0.1)
        move = cand & (ratio < s2d_thr)
        gaussians._type[move] = 1
        print(f"[stab_s2d] iter {it}: {int(move.sum())} of {int(cand.sum())} checked static → dynamic "
              f"(static match-ratio median {ratio[cand].median().item():.2f}); "
              f"now dynamic {int((gaussians._type == 1).sum())} / {N}", flush=True)

    stab_reloc = stab_reloc or {}
    reloc_iters = sorted(int(x) for x in str(stab_reloc.get("stab_reloc_iters") or "").split(",") if x.strip())
    reloc_inputs = list(stab_reloc.get("stab_reloc_inputs") or [])
    if reloc_iters:
        print(f"[stab_reloc] at stabilizer iters {reloc_iters}, input views {reloc_inputs}")

    
    # world-space position gradient of each iteration (one training view per iteration): S = sum g_v, A = sum |g_v|.
    # At each densify step, Gaussians with |S| / A < thr (views pull in conflicting directions) are not cloned/split.
    gc_thr = (stab_gradcons or {}).get("stab_gradcons_thr")
    gc_thr = float(gc_thr) if gc_thr is not None else None
    gc_S = gc_A = None
    if gc_thr is not None:
        print(f"[gradcons] densify only Gaussians with cross-view gradient consistency >= {gc_thr}")
    # densify split by cross-view consistency: among the usual candidates (accumulated grad >= thr),
    # densify only the half below ("conflict") / above ("consistent") the candidates' median consistency, or a random
    # half ("random", count control). Consistency = |Σ_v g_v| / Σ_v |g_v| of the position gradient of the training loss
    # over all training views at the current parameters (snapshot). STAB_DENSIFY_SPLIT=conflict|consistent|random
    ds_mode = os.environ.get("STAB_DENSIFY_SPLIT") or None
    if ds_mode:
        print(f"[densify_split] mode {ds_mode}: densify only the {ds_mode} half of the candidates at each densify step")
    # densify rule by in-view / cross-view gradient consistency (src/trainer/densify_rule.py)
    dr_mode = os.environ.get("STAB_DENSIFY_RULE") or None
    if dr_mode:
        from . import densify_rule as _dr
        print(f"[densify_rule] {dr_mode}")
    
    dr_acc = None
    if dr_mode and os.environ.get("STAB_DR_ACCUM"):
        dr_acc = _dr.Accum(); _render_diag = _dr._diag()[0]
        print("[densify_rule] signals accumulated during training (no extra renders)")
    if os.environ.get("STAB_SEED"):
        import random as _rnd
        _sd = int(os.environ["STAB_SEED"]); _rnd.seed(_sd); np.random.seed(_sd); torch.manual_seed(_sd); torch.cuda.manual_seed_all(_sd)
        print(f"[seed] {_sd}")

    for iteration in range(first_iter, opt.iterations + 1):
        if _near_z is not None and iteration % 1000 == 500:
            _pos_prune(f"iter {iteration}")
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifier=scaling_modifer, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

        if iteration in s2d_iters:
            _stab_s2d(iteration)
        if iteration in reloc_iters:
            from src.trainer.stab_reloc import relocate
            _nm = lambda c: os.path.splitext(c.image_name)[0]   # DyNeRF image names carry ".png"
            _in = [c for c in all_train_cams if _nm(c) in reloc_inputs]
            _chk = [c for c in all_train_cams if _nm(c) not in reloc_inputs]
            if stab_reloc.get("stab_reloc_check"):   # HyperNeRF: only training frames near the input pair in time
                _chk = [c for c in _chk if _nm(c) in set(stab_reloc["stab_reloc_check"])]
            if os.environ.get("STAB_RELOC_MODE") == "point" and stab_reloc.get("stab_reloc_pt"):   # fixed judgment (P vis)
                from src.trainer.stab_reloc import relocate_points
                relocate_points(gaussians, stab_reloc["stab_reloc_pt"], tmp_dir=dataset.model_path,
                                log=lambda m: print(f"[iter {iteration}] " + m, flush=True), input_cams=_in,
                                render_fn=lambda c, g, p, b, **kw: render(c, g, p, b, separate_sh=SPARSE_ADAM_AVAILABLE, **kw),
                                pipe=pipe, background=background)
            else:
                relocate(gaussians, _in, _chk,
                         lambda c, g, p, b, **kw: render(c, g, p, b, separate_sh=SPARSE_ADAM_AVAILABLE, **kw), pipe, background,
                         log=lambda m: print(f"[iter {iteration}] " + m, flush=True))

        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()
            if show_denom:
                n_total = gaussians.denom.shape[0]
                n_zero  = (gaussians.denom == 0).sum().item()
                _denom_stat[iteration] = {
                    "denom_zero": n_zero,
                    "total":      n_total,
                    "ratio":      round(n_zero / n_total, 4) if n_total > 0 else 0.0,
                }
                with open(_denom_stat_path, 'w') as _f:
                    json.dump(_denom_stat, _f, indent=2)

        # Pick a random Camera
        if kf_cams is not None:
            if kf_p0 is not None:
                # --kf_frame0_prob: frame-0 cameras with probability p, keyframe cameras otherwise
                _pool = kf_f0 if random.random() < kf_p0 else kf_rest
                viewpoint_cam, kf_j = _pool[randint(0, len(_pool) - 1)]
            else:
                viewpoint_cam, kf_j = kf_cams[randint(0, len(kf_cams) - 1)]
            _kf.set_view(gaussians, kf_j)
            kf_visible = gaussians._kf_vis.clone()
            if kf_static_f0 and kf_j > 0:
                # --kf_static_frame0: static is trained on frame 0 only; at keyframes only the copies learn
                gaussians._kf_detach_static = True
                kf_visible &= ~gaussians._kf_static_rows
        else:
          if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
            viewpoint_indices = list(range(len(viewpoint_stack)))
          rand_idx = randint(0, len(viewpoint_indices) - 1)
          viewpoint_cam = viewpoint_stack.pop(rand_idx)
          vind = viewpoint_indices.pop(rand_idx)

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background

        if dr_acc is not None:
            dr_acc.begin(gaussians)
            render_pkg = _render_diag(viewpoint_cam, gaussians, pipe, bg, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)
        else:
            render_pkg = render(viewpoint_cam, gaussians, pipe, bg, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

        if viewpoint_cam.alpha_mask is not None:
            alpha_mask = viewpoint_cam.alpha_mask.cuda()
            image *= alpha_mask

        kf_vs2 = None
        if f0_masks is not None and viewpoint_cam.image_name in f0_masks:
            _M = f0_masks[viewpoint_cam.image_name]
            gaussians._kf_static_rows = (gaussians._type.view(-1) == 0)
            gaussians._kf_detach_static = True
            _pkg2 = render(viewpoint_cam, gaussians, pipe, bg, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)
            gaussians._kf_detach_static = False
            image = image * (1 - _M) + _pkg2["render"] * _M
            kf_vs2 = _pkg2["viewspace_points"]
        if kf_cams is not None and kf_masks is not None and kf_j > 0:
            kf_M = _kf.load_mask(kf_masks, viewpoint_cam, image.shape[1:])
            if kf_M is not None:
                # second render with static detached: static learns only outside the moving pixels
                gaussians._kf_detach_static = True
                pkg2 = render(viewpoint_cam, gaussians, pipe, bg, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)
                gaussians._kf_detach_static = False
                image = image * (1 - kf_M) + pkg2["render"] * kf_M
                kf_vs2 = pkg2["viewspace_points"]

        # Loss
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        if FUSED_SSIM_AVAILABLE:
            ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
        else:
            ssim_value = ssim(image, gt_image)

        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)

        # Depth regularization
        Ll1depth_pure = 0.0
        if depth_l1_weight(iteration) > 0 and viewpoint_cam.depth_reliable:
            invDepth = render_pkg["depth"]
            mono_invdepth = viewpoint_cam.invdepthmap.cuda()
            depth_mask = viewpoint_cam.depth_mask.cuda()

            Ll1depth_pure = torch.abs((invDepth  - mono_invdepth) * depth_mask).mean()
            Ll1depth = depth_l1_weight(iteration) * Ll1depth_pure 
            loss += Ll1depth
            Ll1depth = Ll1depth.item()
        else:
            Ll1depth = 0

        
        
        _scr = os.environ.get("STAB_COSTREG")
        if _scr:
            _scr = _scr.split(","); _sl, _ss = float(_scr[0]), int(_scr[1]) if len(_scr) > 1 else 500
            if iteration >= _ss:
                import math as _m
                _x = gaussians.get_xyz; _P = _x.shape[0]
                _hh = torch.cat([_x, torch.ones(_P, 1, device=_x.device)], 1)
                _zc = (_hh @ viewpoint_cam.world_view_transform)[:, 2]
                _cl = _hh @ viewpoint_cam.full_proj_transform; _nd = _cl[:, :2] / _cl[:, 3:4].clamp(min=1e-6)
                _on = (_zc > 0.2) & (_nd.abs() < 1.3).all(1)
                if os.environ.get("STAB_COSTREG_STATIC") and getattr(gaussians, "_type", None) is not None:   
                    _on = _on & (gaussians._type.view(-1).to(_on.device) == 0)
                _fx = viewpoint_cam.image_width / (2 * _m.tan(viewpoint_cam.FoVx / 2))
                _A = _m.pi * (3 * _fx * gaussians.get_scaling.max(dim=1).values / _zc.clamp(min=0.2)) ** 2 / 256
                _nt = _m.ceil(viewpoint_cam.image_width / 16) * _m.ceil(viewpoint_cam.image_height / 16)
                _sc = _A[_on].sum() / _nt
                if not hasattr(gaussians, "_scr0"):
                    gaussians._scr0 = _sc.detach().clamp(min=1e-6); print(f"\n[stab] STAB_COSTREG λ={_sl} from {_ss}: cost0 {gaussians._scr0.item():.2f}", flush=True)
                loss = loss + _sl * _sc / gaussians._scr0
                if iteration % 1000 == 0:
                    print(f"\n[stab] STAB_COSTREG it{iteration}: cost {_sc.item():.2f} ({_sc.item() / gaussians._scr0.item():.2f}× cost0), N {_P}", flush=True)
        _extra = []
        if _stab_batch > 1 and kf_cams is None:
            # STAB_BATCH=B: average the loss over B training cameras per step
            (loss / _stab_batch).backward()
            _pool = [c for c in scene.getTrainCameras() if c is not viewpoint_cam]
            for _c in random.sample(_pool, min(_stab_batch - 1, len(_pool))):
                _pk = render(_c, gaussians, pipe, bg, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)
                _g = _c.original_image.cuda()
                _l = (1.0 - opt.lambda_dssim) * l1_loss(_pk["render"], _g) + opt.lambda_dssim * (1.0 - ssim(_pk["render"], _g))
                (_l / _stab_batch).backward()
                _extra.append(_pk)
        else:
            loss.backward()
            if dr_acc is not None:
                dr_acc.end(gaussians, viewspace_point_tensor.grad)
        if kf_cams is not None:
            _kf.clear(gaussians)   # before densify / prune / opacity reset, which read get_opacity

        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_Ll1depth_for_log = 0.4 * Ll1depth + 0.6 * ema_Ll1depth_for_log

            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}", "Depth Loss": f"{ema_Ll1depth_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()
                _training_elapsed = progress_bar.format_dict.get('elapsed', 0.0)

            # STAB_CURVE_EVERY=N: every N iterations, loss (same L1+SSIM as training) and PSNR on the
            # test camera and on every training camera (frame 0) → <model>/analysis/stab_curve.json, to see over-fitting
            if _curve_every and (iteration % _curve_every == 0 or iteration == opt.iterations):
                _cur = {"iteration": iteration}
                if kf_cams is not None:
                    _kf.set_view(gaussians, 0)   # frame-0 cameras: static + the frame-0 copy only
                for _lab, _cs in (("test", list(scene.getTestCameras())), ("train", list(scene.getTrainCameras()))):
                    _ls, _ps = [], []
                    for _c in _cs:
                        _o = render(_c, gaussians, pipe, background, separate_sh=SPARSE_ADAM_AVAILABLE)["render"].clamp(0, 1)
                        _g = _c.original_image.cuda()
                        _ls.append(((1.0 - opt.lambda_dssim) * l1_loss(_o, _g) + opt.lambda_dssim * (1.0 - ssim(_o, _g))).item())
                        _ps.append(float(-10 * torch.log10(((_o - _g) ** 2).mean())))
                    if _cs:
                        _cur[f"{_lab}_loss"], _cur[f"{_lab}_psnr"] = float(np.mean(_ls)), float(np.mean(_ps))
                if kf_cams is not None:
                    _kf.clear(gaussians)
                _cur["n_gauss"] = int(gaussians.get_xyz.shape[0])
                _curve.append(_cur)
                os.makedirs(os.path.join(dataset.model_path, "analysis"), exist_ok=True)
                with open(os.path.join(dataset.model_path, "analysis", "stab_curve.json"), "w") as _f:
                    json.dump(_curve, _f, indent=1)
                print(f"\n[stab_curve] iter {iteration}: " + " ".join(f"{k} {v:.4f}" for k, v in _cur.items() if k != "iteration"), flush=True)

            # Log and save
            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background, 1., SPARSE_ADAM_AVAILABLE, None, dataset.train_test_exp), dataset.train_test_exp)
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            # Densification
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                if kf_cams is not None:
                    visibility_filter = (radii > 0) & kf_visible     # renderer returns indices; use a mask here
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                if kf_cams is not None:
                    _kf.add_stats(gaussians, [viewspace_point_tensor] + ([kf_vs2] if kf_vs2 is not None else []), visibility_filter)
                else:
                    gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)
                    if kf_vs2 is not None and f0_masks is not None and kf_vs2.grad is not None:   # same view: add the gradient, not a second count
                        gaussians.xyz_gradient_accum[visibility_filter] += torch.norm(kf_vs2.grad[visibility_filter, :2], dim=-1, keepdim=True)
                    for _pk in _extra:
                        gaussians.max_radii2D[_pk["visibility_filter"]] = torch.max(gaussians.max_radii2D[_pk["visibility_filter"]], _pk["radii"][_pk["visibility_filter"]])
                        gaussians.add_densification_stats(_pk["viewspace_points"], _pk["visibility_filter"])

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    desicnt = getattr(opt, "desicnt", None)
                    if desicnt is None or _densify_flag < desicnt:
                        if gc_thr is not None:
                            # snapshot: per-view L1 gradient of the positions at the current parameters, all training views
                            # (accumulating over optimisation steps is dominated by Adam oscillation, so measure at one state)
                            N_ = gaussians.get_xyz.shape[0]
                            gc_S = torch.zeros(N_, 3, device="cuda"); gc_A = torch.zeros(N_, device="cuda")
                            with torch.enable_grad():
                                for _cam in all_train_cams:
                                    _img = render(_cam, gaussians, pipe, background, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
                                    _g = torch.autograd.grad(torch.abs(_img - _cam.original_image.cuda()).mean(), gaussians._xyz)[0]
                                    gc_S += _g; gc_A += _g.norm(dim=1)
                            cons = gc_S.norm(dim=1) / gc_A.clamp(min=1e-20)
                            cand = (gaussians.xyz_gradient_accum[:, 0] / gaussians.denom[:, 0].clamp(min=1)) >= opt.densify_grad_threshold
                            block = cand & (cons < gc_thr) & (gc_A > 0)
                            gaussians.xyz_gradient_accum[block] = 0.0
                            if iteration % 1000 == 0:
                                print(f"[gradcons] iter {iteration}: blocked {int(block.sum())} of {int(cand.sum())} densify candidates "
                                      f"(consistency median of candidates {cons[cand].median().item() if cand.any() else 0:.3f})", flush=True)
                            gc_S = None; gc_A = None
                        if ds_mode:
                            cand = (gaussians.xyz_gradient_accum[:, 0] / gaussians.denom[:, 0].clamp(min=1)) >= opt.densify_grad_threshold
                            if ds_mode == "random":
                                block = cand & (torch.rand(cand.shape[0], device="cuda") < 0.5)
                            else:
                                N_ = gaussians.get_xyz.shape[0]
                                ds_S = torch.zeros(N_, 3, device="cuda"); ds_A = torch.zeros(N_, device="cuda")
                                with torch.enable_grad():
                                    for _cam in all_train_cams:
                                        _img = render(_cam, gaussians, pipe, background, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
                                        _gt = _cam.original_image.cuda()
                                        _l = (1.0 - opt.lambda_dssim) * l1_loss(_img, _gt) + opt.lambda_dssim * (1.0 - ssim(_img, _gt))
                                        _g = torch.autograd.grad(_l, gaussians._xyz)[0]
                                        ds_S += _g; ds_A += _g.norm(dim=1)
                                cons = ds_S.norm(dim=1) / ds_A.clamp(min=1e-20)
                                ok = cand & (ds_A > 0)
                                med = cons[ok].median() if ok.any() else torch.tensor(0.0, device="cuda")
                                block = cand & ((cons >= med) if ds_mode == "conflict" else (cons < med))
                                ds_S = ds_A = None
                            gaussians.xyz_gradient_accum[block] = 0.0
                            if iteration % 1000 == 0:
                                print(f"[densify_split] iter {iteration}: {ds_mode}, kept {int((cand & ~block).sum())} of {int(cand.sum())} candidates", flush=True)
                        if dr_mode:
                            if dr_acc is not None:
                                _sig = dr_acc.signals(gaussians)
                            elif kf_cams is not None:   
                                _sig = _dr.signals(gaussians, kf_rest if kf_p0 is not None else kf_cams, pipe, background, opt.lambda_dssim,
                                                   kf_set_view=_kf.set_view, kf_clear=_kf.clear)
                            else:
                                _sig = _dr.signals(gaussians, all_train_cams, pipe, background, opt.lambda_dssim)
                            _dri = _dr.apply(dr_mode, gaussians, _sig,
                                             opt.densify_grad_threshold, clone_size=opt.percent_dense * scene.cameras_extent)
                            if iteration % 1000 == 0 or kf_cams is not None:
                                print(f"[densify_rule] iter {iteration}: {dr_mode} {_dri}", flush=True)
                        if dr_acc is not None:
                            dr_acc.reset()
                        counts = gaussians.densify_and_prune(opt.densify_grad_threshold, opt.opa_pruning_ths, scene.cameras_extent, size_threshold, radii, _track=track_densification)
                        _densify_flag += 1
                        if track_densification and counts is not None:
                            _densify_log.append({"iteration": iteration, **counts})
                    else:
                        n_before = gaussians.get_xyz.shape[0] if track_densification else 0
                        prune_mask = (gaussians.get_opacity < opt.opa_pruning_ths).squeeze()
                        gaussians.tmp_radii = radii
                        gaussians.prune_points(prune_mask)
                        gaussians.tmp_radii = None
                        
                        if os.environ.get("STAB_BIGSPLIT"):
                            from . import densify_rule as _drb
                            _nb = _drb.big_split(gaussians, radii, float(os.environ["STAB_BIGSPLIT"]), scene.cameras_extent)
                            if iteration % 1000 == 0:
                                print(f"[big_split] iter {iteration}: split {_nb} Gaussians with screen radius > {os.environ['STAB_BIGSPLIT']} px, total {gaussians.get_xyz.shape[0]}", flush=True)
                        if track_densification:
                            n_after = gaussians.get_xyz.shape[0]
                            _densify_log.append({"iteration": iteration, "clone": 0, "split": 0, "pruned": n_before - n_after, "total": n_after})

                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.exposure_optimizer.step()
                gaussians.exposure_optimizer.zero_grad(set_to_none = True)
                if use_sparse_adam:
                    visible = radii > 0
                    gaussians.optimizer.step(visible, radii.shape[0])
                    gaussians.optimizer.zero_grad(set_to_none = True)
                else:
                    gaussians.optimizer.step()
                    gaussians.optimizer.zero_grad(set_to_none = True)

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

    if _densify_log_path and _densify_log:
        with open(_densify_log_path, "w") as _f:
            json.dump(_densify_log, _f, indent=2)
        print(f"[3dgs] Densification log → {_densify_log_path}")

    
    if kf_cams is not None and os.environ.get("KF_GRADSW"):
        from . import grad_switch as _gsw
        def _rf(cam):
            return render(cam, gaussians, pipe, background, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
        def _lf(img, gt):
            ss = fused_ssim(img.unsqueeze(0), gt.unsqueeze(0)) if FUSED_SSIM_AVAILABLE else ssim(img, gt)
            return (1.0 - opt.lambda_dssim) * l1_loss(img, gt) + opt.lambda_dssim * (1.0 - ss)
        os.makedirs(os.path.join(dataset.model_path, "analysis"), exist_ok=True)
        _t = _gsw.compute(gaussians, kf_cams, len(kf_stab["frames"]), _rf, _lf, _kf.set_view, _kf.clear,
                          os.path.join(dataset.model_path, "analysis", "grad_switch.npz"))
        with open(os.path.join(dataset.model_path, "analysis", "grad_switch_time.json"), "w") as _f:
            json.dump({"score_time_s": round(_t, 1)}, _f)

    return _training_elapsed

def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        _quiet("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs, train_test_exp):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})
        if getattr(scene, "holdout_cameras", None):     # STAB_HOLDOUT
            validation_configs = validation_configs + ({'name': 'holdout', 'cameras': scene.holdout_cameras},)

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    image = torch.clamp(renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if train_test_exp:
                        image = image[..., image.shape[-1] // 2:]
                        gt_image = gt_image[..., gt_image.shape[-1] // 2:]
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])          
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument('--disable_viewer', action='store_true', default=False)
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    if not args.disable_viewer:
        network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from)

    # All done
    print("\nTraining complete.")
