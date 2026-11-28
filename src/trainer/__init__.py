import os
import sys
from pathlib import Path
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor

# ── Path setup ─────────────────────────────────────────────────────────────────
# This file lives at  code/src/trainer/__init__.py
# gaussian-splatting repo is at  code/thirdparty/gaussian-splatting/
# Adding it to sys.path makes  utils.*, gaussian_renderer, scene, arguments
# resolve against thirdparty/gaussian-splatting/, exactly as in the original train.py.
_3DGS_ROOT = Path(__file__).resolve().parent.parent.parent / "thirdparty" / "gaussian-splatting"
_STG_ROOT  = Path(__file__).resolve().parent.parent.parent / "thirdparty" / "SpacetimeGaussians"
sys.path.insert(0, str(_3DGS_ROOT))
# ───────────────────────────────────────────────────────────────────────────────

from arguments import ModelParams, PipelineParams, OptimizationParams  # noqa: E402 (needs sys.path above)

def _quiet(*a, **k):   # messages not shown in the release
    pass



# ── Background image pre-loader ────────────────────────────────────────────────

def _preload_images(gaussian_set: dict, duration: int, io_workers: int = 4) -> "dict | None":
    """Load all dynamic-refiner training images into RAM while stabilizer trains.

    Reads COLMAP binary directly (3DGS colmap_loader already on sys.path) and
    replicates STG's image-path construction:
        colmap_0/images/cam00.png  →  colmap_j/images/cam00.png  (for each j)

    Returns:
        {image_path: uint8 [3,H,W] tensor} or None on any failure.
        CameraDataset will use dict lookup instead of disk I/O when this is given.
    """
    try:
        from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary
        from concurrent.futures import ThreadPoolExecutor as _TPE
        from PIL import Image as _PIL
        import numpy as _np
        import torch as _torch

        source_path  = os.path.abspath(gaussian_set["source_path"])
        images_sub   = gaussian_set.get("images", "images")
        resolution   = gaussian_set.get("resolution", -1)
        test_idx     = gaussian_set.get("test_idx", None)
        gtisint8     = gaussian_set.get("gtisint8", 0)

        test_cam     = f"cam{test_idx:02d}" if test_idx is not None else None
        tidx_str     = Path(source_path).name.split("_", 1)[1]   # "colmap_0" → "0"

        sparse_dir   = os.path.join(source_path, "sparse", "0")
        cam_ext = read_extrinsics_binary(os.path.join(sparse_dir, "images.bin"))
        cam_int = read_intrinsics_binary(os.path.join(sparse_dir, "cameras.bin"))

        # Build (image_path, W, H) for every training frame
        entries = []
        for key in cam_ext:
            extr = cam_ext[key]
            intr = cam_int[extr.camera_id]
            cam_name = Path(extr.name).stem          # "cam00.png" → "cam00"
            if cam_name == test_cam:
                continue

            orig_w, orig_h = intr.width, intr.height
            if resolution in [1, 2, 4, 8]:
                W, H = round(orig_w / resolution), round(orig_h / resolution)
            elif resolution == -1:
                down = (orig_w / 1600) if orig_w > 1600 else 1
                W, H = int(orig_w / down), int(orig_h / down)
            else:
                down = orig_w / resolution
                W, H = int(orig_w / down), int(orig_h / down)

            base = os.path.join(source_path, images_sub, os.path.basename(extr.name))
            start = int(gaussian_set.get("dynamic_start") or 0)
            for j in range(start, start + duration):
                img_path = base.replace(f"colmap_{tidx_str}", f"colmap_{j}", 1)
                if os.path.exists(img_path):
                    entries.append((img_path, W, H))

        if not entries:
            return None

        images_dict: dict = {}

        def _load(entry):
            img_path, W, H = entry
            img = _PIL.open(img_path).convert("RGB")
            img = img.resize((W, H), _PIL.BILINEAR)
            arr = _np.array(img, dtype=_np.uint8)
            return img_path, _torch.from_numpy(arr).permute(2, 0, 1)

        with _TPE(max_workers=min(io_workers, len(entries))) as ex:
            for img_path, tensor in ex.map(_load, entries):
                images_dict[img_path] = tensor

        print(f"[preload] Done — {len(images_dict)} images in RAM.")
        return images_dict

    except Exception as e:
        _quiet(f"[preload] Warning: background pre-loading failed ({e}), will load on-the-fly.")
        return None


# ── Param builders ─────────────────────────────────────────────────────────────

def _build_dataset_params(gaussian_set: dict) -> Namespace:
    """Build a ModelParams-compatible Namespace from a gaussian_set dict."""
    ns = Namespace()
    ns.sh_degree        = gaussian_set.get("sh_degree", 3)
    ns.source_path      = os.path.abspath(gaussian_set["source_path"])
    ns.model_path       = gaussian_set["model_path"]
    ns.images           = gaussian_set.get("images", "images")
    ns.depths           = gaussian_set.get("depths", "")
    ns.resolution       = gaussian_set.get("resolution", -1)
    ns.white_background = gaussian_set.get("white_background", False)
    ns.train_test_exp   = gaussian_set.get("train_test_exp", False)
    ns.data_device      = gaussian_set.get("data_device", "cpu")
    ns.eval             = gaussian_set.get("eval", False)
    return ns


def _build_opt_params(gaussian_set: dict, iterations: int) -> Namespace:
    """Build an OptimizationParams-compatible Namespace from a gaussian_set dict."""
    ns = Namespace()
    ns.iterations                = iterations
    ns.position_lr_init          = gaussian_set.get("position_lr_init",        0.00016)
    ns.position_lr_final         = gaussian_set.get("position_lr_final",       0.0000016)
    ns.position_lr_delay_mult    = gaussian_set.get("position_lr_delay_mult",  0.01)
    ns.position_lr_max_steps     = gaussian_set.get("position_lr_max_steps",   iterations)
    ns.feature_lr                = gaussian_set.get("feature_lr",              0.0025)
    ns.opacity_lr                = gaussian_set.get("stab_opacity_lr") or gaussian_set.get("opacity_lr",              0.025)
    ns.scaling_lr                = gaussian_set.get("stab_scaling_lr") or gaussian_set.get("scaling_lr",              0.005)
    ns.rotation_lr               = gaussian_set.get("rotation_lr",             0.001)
    ns.exposure_lr_init          = gaussian_set.get("exposure_lr_init",        0.01)
    ns.exposure_lr_final         = gaussian_set.get("exposure_lr_final",       0.001)
    ns.exposure_lr_delay_steps   = gaussian_set.get("exposure_lr_delay_steps", 0)
    ns.exposure_lr_delay_mult    = gaussian_set.get("exposure_lr_delay_mult",  0.0)
    ns.percent_dense             = gaussian_set.get("percent_dense",           0.01)
    ns.lambda_dssim              = gaussian_set.get("lambda_dssim",            0.2)
    ns.densification_interval    = gaussian_set.get("stabilizer_densification_interval",
                                   gaussian_set.get("densification_interval",  100))
    ns.opacity_reset_interval    = gaussian_set.get("opacity_reset_interval",  3000)
    ns.densify_from_iter         = gaussian_set.get("densify_from_iter",       500)
    if not gaussian_set.get("stablizer_densify", True):
        ns.densify_until_iter    = 0
    else:
        ns.densify_until_iter    = gaussian_set.get("stab_densify_until") or gaussian_set.get("densify_until_iter",      min(15_000, iterations))
    ns.densify_grad_threshold    = gaussian_set.get("stabilizer_grad_ths",
                                   gaussian_set.get("densify_grad_threshold",  0.0002))
    ns.opa_pruning_ths           = gaussian_set.get("stabilizer_opa_pruning_ths", 0.005)
    ns.desicnt                   = gaussian_set.get("stabilizer_densification_limit", None)  # None = unlimited
    ns.depth_l1_weight_init      = gaussian_set.get("depth_l1_weight_init",    1.0)
    ns.depth_l1_weight_final     = gaussian_set.get("depth_l1_weight_final",   0.01)
    ns.random_background         = gaussian_set.get("random_background",       False)
    ns.optimizer_type            = gaussian_set.get("optimizer_type",          "default")
    return ns


def _build_pipe_params(gaussian_set: dict) -> Namespace:
    """Build a PipelineParams-compatible Namespace from a gaussian_set dict."""
    ns = Namespace()
    ns.convert_SHs_python  = gaussian_set.get("convert_SHs_python",  False)
    ns.compute_cov3D_python = gaussian_set.get("compute_cov3D_python", False)
    ns.debug               = gaussian_set.get("debug",                False)
    ns.antialiasing        = gaussian_set.get("antialiasing",         False)
    return ns


# ── Core runners ───────────────────────────────────────────────────────────────

def _run_3dgs(gaussian_set: dict, iterations: int) -> dict:
    """Run the 3D Gaussian Splatting optimiser for *iterations* steps.

    Args:
        gaussian_set: Dict that must contain at minimum:
            - ``source_path`` – path to the scene directory (COLMAP format)
            - ``model_path``  – directory where outputs will be saved
            Other keys are used as optional overrides for training hyper-params.
        iterations: Number of training iterations to run.

    Returns:
        Updated gaussian_set with ``model_path`` pointing to the trained output.
    """
    # ── Lazy import with namespace-package reset ────────────────────────────────
    # FlowFormer-Official/core/ is also on sys.path and contains a 'utils/'
    # directory. If src.classifier was imported first, Python may have cached a
    # 'utils' namespace package that lacks gaussian-splatting's loss_utils etc.
    # We clear that cache here and ensure _3DGS_ROOT is first on sys.path before
    # importing _3dgs_utils, so the correct 'utils' package is resolved.
    for _k in [k for k in sys.modules if k == "utils" or k.startswith("utils.")]:
        del sys.modules[_k]
    if str(_3DGS_ROOT) in sys.path:
        sys.path.remove(str(_3DGS_ROOT))
    sys.path.insert(0, str(_3DGS_ROOT))
    from . import _3dgs_utils
    # ───────────────────────────────────────────────────────────────────────────

    dataset = _build_dataset_params(gaussian_set)
    opt     = _build_opt_params(gaussian_set, iterations)
    pipe    = _build_pipe_params(gaussian_set)

    testing_iterations    = gaussian_set.get("testing_iterations",    [iterations])
    saving_iterations     = gaussian_set.get("saving_iterations",     [iterations])
    # extra stabilizer snapshots for diagnostics, e.g. STAB_SAVE_ITERS=1000,2000,6000
    saving_iterations     = sorted(set(saving_iterations) | {int(x) for x in os.environ.get("STAB_SAVE_ITERS", "").split(",") if x.strip()})
    checkpoint_iterations = gaussian_set.get("checkpoint_iterations", [])
    checkpoint            = gaussian_set.get("start_checkpoint",      None)
    debug_from            = gaussian_set.get("debug_from",            -1)

    elapsed = _3dgs_utils.training(
        dataset,
        opt,
        pipe,
        testing_iterations,
        saving_iterations,
        checkpoint_iterations,
        checkpoint,
        debug_from,
        init_ply_path=gaussian_set.get("init_ply_path"),
        test_idx=gaussian_set.get("test_idx"),
        show_denom=gaussian_set.get("show_denom", False),
        track_densification=gaussian_set.get("track_densification", False),
        frame_window=gaussian_set.get("stablizer_frame_window"),
        frame_center=gaussian_set.get("stablizer_frame_center"),
        stab_s2d={k: gaussian_set.get(k) for k in ("stab_s2d_iters", "stab_s2d_thr", "stab_s2d_views", "stab_s2d_ctol")},
        stab_reloc={k: gaussian_set.get(k) for k in ("stab_reloc_iters", "stab_reloc_inputs", "stab_reloc_check", "stab_reloc_pt")},
        stab_gradcons={"stab_gradcons_thr": gaussian_set.get("stab_gradcons_thr")},
        kf_stab=gaussian_set.get("kf_stab"),
        exclude_test_strict=bool(gaussian_set.get("stab_exclude_test", False)),
    )

    return {**gaussian_set, "model_path": dataset.model_path, "_elapsed": elapsed or 0.0}


_STG_VARIANT_DEFAULTS = {
    "full": {"model": "ours_full", "preprocesspoints": 0, "rdpip": "train_ours_full", "rgbfunction": "sandwich"},
    "lite": {"model": "ours_lite", "preprocesspoints": 3, "rdpip": "train_ours_lite", "rgbfunction": "rgbv1"},
}


def _run_stg(gaussian_set: dict, iterations: int, variant: str = "full", preloaded_images: dict = None, static_opacity: bool = False) -> dict:
    """Run the SpacetimeGaussians optimiser for *iterations* steps.

    Args:
        gaussian_set: Dict that must contain at minimum:
            - ``source_path`` – path to the scene directory (COLMAP format)
            - ``model_path``  – directory where outputs will be saved
            Other keys are used as optional overrides for training hyper-params.
        iterations: Number of training iterations to run.
        variant: ``"full"`` or ``"lite"`` — selects the STG model variant.

    Returns:
        Updated gaussian_set with ``model_path`` pointing to the trained output.
    """
    if variant not in _STG_VARIANT_DEFAULTS:
        raise ValueError(f"Unknown STG variant: '{variant}'. Expected 'full' or 'lite'.")
    vdefaults = _STG_VARIANT_DEFAULTS[variant]
    # ── Lazy import with namespace-package reset ────────────────────────────────
    # Ensure STG root is first on sys.path so helper_train and
    # thirdparty.gaussian_splatting.* resolve to STG's copies.
    _STG_GS_ROOT = _STG_ROOT / "thirdparty" / "gaussian_splatting"
    for _k in [k for k in sys.modules if k == "helper_train" or k.startswith("thirdparty.") or k == "scene" or k.startswith("scene.") or k == "utils" or k.startswith("utils.")]:
        del sys.modules[_k]
    for _p in [str(_STG_ROOT), str(_STG_GS_ROOT), str(_3DGS_ROOT)]:
        if _p in sys.path:
            sys.path.remove(_p)
    sys.path.insert(0, str(_STG_GS_ROOT))
    sys.path.insert(0, str(_STG_ROOT))
    from . import _stg_utils
    # ───────────────────────────────────────────────────────────────────────────

    _stg_utils.setgtisint8(gaussian_set.get("gtisint8", 0))

    dataset = Namespace(
        sh_degree       = gaussian_set.get("sh_degree", 3),
        source_path     = os.path.abspath(gaussian_set["source_path"]),
        model_path      = gaussian_set["model_path"],
        images          = gaussian_set.get("images", "images"),
        resolution      = gaussian_set.get("resolution", -1),
        white_background= gaussian_set.get("white_background", False),
        data_device     = gaussian_set.get("data_device", "cpu"),
        eval            = gaussian_set.get("eval", False),
        loader          = gaussian_set.get("loader", "colmap"),
        model           = gaussian_set.get("model", vdefaults["model"]),
        stab_ply_path   = gaussian_set.get("stab_ply_path", ""),
        test_idx        = gaussian_set.get("test_idx", None),
        frame_start     = gaussian_set.get("dynamic_start"),
    )

    opt = Namespace(
        iterations          = iterations,
        position_lr_init    = gaussian_set.get("position_lr_init",    0.00016),
        position_lr_final   = gaussian_set.get("position_lr_final",   0.0000016),
        position_lr_delay_mult = gaussian_set.get("position_lr_delay_mult", 0.01),
        position_lr_max_steps  = gaussian_set.get("position_lr_max_steps",  iterations),
        feature_lr          = gaussian_set.get("feature_lr",          0.0025),
        opacity_lr          = (gaussian_set.get("dynref_opacity_lr") if gaussian_set.get("dynref_opacity_lr") is not None
                               else gaussian_set.get("opacity_lr", 0.025)),
        scaling_lr          = gaussian_set.get("scaling_lr",          0.005),
        rotation_lr         = gaussian_set.get("rotation_lr",         0.001),
        percent_dense       = gaussian_set.get("percent_dense",        0.01),
        lambda_dssim        = gaussian_set.get("lambda_dssim",         0.2),
        densification_interval = gaussian_set.get("dynref_densification_interval",
                               gaussian_set.get("densification_interval", 100)),
        opacity_reset_interval = gaussian_set.get("opacity_reset_interval", 3000),
        densify_from_iter   = gaussian_set.get("densify_from_iter",   500),
        densify_until_iter  = gaussian_set.get("densify_until_iter",  min(15_000, iterations)),
        densify_grad_threshold = gaussian_set.get("dynref_grad_ths",
                               gaussian_set.get("densify_grad_threshold", 0.0002)),
        desicnt             = gaussian_set.get("dynref_densification_limit",
                               gaussian_set.get("desicnt",              6)),
        opthr               = gaussian_set.get("dynref_opa_pruning_ths",
                               gaussian_set.get("opthr",               0.005)),
        trbfslinit          = gaussian_set.get("trbfslinit",          0.0),
        omega_lr            = gaussian_set.get("omega_lr",            0.0001),
        trbfc_lr            = gaussian_set.get("trbfc_lr",            0.0001),
        trbfs_lr            = gaussian_set.get("trbfs_lr",            0.03),
        movelr              = gaussian_set.get("movelr",              3.5),
        featuret_lr         = gaussian_set.get("featuret_lr",         0.001),
        rgb_lr              = gaussian_set.get("rgb_lr",              0.0001),
        preprocesspoints    = gaussian_set.get("preprocesspoints",    vdefaults["preprocesspoints"]),
        addsphpointsscale   = gaussian_set.get("addsphpointsscale",   0.8),
        raystart            = gaussian_set.get("raystart",            0.7),
        prevpath            = gaussian_set.get("prevpath",            ""),
        batch               = gaussian_set.get("dynamic_batch", gaussian_set.get("batch", 2)),
        reg                 = gaussian_set.get("reg",                 0),
        gtmask              = gaussian_set.get("gtmask",              0),
        emsthr              = gaussian_set.get("emsthr",              0.2),
        farray              = gaussian_set.get("farray",              1),
        rayends             = gaussian_set.get("rayends",             0.5),
        shuffleems          = gaussian_set.get("shuffleems",          0),
        gtisint8            = gaussian_set.get("gtisint8",            0),
        num_workers                 = gaussian_set.get("num_workers",                 4),
        profile                     = gaussian_set.get("profile",                     False),
        dynamic_refiner_render_mode = gaussian_set.get("dynamic_refiner_render_mode", "fine"),
        render_mode                 = gaussian_set.get("render_mode",                 "fine"),
        prune_with_densify          = bool(gaussian_set.get("dynref_prune_with_densify", 0)),
        dyn_opacity_reset_interval  = (gaussian_set.get("dynref_opacity_reset_interval")
                                       if gaussian_set.get("dynref_opacity_reset_interval") is not None else 3000),
        lowopa_prune_ths            = gaussian_set.get("dynref_lowopa_prune_ths", None),
        lowopa_prune_ratio          = gaussian_set.get("dynref_lowopa_prune_ratio", None),
        lowopa_prune_iter           = gaussian_set.get("dynref_lowopa_prune_iter") or 15000,
        # emsstart is set below after stg_densify is resolved
        emsstart                    = 0,  # placeholder, overwritten below
    )

    # ── STG densification control ──────────────────────────────────────────────
    # stg_densify=True  → N3D-style densification (densify=2)
    # EMS_activate=True → EMS enabled (only meaningful when stg_densify=True)
    stg_densify  = gaussian_set.get("stg_densify",  False)
    ems_activate = gaussian_set.get("EMS_activate", True)
    if stg_densify:
        densify      = gaussian_set.get("densify", 2)
        opt.emsstart = gaussian_set.get("emsstart", 7000) if ems_activate else iterations + 99999
    else:
        densify      = 0
        opt.emsstart = iterations + 99999   # never trigger EMS
    # ──────────────────────────────────────────────────────────────────────────

    pipe = Namespace(
        convert_SHs_python  = gaussian_set.get("convert_SHs_python",  False),
        compute_cov3D_python = gaussian_set.get("compute_cov3D_python", False),
        debug               = gaussian_set.get("debug",                False),
    )

    saving_iterations = gaussian_set.get("saving_iterations", [iterations])
    saving_iterations = sorted(set(saving_iterations) | {int(x) for x in os.environ.get("DYN_SAVE_ITERS", "").split(",") if x.strip()})   # diag: extra dynamic-stage checkpoints
    debug_from        = gaussian_set.get("debug_from",        -1)
    duration          = gaussian_set.get("duration",          300)
    rgbfunction       = gaussian_set.get("rgbfunction",       vdefaults["rgbfunction"])
    rdpip             = gaussian_set.get("rdpip",             vdefaults["rdpip"])

    T_threshold = gaussian_set.get("T_threshold", 0.0001)
    dynamic_copy = gaussian_set.get("dynamic_copy", None)
    trbf_scale_init = gaussian_set.get("trbf_scale_init", None)
    dynamic_window = gaussian_set.get("dynamic_window", None)
    dynamic_window_margin = gaussian_set.get("dynamic_window_margin", 0) or 0
    dynamic_window_cont = gaussian_set.get("dynamic_window_cont", 0) or 0
    dynamic_cull = bool(gaussian_set.get("dynamic_cull", False))
    dynamic_cull_fast = bool(gaussian_set.get("dynamic_cull_fast", False))
    dynamic_cull_eps = gaussian_set.get("dynamic_cull_eps")
    dynamic_cull_grace = gaussian_set.get("dynamic_cull_grace", 500)
    static_cache_1pass = bool(gaussian_set.get("static_cache_1pass", False))
    s2d = {k: gaussian_set.get(k) for k in ("s2d_iters", "s2d_ratio", "s2d_score", "s2d_views")}
    dynamic_frame_schedule = gaussian_set.get("dynamic_frame_schedule")
    dynamic_copy_center = gaussian_set.get("dynamic_copy_center") or "start"
    inherit_tcenter = bool(gaussian_set.get("inherit_tcenter", False))
    kf_frames = (gaussian_set.get("kf_stab") or {}).get("frames")
    kf_vel_path = gaussian_set.get("kf_vel_path")
    copy_flow = None
    if gaussian_set.get("copy_flow_tracks") is not None:
        copy_flow = {"tracks": gaussian_set["copy_flow_tracks"], "views": gaussian_set["relabel_cam_names"],
                     "pos": gaussian_set.get("copy_flow_pos"), "vel": gaussian_set.get("copy_flow_vel")}

    elapsed = _stg_utils.train(
        dataset,
        opt,
        pipe,
        saving_iterations,
        debug_from,
        densify=densify,
        duration=duration,
        rgbfunction=rgbfunction,
        rdpip=rdpip,
        preloaded_images=preloaded_images,
        T_threshold=T_threshold,
        static_opacity=static_opacity,
        dynamic_copy=dynamic_copy,
        trbf_scale_init=trbf_scale_init,
        dynamic_window=dynamic_window,
        dynamic_window_margin=dynamic_window_margin,
        dynamic_window_cont=dynamic_window_cont,
        dynamic_cull=dynamic_cull,
        dynamic_cull_fast=dynamic_cull_fast,
        dynamic_cull_eps=dynamic_cull_eps,
        dynamic_cull_grace=dynamic_cull_grace,
        static_cache_1pass=static_cache_1pass,
        s2d=s2d,
        dynamic_frame_schedule=dynamic_frame_schedule,
        dynamic_copy_center=dynamic_copy_center,
        inherit_tcenter=inherit_tcenter,
        copy_flow=copy_flow,
        kf_frames=kf_frames,
        kf_vel_path=kf_vel_path,
    )

    return {**gaussian_set, "model_path": dataset.model_path, "_elapsed": elapsed or 0.0}


def _run_dynamic_refiner(gaussian_set: dict, dynamic_iter: int, dynamic_refiner_type: str = "stg", preloaded_images: dict = None) -> dict:
    """Refine dynamic Gaussians.

    Args:
        gaussian_set: Gaussian set produced by the stabiliser stage.
        dynamic_iter: Number of iterations for dynamic refinement.
        dynamic_refiner_type: Which refiner to use.  Currently supports ``"stg"``.

    Returns:
        Refined gaussian_set.
    """
    if dynamic_refiner_type in ("stg", "stg_full"):
        return _run_stg(gaussian_set, dynamic_iter, variant="full", preloaded_images=preloaded_images)
    if dynamic_refiner_type == "stg_lite":
        return _run_stg(gaussian_set, dynamic_iter, variant="lite", preloaded_images=preloaded_images)
    if dynamic_refiner_type == "ours1":
        return _run_stg(gaussian_set, dynamic_iter, variant="lite", preloaded_images=preloaded_images, static_opacity=True)

    raise ValueError(f"Unknown dynamic_refiner_type: '{dynamic_refiner_type}'")


# ── Stablizer dispatcher ───────────────────────────────────────────────────────

def _run_stablizer(gaussian_set: dict, stablizer_type: str, stablizer_iter: int) -> dict:
    """Run the stabiliser stage.

    Args:
        gaussian_set: Input Gaussian set (dict).
        stablizer_type: Which stabiliser to use.  Currently supports ``"3dgs"``.
        stablizer_iter: Number of training iterations for the stabiliser.

    Returns:
        Stabilised gaussian_set.
    """
    if stablizer_type == "3dgs":
        return _run_3dgs(gaussian_set, stablizer_iter)

    raise ValueError(f"Unknown stablizer_type: '{stablizer_type}'")


# ── Public entry point ─────────────────────────────────────────────────────────

def run_trainer(gaussian_set: dict, stablizer_iter: int, dynamic_iter: int, stablizer_type: str = "3dgs", dynamic_refiner_type: str = "stg") -> dict:
    """Run the full training pipeline.

    Stages (executed sequentially):
        1. Stabiliser  – optimises the initial Gaussian set (e.g. via 3DGS)
        2. Dynamic refiner – refines the dynamic Gaussian regions

    Args:
        gaussian_set: Dict produced by the classifier pipeline.  Must contain
            at minimum ``source_path`` and ``model_path``.
        stablizer_iter: Number of iterations for the stabiliser stage.
        dynamic_iter: Number of iterations for the dynamic refiner stage.
        stablizer_type: Stabiliser backend to use (default: ``"3dgs"``).

    Returns:
        Final gaussian_set after both stages.
    """
    stab_gs = {**gaussian_set, "resolution": gaussian_set.get("stablizer_resolution", gaussian_set.get("resolution", -1))}

    # ── Background pre-loading ─────────────────────────────────────────────────
    # Start loading dynamic-refiner training images into RAM now, so they are
    # ready (or nearly ready) by the time the stabiliser finishes.
    # This is pure CPU/disk work and does not interfere with GPU training.
    _preload_future = None
    if dynamic_iter > 0:
        duration = gaussian_set.get("duration", 300)
        dyn_gs_params = {
            **gaussian_set,
            "resolution": gaussian_set.get("dynamic_refiner_resolution",
                                           gaussian_set.get("resolution", -1)),
        }
        _executor = ThreadPoolExecutor(max_workers=1)
        io_workers = gaussian_set.get("preload_io_workers", 4)
        _preload_future = _executor.submit(_preload_images, dyn_gs_params, duration, io_workers)
        _quiet("[preload] Background image pre-loading started.")
    # ──────────────────────────────────────────────────────────────────────────

    if gaussian_set.get("reuse_stab_dir"):
        # dynamic-only run: take the stabilizer output (iteration_{stablizer_iter}) of another run
        import shutil
        dst = Path(gaussian_set["model_path"]) / "point_cloud" / f"iteration_{stablizer_iter}"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(gaussian_set["reuse_stab_dir"], dst)
        print(f"[trainer] reuse_stab_dir: stabilizer skipped, using {gaussian_set['reuse_stab_dir']}")
        stab_time = 0.0
    else:
        gaussian_set = _run_stablizer(stab_gs, stablizer_type, stablizer_iter)
        stab_time = gaussian_set.pop("_elapsed", 0.0)

    # Record stabilizer output PLY path for dynamic refiner.
    # When stablizer_iter=0 the stabilizer never runs, so fall back to the
    # classifier's initial PLY which already carries type labels.
    _stab_ply = Path(gaussian_set["model_path"]) / "point_cloud" / f"iteration_{stablizer_iter}" / "point_cloud.ply"
    if _stab_ply.exists():
        gaussian_set["stab_ply_path"] = str(_stab_ply)
    else:
        _init_ply = Path(gaussian_set.get("init_ply_path", ""))
        gaussian_set["stab_ply_path"] = str(_init_ply) if _init_ply.exists() else ""

    # --kf_after_stab: the copies were built from the stabilized model; refine only them on keyframe cameras
    kfa = gaussian_set.get("kf_after_stab")
    if kfa:
        if kfa["iters"] > 0:
            
            _kfd = os.environ.get("KF_DENSIFY")
            rg = {**stab_gs, "init_ply_path": kfa["ply"], "stablizer_densify": bool(_kfd),
                  **({"stab_densify_until": int(_kfd), "densify_from_iter": 500} if _kfd else {}),
                  "kf_stab": {**gaussian_set["kf_stab"], "static_frame0": True, "frame0_prob": 0.0, "masks": None}}
            rg = _run_3dgs(rg, kfa["iters"])
            stab_time += rg.get("_elapsed", 0.0)
            gaussian_set["stab_ply_path"] = str(Path(gaussian_set["model_path"]) / "point_cloud" / f"iteration_{kfa['iters']}" / "point_cloud.ply")
        else:
            gaussian_set["stab_ply_path"] = kfa["ply"]
        print(f"[trainer] kf_after_stab: copies refined for {kfa['iters']} iterations → {gaussian_set['stab_ply_path']}")
        
        _gsw_mode = os.environ.get("KF_GRADSW")
        if _gsw_mode:
            import json as _json
            from . import grad_switch as _gsw
            _an = Path(gaussian_set["model_path"]) / "analysis"
            if _gsw_mode == "apply":
                import time as _time
                _quiet(f"[prep] gradient start {_time.strftime('%H:%M:%S')}", flush=True)
                _t = _time.time()
                
                
                _gate = None
                if os.environ.get("KF_GRADSW_GATE") == "photo":
                    import importlib.util as _ilu_g
                    _sp = _ilu_g.spec_from_file_location("switch_gate", Path(__file__).resolve().parents[1] / "classifier" / "switch_gate.py")
                    _sg = _ilu_g.module_from_spec(_sp); _sp.loader.exec_module(_sg)
                    _kfs = gaussian_set["kf_stab"]
                    _gcams = [int(c) for c in os.environ.get("KF_GRADSW_GATE_CAMS", "5,9,11").split(",")]
                    _gthr, _gfrac = float(os.environ.get("KF_GRADSW_GATE_THR", 0.1)), float(os.environ.get("KF_GRADSW_GATE_FRAC", 0.2))
                    if "img_tmpl" in _kfs:      # Technicolor
                        _gate = _sg.technicolor_gate_fn(_kfs["input_path"], _kfs["img_tmpl"], _kfs["img_offset"], int(gaussian_set["duration"]),
                                                        _gcams, thr=_gthr, frac=_gfrac)
                    else:                       # DyNeRF
                        _gate = _sg.dynerf_gate_fn(_kfs["input_path"], int(gaussian_set["duration"]), _gcams, thr=_gthr, frac=_gfrac)
                _info = _gsw.apply(gaussian_set["stab_ply_path"], _an / "grad_switch.npz", float(os.environ["KF_GRADSW_LAM"]),
                                   len(gaussian_set["kf_stab"]["frames"]), vel_path=gaussian_set.get("kf_vel_path"),
                                   key=os.environ.get("KF_GRADSW_KEY", "r"), do_down=bool(os.environ.get("KF_GRADSW_DOWN")), gate_fn=_gate)
                _info["score_time_s"] = _json.load(open(_an / "grad_switch_time.json"))["score_time_s"]
                _info["apply_time_s"] = round(_time.time() - _t, 1)
                _quiet(f"[prep] gradient end {_time.strftime('%H:%M:%S')}", flush=True)
                _json.dump(_info, open(_an / "grad_switch.json", "w"), indent=1)
            if os.environ.get("KF_GRADSW_EXIT"):
                raise SystemExit("[grad_switch] KF_GRADSW_EXIT: stop after scores")

    # Optional: re-label dynamic Gaussians that the stabilizer spread outside the 2D dynamic masks
    if gaussian_set.get("relabel_after_stabilizer") and gaussian_set.get("stab_ply_path"):
        from .relabel import relabel_dynamic
        gaussian_set["stab_ply_path"] = relabel_dynamic(
            gaussian_set["stab_ply_path"], gaussian_set["source_path"], gaussian_set["model_path"],
            gaussian_set["relabel_view_labels"], gaussian_set["relabel_cam_names"])

    # Optional (Technicolor): promote slowly-moving static Gaussians to dynamic by temporal colour consistency
    if gaussian_set.get("promote_temporal_thr") is not None and gaussian_set.get("stab_ply_path"):
        from .promote_temporal import promote
        gaussian_set["stab_ply_path"] = promote(
            gaussian_set["stab_ply_path"], gaussian_set["source_path"], Path(gaussian_set["source_path"]).name,
            int(gaussian_set["frame_offset"]), int(gaussian_set["test_idx"]), thr=float(gaussian_set["promote_temporal_thr"]))

    dyn_time = 0.0
    if dynamic_iter > 0:
        # Collect pre-loaded images (wait if still in progress)
        preloaded_images = _preload_future.result()
        _executor.shutdown(wait=False)

        dyn_gs = {**gaussian_set, "resolution": gaussian_set.get("dynamic_refiner_resolution", gaussian_set.get("resolution", -1))}
        gaussian_set = _run_dynamic_refiner(dyn_gs, dynamic_iter, dynamic_refiner_type, preloaded_images=preloaded_images)
        dyn_time = gaussian_set.pop("_elapsed", 0.0)

        # Dynamic refiner does not retrain the rgbdecoder, so .pt is only saved
        # at stablizer_iter. Copy it to the final iteration folder so render.py
        # can find it alongside the final .ply.
        model_path = Path(gaussian_set["model_path"])
        src_pt = model_path / "point_cloud" / f"iteration_{stablizer_iter}" / "dynamic_point_cloud.pt"
        dst_pt = model_path / "point_cloud" / "final" / "dynamic_point_cloud.pt"
        if src_pt.exists() and not dst_pt.exists():
            import shutil
            dst_pt.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_pt, dst_pt)

    gaussian_set["_train_stab_time"] = stab_time
    gaussian_set["_train_dyn_time"]  = dyn_time
    return gaussian_set
