import argparse
import os
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from src.config_util import load_config, save_config, finalize_outputs
from src.classifier import initial_classifier, load_depthsplat_cfg, load_technicolor_cameras, cam_center_world
from src.trainer import run_trainer
import time as _tprep

def _quiet(*a, **k):   # messages not shown in the release
    pass



def _PS(tag):   
    print(f"[prep] {tag} {_tprep.strftime('%H:%M:%S')}.{int((_tprep.time() % 1) * 1000):03d}", flush=True)

# ── Technicolor view selection helpers ────────────────────────────────────────
# Technicolor cameras are static (one calibration for the whole scene, parsed
# directly from cameras_parameters.txt) — no COLMAP/per-frame pose data needed.

def _load_cam_centers(input_path: Path, tidx: int) -> dict:
    """Return {cam_idx: world_position (np.ndarray [3])} from cameras_parameters.txt.

    `tidx` is unused (kept for signature parity with the dynerf/hypernerf
    variants) since Technicolor's rig calibration does not change per frame.
    """
    cams = load_technicolor_cameras(input_path)
    return {i: cam_center_world(c) for i, c in cams.items()}


def _fps_select(cam_centers: dict, vnum: int, exclude_idx: int) -> list:
    """Farthest-based selection: choose `vnum` train cameras maximising spread.

    For vnum==2: O(n²) exhaustive search for the farthest pair.
    For vnum>2:  greedy FPS (start from index 0 of sorted train cameras,
                 iteratively pick the one farthest from the current set).
    """
    train = {k: v for k, v in cam_centers.items() if k != exclude_idx}
    indices = sorted(train.keys())
    positions = np.array([train[i] for i in indices])   # (N, 3)

    if vnum == 2:
        best_dist, best_pair = -1.0, (indices[0], indices[1])
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                d = float(np.linalg.norm(positions[i] - positions[j]))
                if d > best_dist:
                    best_dist, best_pair = d, (indices[i], indices[j])
        selected = sorted(best_pair)
        _quiet(f"[view_selection] FPS: cam{selected[0]:02d} & cam{selected[1]:02d} "
              f"(max pairwise dist={best_dist:.4f})")
        return selected

    # Greedy FPS for vnum > 2
    selected_local = [0]                                # index into `indices`
    min_dists = np.full(len(indices), np.inf)
    for _ in range(vnum - 1):
        last = positions[selected_local[-1]]
        dists = np.linalg.norm(positions - last, axis=1)
        min_dists = np.minimum(min_dists, dists)
        min_dists[selected_local] = -1                  # already selected
        selected_local.append(int(np.argmax(min_dists)))

    selected = sorted(indices[i] for i in selected_local)
    _quiet(f"[view_selection] FPS (greedy): selected {[f'cam{i:02d}' for i in selected]}")
    return selected


def _nps_select(cam_centers: dict, vnum: int, test_idx: int) -> list:
    """Nearest-to-test-camera selection: choose `vnum` train cameras closest to test."""
    if test_idx not in cam_centers:
        raise ValueError(f"Test camera cam{test_idx:02d} not found in COLMAP data")
    test_pos = cam_centers[test_idx]
    train = {k: v for k, v in cam_centers.items() if k != test_idx}
    dists = sorted(train.items(), key=lambda kv: float(np.linalg.norm(kv[1] - test_pos)))
    selected = sorted(kv[0] for kv in dists[:vnum])
    detail = ", ".join(f"cam{kv[0]:02d}(d={np.linalg.norm(kv[1]-test_pos):.4f})"
                       for kv in dists[:vnum])
    _quiet(f"[view_selection] NPS: selected {detail}  (nearest to cam{test_idx:02d})")
    return selected


def _random_select(cam_centers: dict, vnum: int, exclude_idx: int) -> list:
    """Random selection: choose `vnum` train cameras uniformly at random."""
    import random
    train_indices = sorted(k for k in cam_centers if k != exclude_idx)
    selected = sorted(random.sample(train_indices, vnum))
    _quiet(f"[view_selection] random: selected {[f'cam{i:02d}' for i in selected]}")
    return selected


def _cam_nums_to_positions(input_path: Path, cam_nums: list) -> list:
    """Identity mapping for Technicolor: cam numbers 00-15 are contiguous, so
    camera number == list position (no missing cameras, unlike some dynerf scenes).
    """
    return sorted(cam_nums)

# ─────────────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_type',      type=str, default='technicolor')
    parser.add_argument('--frame_offset',    type=int, default=None,
                        help='Absolute start frame of the 50-frame window (overrides '
                             'config/technicolor.json "frame_offsets" lookup by scene name)')
    parser.add_argument('--duration',        type=int, default=None,
                        help='Number of frames (overrides config duration 50). Full-sequence runs: '
                             'Birthday 304, Fabien 200, Painter 372, Theater 391, Train 340 (with --frame_offset)')
    parser.add_argument('--input_path',      type=str, required=True,
                        help='Path to the scene root directory')
    parser.add_argument('--output_path',     type=str, default='outputs/classifier',
                        help='Root output directory for PLY files')
                        
    parser.add_argument('--save_init',       action='store_true', default=True,
                        help='Save initial Gaussians as PLY')
    parser.add_argument('--stablizer_iter',  type=int, default=None,
                        help='Override stablizer_iter from config')
    parser.add_argument('--dynamic_iter',    type=int, default=None,
                        help='Override dynamic_iter from config')
    parser.add_argument('--classifier_ths',      type=float, default=None,
                        help='Override classifier_ths from config')
    parser.add_argument('--classifier_ths_type', type=str,   default=None,
                        help='Override classifier_ths_type from config (fixed | clustering | 2order-kmeans)')
    parser.add_argument('--classifier_kmeans_n', type=int,   default=None,
                        help='Override classifier_kmeans_n from config (N for 2order-kmeans)')
    parser.add_argument('--classifier_interval', type=int,   default=None,
                        help='Override classifier_interval from config')
    parser.add_argument('--compact_flowformer', action='store_true', default=False,
                        help='Only compare tidx vs tidx+1 for optical flow (single pair)')
    parser.add_argument('--classifier_only', action='store_true', default=False,
                        help='Run only the classifier stage and exit (no stabilizer/dynamic refiner training). '
                             'Saves optical_flow_v*.png (B/W mask) and overlay_v*.png (mask over original image) '
                             'under <output_path>/<scene>/analysis/.')
    parser.add_argument('--init_resolution', type=int, nargs=2, default=None,
                        metavar=('W', 'H'),
                        help='Override init_resolution from config (e.g. --init_resolution 960 536)')
    parser.add_argument('--track_densification', action='store_true', default=False,
                        help='Record split/clone/pruned Gaussian counts per densification step')
    # dyncopy / static caching 1-pass / training culling (same semantics as optimization.py)
    parser.add_argument('--dynamic_copy',         type=int,   default=None,
                        help='Static->dynamic handoff: copy each dynamic primitive duration//X times and space '
                             'their trbf_center at intervals of X frames (see optimization.py)')
    parser.add_argument('--trbf_scale_init',      type=float, default=None,
                        help='Override the raw trbf_scale init value at the static->dynamic handoff')
    parser.add_argument('--static_cache_1pass',   action=argparse.BooleanOptionalAction, default=None,
                        help='Dynamic refiner static caching: render dynamic once over the cached static image '
                             'instead of twice. Default from config (static_cache_1pass)')
    parser.add_argument('--fix_pad_intrinsics',   action='store_true', default=False,
                        help='Rescale DepthSplat intrinsics for the 32-multiple padding (136 -> 160 squashes '
                             'the Technicolor init geometry by 15%% without this)')
    
    parser.add_argument('--inherit_tcenter', action='store_true', default=False,
                        help='densification children inherit the parent temporal centre')
    parser.add_argument('--kf_stab', action='store_true', default=False,
                        help='keyframe stabilizer: dynamic copies placed by flow at keyframes, stabilizer trained on '
                             'frame 0 + keyframe cameras (src/classifier/kf_init.py, src/trainer/kf_stab.py)')
    parser.add_argument('--kf_static_frame0', action='store_true', default=False,
                        help='with --kf_stab: static learns only from frame-0 cameras')
    parser.add_argument('--kf_frame0_prob', type=float, default=None,
                        help='with --kf_stab: probability of sampling a frame-0 camera')
    parser.add_argument('--kf_flow_vel', action='store_true', default=False,
                        help='with --kf_stab: initialise copy velocity from flow')
    parser.add_argument('--kf_after_stab', type=int, default=None,
                        help='with --kf_stab and --reuse_stab_dir: build the copies from the reused frame-0 stabilizer and '
                             'refine only them on keyframe cameras for this many iterations')
    parser.add_argument('--kf_static_mask', action='store_true', default=False,
                        help='with --kf_stab: static is not trained on moving pixels of keyframes (FlowFormer mask)')
    parser.add_argument('--reuse_stab_dir', type=str, default=None,
                        help='skip the stabilizer and use this stabilizer output folder (…/point_cloud/iteration_15000)')
    parser.add_argument('--kf_track_size', type=int, nargs=2, default=[408, 768], metavar=('H', 'W'),
                        help='resolution of the flow tracks used to place keyframe copies')
    parser.add_argument('--stab_reloc_iters',     type=str,   default=None,
                        help='Stabilizer iterations (comma separated) at which wrong-depth Gaussians are relocated '
                             'by multi-view consistency of the input views\' rendered depth (src/trainer/stab_reloc.py)')
    parser.add_argument('--stab_gradcons_thr',    type=float, default=None,
                        help='Stabilizer: do not densify Gaussians whose cross-view gradient consistency |sum g|/sum|g| '
                             'is below this (src/trainer/_3dgs_utils.py)')
    parser.add_argument('--relabel_after_stabilizer', action='store_true', default=False,
                        help='After the stabilizer keep a Gaussian dynamic only if it projects inside the (dilated) 2D '
                             'dynamic mask of every input view it is visible in (src/trainer/relabel.py)')
    parser.add_argument('--promote_temporal_thr', type=float, default=None,
                        help='After the stabilizer, static Gaussians whose colour matches later frames in fewer than this '
                             'fraction of (camera, frame) pairs become dynamic (src/trainer/promote_temporal.py)')
    parser.add_argument('--init_reloc',           action='store_true', default=False,
                        help='Before training, move DepthSplat init Gaussians whose depth is judged wrong by multi-view '
                             'patch consistency (src/classifier/init_reloc.py)')
    parser.add_argument('--depth_scale_calib',    action='store_true', default=False,
                        help='Rescale the DepthSplat init by one per-scene depth scale chosen by photo-consistency '
                             'with the other training cameras (src/classifier/depth_scale.py)')
    parser.add_argument('--colmap_init',          action='store_true', default=False,
                        help='Diagnostic: replace the DepthSplat init geometry with the frame-0 COLMAP points '
                             '(<data>_proc/<scene>/colmap_0/sparse/0/points3D.bin), labelled with our 2D masks')
    parser.add_argument('--scene_extent',         type=str,   default=None,
                        help='Scene extent used for position lr / percent_dense / world-size prune: '
                             'camera (3DGS default: camera-spread radius, ~0.16 here) | init_depth '
                             '(median depth of the DepthSplat init Gaussians over the training cameras). '
                             'Default from config (scene_extent)')
    parser.add_argument('--dynamic_cull',         action='store_true', default=False,
                        help='RBF dynamic Gaussians: during training rasterize only those whose opacity x '
                             'temporal weight is >= 1/255 at the sampled frame')
    parser.add_argument('--dynamic_cull_fast',    action='store_true', default=False,
                        help='With --dynamic_cull: compute position/rotation/colour only for the kept Gaussians')
    parser.add_argument('--num_workers',          type=int,   default=None,
                        help='Override num_workers from config (DataLoader workers for dynamic refiner)')
    parser.add_argument('--gtisint8',             type=int,   default=None,
                        help='Override gtisint8 from config (0=float, 1=int8 GT images)')
    parser.add_argument('--dynamic_refiner_type', type=str,   default=None,
                        help='Override dynamic_refiner_type from config (e.g. stg_lite, ours1)')
    parser.add_argument('--tidx',                 type=int,   default=None,
                        help='Override tidx from config (reference frame index for COLMAP)')
    parser.add_argument('--view_selection', type=str, default=None,
                        help='Override view_selection from config (manual | FPS | NPS)')
    parser.add_argument('--vidx', type=int, nargs='+', default=None,
                        help='Override vidx from config (camera indices for manual view_selection, e.g. --vidx 0 15)')
    parser.add_argument('--vnum', type=int, default=None,
                        help='Override vnum from config (number of DepthSplat context views, e.g. --vnum 4)')
    parser.add_argument('--render_mode', type=str, default=None,
                        help='Override render_mode from config (e.g. fine, fast, fast2)')
    parser.add_argument('--fast_luminance_threshold', type=float, default=None,
                        help='Override fast_luminance_threshold from config')
    parser.add_argument('--stablizer_resolution', type=int, default=None,
                        help='Override stablizer_resolution from config (1 = original resolution)')
    parser.add_argument('--dynamic_refiner_resolution', type=int, default=None,
                        help='Override dynamic_refiner_resolution from config (1 = original resolution)')
    parser.add_argument('--render_resolution', type=int, default=None,
                        help='Override render_resolution from config (1 = original resolution)')
    parser.add_argument('--emsstart', type=int, default=None,
                        help='Override EMS start iteration from config (STG Technicolor default: 1600; our default: 7000)')
    parser.add_argument('--emsthr', type=float, default=None,
                        help='Override EMS trigger threshold from config (STG Technicolor default: 0.6; our default: 0.2)')
    parser.add_argument('--densify_until_iter', type=int, default=None,
                        help='Override densify_until_iter from config (STG Technicolor default: 9000; our default: min(15000, dynamic_iter))')
    parser.add_argument('--rgbfunction', type=str, default=None,
                        help='Override rgbfunction from config (STG Technicolor default: "None"; our default: "rgbv1")')
    # Stabilizer densification
    parser.add_argument('--stabilizer_opa_pruning_ths',        type=float, default=None)
    parser.add_argument('--stabilizer_grad_ths',               type=float, default=None)
    parser.add_argument('--stabilizer_densification_interval', type=int,   default=None)
    parser.add_argument('--stabilizer_densification_limit',    type=int,   default=None)
    parser.add_argument('--stabilizer_densification_limit_type', type=str, default=None,
                        help='Override stabilizer_densification_limit_type (fixed | ED)')
    parser.add_argument('--stabilizer_densification_limit_ED',  type=float, default=None,
                        help='Override stabilizer_densification_limit_ED multiplier')
    # Dynamic refiner densification
    parser.add_argument('--dynref_opa_pruning_ths',            type=float, default=None)
    parser.add_argument('--dynref_grad_ths',                   type=float, default=None)
    parser.add_argument('--dynref_densification_interval',     type=int,   default=None)
    parser.add_argument('--dynref_densification_limit',        type=int,   default=None)
    ems_group = parser.add_mutually_exclusive_group()
    ems_group.add_argument('--EMS_activate',    dest='EMS_activate', action='store_true',  default=None)
    ems_group.add_argument('--no_EMS_activate', dest='EMS_activate', action='store_false')
    args = parser.parse_args()

    config = load_config(args.input_type)
    if args.stablizer_iter is not None:
        config['stablizer_iter'] = args.stablizer_iter
    if args.dynamic_iter is not None:
        config['dynamic_iter'] = args.dynamic_iter
    if args.classifier_ths is not None:
        config['classifier_ths'] = args.classifier_ths
    if args.classifier_ths_type is not None:
        config['classifier_ths_type'] = args.classifier_ths_type
    if args.classifier_kmeans_n is not None:
        config['classifier_kmeans_n'] = args.classifier_kmeans_n
    if args.classifier_interval is not None:
        config['classifier_interval'] = args.classifier_interval
    if args.num_workers is not None:
        config['num_workers'] = args.num_workers
    if args.gtisint8 is not None:
        config['gtisint8'] = args.gtisint8
    if args.dynamic_refiner_type is not None:
        config['dynamic_refiner_type'] = args.dynamic_refiner_type
    if args.tidx is not None:
        config['tidx'] = args.tidx
    if args.init_resolution is not None:
        config['init_resolution'] = args.init_resolution
        # NOTE: org_resolution must stay at the true native capture resolution
        # (2048x1088) — it's passed to DepthSplat as dataset.ori_image_shape,
        # so overwriting it here would misinform DepthSplat about the actual
        # native resolution of the source images.
    # Flow threshold (px at the initialization resolution) = classifier_ths_ratio x image width, so the same setting
    # holds at any resolution (0.3 px at 256 px width on Technicolor, 0.6 px at 512 px on Neural 3D).
    # An explicit --classifier_ths overrides it.
    if args.classifier_ths is None and "classifier_ths_ratio" in config:
        config['classifier_ths'] = config['classifier_ths_ratio'] * config['init_resolution'][1]
    print(f"[config] flow threshold {config['classifier_ths']:.3f} px at init resolution {config['init_resolution']}", flush=True)
    # Stabilizer densification overrides
    _stab_keys = ['stabilizer_opa_pruning_ths', 'stabilizer_grad_ths',
                  'stabilizer_densification_interval', 'stabilizer_densification_limit']
    for _k in _stab_keys:
        if getattr(args, _k) is not None:
            config[_k] = getattr(args, _k)
    if args.stabilizer_densification_limit_type is not None:
        config['stabilizer_densification_limit_type'] = args.stabilizer_densification_limit_type
    if args.stabilizer_densification_limit_ED is not None:
        config['stabilizer_densification_limit_ED'] = args.stabilizer_densification_limit_ED
    # Dynamic refiner densification overrides
    _dyn_keys = ['dynref_opa_pruning_ths', 'dynref_grad_ths',
                 'dynref_densification_interval', 'dynref_densification_limit']
    for _k in _dyn_keys:
        if getattr(args, _k) is not None:
            config[_k] = getattr(args, _k)
    if args.fix_pad_intrinsics:
        config['fix_pad_intrinsics'] = True
    if args.scene_extent is not None:
        config['scene_extent'] = args.scene_extent
    if args.dynamic_copy is not None:
        config['dynamic_copy'] = args.dynamic_copy
    if args.trbf_scale_init is not None:
        config['trbf_scale_init'] = args.trbf_scale_init
    if args.static_cache_1pass is not None:
        config['static_cache_1pass'] = args.static_cache_1pass
    if args.dynamic_cull:
        config['dynamic_cull'] = True
    if args.dynamic_cull_fast:
        config['dynamic_cull_fast'] = True
    if args.EMS_activate is not None:
        config['EMS_activate'] = args.EMS_activate
    if args.emsstart is not None:
        config['emsstart'] = args.emsstart
    if args.emsthr is not None:
        config['emsthr'] = args.emsthr
    if args.densify_until_iter is not None:
        config['densify_until_iter'] = args.densify_until_iter
    if args.rgbfunction is not None:
        config['rgbfunction'] = args.rgbfunction
    if args.render_mode is not None:
        config['render_mode'] = args.render_mode
    if args.fast_luminance_threshold is not None:
        config['fast_luminance_threshold'] = args.fast_luminance_threshold
    if args.stablizer_resolution is not None:
        config['stablizer_resolution'] = args.stablizer_resolution
    if args.dynamic_refiner_resolution is not None:
        config['dynamic_refiner_resolution'] = args.dynamic_refiner_resolution
    if args.render_resolution is not None:
        config['render_resolution'] = args.render_resolution
    
    _sv = config.get("scene_views", {}).get(Path(args.input_path).name)
    if _sv:
        config.update(_sv)
        print(f"[optimization] scene_views default for {Path(args.input_path).name}: {_sv}")
    if args.view_selection is not None:
        config['view_selection'] = args.view_selection
    if args.vidx is not None:
        config['vidx'] = args.vidx
    if args.vnum is not None:
        config['vnum'] = args.vnum

    
    view_selection = config.get("view_selection", "manual")
    vnum     = config["vnum"]
    test_idx = config.get("test_idx", 0)

    if view_selection == "manual":
        vidx = config["vidx"]
    elif view_selection == "FPS":
        cam_centers = _load_cam_centers(Path(args.input_path), config["tidx"])
        cam_nums = _fps_select(cam_centers, vnum, exclude_idx=test_idx)
        vidx = _cam_nums_to_positions(Path(args.input_path), cam_nums)
        _quiet(f"[view_selection] FPS cam nums {cam_nums} → list positions {vidx}")
    elif view_selection == "NPS":
        cam_centers = _load_cam_centers(Path(args.input_path), config["tidx"])
        cam_nums = _nps_select(cam_centers, vnum, test_idx=test_idx)
        vidx = _cam_nums_to_positions(Path(args.input_path), cam_nums)
        _quiet(f"[view_selection] NPS cam nums {cam_nums} → list positions {vidx}")
    elif view_selection == "random":
        cam_centers = _load_cam_centers(Path(args.input_path), config["tidx"])
        cam_nums = _random_select(cam_centers, vnum, exclude_idx=test_idx)
        vidx = _cam_nums_to_positions(Path(args.input_path), cam_nums)
        _quiet(f"[view_selection] random cam nums {cam_nums} → list positions {vidx}")
    else:
        raise ValueError(f"Unknown view_selection: '{view_selection}'. "
                         f"Choose from: 'manual', 'FPS', 'NPS', 'random'")
    config["vidx"] = vidx  
    # ──────────────────────────────────────────────────────────────────────────

    # ── frame_offset: absolute start frame of this scene's 50-frame window ──────
    scene_name = Path(args.input_path).name
    if args.duration is not None:
        config['duration'] = args.duration
    if args.frame_offset is not None:
        frame_offset = args.frame_offset
    else:
        frame_offset = config.get("frame_offsets", {}).get(scene_name)
        if frame_offset is None:
            raise ValueError(
                f"No frame_offset found for scene '{scene_name}' in "
                f"config/technicolor.json's 'frame_offsets'. Pass --frame_offset explicitly."
            )
    print(f"[optimization] scene={scene_name}  frame_offset={frame_offset}  "
          f"(absolute frames {frame_offset}..{frame_offset + config.get('duration', 50) - 1})")
    # ──────────────────────────────────────────────────────────────────────────

    depthsplat_overrides = {
        "experiment":    config['depthsplat_experiment'],
        "ckpt_path":     config['depthsplat_ckpt'],
        "image_shape":   config['init_resolution'],
        "org_image_shape": config['org_resolution'],
    }

    cfg = load_depthsplat_cfg(**depthsplat_overrides)

    _PS("initialization start")
    classifier_result = initial_classifier(
        cfg=cfg,
        save_init=args.save_init,
        input_type=args.input_type,
        input_path=Path(args.input_path),
        output_path=Path(args.output_path),
        init_resolution=tuple(config['init_resolution']),
        org_resolution=tuple(config['org_resolution']),
        tidx=config['tidx'],
        vnum=config['vnum'],
        vidx=config['vidx'],
        classifier_ths=config['classifier_ths'],
        classifier_interval=config.get('classifier_interval', 1),
        duration=config.get('duration', 300),
        classifier_ths_type=config.get('classifier_ths_type', 'fixed'),
        classifier_kmeans_n=config.get('classifier_kmeans_n', 8),
        fix_pad_intrinsics=config.get('fix_pad_intrinsics', False),
        compact_flowformer=args.compact_flowformer,
        frame_offset=frame_offset,
    )
    gaussians = classifier_result[0]
    classifier_time = classifier_result[0].get("classifier_time_s", 0.0)

    if args.classifier_only:
        print(f"[optimization] --classifier_only: stopping after classification "
              f"(see {Path(args.output_path) / gaussians['scene'] / 'analysis'})")
        return

    # Native (no-COLMAP) loader: source_path is the raw scene root itself.
    # `images` is repurposed to carry frame_offset through to the Technicolor
    # SceneInfo readers (see thirdparty/gaussian-splatting and
    # thirdparty/SpacetimeGaussians dataset_readers.py).
    gaussians["source_path"]   = str(Path(args.input_path))
    gaussians["images"]        = str(frame_offset)
    gaussians["loader"]        = "technicolor"
    gaussians["frame_offset"]  = frame_offset
    gaussians["model_path"]    = str(Path(args.output_path) / gaussians["scene"])
    gaussians["init_ply_path"] = str(Path(args.output_path) / gaussians["scene"] / "point_cloud" / "_initial" / "point_cloud.ply")

    if args.colmap_init:
        import shutil as _sh, importlib.util as _ilu2
        import numpy as _np_cd
        _spec2 = _ilu2.spec_from_file_location("colmap_init", Path(__file__).resolve().parent / "src" / "classifier" / "colmap_init.py")
        _ci = _ilu2.module_from_spec(_spec2); _spec2.loader.exec_module(_ci)
        _ip = Path(gaussians["init_ply_path"])
        _sh.copy(_ip, _ip.with_name("point_cloud_depthsplat.ply"))
        _scene_name = Path(args.input_path).name
        if os.environ.get("COLMAP_INIT_PLY"):   
            from plyfile import PlyData as _PlyCD
            _vd = _PlyCD.read(os.environ["COLMAP_INIT_PLY"])["vertex"].data
            _xd = _np_cd.stack([_vd["x"], _vd["y"], _vd["z"]], 1).astype(_np_cd.float64)
            _rd = _np_cd.stack([_vd["red"], _vd["green"], _vd["blue"]], 1).astype(_np_cd.float64)
            print(f"[colmap_init] dense COLMAP {len(_xd)} points from {os.environ['COLMAP_INIT_PLY']}", flush=True)
            _ci.build(None, args.input_path, Path(args.output_path) / gaussians["scene"] / "analysis",
                      config["vidx"], tuple(config["init_resolution"]), _ip, xyz=_xd, rgb=_rd)
        else:
            _ci.build(Path(str(Path(args.input_path).parent) + "_proc") / _scene_name / "colmap_0" / "sparse" / "0" / "points3D.bin",
                  args.input_path, Path(args.output_path) / gaussians["scene"] / "analysis",
                  config["vidx"], tuple(config["init_resolution"]), _ip)

    _PS("initialization end")
    if args.init_reloc and (not args.colmap_init or os.environ.get("COLMAP_RELOC", "") not in ("", "0")):   
        import shutil as _sh4, importlib.util as _ilu4
        _spec4 = _ilu4.spec_from_file_location("init_reloc", Path(__file__).resolve().parent / "src" / "classifier" / "init_reloc.py")
        _PS("relocation start")
        _ir = _ilu4.module_from_spec(_spec4); _spec4.loader.exec_module(_ir)
        _ip = Path(gaussians["init_ply_path"])
        _sh4.copy(_ip, _ip.with_name("point_cloud_depthsplat.ply"))
        # same strictness knobs as optimization.py (defaults = correct_init defaults, so unset env keeps old behaviour)
        config["init_reloc_time_s"] = _ir.correct_init(_ip, args.input_path, Path(args.input_path).name, frame_offset,
                                                        list(config["vidx"]), config["test_idx"],
                                                        fill=float(os.environ.get("INIT_RELOC_FILL", 8.0)),
                                                        uniq=float(os.environ.get("INIT_RELOC_UNIQ", 0.05)),
                                                        edge=float(os.environ.get("INIT_RELOC_EDGE", 0)))
        _PS("relocation end")
        config["init_reloc_fill"] = float(os.environ.get("INIT_RELOC_FILL", 8.0))
        config["init_reloc_uniq"] = float(os.environ.get("INIT_RELOC_UNIQ", 0.05))
        config["init_reloc_edge"] = float(os.environ.get("INIT_RELOC_EDGE", 0))

    
    
    
    if os.environ.get("STAB_INIT_ISO", "1" if config.get("stab_init_iso") else "0") != "0" and not args.colmap_init:
        from plyfile import PlyData as _PlyIso, PlyElement as _PlyElIso
        from scipy.spatial import cKDTree as _KDT
        import numpy as _npiso
        _ipi = Path(gaussians["init_ply_path"]); _vi = _PlyIso.read(str(_ipi))["vertex"].data.copy()
        _Xi = _npiso.stack([_vi["x"], _vi["y"], _vi["z"]], 1).astype(_npiso.float64)
        _di = _KDT(_Xi).query(_Xi, k=4)[0][:, 1:].mean(1)
        _di = _npiso.clip(_di, _npiso.percentile(_di, 1), _npiso.percentile(_di, 99))
        for _k in ("scale_0", "scale_1", "scale_2"):
            _vi[_k] = _npiso.log(_di).astype(_npiso.float32)
        _vi["rot_0"], _vi["rot_1"], _vi["rot_2"], _vi["rot_3"] = 1.0, 0.0, 0.0, 0.0
        _PlyIso([_PlyElIso.describe(_vi, "vertex")]).write(str(_ipi))
        config["init_iso"] = True
        print(f"[init_iso] {len(_vi)} init Gaussians → isotropic scale (kNN-3 mean, median {_npiso.median(_di):.4f})", flush=True)

    if args.depth_scale_calib and not args.colmap_init:
        import shutil as _sh3, importlib.util as _ilu3
        _spec3 = _ilu3.spec_from_file_location("depth_scale", Path(__file__).resolve().parent / "src" / "classifier" / "depth_scale.py")
        _ds = _ilu3.module_from_spec(_spec3); _spec3.loader.exec_module(_ds)
        _ip = Path(gaussians["init_ply_path"])
        _sh3.copy(_ip, _ip.with_name("point_cloud_depthsplat.ply"))
        config["depth_scale"] = _ds.calibrate(_ip, args.input_path, Path(args.input_path).name, frame_offset,
                                              list(config["vidx"]), config["test_idx"],
                                              out_log=_ip.with_name("depth_scale_curve.txt"))

    # Scene extent. The 3DGS/STG default extent is the camera-spread radius; the Technicolor
    # rig spans ~0.2 m while the scene is ~5 m away, which makes position lr, percent_dense and the
    # world-size prune ~30x too small (stabilizer train PSNR ~16 on Birthday). init_depth uses the
    # median depth of the DepthSplat init Gaussians instead (no tuning, read from the init itself).
    if config.get("scene_extent", "camera") == "init_depth":
        import numpy as _np
        from plyfile import PlyData
        import importlib.util as _ilu
        _spec = _ilu.spec_from_file_location("convert_technicolor", Path(__file__).resolve().parent / "src" / "classifier" / "convert_technicolor.py")
        _ct = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_ct)
        load_technicolor_cameras = _ct.load_technicolor_cameras
        _v = PlyData.read(gaussians["init_ply_path"])["vertex"]
        _xyz = _np.stack([_v["x"], _v["y"], _v["z"]], 1)
        _cams = load_technicolor_cameras(Path(args.input_path))
        _med = [float(_np.median((_xyz @ c["R_w2c"].T + c["T_w2c"])[:, 2]))
                for i, c in _cams.items() if i != config["test_idx"]]
        _extent = float(_np.mean(_med))
        os.environ["TECHNICOLOR_EXTENT"] = str(_extent)
        config["scene_extent_value"] = _extent
        print(f"[optimization] scene_extent=init_depth: {_extent:.3f} (median init depth over train cameras)")
    gaussians["test_idx"]               = config["test_idx"]
    gaussians["sh_degree"]              = config["SH_degree"]
    gaussians["stablizer_resolution"]   = config.get("stablizer_resolution", -1)
    gaussians["dynamic_refiner_resolution"] = config.get("dynamic_refiner_resolution", -1)
    gaussians["duration"]               = config.get("duration", 50)
    gaussians["stablizer_densify"]      = config.get("stablizer_densify", True)
    gaussians["stg_densify"]            = config.get("stg_densify", False)
    # densify=3 ("techni" mode): standard grad-threshold densify+prune, no z<4.5
    # heuristic (that heuristic assumes DyNeRF's LLFF-normalized coordinate scale).
    gaussians["densify"]                = config.get("densify", 3)
    gaussians["EMS_activate"]           = config.get("EMS_activate", True)
    gaussians["emsstart"]               = config.get("emsstart", 7000)
    gaussians["emsthr"]                 = config.get("emsthr", 0.2)
    if "densify_until_iter" in config:
        gaussians["densify_until_iter"] = config["densify_until_iter"]
    if "rgbfunction" in config:
        gaussians["rgbfunction"]        = config["rgbfunction"]
    gaussians["data_device"]            = config.get("data_device", "cpu")
    gaussians["gtisint8"]               = config.get("gtisint8", 0)
    gaussians["show_denom"]             = config.get("show_denom", False)
    gaussians["track_densification"]    = args.track_densification
    _render_mode       = config.get("render_mode",        "fine")
    _render_opacity_acc= config.get("render_opacity_acc", 0.9999)
    gaussians["T_threshold"]  = 1.0 - _render_opacity_acc if _render_mode == "fast" else 0.0001
    gaussians["render_mode"]  = _render_mode
    gaussians["dynamic_copy"]           = config.get("dynamic_copy")
    gaussians["stab_reloc_iters"]       = args.stab_reloc_iters
    gaussians["stab_gradcons_thr"]      = args.stab_gradcons_thr
    gaussians["promote_temporal_thr"]   = args.promote_temporal_thr
    gaussians["relabel_after_stabilizer"] = args.relabel_after_stabilizer
    gaussians["relabel_view_labels"]    = [f"v{int(v)}" for v in config["vidx"]]
    gaussians["relabel_cam_names"]      = [f"cam{int(v):02d}" for v in config["vidx"]]
    gaussians["stab_reloc_inputs"]      = [f"cam{int(v):02d}" for v in config["vidx"]]
    gaussians["stab_reloc_pt"]          = dict(input_dir=args.input_path, scene=Path(args.input_path).name, frame=frame_offset,
                                               inputs=list(config["vidx"]), test=config["test_idx"])   # STAB_RELOC_MODE=point
    gaussians["trbf_scale_init"]        = config.get("trbf_scale_init")
    gaussians["static_cache_1pass"]     = config.get("static_cache_1pass", False)
    gaussians["dynamic_cull"]           = config.get("dynamic_cull", False)
    gaussians["dynamic_cull_fast"]      = config.get("dynamic_cull_fast", False)
    for _k in _stab_keys + _dyn_keys:
        gaussians[_k] = config.get(_k)

    
    gaussians["inherit_tcenter"] = args.inherit_tcenter
    config["inherit_tcenter"] = args.inherit_tcenter
    gaussians["reuse_stab_dir"] = args.reuse_stab_dir
    config["reuse_stab_dir"] = args.reuse_stab_dir
    if args.kf_stab:
        import importlib.util as _ilu7, time as _time7
        if not config.get("dynamic_copy"):
            raise ValueError("--kf_stab needs --dynamic_copy (keyframe spacing)")
        _scene = Path(args.input_path).name
        _tmpl = str(Path(args.input_path) / f"{_scene}_undist_{{frame:05d}}_{{cam}}.png")
        _path_fn = lambda cam, f: _tmpl.format(frame=frame_offset + f, cam=cam[3:])
        _spec6 = _ilu7.spec_from_file_location("flow_tracks", Path(__file__).resolve().parent / "src" / "classifier" / "flow_tracks.py")
        _ft = _ilu7.module_from_spec(_spec6); _spec6.loader.exec_module(_ft)
        _spec7 = _ilu7.spec_from_file_location("kf_init", Path(__file__).resolve().parent / "src" / "classifier" / "kf_init.py")
        _kfi = _ilu7.module_from_spec(_spec7); _spec7.loader.exec_module(_kfi)
        _spec8 = _ilu7.spec_from_file_location("convert_technicolor", Path(__file__).resolve().parent / "src" / "classifier" / "convert_technicolor.py")
        _ct8 = _ilu7.module_from_spec(_spec8); _spec8.loader.exec_module(_ct8)
        _PS("flow tracks start")
        _t7 = _time7.time()
        # FT_STEP (same as optimization.py): trajectory flow frame step (default 5)
        _ft_step = int(os.environ.get("FT_STEP", 5))
        _tracks = _ft.compute_tracks(args.input_path, gaussians["relabel_cam_names"], duration=gaussians["duration"],
                                     step=_ft_step, size=tuple(args.kf_track_size), path_fn=_path_fn)
        _PS("flow tracks end")
        config["copy_flow_time_s"] = round(_time7.time() - _t7, 1)
        config["copy_flow_step"], config["copy_flow_size"] = _ft_step, list(args.kf_track_size)
        _kf_frames = _kfi.keyframes(int(config["dynamic_copy"]), gaussians["duration"])
        _vel_path = (Path(gaussians["model_path"]) / "analysis" / "kf_copy_vel.npz") if args.kf_flow_vel else None
        if _vel_path is not None:
            _vel_path.parent.mkdir(parents=True, exist_ok=True)
        _copies_ply = gaussians["init_ply_path"]
        if args.kf_after_stab is not None:
            if not args.reuse_stab_dir:
                raise ValueError("--kf_after_stab needs --reuse_stab_dir (the frame-0 stabilizer to copy from)")
            import shutil as _sh9
            _copies_ply = Path(gaussians["model_path"]) / "point_cloud" / "_kf_copies" / "point_cloud.ply"
            _copies_ply.parent.mkdir(parents=True, exist_ok=True)
            _sh9.copy(Path(args.reuse_stab_dir) / "point_cloud.ply", _copies_ply)
            # KF_RELABEL=d1 (ported from optimization.py): dynamic → static for copies whose trajectory barely moves.
            # S1 reads DyNeRF image folders, so only D1 is supported here.
            _kr_mode = os.environ.get("KF_RELABEL")
            if _kr_mode:
                if _kr_mode != "d1":
                    raise ValueError("optimization_technicolor.py supports KF_RELABEL=d1 only")
                _spec10 = _ilu7.spec_from_file_location("kf_relabel", Path(__file__).resolve().parent / "src" / "classifier" / "kf_relabel.py")
                _kr = _ilu7.module_from_spec(_spec10); _spec10.loader.exec_module(_kr)
                _icams = _kfi.simple_cams(_ct8.load_technicolor_cameras(Path(args.input_path)), gaussians["relabel_cam_names"], principal_point=True)
                config["kf_relabel"] = dict(mode=_kr_mode, **_kr.relabel(
                    _copies_ply, args.input_path, [], _icams, _tracks, gaussians["duration"], do_s1=False, do_d1=True,
                    move_px=float(os.environ.get("KF_D1_MOVE", 1.0)), valid_min=float(os.environ.get("KF_D1_VALID", 0.8))),
                    d1_move_px=float(os.environ.get("KF_D1_MOVE", 1.0)), d1_valid_min=float(os.environ.get("KF_D1_VALID", 0.8)))
        _PS("relabel end / keyframe copies start")
        _kfi.build_kf_copies(_copies_ply, _kfi.simple_cams(_ct8.load_technicolor_cameras(Path(args.input_path)),
                                                           gaussians["relabel_cam_names"], principal_point=True),
                             _tracks, _kf_frames, gaussians["duration"], vel_path=_vel_path)
        
        
        
        _PS("keyframe copies end")
        if os.environ.get("KF_DISOCC"):
            print("[prep] Emergent-Content Seeding in progress", flush=True)
            _stdout_kd = sys.stdout; sys.stdout = open(os.devnull, "w")   # silence the per-keyframe messages
            from plyfile import PlyData
            import numpy as _np
            _spec11 = _ilu7.spec_from_file_location("kf_disocc", Path(__file__).resolve().parent / "src" / "classifier" / "kf_disocc.py")
            _kd = _ilu7.module_from_spec(_spec11); _spec11.loader.exec_module(_kd)
            _spec12 = _ilu7.spec_from_file_location("init_reloc_kd", Path(__file__).resolve().parent / "src" / "classifier" / "init_reloc.py")
            _irk = _ilu7.module_from_spec(_spec12); _spec12.loader.exec_module(_irk)
            _kd_min = float(os.environ.get("KF_DISOCC_MIN", 0.005)); _kd_stride = int(os.environ.get("KF_DISOCC_STRIDE", 2))
            _He, _We = (int(x) for x in config["init_resolution"])
            _kd_info = []
            for _j, _f in enumerate(_kf_frames):
                if _f == 0 or _f + 1 >= gaussians["duration"]:
                    continue
                _kd_chg = float(os.environ.get("KF_DISOCC_CHG", 0))   
                _ms = [_kd.disocc_mask(_tracks[_c], _f, img0=_tmpl.format(frame=frame_offset, cam=_c[3:]) if _kd_chg > 0 else None,
                                       imgf=_tmpl.format(frame=frame_offset + int(_f), cam=_c[3:]), chg=_kd_chg)
                       for _c in gaussians["relabel_cam_names"]]
                _frac = float(_np.mean([_m.mean() for _m in _ms]))
                if not (os.environ.get("KF_DISOCC_LIGHT", "1") not in ("", "0")):   
                  _kd.save_vis(Path(gaussians["model_path"]) / "analysis" / "kf_disocc", _ms, gaussians["relabel_cam_names"],
                             lambda c: _tmpl.format(frame=frame_offset + int(_f), cam=c[3:]),
                             lambda c: _tmpl.format(frame=frame_offset, cam=c[3:]), int(_f), _frac >= _kd_min)
                if _frac < _kd_min:
                    _kd_info.append(dict(kf=int(_f), hole=round(_frac, 4), added=0)); continue
                _od = Path(gaussians["model_path"]) / "analysis" / "kf_disocc" / f"kf{_f:03d}"
                _PS(f"disocc kf{_f:03d} FF start")
                if os.environ.get("KF_DISOCC_COLMAP"):   
                    _cf = Path(os.environ["KF_DISOCC_COLMAP"]) / f"f{frame_offset + int(_f):05d}" / os.environ.get("KF_DISOCC_COLMAP_FILE", "dense/fused.ply")   
                    _kp = _od / "colmap_seeds.ply"
                    if not _cf.exists():
                        print(f"[kf_disocc] no COLMAP points at {_cf}, keyframe {_j} skipped", flush=True)
                        _kd_info.append(dict(kf=int(_f), hole=round(_frac, 4), added=0)); _PS(f"disocc kf{_f:03d} FF end"); continue
                    _nc = _kd.colmap_seeds(_cf, _ms, gaussians["relabel_cam_names"], _ct8.load_technicolor_cameras(Path(args.input_path)),
                                           _kp, (_He, _We), _kd_stride)
                    _keep = _np.ones(_nc, dtype=bool)
                    _PS(f"disocc kf{_f:03d} FF end")
                    if _nc == 0:
                        _kd_info.append(dict(kf=int(_f), hole=round(_frac, 4), added=0)); continue
                else:
                  _kp = None
                _kd_light = (os.environ.get("KF_DISOCC_LIGHT", "1") not in ("", "0"))   
                if _kp is None and _kd_light and "_kd_enc" not in dir():
                    from src.classifier import _build_depthsplat_encoder as _bde
                    _kd_enc = _bde(cfg, "cuda")
                if _kp is None:
                  initial_classifier(cfg=cfg, save_init=True, input_type=args.input_type, input_path=Path(args.input_path), output_path=_od,
                                   depth_only=_kd_light, encoder=_kd_enc if _kd_light else None,
                                   init_resolution=tuple(config['init_resolution']), org_resolution=tuple(config['org_resolution']),
                                   tidx=int(_f), vnum=config['vnum'], vidx=config['vidx'], classifier_ths=config['classifier_ths'],
                                   classifier_interval=1, duration=int(_f) + 2, classifier_ths_type=config.get('classifier_ths_type', 'fixed'),
                                   fix_pad_intrinsics=config.get('fix_pad_intrinsics', False), compact_flowformer=args.compact_flowformer,
                                   frame_offset=frame_offset)
                  _PS(f"disocc kf{_f:03d} FF end")
                  _kp = next(_od.glob("*/point_cloud/_initial/point_cloud.ply"))
                  _nr = len(PlyData.read(str(_kp))["vertex"].data)
                  _keep = _kd.select_rows(_nr, len(config["vidx"]), _He, _We, [_kd.to_ds(_m, _He, _We) for _m in _ms], _kd_stride)
                
                _seed_only = (os.environ.get("KF_DISOCC_SEEDRELOC", "1") not in ("", "0")) and args.init_reloc and float(os.environ.get("INIT_RELOC_FILL", 8.0)) == 0 and float(os.environ.get("INIT_RELOC_EDGE", 0)) == 0   
                if _seed_only:
                    assert float(os.environ.get("INIT_RELOC_FILL", 8.0)) == 0 and float(os.environ.get("INIT_RELOC_EDGE", 0)) == 0, "KF_DISOCC_SEEDRELOC needs INIT_RELOC_FILL=0, INIT_RELOC_EDGE=0"
                    from plyfile import PlyData as _PlyS, PlyElement as _PlyElS
                    _pk = _PlyS.read(str(_kp)); _kp_s = _kp.with_name("point_cloud_seeds.ply")
                    _PlyS([_PlyElS.describe(_pk["vertex"].data[_keep], "vertex")], text=_pk.text, byte_order=_pk.byte_order).write(str(_kp_s))
                    _kp, _keep = _kp_s, _np.ones(int(_keep.sum()), dtype=bool)
                _PS(f"disocc kf{_f:03d} relocation start")
                if args.init_reloc:
                    _irk.correct_init(_kp, args.input_path, Path(args.input_path).name, frame_offset + int(_f), list(config["vidx"]),
                                      config["test_idx"], fill=float(os.environ.get("INIT_RELOC_FILL", 8.0)),
                                      uniq=float(os.environ.get("INIT_RELOC_UNIQ", 0.05)), edge=float(os.environ.get("INIT_RELOC_EDGE", 0)))
                _PS(f"disocc kf{_f:03d} relocation end")
                if (os.environ.get("KF_DISOCC_LIGHT", "1") not in ("", "0")):   
                    _kd_pend = locals().get("_kd_pend") or []; _kd_pend.append((_kp, _keep, _j)); _na = int(_keep.sum())
                else:
                    _na = _kd.append_copies(_copies_ply, _vel_path, _kp, _keep, _j)
                _kd_info.append(dict(kf=int(_f), hole=round(_frac, 4), added=_na))
                print(f"[kf_disocc] keyframe {_j} (frame {_f}): hole {_frac*100:.1f}% → added {_na} Gaussians to copy {_j}", flush=True)
            if locals().get("_kd_pend"):
                _kd.append_copies_many(_copies_ply, _vel_path, _kd_pend)
            sys.stdout.close(); sys.stdout = _stdout_kd
            if "_kd_enc" in dir():
                del _kd_enc; import torch as _tkd; _tkd.cuda.empty_cache()
            config["kf_disocc"] = dict(min_frac=_kd_min, stride=_kd_stride, per_kf=_kd_info,
                                       added=int(sum(d["added"] for d in _kd_info)))
        del _tracks
        gaussians["kf_vel_path"] = str(_vel_path) if _vel_path is not None else None
        if args.kf_after_stab is not None:
            gaussians["kf_after_stab"] = {"ply": str(_copies_ply), "iters": int(args.kf_after_stab)}
        _kf_masks = None
        if args.kf_static_mask:
            _train_names = [f"cam{i:02d}" for i in range(16) if i != config["test_idx"]]
            _kf_masks = _kfi.compute_kf_masks(args.input_path, _train_names, _kf_frames, gaussians["duration"],
                                              tuple(config["init_resolution"]), float(config["classifier_ths"]),
                                              path_fn=_path_fn)
        gaussians["kf_stab"] = {"frames": _kf_frames, "input_path": args.input_path, "masks": _kf_masks,
                                "static_frame0": args.kf_static_frame0, "frame0_prob": args.kf_frame0_prob,
                                "img_tmpl": _tmpl, "img_offset": frame_offset}
        config.update(kf_stab=True, kf_static_mask=args.kf_static_mask, kf_frames=_kf_frames,
                      kf_static_frame0=args.kf_static_frame0, kf_frame0_prob=args.kf_frame0_prob,
                      kf_flow_vel=args.kf_flow_vel, kf_after_stab=args.kf_after_stab,
                      kf_init_time_s=round(_time7.time() - _t7, 1))

    # ── ED-based stabilizer_densification_limit ───────────────────────────────
    _limit_type = config.get("stabilizer_densification_limit_type", "fixed")
    if _limit_type == "ED":
        _limit_ed = config.get("stabilizer_densification_limit_ED", 1000)
        _test_idx = config["test_idx"]
        _abs_ref_frame = frame_offset + config["tidx"]
        _other_imgs = [
            Path(args.input_path) / f"{scene_name}_undist_{_abs_ref_frame:05d}_{cam_idx:02d}.png"
            for cam_idx in range(16) if cam_idx != _test_idx
        ]
        _other_imgs = [p for p in _other_imgs if p.exists()]

        if _other_imgs:
            import numpy as np
            from PIL import Image as _PILImage

            def _edge_density(path):
                img = np.array(_PILImage.open(path).convert("RGB"), dtype=np.float32) / 255.0
                gray = (0.2989 * img[:, :, 0]
                      + 0.5870 * img[:, :, 1]
                      + 0.1140 * img[:, :, 2])
                kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32) / 8.0
                try:
                    from scipy.signal import convolve2d
                    gx = convolve2d(gray, kx, mode="same", boundary="symm")
                    gy = convolve2d(gray, kx.T, mode="same", boundary="symm")
                except ImportError:
                    gx = np.gradient(gray, axis=1)
                    gy = np.gradient(gray, axis=0)
                grad_mag = np.sqrt(gx ** 2 + gy ** 2)
                return float(np.mean(grad_mag > 0.05))

            from concurrent.futures import ThreadPoolExecutor as _TPEed   
            with _TPEed(8) as _exed:
                _eds = list(_exed.map(_edge_density, _other_imgs))
            _avg_ed = float(np.mean(_eds))
            _computed_limit = round(_avg_ed * _limit_ed)
            _quiet(f"[optimization] ED-based limit: avg_ED={_avg_ed:.6f}  "
                  f"× {_limit_ed} = {_computed_limit}  "
                  f"(from {len(_other_imgs)} views, excluding cam{_test_idx:02d})")
            config["stabilizer_densification_limit"] = _computed_limit
            gaussians["stabilizer_densification_limit"] = _computed_limit
        else:
            _quiet(f"[optimization] ED-based limit: no reference-frame images found for "
                  f"{scene_name} @ abs frame {_abs_ref_frame}, falling back to fixed limit")
    # ─────────────────────────────────────────────────────────────────────────

    if os.environ.get("PREP_ONLY"):   
        print("[prep] PREP_ONLY: stop before training", flush=True)
        return
    gaussians = run_trainer(
        gaussians,
        stablizer_iter=config['stablizer_iter'],
        dynamic_iter=config['dynamic_iter'],
        stablizer_type=config.get('stablizer_type', '3dgs'),
        dynamic_refiner_type=config.get('dynamic_refiner_type', 'stg'),
    )

    total_iter = config['stablizer_iter'] + config['dynamic_iter']
    dynamic_iter = config['dynamic_iter']
    stablizer_iter = config['stablizer_iter']
    dst_dir = Path(args.output_path) / gaussians['scene'] / "point_cloud" / "final"

    if dynamic_iter > 0:
        # STG saves to iteration_{dynamic_iter}; move dynamic+static PLYs to iteration_{total_iter}
        src_dir = Path(gaussians['model_path']) / "point_cloud" / f"iteration_{dynamic_iter}"
        if src_dir != dst_dir:
            dst_dir.mkdir(parents=True, exist_ok=True)
            for fname in ("dynamic_point_cloud.ply", "static_point_cloud.ply"):
                src_f = src_dir / fname
                if src_f.exists():
                    shutil.move(str(src_f), dst_dir / fname)
            # remove src_dir only if now empty (checkpoint .pt may remain)
            remaining = list(src_dir.iterdir()) if src_dir.exists() else []
            if not remaining:
                src_dir.rmdir()
        print(f"[optimization] Saved final Gaussians → {dst_dir}")
    else:
        # No dynamic stage: move stabilizer PLY only
        src_ply = Path(gaussians['model_path']) / "point_cloud" / f"iteration_{stablizer_iter}" / "point_cloud.ply"
        if src_ply.parent != dst_dir:
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src_ply), dst_dir / "point_cloud.ply")
            shutil.rmtree(src_ply.parent)
        print(f"[optimization] Saved final Gaussians → {dst_dir / 'point_cloud.ply'}")

    stab_time = gaussians.get("_train_stab_time", 0.0)
    dyn_time  = gaussians.get("_train_dyn_time",  0.0)

    def _fmt_time(s: float) -> str:
        s = round(s)
        h, rem = divmod(s, 3600)
        m, sec = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{sec:02d}"

    training_time = {
        "snapshot_training_s" if dynamic_iter == 0 else "keyframe_training_s": round(stab_time, 1),
        "dynamic_training_s": round(dyn_time, 1),
    }
    if getattr(args, "reuse_stab_dir", None):   # snapshot training ran in the earlier run whose output is reused
        _smc = Path(args.reuse_stab_dir).resolve().parents[1] / "model_config.json"
        if _smc.exists():
            _st = json.load(open(_smc)).get("training_time", {}).get("snapshot_training_s")
            if _st is not None:
                training_time["snapshot_training_s"] = _st

    save_config(
        output_path=args.output_path,
        scene=gaussians['scene'],
        config=config,
        args=args,
    )
    # render.py reads the run's own start frame from here (full-sequence runs differ from config frame_offsets)
    _mc = Path(args.output_path) / gaussians['scene'] / "model_config.json"
    if _mc.exists():
        _d = json.load(open(_mc)); _d["technicolor_frame_offset"] = int(frame_offset)
        json.dump(_d, open(_mc, "w"), indent=1)
    finalize_outputs(Path(args.output_path) / gaussians['scene'], training_time)


if __name__ == '__main__':
    main()
