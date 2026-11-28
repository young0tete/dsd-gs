import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

from src.config_util import load_config, save_config, finalize_outputs
from src.classifier import initial_classifier, load_depthsplat_cfg
from src.trainer import run_trainer
import time as _tprep

def _quiet(*a, **k):   # messages not shown in the release
    pass



def _PS(tag):   
    print(f"[prep] {tag} {_tprep.strftime('%H:%M:%S')}.{int((_tprep.time() % 1) * 1000):03d}", flush=True)

# ── COLMAP-based view selection helpers ──────────────────────────────────────

def _load_cam_centers(input_path: Path, tidx: int) -> dict:
    """Read COLMAP images.bin and return {cam_idx: world_position (np.ndarray [3])}."""
    import importlib.util
    _loader_path = (Path(__file__).resolve().parent
                    / "thirdparty" / "gaussian-splatting" / "scene" / "colmap_loader.py")
    _spec = importlib.util.spec_from_file_location("colmap_loader", _loader_path)
    _mod  = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    read_extrinsics_binary = _mod.read_extrinsics_binary
    read_extrinsics_text   = _mod.read_extrinsics_text
    qvec2rotmat            = _mod.qvec2rotmat

    images_bin = input_path / f"colmap_{tidx}" / "sparse" / "0" / "images.bin"
    images_txt = input_path / f"colmap_{tidx}" / "manual" / "images.txt"
    if images_bin.exists():
        extrinsics = read_extrinsics_binary(str(images_bin))
    else:
        # sparse/0 (full COLMAP SfM output) may have been cleaned up to save disk;
        # manual/images.txt holds the same extrinsics (known calibrated poses, no SfM needed).
        extrinsics = read_extrinsics_text(str(images_txt))

    cam_centers = {}
    for extr in extrinsics.values():
        stem = Path(extr.name).stem          # e.g. "cam04"
        if not stem.startswith("cam"):
            continue
        try:
            cam_idx = int(stem[3:])
        except ValueError:
            continue
        R_w2c = qvec2rotmat(extr.qvec)      # (3,3) world → camera rotation
        T_w2c = np.array(extr.tvec)         # (3,)  world → camera translation
        cam_centers[cam_idx] = -R_w2c.T @ T_w2c   # camera center in world space
    return cam_centers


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
    """Convert camera numbers (e.g. [11, 20]) to sorted list positions in cam_dirs.

    cam_dirs is sorted alphabetically over directories named camXX inside input_path.
    poses_bounds.npy rows match this order, so classifier expects list positions, not
    camera numbers.  Datasets with missing cameras (e.g. coffee_martini has no cam03)
    make these two differ.
    """
    cam_dirs = sorted(
        d for d in input_path.iterdir() if d.is_dir() and d.name.startswith("cam")
    )
    cam_num_to_pos = {int(d.name[3:]): i for i, d in enumerate(cam_dirs)}
    positions = []
    for num in cam_nums:
        if num not in cam_num_to_pos:
            raise ValueError(f"cam{num:02d} not found in {input_path}")
        positions.append(cam_num_to_pos[num])
    return sorted(positions)

# ─────────────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_type',      type=str, default='dynerf')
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
    parser.add_argument('--stablizer_resolution', type=int, default=None,
                        help='Override stablizer_resolution from config (1 = original resolution)')
    parser.add_argument('--dynamic_refiner_resolution', type=int, default=None,
                        help='Override dynamic_refiner_resolution from config (1 = original resolution)')
    parser.add_argument('--render_resolution', type=int, default=None,
                        help='Override render_resolution from config (1 = original resolution)')
    parser.add_argument('--init_resolution', type=int, nargs=2, default=None,
                        metavar=('W', 'H'),
                        help='Override init_resolution from config (e.g. --init_resolution 960 536)')
    parser.add_argument('--track_densification', action='store_true', default=False,
                        help='Record split/clone/pruned Gaussian counts per densification step')
    parser.add_argument('--num_workers',          type=int,   default=None,
                        help='Override num_workers from config (DataLoader workers for dynamic refiner)')
    parser.add_argument('--gtisint8',             type=int,   default=None,
                        help='Override gtisint8 from config (0=float, 1=int8 GT images)')
    parser.add_argument('--dynamic_refiner_type', type=str,   default=None,
                        help='Override dynamic_refiner_type from config (e.g. stg_lite, ours1)')
    parser.add_argument('--dynamic_window',       type=str,   default=None,
                        help='Temporal window of dynamic_copy copies: rbf (default, learnable temporal '
                             'Gaussian) | box (copy k exists only in frames [k*X, (k+1)*X), constant opacity)')
    parser.add_argument('--dynamic_window_margin', type=int,  default=None,
                        help='box window only: copy k is also trained (not rendered) on this many '
                             'frames beyond each end of its window (0 = no overlap)')
    parser.add_argument('--dynamic_window_cont',  type=float, default=None,
                        help='box window only (needs margin >= 1): weight of the L1 loss that ties the '
                             'renders of the two neighbouring copies together on shared boundary frames')
    parser.add_argument('--s2d_iters',            type=str,   default=None,
                        help='static->dynamic switch: comma-separated dynamic-refiner iterations at which '
                             'static Gaussians pulled inconsistently over time are moved to the dynamic set')
    parser.add_argument('--s2d_ratio',            type=float, default=None,
                        help='static->dynamic switch: fraction of static Gaussians moved at each switch (e.g. 0.01)')
    parser.add_argument('--s2d_score',            type=str,   default=None,
                        help='static->dynamic switch score: incons (default: sum|g| - |sum g| of the 3D position '
                             'gradient over views at different times) | norm (mean |g|)')
    parser.add_argument('--s2d_views',            type=int,   default=None,
                        help='static->dynamic switch: training views (spread over time) used to score (default 64)')
    parser.add_argument('--static_cache_1pass',   action=argparse.BooleanOptionalAction, default=None,
                        help='dynamic refiner static caching: render dynamic once with the cached static image '
                             'as the per-pixel background (diff_gaussian_rasterization_ch3_bgimg) instead of twice. '
                             'Default from config (static_cache_1pass); --no-static_cache_1pass = old 2-pass')
    parser.add_argument('--dynamic_cull_fast',    action='store_true', default=False,
                        help='with --dynamic_cull: compute position/rotation/colour only for the Gaussians '
                             'that pass the cull (same image and gradients, less work)')
    parser.add_argument('--dynamic_cull_eps',     type=float, default=None,
                        help='with --dynamic_cull: threshold on opacity x temporal weight (default 1/255 = '
                             'the rasterizer cutoff, lossless). Larger is lossy; it is lowered back to 1/255 for '
                             '--dynamic_cull_grace iterations after every opacity reset')
    parser.add_argument('--dynamic_cull_grace',   type=int,   default=None,
                        help='iterations after each dynamic opacity reset during which --dynamic_cull_eps is '
                             'not applied (default 500)')
    parser.add_argument('--colmap_init',          action='store_true', default=False,
                        help='Replace the DepthSplat init geometry by frame-0 COLMAP points (baseline, no depth calibration). '
                             'Points = t==0 points of the STG N3D input.ply (= colmap_0 points3D.bin). Labels from our 2D masks')
    parser.add_argument('--colmap_init_all_frames', action='store_true', default=False,
                        help='With --colmap_init: use the COLMAP points of all frames (STG input.ply, about 1.1M on DyNeRF) '
                             'instead of frame 0 only (labels still from the frame-0 2D masks)')
    parser.add_argument('--colmap_init_static_frames', type=int, default=None,
                        help='With --colmap_init_all_frames: keep only points whose small voxel is triangulated in >= K frames (static structure)')
    parser.add_argument('--mf_init',              type=str,   default=None,
                        help='Dense FF init without COLMAP (src/classifier/mf_init.py): comma-separated frames; DepthSplat is run '
                             'for --mf_groups camera groups x these frames, static points pooled, voxel-fused with a support filter')
    parser.add_argument('--mf_groups',            type=int,   default=5,
                        help='With --mf_init: number of camera groups (vnum neighbouring train cameras each, spread over the rig)')
    parser.add_argument('--mf_voxel',             type=float, default=0.001,
                        help='With --mf_init: voxel size as a fraction of the scene diagonal (1-99 percentile box)')
    parser.add_argument('--mf_min_support',       type=int,   default=2,
                        help='With --mf_init: keep a voxel only if >= this many predictions (group x frame) put a point in it')
    parser.add_argument('--mf_cache',             type=str,   default=None,
                        help='With --mf_init: directory caching the per-prediction static points (npz), reused across runs')
    parser.add_argument('--colmap_init_ply',      type=str,   default=None,
                        help='With --colmap_init: COLMAP point cloud. A PLY with a t field (e.g. the input.ply of Spacetime Gaussians; its frame-0 points are used) or a dense fused.ply (all points are used)')
    parser.add_argument('--init_reloc',           action='store_true', default=False,
                        help='Before training, move DepthSplat init Gaussians whose depth is judged wrong by multi-view '
                             'patch consistency (src/classifier/init_reloc.py)')
    parser.add_argument('--stab_reloc_iters',     type=str,   default=None,
                        help='Stabilizer iterations (comma separated) at which wrong-depth Gaussians are relocated '
                             'by multi-view consistency of the input views\' rendered depth (src/trainer/stab_reloc.py)')
    parser.add_argument('--relabel_after_stabilizer', action='store_true', default=False,
                        help='After the stabilizer, keep a Gaussian dynamic only if it projects inside the '
                             'classifier 2D dynamic mask in every input view it is visible in')
    parser.add_argument('--dynamic_cull',         action='store_true', default=False,
                        help='RBF dynamic Gaussians: during training rasterize only those whose opacity x '
                             'temporal weight is >= 1/255 at the sampled frame (the rest get zero gradient anyway)')
    parser.add_argument('--dynamic_copy',         type=int,   default=None,
                        help='Static->dynamic handoff: copy each dynamic primitive duration//X times '
                             'and space their trbf_center at intervals of X frames (0, X, 2X, ...) '
                             'instead of one copy with a random trbf_center')
    parser.add_argument('--trbf_scale_init',      type=float, default=None,
                        help='Override the raw trbf_scale init value used at the static->dynamic '
                             'handoff (exp(this) = temporal Gaussian width in normalized-duration '
                             'units). Default is 0.0 (exp=1.0) unless dynamic_copy narrows it.')
    parser.add_argument('--SH_degree',            type=int,   default=None,
                        help='Override SH_degree from config (0=diffuse only, 3=full view-dependent SH)')
    parser.add_argument('--tidx',                 type=int,   default=None,
                        help='Override tidx from config (reference frame index for COLMAP)')
    parser.add_argument('--view_selection', type=str, default=None,
                        help='Override view_selection from config (manual | FPS | NPS)')
    parser.add_argument('--render_mode', type=str, default=None,
                        help='Override render_mode from config (e.g. fine, fast, fast2)')
    parser.add_argument('--fast_luminance_threshold', type=float, default=None,
                        help='Override fast_luminance_threshold from config')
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
    parser.add_argument('--dynref_prune_with_densify',         type=int,   default=None,
                        help='1 = also prune opacity < dynref_opa_pruning_ths at every densification step '
                             '(default 0: pruning only starts after dynref_densification_limit is reached)')
    parser.add_argument('--dynref_opacity_reset_interval',     type=int,   default=None,
                        help='Opacity reset period of the dynamic refiner (default 3000, 0 = never reset)')
    parser.add_argument('--dynamic_duration',     type=int,   default=None,
                        help='Train the dynamic refiner (and render) on frames [0, N) only. The classifier still '
                             'uses config duration, so the static/dynamic split is unchanged')
    parser.add_argument('--dynamic_start',        type=int,   default=None,
                        help='First frame of the dynamic refiner window: train (and render) frames '
                             '[dynamic_start, dynamic_start + dynamic_duration). Default 0')
    parser.add_argument('--dynamic_frame_schedule', type=str, default=None,
                        help='"lo-hi,lo-hi,...": split the dynamic iterations into equal shares; share k samples '
                             'only frames [lo, hi) (progressive / sliding-window training of one model)')
    parser.add_argument('--dynamic_copy_center', type=str, default=None, choices=['start', 'mid'],
                        help='dyncopy time centre of copy k: start = k*p (default), mid = midpoint of frames [k*p, (k+1)*p)')
    parser.add_argument('--inherit_tcenter', action='store_true', default=False,
                        help='Densified dynamic Gaussians keep the parent trbf_center (default: random, as in STG); '
                             'EMS-added points take the frame time of the camera that added them')
    parser.add_argument('--copy_flow_pos', action='store_true', default=False,
                        help='dyncopy: move copy k to its time-centre position tracked with optical flow (src/trainer/copy_flow.py)')
    parser.add_argument('--copy_flow_vel', action='store_true', default=False,
                        help='dyncopy: initialise the motion velocity of copy k from the flow-tracked positions around its time centre')
    parser.add_argument('--kf_stab', action='store_true', default=False,
                        help='Keyframe stabilizer: copy the dynamic Gaussians to keyframes 0, p/2, p/2+p, ... (p = --dynamic_copy), '
                             'move each copy with optical flow, and train the stabilizer on frame 0 + every keyframe '
                             '(src/classifier/kf_init.py, src/trainer/kf_stab.py)')
    parser.add_argument('--kf_static_frame0', action='store_true', default=False,
                        help='With --kf_stab: static Gaussians are trained on frame-0 cameras only (detached at keyframes)')
    parser.add_argument('--kf_frame0_prob', type=float, default=None,
                        help='With --kf_stab: probability of drawing a frame-0 camera each iteration (default: uniform over all views)')
    parser.add_argument('--kf_flow_vel', action='store_true', default=False,
                        help='With --kf_stab: initialise the motion velocity of every keyframe copy from flow; computed at copy '
                             'time and given to the nearest stabilized Gaussian of the same copy (densified children sit next to their parent)')
    parser.add_argument('--kf_after_stab', type=int, default=None,
                        help='With --kf_stab and --reuse_stab_dir: copy the *stabilized* dynamic Gaussians to the keyframes '
                             '(flow positions), then refine only the copies on keyframe cameras for N iterations '
                             '(static frozen, no densification, no opacity reset). N = 0 skips the refinement')
    parser.add_argument('--kf_static_mask', action='store_true', default=False,
                        help='With --kf_stab: static Gaussians get no gradient from moving pixels of keyframes other than 0')
    parser.add_argument('--stab_exclude_test', action='store_true', default=False,
                        help='Really exclude the test camera from the stabilizer (DyNeRF image names carry .png, so the default '
                             'filter keeps it in, as in all earlier runs)')
    parser.add_argument('--stab_opacity_lr', type=float, default=None, help='stabilizer opacity lr (default 0.025; STG 0.05)')
    parser.add_argument('--stab_scaling_lr', type=float, default=None, help='stabilizer scaling lr (default 0.005; STG 0.003)')
    parser.add_argument('--stab_densify_until', type=int, default=None, help='stabilizer densify/prune window end (default min(15000, iters); STG 9000)')
    parser.add_argument('--vnum', type=int, default=None,
                        help='Override vnum: number of DepthSplat input views (the checkpoint is trained with 2-6 random views)')
    parser.add_argument('--reuse_stab_dir',       type=str,   default=None,
                        help='Skip the stabilizer and copy this point_cloud/iteration_<stablizer_iter> dir of another run')
    parser.add_argument('--dynref_opacity_lr',                 type=float, default=None,
                        help='Opacity learning rate of the dynamic refiner (default 0.025)')
    parser.add_argument('--dynref_lowopa_prune_ths',           type=float, default=None,
                        help='One-shot random pruning: candidates are dynamic Gaussians with opacity below this')
    parser.add_argument('--dynref_lowopa_prune_ratio',         type=float, default=None,
                        help='One-shot random pruning: fraction of the candidates removed (uniformly at random)')
    parser.add_argument('--dynref_lowopa_prune_iter',          type=int,   default=None,
                        help='One-shot random pruning: dynamic-refiner iteration at which it happens (default 15000)')
    ems_group = parser.add_mutually_exclusive_group()
    ems_group.add_argument('--EMS_activate',    dest='EMS_activate', action='store_true',  default=None)
    ems_group.add_argument('--no_EMS_activate', dest='EMS_activate', action='store_false')
    args = parser.parse_args()

    config = load_config(args.input_type)
    if os.environ.get("CFG_OVERRIDE"):   
        config.update(json.loads(os.environ["CFG_OVERRIDE"])); print(f"[config] CFG_OVERRIDE {os.environ['CFG_OVERRIDE']}", flush=True)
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
    if args.dynamic_copy is not None:
        config['dynamic_copy'] = args.dynamic_copy
    if args.vnum is not None:
        config['vnum'] = args.vnum
    if args.dynamic_duration is not None:
        config['dynamic_duration'] = args.dynamic_duration
    if args.dynamic_start is not None:
        config['dynamic_start'] = args.dynamic_start
    if args.dynamic_frame_schedule is not None:
        config['dynamic_frame_schedule'] = args.dynamic_frame_schedule
    if args.dynamic_copy_center is not None:
        config['dynamic_copy_center'] = args.dynamic_copy_center
    if args.inherit_tcenter:
        config['inherit_tcenter'] = True
    if args.dynamic_window is not None:
        config['dynamic_window'] = args.dynamic_window
    if args.dynamic_window_margin is not None:
        config['dynamic_window_margin'] = args.dynamic_window_margin
    if args.dynamic_window_cont is not None:
        config['dynamic_window_cont'] = args.dynamic_window_cont
    if args.dynamic_cull:
        config['dynamic_cull'] = True
    if args.relabel_after_stabilizer:
        config['relabel_after_stabilizer'] = True
    if args.dynamic_cull_fast:
        config['dynamic_cull_fast'] = True
    if args.dynamic_cull_eps is not None:
        config['dynamic_cull_eps'] = args.dynamic_cull_eps
    if args.dynamic_cull_grace is not None:
        config['dynamic_cull_grace'] = args.dynamic_cull_grace
    if args.static_cache_1pass is not None:
        config['static_cache_1pass'] = args.static_cache_1pass
    for _k in ('s2d_iters', 's2d_ratio', 's2d_score', 's2d_views'):
        if getattr(args, _k) is not None:
            config[_k] = getattr(args, _k)
    if args.trbf_scale_init is not None:
        config['trbf_scale_init'] = args.trbf_scale_init
    if args.SH_degree is not None:
        config['SH_degree'] = args.SH_degree
    if args.tidx is not None:
        config['tidx'] = args.tidx
    if args.stablizer_resolution is not None:
        config['stablizer_resolution'] = args.stablizer_resolution
    if args.dynamic_refiner_resolution is not None:
        config['dynamic_refiner_resolution'] = args.dynamic_refiner_resolution
    if args.render_resolution is not None:
        config['render_resolution'] = args.render_resolution
    if args.init_resolution is not None:
        config['init_resolution'] = args.init_resolution
        config['org_resolution']  = args.init_resolution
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
                 'dynref_densification_interval', 'dynref_densification_limit',
                 'dynref_prune_with_densify', 'dynref_opacity_reset_interval', 'dynref_opacity_lr',
                 'dynref_lowopa_prune_ths', 'dynref_lowopa_prune_ratio', 'dynref_lowopa_prune_iter']
    for _k in _dyn_keys:
        if getattr(args, _k) is not None:
            config[_k] = getattr(args, _k)
    if args.EMS_activate is not None:
        config['EMS_activate'] = args.EMS_activate
    if args.render_mode is not None:
        config['render_mode'] = args.render_mode
    if args.fast_luminance_threshold is not None:
        config['fast_luminance_threshold'] = args.fast_luminance_threshold
    if args.view_selection is not None:
        config['view_selection'] = args.view_selection

    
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
        compact_flowformer=args.compact_flowformer,
    )
    gaussians = classifier_result[0]
    classifier_time = classifier_result[0].get("classifier_time_s", 0.0)

    gaussians["source_path"]   = str(Path(args.input_path) / "colmap_0")
    gaussians["model_path"]    = str(Path(args.output_path) / gaussians["scene"])
    gaussians["init_ply_path"] = str(Path(args.output_path) / gaussians["scene"] / "point_cloud" / "_initial" / "point_cloud.ply")
    if os.environ.get("CLS_TRACK", "") not in ("", "0") and not args.reuse_stab_dir:
        
        
        
        import importlib.util as _iluct, time as _tct, shutil as _shct, numpy as _npct
        from plyfile import PlyData as _PDct, PlyElement as _PEct
        _tc0 = _tct.time()
        _specct = _iluct.spec_from_file_location("flow_tracks", Path(__file__).resolve().parent / "src" / "classifier" / "flow_tracks.py")
        _ftc = _iluct.module_from_spec(_specct); _specct.loader.exec_module(_ftc)
        _cdirs = sorted(d.name for d in Path(args.input_path).iterdir() if d.is_dir() and d.name.startswith("cam"))
        _names = [_cdirs[v] for v in config["vidx"]]; _Hc, _Wc = (int(x) for x in config["init_resolution"])
        _tr = _ftc.compute_tracks(args.input_path, _names, duration=config.get("duration", 300), step=int(os.environ.get("CLS_TRACK_STEP", 3)), size=(_Hc, _Wc))
        _thr = float(config["classifier_ths"]); _mov = []
        for _n in _names:
            _p, _vl = _tr[_n]["pos"], _tr[_n]["valid"]
            _d = _npct.linalg.norm(_p - _p[:1], axis=-1); _d[~_vl] = 0
            _mov.append((_d.max(0) > _thr) | ((~_vl).any(0) if os.environ.get("CLS_TRACK_LOST", "") not in ("", "0") else False))   
        _ip = Path(gaussians["init_ply_path"]); _shct.copy(_ip, _ip.with_name("point_cloud_flowlabel.ply"))
        _v = _PDct.read(str(_ip))["vertex"].data.copy(); _T = 8   # GAUSSIAN_TRIM
        _old = _npct.asarray(_v["type"]).copy()
        _new = _npct.stack([m[_T:_Hc - _T, _T:_Wc - _T] for m in _mov], -1).reshape(-1).astype(_old.dtype)   
        assert len(_new) == len(_v), (len(_new), len(_v))
        _v["type"] = _new; _PDct([_PEct.describe(_v, "vertex")]).write(str(_ip))
        print(f"[CLS_TRACK] step {os.environ.get('CLS_TRACK_STEP', 3)}, lost=moving {os.environ.get('CLS_TRACK_LOST', '0')}, thr {_thr}px: dynamic {(_old == 1).mean():.3f} → {(_new == 1).mean():.3f} "
              f"(flow-dyn→static {int(((_old == 1) & (_new == 0)).sum())}, static→dyn {int(((_old == 0) & (_new == 1)).sum())}), {_tct.time() - _tc0:.1f}s", flush=True)
        config["cls_track_time_s"] = round(_tct.time() - _tc0, 1)
    if args.colmap_init:
        import shutil as _sh2, importlib.util as _ilu2
        import numpy as _np2
        from plyfile import PlyData as _PD2
        _spec2 = _ilu2.spec_from_file_location("colmap_init", Path(__file__).resolve().parent / "src" / "classifier" / "colmap_init.py")
        _ci = _ilu2.module_from_spec(_spec2); _spec2.loader.exec_module(_ci)
        _spec5 = _ilu2.spec_from_file_location("init_reloc", Path(__file__).resolve().parent / "src" / "classifier" / "init_reloc.py")
        _ir5 = _ilu2.module_from_spec(_spec5); _spec5.loader.exec_module(_ir5)
        _ip = Path(gaussians["init_ply_path"])
        _sh2.copy(_ip, _ip.with_name("point_cloud_depthsplat.ply"))
        _src = args.colmap_init_ply
        _v = _PD2.read(_src)["vertex"]
        if "t" not in _v.data.dtype.names:   
            _t0 = _np2.ones(len(_v.data), bool); print(f"[colmap_init] dense COLMAP {len(_v.data)} points from {_src}", flush=True)
        else:
            _t0 = (_np2.asarray(_v["t"]) == 0) if not args.colmap_init_all_frames else _np2.ones(len(_v["t"]), bool)
        if args.colmap_init_static_frames:
            # keep points whose voxel (0.25% of the scene diagonal) is re-triangulated in >= K different frames: static structure
            # is found again and again, moving objects land in different voxels each frame
            _xyzall = _np2.stack([_v["x"], _v["y"], _v["z"]], 1).astype(_np2.float64); _tt = _np2.asarray(_v["t"])
            _lo, _hi = _np2.percentile(_xyzall, 1, 0), _np2.percentile(_xyzall, 99, 0)
            _vs = 0.0025 * _np2.linalg.norm(_hi - _lo)
            _key = _np2.floor((_xyzall - _lo) / _vs).astype(_np2.int64)
            _key = (_key[:, 0] * 1000003 + _key[:, 1]) * 1000003 + _key[:, 2]
            _pair = _np2.unique(_np2.stack([_key, _np2.round(_tt * 100000).astype(_np2.int64)], 1), axis=0)
            _uk, _cnt = _np2.unique(_pair[:, 0], return_counts=True)
            _good = _np2.isin(_key, _uk[_cnt >= args.colmap_init_static_frames])
            print(f"[colmap_init] static filter: voxel {_vs:.4f}, keep points seen in >= {args.colmap_init_static_frames} frames: "
                  f"{int((_t0 & _good).sum())} of {int(_t0.sum())}")
            _t0 = _t0 & _good
        _xyz = _np2.stack([_v["x"], _v["y"], _v["z"]], 1)[_t0].astype(_np2.float64)
        _rgb = _np2.stack([_v["red"], _v["green"], _v["blue"]], 1)[_t0].astype(_np2.float64)
        _dirs = sorted(d.name for d in Path(args.input_path).iterdir() if d.is_dir() and d.name.startswith("cam"))
        _ci.build(None, args.input_path, Path(args.output_path) / gaussians["scene"] / "analysis",
                  [int(_dirs[v][3:]) for v in config["vidx"]], tuple(config["init_resolution"]), _ip,
                  xyz=_xyz, rgb=_rgb, cams=_ir5.load_colmap_txt_cameras(Path(args.input_path) / f"colmap_{config['tidx']}" / "sparse" / "0"),
                  mask_labels=[str(v) for v in config["vidx"]])
    if args.mf_init:
        import time as _time8, importlib.util as _ilu8, shutil as _sh8, json as _json8
        import numpy as _np8
        _t8 = _time8.time()
        def _load8(name):
            _s = _ilu8.spec_from_file_location(name, Path(__file__).resolve().parent / "src" / "classifier" / f"{name}.py")
            _m = _ilu8.module_from_spec(_s); _s.loader.exec_module(_m); return _m
        _mf, _ci8, _ir8 = _load8("mf_init"), _load8("colmap_init"), _load8("init_reloc")
        _ip = Path(gaussians["init_ply_path"])
        _sh8.copy(_ip, _ip.with_name("point_cloud_depthsplat.ply"))
        _frames = [int(x) for x in args.mf_init.split(",")]
        _groups = _mf.camera_groups(_load_cam_centers(Path(args.input_path), config["tidx"]), test_idx, config["vnum"], args.mf_groups)
        _ana = Path(args.output_path) / gaussians["scene"] / "analysis"
        _cache = Path(args.mf_cache) if args.mf_cache else _ana / "mf_cache"
        _cache.mkdir(parents=True, exist_ok=True)
        _preds = []
        for _g in _groups:
            for _f in _frames:
                _npz = _cache / f"v{config['vnum']}_{config['init_resolution'][0]}x{config['init_resolution'][1]}_cam{'-'.join(map(str, _g))}_f{_f}.npz"
                if not _npz.exists():
                    _tmp = _ana / "mf_tmp"
                    initial_classifier(cfg=cfg, save_init=True, input_type=args.input_type, input_path=Path(args.input_path),
                                       output_path=_tmp, init_resolution=tuple(config['init_resolution']),
                                       org_resolution=tuple(config['org_resolution']), tidx=_f, vnum=config['vnum'],
                                       vidx=_cam_nums_to_positions(Path(args.input_path), _g), classifier_ths=config['classifier_ths'],
                                       classifier_interval=config.get('classifier_interval', 1), duration=config.get('duration', 300),
                                       classifier_ths_type=config.get('classifier_ths_type', 'fixed'),
                                       classifier_kmeans_n=config.get('classifier_kmeans_n', 8), compact_flowformer=args.compact_flowformer)
                    _x, _c = _mf.read_prediction(_tmp / gaussians["scene"] / "point_cloud" / "_initial" / "point_cloud.ply", keep_dynamic=(_f == config["tidx"]))
                    _np8.savez(_npz, xyz=_x, rgb=_c)
                    _sh8.rmtree(_tmp, ignore_errors=True)
                _d = _np8.load(_npz); _preds.append((_d["xyz"], _d["rgb"]))
        _xyz8, _rgb8, _st8 = _mf.fuse(_preds, args.mf_voxel, args.mf_min_support)
        _st8.update(groups=_groups, frames=_frames)
        print(f"[mf_init] {_st8}")
        _dirs8 = sorted(d.name for d in Path(args.input_path).iterdir() if d.is_dir() and d.name.startswith("cam"))
        _ci8.build(None, args.input_path, _ana, [int(_dirs8[v][3:]) for v in config["vidx"]], tuple(config["init_resolution"]), _ip,
                   xyz=_xyz8, rgb=_rgb8, cams=_ir8.load_colmap_txt_cameras(Path(args.input_path) / f"colmap_{config['tidx']}" / "sparse" / "0"),
                   mask_labels=[str(v) for v in config["vidx"]])
        config["mf_init"] = dict(frames=_frames, groups=_groups, voxel=args.mf_voxel, min_support=args.mf_min_support,
                                 kept=_st8["kept"], raw_points=_st8["raw_points"], time_s=round(_time8.time() - _t8, 1))
        _json8.dump(_st8, open(_ana / "mf_init_stats.json", "w"), indent=1)
    if args.init_reloc and (not args.colmap_init or os.environ.get("COLMAP_RELOC", "") not in ("", "0")):   
        import shutil as _sh4, importlib.util as _ilu4
        _spec4 = _ilu4.spec_from_file_location("init_reloc", Path(__file__).resolve().parent / "src" / "classifier" / "init_reloc.py")
        _ir = _ilu4.module_from_spec(_spec4); _spec4.loader.exec_module(_ir)
        _ip = Path(gaussians["init_ply_path"])
        _sh4.copy(_ip, _ip.with_name("point_cloud_depthsplat.ply"))
        _dirs = sorted(d.name for d in Path(args.input_path).iterdir() if d.is_dir() and d.name.startswith("cam"))
        _tidx = config["tidx"]
        config["init_reloc_time_s"] = _ir.correct_init(
            _ip, args.input_path, Path(args.input_path).name, _tidx, [int(_dirs[v][3:]) for v in config["vidx"]],
            int(config.get("test_idx", 0)),
            cams=_ir.load_colmap_txt_cameras(Path(args.input_path) / f"colmap_{_tidx}" / "sparse" / "0"),
            img_path=lambda i, f: Path(args.input_path) / f"colmap_{f}" / "images" / f"cam{i:02d}.png",
            
            fill=float(os.environ.get("INIT_RELOC_FILL", 8.0)),
            
            uniq=float(os.environ.get("INIT_RELOC_UNIQ", 0.05)),
            
            edge=float(os.environ.get("INIT_RELOC_EDGE", 0)))
        config["init_reloc_fill"] = float(os.environ.get("INIT_RELOC_FILL", 8.0))
        config["init_reloc_uniq"] = float(os.environ.get("INIT_RELOC_UNIQ", 0.05))
        config["init_reloc_edge"] = float(os.environ.get("INIT_RELOC_EDGE", 0))
    
    
    if os.environ.get("STAB_INIT_ISO") and not args.colmap_init:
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
    gaussians["test_idx"]               = config["test_idx"]
    gaussians["sh_degree"]              = config["SH_degree"]
    gaussians["stablizer_resolution"]   = config.get("stablizer_resolution", -1)
    gaussians["dynamic_refiner_resolution"] = config.get("dynamic_refiner_resolution", -1)
    gaussians["duration"]               = config.get("dynamic_duration") or config.get("duration", 50)
    gaussians["dynamic_start"]          = config.get("dynamic_start")
    gaussians["dynamic_frame_schedule"] = config.get("dynamic_frame_schedule")
    gaussians["reuse_stab_dir"]         = args.reuse_stab_dir
    gaussians["stab_exclude_test"]      = args.stab_exclude_test
    gaussians["stab_opacity_lr"], gaussians["stab_scaling_lr"] = args.stab_opacity_lr, args.stab_scaling_lr
    gaussians["stab_densify_until"] = args.stab_densify_until
    config["stab_exclude_test"]         = args.stab_exclude_test
    gaussians["dynamic_copy_center"]    = config.get("dynamic_copy_center")
    gaussians["inherit_tcenter"]        = config.get("inherit_tcenter", False)
    gaussians["dynamic_copy"]           = config.get("dynamic_copy")
    gaussians["dynamic_window"]         = config.get("dynamic_window")
    gaussians["dynamic_window_margin"]  = config.get("dynamic_window_margin", 0)
    gaussians["dynamic_window_cont"]    = config.get("dynamic_window_cont", 0)
    gaussians["dynamic_cull"]           = config.get("dynamic_cull", False)
    gaussians["relabel_after_stabilizer"] = config.get("relabel_after_stabilizer", False)
    _cam_dirs = sorted(d.name for d in Path(args.input_path).iterdir() if d.is_dir() and d.name.startswith("cam"))
    gaussians["relabel_view_labels"] = [f"v{v}" for v in config["vidx"]]
    gaussians["relabel_cam_names"]   = [_cam_dirs[v] for v in config["vidx"]]
    gaussians["dynamic_cull_fast"]      = config.get("dynamic_cull_fast", False)
    gaussians["dynamic_cull_eps"]       = config.get("dynamic_cull_eps")
    gaussians["dynamic_cull_grace"]     = config.get("dynamic_cull_grace", 500)
    gaussians["static_cache_1pass"]     = config.get("static_cache_1pass", False)
    gaussians["stab_reloc_iters"]       = args.stab_reloc_iters
    gaussians["stab_reloc_inputs"]      = list(gaussians["relabel_cam_names"])
    gaussians["copy_flow_pos"]          = args.copy_flow_pos
    gaussians["copy_flow_vel"]          = args.copy_flow_vel
    if args.copy_flow_pos or args.copy_flow_vel or args.kf_stab:
        import importlib.util as _ilu6, time as _time6
        _spec6 = _ilu6.spec_from_file_location("flow_tracks", Path(__file__).resolve().parent / "src" / "classifier" / "flow_tracks.py")
        _ft = _ilu6.module_from_spec(_spec6); _spec6.loader.exec_module(_ft)
        _t6 = _time6.time()
        
        _ft_kw = {}
        if os.environ.get("FT_STEP"):
            _ft_kw["step"] = int(os.environ["FT_STEP"])
        if os.environ.get("FT_SIZE"):
            _ft_kw["size"] = tuple(int(v) for v in os.environ["FT_SIZE"].split(","))
        
        
        _ftc = os.environ.get("FT_CAMS", "")
        _ft_names = list(gaussians["relabel_cam_names"])
        if _ftc:
            _all_dirs = sorted(d.name for d in Path(args.input_path).iterdir() if d.is_dir() and d.name.startswith("cam"))
            _extra = [d for d in _all_dirs if d != f"cam{int(config.get('test_idx', 0)):02d}"] if _ftc == "all" else [f"cam{int(x):02d}" for x in _ftc.split(",")]
            _ft_names += [d for d in _extra if d not in _ft_names]
            print(f"[flow_tracks] FT_CAMS={_ftc}: {len(_ft_names)} track cams {_ft_names}", flush=True)
        gaussians["ft_cam_names"] = _ft_names
        gaussians["copy_flow_tracks"] = _ft.compute_tracks(args.input_path, _ft_names,
                                                           duration=gaussians["duration"], **_ft_kw)
        config["copy_flow_step"], config["copy_flow_size"] = _ft_kw.get("step", 5), list(_ft_kw.get("size", (507, 676)))
        config["copy_flow_time_s"] = round(_time6.time() - _t6, 1)
        config["copy_flow_pos"], config["copy_flow_vel"] = args.copy_flow_pos, args.copy_flow_vel
    if args.kf_stab:
        if not config.get("dynamic_copy"):
            raise ValueError("--kf_stab needs --dynamic_copy (keyframe spacing)")
        if args.copy_flow_pos or args.copy_flow_vel:
            raise ValueError("--kf_stab already places the copies; do not combine with --copy_flow_pos/--copy_flow_vel")
        import importlib.util as _ilu7, time as _time7
        _spec7 = _ilu7.spec_from_file_location("kf_init", Path(__file__).resolve().parent / "src" / "classifier" / "kf_init.py")
        _kfi = _ilu7.module_from_spec(_spec7); _spec7.loader.exec_module(_kfi)
        _spec8 = _ilu7.spec_from_file_location("init_reloc", Path(__file__).resolve().parent / "src" / "classifier" / "init_reloc.py")
        _ir8 = _ilu7.module_from_spec(_spec8); _spec8.loader.exec_module(_ir8)
        _t7 = _time7.time()
        _kf_frames = _kfi.keyframes(int(config["dynamic_copy"]), gaussians["duration"])
        _cams_all = _ir8.load_colmap_txt_cameras(Path(args.input_path) / f"colmap_{config['tidx']}" / "sparse" / "0")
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
            
            
            _kr_mode = os.environ.get("KF_RELABEL")
            if _kr_mode:
                _spec10 = _ilu7.spec_from_file_location("kf_relabel", Path(__file__).resolve().parent / "src" / "classifier" / "kf_relabel.py")
                _kr = _ilu7.module_from_spec(_spec10); _spec10.loader.exec_module(_kr)
                _train_names = [f"cam{i:02d}" for i in sorted(_cams_all)
                                if i != int(config.get("test_idx", 0)) and (Path(args.input_path) / f"cam{i:02d}").is_dir()]
                config["kf_relabel"] = dict(mode=_kr_mode, **_kr.relabel(
                    _copies_ply, args.input_path, _kfi.simple_cams(_cams_all, _train_names),
                    _kfi.simple_cams(_cams_all, gaussians.get("ft_cam_names", gaussians["relabel_cam_names"])), gaussians["copy_flow_tracks"],
                    gaussians["duration"], do_s1="s1" in _kr_mode, do_d1="d1" in _kr_mode,
                    
                    move_px=float(os.environ.get("KF_D1_MOVE", 1.0)), valid_min=float(os.environ.get("KF_D1_VALID", 0.8))),
                    d1_move_px=float(os.environ.get("KF_D1_MOVE", 1.0)), d1_valid_min=float(os.environ.get("KF_D1_VALID", 0.8)))
        _PS("keyframe copies start")   
        _kfi.build_kf_copies(_copies_ply, _kfi.simple_cams(_cams_all, gaussians.get("ft_cam_names", gaussians["relabel_cam_names"])),
                             gaussians["copy_flow_tracks"], _kf_frames, gaussians["duration"], vel_path=_vel_path)
        _PS("keyframe copies end")
        
        
        
        if os.environ.get("KF_DISOCC"):
            print("[prep] Emergent-Content Seeding in progress", flush=True)
            _stdout_kd = sys.stdout; sys.stdout = open(os.devnull, "w")   # silence the per-keyframe messages
            from plyfile import PlyData as _PlyKD
            import numpy as _npkd
            _spec11 = _ilu7.spec_from_file_location("kf_disocc", Path(__file__).resolve().parent / "src" / "classifier" / "kf_disocc.py")
            _kd = _ilu7.module_from_spec(_spec11); _spec11.loader.exec_module(_kd)
            _kd_min = float(os.environ.get("KF_DISOCC_MIN", 0.005)); _kd_stride = int(os.environ.get("KF_DISOCC_STRIDE", 2))
            _He, _We = (int(x) for x in config["init_resolution"])
            _kd_info = []
            _dirs_kd = sorted(d.name for d in Path(args.input_path).iterdir() if d.is_dir() and d.name.startswith("cam"))
            for _j, _f in enumerate(_kf_frames):
                if _f == 0 or _f + 1 >= gaussians["duration"]:
                    continue
                _ms = [_kd.disocc_mask(gaussians["copy_flow_tracks"][_c], _f) for _c in gaussians["relabel_cam_names"]]
                _frac = float(_npkd.mean([_m.mean() for _m in _ms]))
                if not (os.environ.get("KF_DISOCC_LIGHT", "1") not in ("", "0")):   
                    _kd.save_vis(Path(gaussians["model_path"]) / "analysis" / "kf_disocc", _ms, gaussians["relabel_cam_names"],
                                 lambda c: str(Path(args.input_path) / c / f"{_f}.png"), lambda c: str(Path(args.input_path) / c / "0.png"),
                                 int(_f), _frac >= _kd_min)
                if _frac < _kd_min:
                    _kd_info.append(dict(kf=int(_f), hole=round(_frac, 4), added=0)); continue
                _od = Path(gaussians["model_path"]) / "analysis" / "kf_disocc" / f"kf{_f:03d}"
                _kd_light = (os.environ.get("KF_DISOCC_LIGHT", "1") not in ("", "0"))   
                if _kd_light and "_kd_enc" not in dir() and not os.environ.get("KF_DISOCC_COLMAP"):
                    from src.classifier import _build_depthsplat_encoder as _bde
                    _kd_enc = _bde(cfg, "cuda")
                _PS(f"disocc kf{_f:03d} FF start")
                if os.environ.get("KF_DISOCC_COLMAP"):   
                    _cf = Path(os.environ["KF_DISOCC_COLMAP"]) / f"f{int(_f):05d}" / os.environ.get("KF_DISOCC_COLMAP_FILE", "sparse.ply")
                    _kp = _od / "colmap_seeds.ply"
                    _nc = _kd.colmap_seeds(_cf, _ms, gaussians["relabel_cam_names"], _cams_all, _kp, (_He, _We), _kd_stride) if _cf.exists() else 0
                    _PS(f"disocc kf{_f:03d} FF end")
                    if _nc == 0:
                        print(f"[kf_disocc] no COLMAP points at {_cf}, keyframe {_j} skipped", flush=True)
                        _kd_info.append(dict(kf=int(_f), hole=round(_frac, 4), added=0)); continue
                    if args.init_reloc:   
                        _PS(f"disocc kf{_f:03d} relocation start")
                        _ir8.correct_init(_kp, args.input_path, Path(args.input_path).name, int(_f), [int(_dirs_kd[v][3:]) for v in config["vidx"]],
                                          int(config.get("test_idx", 0)), cams=_cams_all,
                                          img_path=lambda i, f: Path(args.input_path) / f"colmap_{f}" / "images" / f"cam{i:02d}.png",
                                          fill=float(os.environ.get("INIT_RELOC_FILL", 8.0)), uniq=float(os.environ.get("INIT_RELOC_UNIQ", 0.05)),
                                          edge=float(os.environ.get("INIT_RELOC_EDGE", 0)))
                        _PS(f"disocc kf{_f:03d} relocation end")
                    _keep = _npkd.ones(_nc, dtype=bool)
                    if (os.environ.get("KF_DISOCC_LIGHT", "1") not in ("", "0")):
                        _kd_pend = locals().get("_kd_pend") or []; _kd_pend.append((_kp, _keep, _j)); _na = int(_nc)
                    else:
                        _na = _kd.append_copies(_copies_ply, _vel_path, _kp, _keep, _j)
                    _kd_info.append(dict(kf=int(_f), hole=round(_frac, 4), added=_na))
                    print(f"[kf_disocc] keyframe {_j} (frame {_f}): hole {_frac*100:.1f}% → added {_na} COLMAP seeds to copy {_j}", flush=True)
                    continue
                initial_classifier(cfg=cfg, save_init=True, input_type=args.input_type, input_path=Path(args.input_path), output_path=_od,
                                   init_resolution=tuple(config['init_resolution']), org_resolution=tuple(config['org_resolution']),
                                   tidx=int(_f), vnum=config['vnum'], vidx=config['vidx'], classifier_ths=config['classifier_ths'],
                                   classifier_interval=1, duration=int(_f) + 2, classifier_ths_type=config.get('classifier_ths_type', 'fixed'),
                                   compact_flowformer=args.compact_flowformer, depth_only=_kd_light, encoder=_kd_enc if _kd_light else None)
                _PS(f"disocc kf{_f:03d} FF end")
                _kp = next(_od.glob("*/point_cloud/_initial/point_cloud.ply"))
                if args.init_reloc:
                    _ir8.correct_init(_kp, args.input_path, Path(args.input_path).name, int(_f), [int(_dirs_kd[v][3:]) for v in config["vidx"]],
                                      int(config.get("test_idx", 0)), cams=_cams_all,
                                      img_path=lambda i, f: Path(args.input_path) / f"colmap_{f}" / "images" / f"cam{i:02d}.png",
                                      fill=float(os.environ.get("INIT_RELOC_FILL", 8.0)), uniq=float(os.environ.get("INIT_RELOC_UNIQ", 0.05)),
                                      edge=float(os.environ.get("INIT_RELOC_EDGE", 0)))
                _nr = len(_PlyKD.read(str(_kp))["vertex"].data)
                _keep = _kd.select_rows(_nr, len(config["vidx"]), _He, _We, [_kd.to_ds(_m, _He, _We) for _m in _ms], _kd_stride)
                if (os.environ.get("KF_DISOCC_LIGHT", "1") not in ("", "0")):   
                    _kd_pend = locals().get("_kd_pend") or []; _kd_pend.append((_kp, _keep, _j)); _na = int(_keep.sum())
                else:
                    _na = _kd.append_copies(_copies_ply, _vel_path, _kp, _keep, _j)
                _kd_info.append(dict(kf=int(_f), hole=round(_frac, 4), added=_na))
                print(f"[kf_disocc] keyframe {_j} (frame {_f}): hole {_frac*100:.1f}% → added {_na} Gaussians to copy {_j}", flush=True)
            if locals().get("_kd_pend"):
                _kd.append_copies_many(_copies_ply, _vel_path, _kd_pend)
            if "_kd_enc" in dir():
                del _kd_enc; import torch as _tkd; _tkd.cuda.empty_cache()
            sys.stdout.close(); sys.stdout = _stdout_kd
            config["kf_disocc"] = dict(min_frac=_kd_min, stride=_kd_stride, per_kf=_kd_info, added=int(sum(d["added"] for d in _kd_info)))
        gaussians["kf_vel_path"] = str(_vel_path) if _vel_path is not None else None
        if args.kf_after_stab is not None:
            gaussians["kf_after_stab"] = {"ply": str(_copies_ply), "iters": int(args.kf_after_stab)}
        gaussians.pop("copy_flow_tracks")
        _kf_masks = None
        if args.kf_static_mask:
            _train_names = [d for d in _cam_dirs if d != f"cam{config['test_idx']:02d}"]
            _kf_masks = _kfi.compute_kf_masks(args.input_path, _train_names, _kf_frames, gaussians["duration"],
                                              tuple(config["init_resolution"]), float(config["classifier_ths"]))
        gaussians["kf_stab"] = {"frames": _kf_frames, "input_path": args.input_path, "masks": _kf_masks,
                                "static_frame0": args.kf_static_frame0, "frame0_prob": args.kf_frame0_prob}
        config["kf_static_frame0"], config["kf_frame0_prob"] = args.kf_static_frame0, args.kf_frame0_prob
        config["kf_flow_vel"], config["kf_after_stab"] = args.kf_flow_vel, args.kf_after_stab
        config["kf_init_time_s"] = round(_time7.time() - _t7, 1)
        config["kf_stab"], config["kf_static_mask"], config["kf_frames"] = True, args.kf_static_mask, _kf_frames
    for _k in ("s2d_iters", "s2d_ratio", "s2d_score", "s2d_views"):
        gaussians[_k] = config.get(_k)
    gaussians["trbf_scale_init"]        = config.get("trbf_scale_init")
    gaussians["stablizer_densify"]      = config.get("stablizer_densify", True)
    gaussians["stg_densify"]            = config.get("stg_densify", False)
    gaussians["data_device"]            = config.get("data_device", "cpu")
    gaussians["gtisint8"]               = config.get("gtisint8", 0)
    gaussians["show_denom"]             = config.get("show_denom", False)
    gaussians["track_densification"]    = args.track_densification
    _render_mode       = config.get("render_mode",        "fine")
    _render_opacity_acc= config.get("render_opacity_acc", 0.9999)
    gaussians["T_threshold"]  = 1.0 - _render_opacity_acc if _render_mode == "fast" else 0.0001
    gaussians["render_mode"]  = _render_mode
    for _k in _stab_keys + _dyn_keys:
        gaussians[_k] = config.get(_k)

    # ── ED-based stabilizer_densification_limit ───────────────────────────────
    _limit_type = config.get("stabilizer_densification_limit_type", "fixed")
    if _limit_type == "ED":
        _limit_ed = config.get("stabilizer_densification_limit_ED", 1000)
        _tidx     = config["tidx"]
        _test_idx = config["test_idx"]
        _img_dir  = Path(args.input_path) / f"colmap_{_tidx}" / "images"
        _cam_imgs = sorted(_img_dir.glob("cam*.png"))
        _other_imgs = [p for p in _cam_imgs
                       if p.stem != f"cam{_test_idx:02d}"]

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
            _quiet(f"[optimization] ED-based limit: no other views found in {_img_dir}, "
                  f"falling back to fixed limit")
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
    finalize_outputs(Path(args.output_path) / gaussians['scene'], training_time)


if __name__ == '__main__':
    main()
