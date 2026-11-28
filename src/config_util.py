import json
import os
import re
from pathlib import Path


def _compact_json(record: dict) -> str:
    """Serialize to JSON with indent=2 but keep list values on a single line."""
    raw = json.dumps(record, indent=2)
    # Collapse any [...] spanning multiple lines into one line
    return re.sub(
        r'\[\n\s+([^\[\]]*?)\n\s+\]',
        lambda m: '[' + re.sub(r'\s+', '', m.group(1).replace('\n', '')) + ']',
        raw,
    )


def load_config(input_type: str) -> dict:
    config_dir = os.path.join(os.path.dirname(__file__), '..', 'config')

    if input_type == "dynerf":
        config_path = os.path.join(config_dir, 'dynerf.json')
    elif input_type == "immersive":
        config_path = os.path.join(config_dir, 'immersive.json')
    elif input_type == "hypernerf":
        config_path = os.path.join(config_dir, 'hypernerf.json')
    elif input_type == "technicolor":
        config_path = os.path.join(config_dir, 'technicolor.json')
    else:
        raise ValueError(f"Unknown input_type: '{input_type}'")

    with open(config_path, 'r') as f:
        config = json.load(f)

    return config


def save_config(
    output_path: Path,
    scene: str,
    config: dict,
    args,
):
    """Save all run parameters to <output_path>/<scene>/model_config.json.

    Args:
        output_path: Root output directory (same as optimization.py --output_path).
        scene:       Scene name (e.g. "coffee_martini").
        config:      Dict loaded from dynerf.json (load_config result).
        args:        argparse.Namespace from optimization.py.
    """
    save_dir = Path(output_path) / scene
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / "model_config.json"

    # Only what render.py needs and what differs between runs; fixed settings stay in config/*.json and run_*.sh.
    ds = config.get("stablizer_resolution", -1); dd = config.get("dynamic_refiner_resolution", -1)
    record = {
        "run_args": {
            "input_type":  args.input_type,
            "input_path":  args.input_path,
            "output_path": args.output_path,
        },
        "iterations": {
            "snapshot": config["stablizer_iter"],
            "keyframe": config.get("kf_after_stab") or 0,
            "dynamic":  config["dynamic_iter"],
        },
        "frames": {
            "duration":           config.get("dynamic_duration") or config.get("duration", 300),
            "keyframe_interval":  config.get("dynamic_copy"),
        },
        "resolution": {
            "native":         config["org_resolution"],
            "initialization": config["init_resolution"],
            "train_downscale":  ds if ds == dd else {"snapshot": ds, "dynamic": dd},
            "render_downscale": config.get("render_resolution", -1),
        },
        "input_views": {
            "selection": config.get("view_selection", "manual"),
            "cameras":   config["vidx"],
        },
        "flow": {
            "threshold_px":    config["classifier_ths"],
            "track_step":      config.get("copy_flow_step"),
            "track_size":      config.get("copy_flow_size"),
        },
    }
    record["method"] = _method_settings(config, args)
    _native = _native_resolution(args)
    if _native:
        record["resolution"]["native"] = _native
    # preprocessing times measured during the run (training times are added by finalize_outputs)

    with open(save_path, 'w') as f:
        f.write(_compact_json(record))

    print(f"[config_util] Saved config → {save_path}")



def _native_resolution(args):
    """[H, W] of the source images, from colmap_0/sparse/0/cameras.txt (Neural 3D). None if not found."""
    p = Path(args.input_path) / "colmap_0" / "sparse" / "0" / "cameras.txt"
    if not p.exists():
        return None
    for line in open(p):
        a = line.split()
        if a and not line.startswith("#"):
            return [int(a[3]), int(a[2])]
    return None


def _method_settings(config: dict, args) -> dict:
    """Settings of the DSD-GS components that run_*.sh passes as environment variables or flags."""
    env = os.environ.get
    colmap = bool(getattr(args, "colmap_init", False))
    reloc = bool(getattr(args, "init_reloc", False)) and (not colmap or env("COLMAP_RELOC", "") not in ("", "0"))
    m = {"initialization": "colmap" if colmap else "feed_forward"}
    if colmap:
        m["colmap_points"] = env("COLMAP_INIT_PLY") or getattr(args, "colmap_init_ply", None)
    m["multi_view_ray_relocation"] = {"fill": float(env("INIT_RELOC_FILL", 8.0)), "uniq": float(env("INIT_RELOC_UNIQ", 0.05))} if reloc else None
    m["d2s_correction"] = ({"move_px": float(env("KF_D1_MOVE", 1.0)), "valid_min": float(env("KF_D1_VALID", 0.8))}
                           if env("KF_RELABEL") else None)
    m["s2d_correction"] = ({"lambda_eta": float(env("KF_GRADSW_LAM"))}
                           if env("KF_GRADSW") and env("KF_GRADSW_LAM") else None)
    m["emergent_content_seeding"] = ({"min_hole": float(env("KF_DISOCC_MIN", 0.005)), "stride": int(env("KF_DISOCC_STRIDE", 2)),
                                      "source": "colmap" if env("KF_DISOCC_COLMAP") else "depthsplat"}
                                     if env("KF_DISOCC") else None)
    cr = env("STG_COSTREG")
    if cr:
        p = cr.split(",")
        m["render_cost_regularization"] = {"lambda": float(p[0]), "start_iter": int(p[1]) if len(p) > 1 else 0}
    else:
        m["render_cost_regularization"] = None
    m["error_guided_sampling"] = bool(config.get("EMS_activate", True))   # EMS of Spacetime Gaussians in dynamic training
    return m

# Intermediate outputs needed only while a run is in progress. They are removed when the run ends
# (set KEEP_INTERMEDIATE=1 to keep them for inspection).
_INTERMEDIATE_FILES = ("exp_log.txt", "cameras.json", "exposure.json", "input.ply", "cfg_args", "training_stats.json")


def finalize_outputs(scene_dir, training_time: dict):
    """Store the training times in model_config.json and remove the intermediate outputs of the run.
    Kept: model_config.json and point_cloud/final/ (render.py adds eval_results.json, eval_per_frames.json, images/)."""
    import os, shutil
    scene_dir = Path(scene_dir)
    mc_path = scene_dir / "model_config.json"
    mc = json.load(open(mc_path))
    mc["training_time"] = training_time
    with open(mc_path, 'w') as f:
        f.write(_compact_json(mc))
    if os.environ.get("KEEP_INTERMEDIATE", "") not in ("", "0"):
        return
    for d in (scene_dir / "point_cloud").iterdir():
        if d.is_dir() and d.name != "final":
            shutil.rmtree(d)
    shutil.rmtree(scene_dir / "analysis", ignore_errors=True)
    for name in _INTERMEDIATE_FILES:
        (scene_dir / name).unlink(missing_ok=True)
