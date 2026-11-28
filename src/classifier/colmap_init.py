"""Replace the DepthSplat init geometry with COLMAP points (diagnostic, Technicolor).

Keeps our 2D static/dynamic decision: each COLMAP point is projected into the classifier input views
(at init resolution) and labelled dynamic if it falls in the dynamic mask of any view where it is
visible (same "any" rule as the classifier). Gaussian params follow 3DGS create_from_pcd: colour from
the point, scale = log(mean distance to 3 nearest neighbours), identity rotation, opacity 0.1.
"""
import numpy as np
from pathlib import Path
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
from PIL import Image
import struct


def read_points3D_binary(path):
    # COLMAP points3D.bin: id(u64) xyz(3d) rgb(3B) error(d) track_len(u64) + track(2*i32 each)
    xyz, rgb = [], []
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            _id, x, y, z, r, g, b, _e = struct.unpack("<QdddBBBd", f.read(43))
            tl = struct.unpack("<Q", f.read(8))[0]
            f.read(8 * tl)
            xyz.append((x, y, z)); rgb.append((r, g, b))
    return np.array(xyz), np.array(rgb, dtype=np.float64), None


def build(points_bin, input_dir, analysis_dir, view_cams, init_hw, out_ply, xyz=None, rgb=None, cams=None, mask_labels=None):
    """Technicolor: points_bin + cameras_parameters.txt, masks optical_flow_v<cam>.png.
    DyNeRF: pass xyz/rgb (frame-0 COLMAP points), cams (load_colmap_txt_cameras, keyed like view_cams) and
    mask_labels (mask file label per view, e.g. list positions "4", "5")."""
    import sys
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    from convert_technicolor import load_technicolor_cameras

    if xyz is None:
        xyz, rgb, _ = read_points3D_binary(str(points_bin))
    if cams is None:
        cams = load_technicolor_cameras(Path(input_dir))
    H, W = init_hw
    dyn = np.zeros(len(xyz), bool)
    for vi, ci in enumerate(view_cams):
        c = cams[ci]
        lab = mask_labels[vi] if mask_labels is not None else ci
        m = np.asarray(Image.open(Path(analysis_dir) / f"optical_flow_v{lab}.png").convert("L")) == 0   # dynamic = black
        X = xyz @ c["R_w2c"].T + c["T_w2c"]
        u = ((c["fx"] * X[:, 0] / X[:, 2] + c["cx"]) * W / c["width"]).astype(int)
        v = ((c["fy"] * X[:, 1] / X[:, 2] + c["cy"]) * H / c["height"]).astype(int)
        ok = (X[:, 2] > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        dyn[ok] |= m[v[ok], u[ok]]
    d, _ = cKDTree(xyz).query(xyz, k=4)
    scale = np.log(np.clip(d[:, 1:].mean(1), 1e-7, None))
    f_dc = (rgb / 255.0 - 0.5) / 0.28209479177387814
    op = np.log(0.1 / 0.9)
    dt = [(k, "f4") for k in ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
                              "rot_0", "rot_1", "rot_2", "rot_3"]] + [("type", "u1")]
    a = np.zeros(len(xyz), dtype=dt)
    a["x"], a["y"], a["z"] = xyz.T
    a["f_dc_0"], a["f_dc_1"], a["f_dc_2"] = f_dc.T
    a["opacity"] = op
    a["scale_0"] = a["scale_1"] = a["scale_2"] = scale
    a["rot_0"] = 1.0
    a["type"] = dyn.astype(np.uint8)
    PlyData([PlyElement.describe(a, "vertex")]).write(str(out_ply))
    print(f"[colmap_init] {len(xyz)} COLMAP points, dynamic {dyn.mean()*100:.1f}% "
          f"(views {view_cams}) -> {out_ply}")
