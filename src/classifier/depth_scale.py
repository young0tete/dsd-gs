"""Multi-view depth-scale calibration of the FFGS (DepthSplat) init (Technicolor).

DepthSplat sees only the 2 input views. On narrow-baseline rigs its depth can be off by a global
factor (Technicolor Painter x1.65, Theater x0.48 vs COLMAP). The other training cameras
are unused at init time, so we pick one scale s per scene that makes the init points photo-consistent
with them: every point is moved along the ray from the input-camera centre, X' = c + s (X - c), projected
into each held-in training camera (not the input views, never the test camera) and its colour compared
with the image there. s is chosen on a log grid by the lowest truncated L1 colour error. Gaussian scales
are multiplied by s too. No COLMAP, no training.
"""
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement


def calibrate(init_ply, input_dir, scene_name, frame, input_cams, test_cam, out_log=None,
              s_grid=None, img_w=512, trunc=0.3):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from convert_technicolor import load_technicolor_cameras

    cams = load_technicolor_cameras(Path(input_dir))
    ply = PlyData.read(str(init_ply), mmap=False)
    v = ply["vertex"]
    X = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    col = np.clip(np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1) * 0.28209479177387814 + 0.5, 0, 1)
    c0 = np.mean([-cams[i]["R_w2c"].T @ cams[i]["T_w2c"] for i in input_cams], 0)

    check = [i for i in sorted(cams) if i not in input_cams and i != test_cam]
    imgs = {}
    for i in check:
        im = Image.open(Path(input_dir) / f"{scene_name}_undist_{frame:05d}_{i:02d}.png").convert("RGB")
        h = round(im.height * img_w / im.width)
        imgs[i] = np.asarray(im.resize((img_w, h), Image.BILINEAR), dtype=np.float32) / 255.0

    if s_grid is None:
        s_grid = np.exp(np.linspace(np.log(0.25), np.log(4.0), 81))
    errs = []
    for s in s_grid:
        Xs = c0 + s * (X - c0)
        tot, n = 0.0, 0
        for i in check:
            c = cams[i]; im = imgs[i]; H, W = im.shape[:2]
            P = Xs @ c["R_w2c"].T + c["T_w2c"]
            z = P[:, 2]
            u = (c["fx"] * P[:, 0] / np.maximum(z, 1e-6) + c["cx"]) * W / c["width"]
            vv = (c["fy"] * P[:, 1] / np.maximum(z, 1e-6) + c["cy"]) * H / c["height"]
            ok = (z > 0.01) & (u >= 0) & (u < W - 1) & (vv >= 0) & (vv < H - 1)
            if ok.sum() == 0:
                continue
            e = np.abs(im[vv[ok].astype(int), u[ok].astype(int)] - col[ok]).mean(1)
            tot += np.minimum(e, trunc).sum() + trunc * (~ok).sum()   # points leaving the view count as max error
            n += len(ok)
        errs.append(tot / max(n, 1))
    errs = np.array(errs)
    best = float(s_grid[int(errs.argmin())])

    # apply: positions about the input-camera centre, Gaussian scales by s (log-space)
    Xb = c0 + best * (X - c0)
    data = v.data.copy()
    data["x"], data["y"], data["z"] = Xb[:, 0], Xb[:, 1], Xb[:, 2]
    for k in ("scale_0", "scale_1", "scale_2"):
        data[k] = data[k] + np.log(best)
    PlyData([PlyElement.describe(data, "vertex")], text=ply.text, byte_order=ply.byte_order).write(str(init_ply))
    msg = (f"[depth_scale] s={best:.3f} (err {errs.min():.4f}; s=1 err {errs[np.argmin(np.abs(s_grid - 1))]:.4f}) "
           f"from {len(check)} views {check}")
    print(msg)
    if out_log:
        np.savetxt(out_log, np.stack([s_grid, errs], 1), header="s err", fmt="%.5f")
    return best
