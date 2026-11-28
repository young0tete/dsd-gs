""
import numpy as np
from scipy import ndimage
from plyfile import PlyData, PlyElement
from pathlib import Path

TRIM = 8   # classifier.GAUSSIAN_TRIM


def disocc_mask(track, f: int, dil: int = 2, min_px: int = 50, img0=None, imgf=None, chg: float = 0.1):
    ""
    import os as _os; dil = int(_os.environ.get("KF_DISOCC_DIL", dil)); min_px = int(_os.environ.get("KF_DISOCC_MINPX", min_px))   
    H, W = track["size"]
    fr = list(track["frames"])
    if f in fr:
        ti = fr.index(f); pos, val = track["pos"][ti], track["valid"][ti]
    else:   
        if f > fr[-1] or f < fr[0]:   
            ti = len(fr) - 1 if f > fr[-1] else 0; pos, val = track["pos"][ti], track["valid"][ti]
        else:
            hi = next(i for i, x in enumerate(fr) if x > f); lo = hi - 1; w = (f - fr[lo]) / (fr[hi] - fr[lo])
            pos = (1 - w) * track["pos"][lo] + w * track["pos"][hi]; val = track["valid"][lo] & track["valid"][hi]
    x = np.rint(pos[..., 0][val]).astype(int); y = np.rint(pos[..., 1][val]).astype(int)
    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    cover = np.zeros((H, W), bool); cover[y[ok], x[ok]] = True
    cover = ndimage.binary_dilation(cover, iterations=dil)
    hole = ~cover
    if img0 is not None and imgf is not None:
        from PIL import Image
        a = np.asarray(Image.open(img0).convert("RGB").resize((W, H), Image.BILINEAR), np.float32) / 255
        b = np.asarray(Image.open(imgf).convert("RGB").resize((W, H), Image.BILINEAR), np.float32) / 255
        d = ndimage.uniform_filter(np.abs(a - b).max(2), size=5)
        hole &= ndimage.binary_dilation(d > chg, iterations=dil)
    hole = ndimage.binary_opening(hole, iterations=1)
    lab, n = ndimage.label(hole)
    if n:
        sizes = ndimage.sum(hole, lab, range(1, n + 1))
        hole = np.isin(lab, 1 + np.nonzero(sizes >= min_px)[0])
    return hole


def select_rows(n_rows: int, V: int, H_eff: int, W_eff: int, masks_ds, stride: int = 2):
    ""
    Ht, Wt = H_eff - 2 * TRIM, W_eff - 2 * TRIM
    assert n_rows == Ht * Wt * V, (n_rows, Ht, Wt, V)
    idx = np.arange(n_rows); v = idx % V; w = (idx // V) % Wt + TRIM; h = idx // (V * Wt) + TRIM
    keep = (h % stride == 0) & (w % stride == 0)
    for vi in range(V):
        m = v == vi
        keep[m] &= masks_ds[vi][h[m], w[m]]
    return keep


def to_ds(mask, H_eff: int, W_eff: int):
    ""
    H, W = mask.shape
    yy = (np.arange(H_eff)[:, None] * H / H_eff).astype(int); xx = (np.arange(W_eff)[None] * W / W_eff).astype(int)
    k = max(1, int(round(H / H_eff)))
    m = ndimage.uniform_filter(mask.astype(np.float32), size=k) >= 0.5
    return m[yy, xx]


def append_copies(copies_ply, vel_path, kf_ply, keep, j: int):
    ""
    a = PlyData.read(str(copies_ply))["vertex"].data
    b = PlyData.read(str(kf_ply))["vertex"].data[keep]
    add = np.empty(len(b), dtype=a.dtype)
    for name in a.dtype.names:
        add[name] = b[name] if name in b.dtype.names else 0
    add["type"] = 1 + j
    PlyData([PlyElement.describe(np.concatenate([a, add]), "vertex")]).write(str(copies_ply))
    if vel_path is not None:
        vz = dict(np.load(vel_path))
        vz["xyz"] = np.concatenate([vz["xyz"], np.stack([b["x"], b["y"], b["z"]], 1).astype(vz["xyz"].dtype)])
        vz["vel"] = np.concatenate([vz["vel"], np.zeros((len(b), vz["vel"].shape[1]), vz["vel"].dtype)])
        vz["type"] = np.concatenate([vz["type"], np.full(len(b), 1 + j, vz["type"].dtype)])
        np.savez(vel_path, **vz)
    return int(len(b))


def save_vis(out_dir, masks, cam_names, img_fn, img0_fn, f: int, used: bool):
    ""
    from pathlib import Path
    from PIL import Image
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for m, c in zip(masks, cam_names):
        H, W = m.shape
        a = np.asarray(Image.open(img0_fn(c)).convert("RGB").resize((W, H)))
        b = np.asarray(Image.open(img_fn(c)).convert("RGB").resize((W, H)))
        o = b.copy(); o[m] = (0.4 * o[m] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
        rows.append(np.concatenate([a, b, o], 1))
    Image.fromarray(np.concatenate(rows, 0)).save(out_dir / f"kf{f:03d}_hole{100 * np.mean([m.mean() for m in masks]):.1f}pct{'' if used else '_skip'}.jpg", quality=85)


def append_copies_many(copies_ply, vel_path, items):
    ""
    a = PlyData.read(str(copies_ply))["vertex"].data
    adds, xyz, typ = [], [], []
    for kf_ply, keep, j in items:
        b = PlyData.read(str(kf_ply))["vertex"].data[keep]
        add = np.empty(len(b), dtype=a.dtype)
        for name in a.dtype.names:
            add[name] = b[name] if name in b.dtype.names else 0
        add["type"] = 1 + j
        adds.append(add); xyz.append(np.stack([b["x"], b["y"], b["z"]], 1)); typ.append(np.full(len(b), 1 + j))
    if not adds:
        return 0
    PlyData([PlyElement.describe(np.concatenate([a] + adds), "vertex")]).write(str(copies_ply))
    if vel_path is not None:
        vz = dict(np.load(vel_path)); X = np.concatenate(xyz)
        vz["xyz"] = np.concatenate([vz["xyz"], X.astype(vz["xyz"].dtype)])
        vz["vel"] = np.concatenate([vz["vel"], np.zeros((len(X), vz["vel"].shape[1]), vz["vel"].dtype)])
        vz["type"] = np.concatenate([vz["type"], np.concatenate(typ).astype(vz["type"].dtype)])
        np.savez(vel_path, **vz)
    return int(sum(len(x) for x in adds))


def colmap_seeds(fused_ply, masks, cam_names, cams, out_ply, init_hw, stride: int = 2):
    ""
    from scipy.spatial import cKDTree
    v = PlyData.read(str(fused_ply))["vertex"].data
    X = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    rgb = np.stack([v["red"], v["green"], v["blue"]], 1).astype(np.float64)
    He, We = init_hw
    pick = np.zeros(len(X), bool)
    for m, cn in zip(masks, cam_names):
        c = cams[int(cn[3:])]; Ht, Wt = m.shape
        P = X @ np.asarray(c["R_w2c"]).T + np.asarray(c["T_w2c"]); z = P[:, 2]
        ok = z > 1e-6
        uf = (c["fx"] * P[:, 0] / np.where(ok, z, 1) + c["cx"]) / c["width"]; vf = (c["fy"] * P[:, 1] / np.where(ok, z, 1) + c["cy"]) / c["height"]
        ok &= (uf >= 0) & (uf < 1) & (vf >= 0) & (vf < 1)
        ut = (uf * Wt).astype(int).clip(0, Wt - 1); vt = (vf * Ht).astype(int).clip(0, Ht - 1)
        zb = np.full(Ht * Wt, np.inf); np.minimum.at(zb, (vt * Wt + ut)[ok], z[ok])
        vis = ok & (z <= zb[vt * Wt + ut] * 1.01)
        cand = vis & m[vt, ut]
        if not cand.any():
            continue
        
        ui = (uf * We).astype(int) // stride; vi = (vf * He).astype(int) // stride
        idx = np.nonzero(cand)[0]; key = vi[idx] * (We // stride + 1) + ui[idx]
        order = np.lexsort((z[idx], key)); first = np.ones(len(order), bool); first[1:] = key[order][1:] != key[order][:-1]
        pick[idx[order][first]] = True
    xs, cs = X[pick], rgb[pick]
    n = len(xs)
    dt = [(k, "f4") for k in ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
                              "rot_0", "rot_1", "rot_2", "rot_3"]] + [("type", "u1")]
    a = np.zeros(n, dtype=dt)
    if n:
        k = min(4, n)
        d, _ = cKDTree(xs).query(xs, k=k)
        sc = np.log(np.clip(d[:, 1:].mean(1) if k > 1 else np.full(n, 1e-3), 1e-7, None))
        a["x"], a["y"], a["z"] = xs.T
        a["f_dc_0"], a["f_dc_1"], a["f_dc_2"] = ((cs / 255.0 - 0.5) / 0.28209479177387814).T
        a["opacity"] = np.log(0.1 / 0.9)
        a["scale_0"] = a["scale_1"] = a["scale_2"] = sc
        a["rot_0"] = 1.0; a["type"] = 1
    Path(out_ply).parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(a, "vertex")]).write(str(out_ply))
    return n
