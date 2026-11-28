""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from plyfile import PlyData, PlyElement

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_technicolor import load_technicolor_cameras


def load_colmap_txt_cameras(sparse_dir):
    """cameras.txt / images.txt (PINHOLE) -> {cam number: dict like load_technicolor_cameras}; image names camXX.png."""
    sparse_dir = Path(sparse_dir)
    K = {}
    for l in open(sparse_dir / "cameras.txt"):
        a = l.split()
        if a and not l.startswith("#"):
            K[a[0]] = (int(a[2]), int(a[3]), *map(float, a[4:8]))
    cams = {}
    for l in open(sparse_dir / "images.txt"):
        a = l.split()
        if len(a) < 10 or l.startswith("#"):
            continue
        qw, qx, qy, qz = map(float, a[1:5])
        Rm = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                       [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                       [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
        w, h, fx, fy, cx, cy = K[a[8]]
        cams[int(Path(a[9]).stem[3:])] = dict(R_w2c=Rm, T_w2c=np.array(list(map(float, a[5:8]))),
                                             fx=fx, fy=fy, cx=cx, cy=cy, width=w, height=h)
    return cams


def load_hypernerf_cameras(input_dir, ids, scale=2):
    """HyperNeRF camera/<id>.json -> {position in ids: dict like load_technicolor_cameras} at rgb/{scale}x resolution."""
    import json
    cams = {}
    for i, fid in enumerate(ids):
        c = json.load(open(Path(input_dir) / "camera" / f"{fid}.json"))
        Rm = np.array(c["orientation"], dtype=np.float64)
        W0, H0 = c["image_size"]
        cams[i] = dict(R_w2c=Rm, T_w2c=-(Rm @ np.array(c["position"], dtype=np.float64)),
                       fx=c["focal_length"] / scale, fy=c["focal_length"] * c["pixel_aspect_ratio"] / scale,
                       cx=c["principal_point"][0] / scale, cy=c["principal_point"][1] / scale,
                       width=W0 // scale, height=H0 // scale)
    return cams


@torch.no_grad()
def correct_init(init_ply, input_dir, scene_name, frame, input_cams, test_cam, W=512, R=2, k_min=0.25, k_max=4.0,
                 n_k=41, topk=0.5, uniq=0.05, fill=8.0, chunk=16384, log=print, cams=None, img_path=None,
                 visible_only=True, use_inputs=True, return_k=False, edge=0.0):
    t0 = time.time()
    dev = "cuda"
    if cams is None:
        cams = load_technicolor_cameras(Path(input_dir))
    if img_path is None:
        img_path = lambda i, f: Path(input_dir) / f"{scene_name}_undist_{f:05d}_{i:02d}.png"
    H = int(round(W * cams[input_cams[0]]["height"] / cams[input_cams[0]]["width"]))

    def K(c):
        return (c["fx"] * W / c["width"], c["fy"] * H / c["height"], c["cx"] * W / c["width"], c["cy"] * H / c["height"])

    def T(a):
        return torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)

    def load(i):
        im = Image.open(img_path(i, frame)).convert("RGB").resize((W, H), Image.BILINEAR)
        return torch.tensor(np.asarray(im, dtype=np.float32) / 255.0, device=dev).permute(2, 0, 1)

    def sample(img, u, v):
        g = torch.stack([(u + 0.5) / W * 2 - 1, (v + 0.5) / H * 2 - 1], -1).reshape(1, -1, 1, 2)
        return F.grid_sample(img[None], g, mode="bilinear", padding_mode="border", align_corners=False)[0, :, :, 0].T.reshape(*u.shape, 3)

    
    
    ply = PlyData.read(str(init_ply))
    ply["vertex"].data = np.array(ply["vertex"].data)
    v_ = ply["vertex"]
    X = T(np.stack([v_["x"], v_["y"], v_["z"]], 1))
    N = X.shape[0]
    offs = torch.tensor([(du, dv) for dv in range(-R, R + 1) for du in range(-R, R + 1)], device=dev, dtype=torch.float32)
    ks = torch.exp(torch.linspace(math.log(k_min), math.log(k_max), n_k, device=dev))
    
    _ho = {int(c) for c in __import__("os").environ.get("STAB_HOLDOUT", "").split(",") if c.strip()}
    _ids = [i for i in cams if i != test_cam and i not in _ho]
    if __import__("os").environ.get("INIT_RELOC_THREADS", "1") not in ("", "0"):   
        from concurrent.futures import ThreadPoolExecutor
        def _dec(i):
            return np.asarray(Image.open(img_path(i, frame)).convert("RGB").resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0
        with ThreadPoolExecutor(8) as _ex:
            _arr = list(_ex.map(_dec, _ids))
        imgs = {i: torch.tensor(a_, device=dev).permute(2, 0, 1) for i, a_ in zip(_ids, _arr)}
    else:
        imgs = {i: load(i) for i in _ids}
    camT = {i: (T(cams[i]["R_w2c"]), T(cams[i]["T_w2c"]), K(cams[i])) for i in imgs}

    kstar = torch.ones(N, device=dev); conf = torch.zeros(N, dtype=torch.bool, device=dev)
    # cost-curve shape (diagnostics): basin width in log k where E <= E_min + 0.05 / + 0.10,
    # flatness (median E - E_min), uniqueness margin, E_min
    c_width = torch.full((N,), float("nan"), device=dev); c_margin = torch.full((N,), float("nan"), device=dev)
    c_emin = torch.full((N,), float("nan"), device=dev); c_w10 = c_width.clone(); c_flat = c_width.clone()
    src_of = torch.full((N,), -1, dtype=torch.long, device=dev)
    u_src = torch.zeros(N, device=dev); v_src = torch.zeros(N, device=dev)
    for si, s in enumerate(input_cams):          # assign source view: first input view where the point is inside
        Rs, Ts, (fx, fy, cx, cy) = camT[s]
        P = X @ Rs.T + Ts; z = P[:, 2]
        u = fx * P[:, 0] / z + cx; v = fy * P[:, 1] / z + cy
        ok = (src_of < 0) & (z > 0) & (u >= R) & (u < W - 1 - R) & (v >= R) & (v < H - 1 - R)
        src_of[ok] = si; u_src[ok] = u[ok]; v_src[ok] = v[ok]
    on_edge = torch.zeros(N, dtype=torch.bool, device=dev)
    if edge > 0:   # depth boundary inside the source patch: z-buffer of all init points in the source view
        for si, s in enumerate(input_cams):
            m = src_of == si
            if not m.any():
                continue
            Rs, Ts, (fx, fy, cx, cy) = camT[s]
            P = X @ Rs.T + Ts; z = P[:, 2]
            u = (fx * P[:, 0] / z + cx).floor().long(); v = (fy * P[:, 1] / z + cy).floor().long()
            ok = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            zb = torch.full((H * W,), float("inf"), device=dev).scatter_reduce(0, v[ok] * W + u[ok], z[ok], "amin").view(1, 1, H, W)
            k_ = 2 * R + 1
            zmax = F.max_pool2d(torch.where(torch.isinf(zb), torch.zeros_like(zb), zb), k_, 1, R)[0, 0]
            zmin = -F.max_pool2d(-zb, k_, 1, R)[0, 0]
            ratio = zmax / zmin.clamp(min=1e-6)
            on_edge[m] = ratio[v_src[m].long(), u_src[m].long()] > edge
    for si, s in enumerate(input_cams):
        idx = torch.where(src_of == si)[0]
        if len(idx) == 0:
            continue
        Rs, Ts, (fx, fy, cx, cy) = camT[s]
        chk = [i for i in imgs if i != s and (use_inputs or i not in input_cams)]   # diagnostics can drop the other input view
        imgV = torch.stack([imgs[i] for i in chk])
        fxV, fyV, cxV, cyV = (torch.tensor([camT[i][2][q] for i in chk], device=dev)[:, None, None] for q in range(4))
        for c0 in range(0, len(idx), chunk):
            ii = idx[c0:c0 + chunk]; n = len(ii)
            P = X[ii] @ Rs.T + Ts; z0 = P[:, 2]
            uu = u_src[ii][:, None] + offs[None, :, 0]; vv = v_src[ii][:, None] + offs[None, :, 1]
            ref = sample(imgs[s], uu, vv); refm = ref - ref.mean(1, keepdim=True)
            E = torch.zeros(n, n_k, device=dev)
            for j, k in enumerate(ks):
                zk = (k * z0)[:, None].expand(-1, offs.shape[0])
                Pc = torch.stack([(uu - cx) / fx * zk, (vv - cy) / fy * zk, zk], -1)      # n,P,3 in source camera
                Pw = (Pc - Ts) @ Rs                                                      # world
                
                Qs = torch.stack([Pw @ camT[i][0].T + camT[i][1] for i in chk])                    # V,n,P,3
                zq = Qs[..., 2].clamp(min=1e-6)
                u2 = fxV * Qs[..., 0] / zq + cxV; v2 = fyV * Qs[..., 1] / zq + cyV
                inside = (Qs[..., 2] > 0.01).all(2) & (u2 >= 0).all(2) & (u2 < W - 1).all(2) & (v2 >= 0).all(2) & (v2 < H - 1).all(2)
                g = torch.stack([(u2 + 0.5) / W * 2 - 1, (v2 + 0.5) / H * 2 - 1], -1).reshape(len(chk), -1, 1, 2)
                val = F.grid_sample(imgV, g, mode="bilinear", padding_mode="border", align_corners=False)[:, :, :, 0].transpose(1, 2).reshape(len(chk), n, -1, 3)
                vm = val - val.mean(2, keepdim=True)
                ncc = (refm[None] * vm).sum((2, 3)) / torch.sqrt((refm[None] ** 2).sum((2, 3)) * (vm ** 2).sum((2, 3)) + 1e-6)
                per = torch.where(inside, (1 - ncc) / 2, torch.full_like(ncc, float("nan") if visible_only else 1.0)).T
                fin = torch.isfinite(per); nvis = fin.sum(1)
                ps = torch.sort(torch.where(fin, per, torch.full_like(per, float("inf"))), 1).values
                m = torch.clamp(torch.round(topk * nvis.float()).long(), min=2, max=per.shape[1])
                cs = torch.cumsum(torch.where(torch.isfinite(ps), ps, torch.zeros_like(ps)), 1)
                E[:, j] = torch.where(nvis >= 2, cs.gather(1, (m - 1)[:, None])[:, 0] / m, torch.ones_like(z0))
            emin, jb = E.min(1)
            far = (torch.arange(n_k, device=dev)[None] - jb[:, None]).abs() >= 4
            e2 = torch.where(far, E, torch.full_like(E, float("inf"))).min(1).values
            kstar[ii] = ks[jb]; conf[ii] = ((e2 - emin) > uniq) & ~on_edge[ii]
            _dl = math.log(k_max / k_min) / (n_k - 1)
            c_width[ii] = (E <= emin[:, None] + 0.05).sum(1).float() * _dl
            c_w10[ii] = (E <= emin[:, None] + 0.10).sum(1).float() * _dl
            c_flat[ii] = E.median(1).values - emin
            c_margin[ii] = e2 - emin; c_emin[ii] = emin
        if fill > 0:   # unjudged points of this source view: median log k* of judged neighbours in the source image
            cj = idx[conf[idx]]; qj = idx[~conf[idx]]
            if len(cj) and len(qj):
                pc = torch.stack([u_src[cj], v_src[cj]], 1); lk = kstar[cj].log()
                for q0 in range(0, len(qj), 2048):
                    qq = qj[q0:q0 + 2048]
                    d = torch.cdist(torch.stack([u_src[qq], v_src[qq]], 1), pc); near = d <= fill
                    med = torch.where(near, lk[None].expand(len(qq), -1), torch.full_like(d, float("nan"))).nanmedian(1).values
                    ok = near.sum(1) >= 3
                    kstar[qq[ok]] = med[ok].exp(); conf[qq[ok]] = True
    move = conf & (kstar.log().abs() > math.log(1.15)) & (src_of >= 0)
    Xn = X.clone()
    for si, s in enumerate(input_cams):
        mm = move & (src_of == si)
        Cs = -(camT[s][0].T @ camT[s][1])
        Xn[mm] = Cs + kstar[mm, None] * (X[mm] - Cs)
    data = v_.data.copy()
    Xc = Xn.cpu().numpy(); lk = torch.where(move, kstar.log(), torch.zeros_like(kstar)).cpu().numpy()
    data["x"], data["y"], data["z"] = Xc[:, 0], Xc[:, 1], Xc[:, 2]
    for k_ in ("scale_0", "scale_1", "scale_2"):
        data[k_] = data[k_] + lk
    PlyData([PlyElement.describe(data, "vertex")], text=ply.text, byte_order=ply.byte_order).write(str(init_ply))
    dt = time.time() - t0
    if return_k:   # diagnostics: per-point k*, judged mask, source view
        if return_k == "curve":
            return (kstar.cpu().numpy(), conf.cpu().numpy(), src_of.cpu().numpy(),
                    c_width.cpu().numpy(), c_margin.cpu().numpy(), c_emin.cpu().numpy(), c_w10.cpu().numpy(), c_flat.cpu().numpy())
        return kstar.cpu().numpy(), conf.cpu().numpy(), src_of.cpu().numpy()
    if edge > 0:
        log(f"[init_reloc] patch on a depth boundary (> {edge}): {int(on_edge.sum())} ({on_edge.float().mean().item()*100:.1f}%) not judged")
    log(f"[init_reloc] {N} init Gaussians: judged {int(conf.sum())} ({conf.float().mean().item()*100:.0f}%), moved {int(move.sum())}, "
        f"k* median of moved {kstar[move].median().item() if move.any() else 1:.2f}, {dt:.1f}s")
    return dt
