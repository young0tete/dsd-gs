""
import os
import numpy as np
import torch


def _project(X, cam):
    """X [N,3] → pixel (u, v) at the camera's image size, camera-space z."""
    W2V = cam.world_view_transform.cuda()            # row-vector convention: [X,1] @ W2V
    Xh = torch.cat([X, torch.ones_like(X[:, :1])], 1)
    pc = Xh @ W2V
    z = pc[:, 2]
    tx, ty = np.tan(cam.FoVx * 0.5), np.tan(cam.FoVy * 0.5)
    W, H = cam.image_width, cam.image_height
    cxr, cyr = getattr(cam, "cxr", 0.0), getattr(cam, "cyr", 0.0)   # principal-point offset (cu/W - 0.5), 0 = centred
    u = ((pc[:, 0] / (z * tx) + 2.0 * cxr + 1.0) * W - 1.0) * 0.5
    v = ((pc[:, 1] / (z * ty) + 2.0 * cyr + 1.0) * H - 1.0) * 0.5
    return u, v, z


def _ray(u, v, cam):
    """pixel (camera image size) → world ray origin [3], unit directions [N,3]."""
    W, H = cam.image_width, cam.image_height
    tx, ty = np.tan(cam.FoVx * 0.5), np.tan(cam.FoVy * 0.5)
    cxr, cyr = getattr(cam, "cxr", 0.0), getattr(cam, "cyr", 0.0)
    xc = ((2.0 * u + 1.0) / W - 1.0 - 2.0 * cxr) * tx
    yc = ((2.0 * v + 1.0) / H - 1.0 - 2.0 * cyr) * ty
    dc = torch.stack([xc, yc, torch.ones_like(xc)], 1)               # camera space, z = 1
    V2W = torch.inverse(cam.world_view_transform.cuda())
    d = dc @ V2W[:3, :3]
    o = V2W[3, :3]
    return o, d                                                       # d has camera-z = 1 scaling


def _zbuffer_visible(X, cam, all_xyz, size, tol=1.03):
    tol = float(os.environ.get("KF_ZB_TOL", tol))   
    H, W = size
    u, v, z = _project(all_xyz, cam)
    s = W / cam.image_width
    iu, iv = ((u + 0.5) * s - 0.5).round().long(), ((v + 0.5) * s - 0.5).round().long()
    ok = (z > 0) & (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)
    zb = torch.full((H * W,), float("inf"), device="cuda")
    zb.scatter_reduce_(0, (iv[ok] * W + iu[ok]), z[ok], reduce="amin")
    u0, v0, z0 = _project(X, cam)
    ju, jv = ((u0 + 0.5) * s - 0.5).round().long(), ((v0 + 0.5) * s - 0.5).round().long()
    inb = (z0 > 0) & (ju >= 0) & (ju < W) & (jv >= 0) & (jv < H)
    vis = torch.zeros_like(inb)
    vis[inb] = z0[inb] <= zb[jv[inb] * W + ju[inb]] * tol
    return vis, ju.clamp(0, W - 1), jv.clamp(0, H - 1), (u0 + 0.5) * s - 0.5, (v0 + 0.5) * s - 0.5, z0


@torch.no_grad()
def track_positions(X0, cams, tracks, all_xyz, triangulate=False):
    """X0 [N,3] → frames [T], positions [T,N,3], valid [T,N] (before neighbour filling)."""
    names = [c.image_name for c in cams]
    frames = tracks[names[0]]["frames"]
    T, N = len(frames), X0.shape[0]
    per_view = []
    for cam in cams:
        tr = tracks[cam.image_name]
        size = tr["size"]
        vis, ju, jv, uf, vf, z0 = _zbuffer_visible(X0, cam, all_xyz, size)
        pos = torch.from_numpy(tr["pos"]).cuda()[:, jv, ju]            # [T, N, 2] track px
        val = torch.from_numpy(tr["valid"]).cuda()[:, jv, ju] & vis[None]
        pos = pos + torch.stack([uf - ju, vf - jv], -1)[None]          # keep the sub-pixel offset
        s = cam.image_width / size[1]
        per_view.append((cam, (pos[..., 0] + 0.5) * s - 0.5, (pos[..., 1] + 0.5) * s - 0.5, val, z0))
    X = X0[None].repeat(T, 1, 1)
    valid = torch.zeros((T, N), dtype=torch.bool, device="cuda")
    for t in range(T):
        pts, cnt, rays = torch.zeros_like(X0), torch.zeros(N, device="cuda"), []
        for cam, U, Vv, val, z0 in per_view:
            o, d = _ray(U[t], Vv[t], cam)
            rays.append((o, d, val[t], z0))
            pts += torch.where(val[t][:, None], o[None] + d * z0[:, None], torch.zeros_like(X0))   # same depth as frame 0
            cnt += val[t].float()
        fallback = pts / cnt.clamp(min=1)[:, None]
        Xt = fallback
        if triangulate and len(rays) == 2:
            (o1, d1, m1, z1), (o2, d2, m2, z2) = rays
            w0 = o1 - o2
            a, b, c = (d1 * d1).sum(1), (d1 * d2).sum(1), (d2 * d2).sum(1)
            dd, e = (d1 * w0).sum(1), (d2 * w0).sum(1)
            den = (a * c - b * b).clamp(min=1e-12)
            s1, s2 = (b * e - c * dd) / den, (a * e - b * dd) / den          # camera-z of each closest point
            tri = 0.5 * ((o1 + d1 * s1[:, None]) + (o2 + d2 * s2[:, None]))
            ok = m1 & m2 & (s1 > 0.75 * z1) & (s1 < 1.33 * z1) & (s2 > 0.75 * z2) & (s2 < 1.33 * z2)
            Xt = torch.where(ok[:, None], tri, fallback)
        X[t] = torch.where((cnt > 0)[:, None], Xt, X0)
        valid[t] = cnt > 0
    return frames, X, valid


@torch.no_grad()
def fill_from_neighbours(X0, D, valid, k=16, radius_frac=0.03):
    k = int(os.environ.get("KF_FILL_K", k)); radius_frac = float(os.environ.get("KF_FILL_R", radius_frac))   
    """D [T,N,3] displacement; invalid entries take the median of valid neighbours' displacement (else 0)."""
    N = X0.shape[0]
    radius = radius_frac * (X0.max(0).values - X0.min(0).values).norm()
    nn_idx, nn_ok = [], []
    for i in range(0, N, 2048):
        dist = torch.cdist(X0[i:i + 2048], X0)
        dk, ik = dist.topk(k + 1, largest=False)
        nn_idx.append(ik[:, 1:]); nn_ok.append(dk[:, 1:] < radius)
    nn_idx, nn_ok = torch.cat(nn_idx), torch.cat(nn_ok)
    out = D.clone()
    for t in range(D.shape[0]):
        m = valid[t][nn_idx] & nn_ok                                       # [N, k]
        nd = D[t][nn_idx]                                                  # [N, k, 3]
        nd = torch.where(m[..., None], nd, torch.full_like(nd, float("nan")))
        med = torch.nanmedian(nd, dim=1).values
        med = torch.where(m.any(1)[:, None], med, torch.zeros_like(med))
        out[t] = torch.where(valid[t][:, None], D[t], med)
    return out


def _interp(frames, D, f):
    """linear interpolation of D [T,N,3] at frame f (clamped to the track range)."""
    fr = np.asarray(frames, dtype=np.float64)
    f = float(np.clip(f, fr[0], fr[-1]))
    i = int(np.clip(np.searchsorted(fr, f, side="right") - 1, 0, len(fr) - 2))
    w = (f - fr[i]) / (fr[i + 1] - fr[i])
    return D[i] * (1 - w) + D[i + 1] * w


@torch.no_grad()
def apply(gaussians, static_gs, cams, tracks, duration: int, use_pos: bool, use_vel: bool, vel_half: float = 5.0,
          triangulate: bool = False):
    meta = gaussians.copy_meta
    n0, nc, centers = meta["n0"], meta["n_copies"], meta["centers_frame"]
    X0 = gaussians._xyz.detach()[:n0].clone()
    all_xyz = torch.cat([static_gs.xyz[static_gs.opacity.squeeze(1) > float(os.environ.get("KF_OCC_OPA", 0.1))],
                         X0[torch.sigmoid(gaussians._opacity.detach()[:n0]).squeeze(1) > float(os.environ.get("KF_OCC_OPA", 0.1))]])
    frames, X, valid = track_positions(X0, cams, tracks, all_xyz, triangulate=triangulate)
    D = fill_from_neighbours(X0, X - X0[None], valid)
    xyz = gaussians._xyz.detach().clone()
    motion = gaussians._motion.detach().clone()
    for k in range(nc):
        c = float(centers[k])
        sl = slice(k * n0, (k + 1) * n0)
        if use_pos:
            xyz[sl] = X0 + _interp(frames, D, c)
        if use_vel:
            lo, hi = max(c - vel_half, frames[0]), min(c + vel_half, frames[-1])
            motion[sl, 0:3] = (_interp(frames, D, hi) - _interp(frames, D, lo)) / ((hi - lo) / duration)
        mv = _interp(frames, D, c).norm(dim=1)
        vt = valid[int(np.clip(round(c / (frames[1] - frames[0])), 0, len(frames) - 1))].float().mean().item()
        print(f"[copy_flow] copy {k} (frame {c:.1f}): tracked {vt:.2f}, displacement median {mv.median().item():.4f} "
              f"/ p90 {mv.quantile(0.9).item():.4f}")
    z = torch.stack([_project(X0, c)[2] for c in cams]).mean(0)
    print(f"[copy_flow] scale: frame-0 camera depth of dynamic Gaussians median {z.median().item():.3f}")
    gaussians._xyz.data.copy_(xyz)
    gaussians._motion.data.copy_(motion)
    print(f"[copy_flow] applied: position={use_pos} velocity={use_vel} ({nc} copies × {n0} Gaussians)")
