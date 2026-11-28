""
import math

import torch
import torch.nn.functional as F


def _cam_pix(cam, Xw, W, H):
    """world points [N,3] -> pixel (u, v) at W x H and camera depth, via the camera's own projection."""
    Xh = torch.cat([Xw, torch.ones_like(Xw[:, :1])], 1)
    clip = Xh @ cam.full_proj_transform           # row-vector convention used by 3DGS
    ndc = clip[:, :2] / clip[:, 3:4].clamp(min=1e-8)
    z = (Xh @ cam.world_view_transform)[:, 2]
    u = ((ndc[:, 0] + 1) * W - 1) * 0.5
    v = ((ndc[:, 1] + 1) * H - 1) * 0.5
    return u, v, z


def _backproject(cam, u, v, z, W, H):
    """pixel (u, v) at W x H with camera depth z -> world points."""
    Pr = cam.projection_matrix.T                  # column-vector projection
    x_ndc = (2 * u + 1) / W - 1
    y_ndc = (2 * v + 1) / H - 1
    X = (x_ndc - Pr[0, 2]) * z / Pr[0, 0]
    Y = (y_ndc - Pr[1, 2]) * z / Pr[1, 1]
    Pc = torch.stack([X, Y, z, torch.ones_like(z)], -1)
    Vinv = torch.linalg.inv(cam.world_view_transform.T)
    return (Pc @ Vinv.T)[..., :3]


def _sample(img, u, v, W, H):
    """bilinear sample img [3,H,W] at pixel coords u, v (any shape) -> [..., 3]."""
    gx = (u + 0.5) / W * 2 - 1
    gy = (v + 0.5) / H * 2 - 1
    g = torch.stack([gx, gy], -1).reshape(1, -1, 1, 2)
    out = F.grid_sample(img[None], g, mode="bilinear", padding_mode="border", align_corners=False)
    return out[0, :, :, 0].T.reshape(*u.shape, 3)


@torch.no_grad()
def relocate(gaussians, input_cams, check_cams, render_fn, pipe, background, W=512, stride=2, R=2,
             k_min=0.25, k_max=4.0, n_k=41, topk=0.5, uniq=0.05, min_opacity=0.1, chunk=4096, log=print,
             visible_only=False, use_inputs=False, fill=0.0):
    dev = gaussians.get_xyz.device
    ks = torch.exp(torch.linspace(math.log(k_min), math.log(k_max), n_k, device=dev))

    def small(cam):
        H = int(round(cam.image_height * W / cam.image_width))
        img = cam.original_image.to(dev).float()
        img = img / 255.0 if img.max() > 1.0 else img
        return F.interpolate(img[None, :3], size=(H, W), mode="bilinear", align_corners=False)[0], H

    chk = [(c,) + small(c) for c in check_cams]
    offs = torch.tensor([(du, dv) for dv in range(-R, R + 1) for du in range(-R, R + 1)], device=dev, dtype=torch.float32)
    X = gaussians.get_xyz
    opa = gaussians.get_opacity.squeeze(1)
    total_move, total_judged, total_pix = 0, 0, 0
    kfac = torch.ones(X.shape[0], device=dev)
    owner_center = torch.zeros_like(X)
    chk_all = chk
    if use_inputs:
        chk_inputs = [(c,) + small(c) for c in input_cams]
    import time as _time; _t0 = _time.time()
    for cam in input_cams:
        img_s, H = small(cam)
        chk = chk_all + ([x for x in chk_inputs if x[0] is not cam] if use_inputs else [])
        invd = render_fn(cam, gaussians, pipe, background)["depth"].squeeze(0)
        # rendered inverse depth is alpha-weighted: normalise by accumulated alpha (matters where alpha < 1, e.g. the sparse init)
        _ones = torch.ones_like(gaussians.get_xyz)
        acc = render_fn(cam, gaussians, pipe, torch.zeros_like(background), override_color=_ones)["render"][0]
        invd = torch.where(acc > 0.5, invd / acc.clamp(min=1e-6), torch.zeros_like(invd))
        invd = F.interpolate(invd[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
        vv, uu = torch.meshgrid(torch.arange(R, H - R, stride, device=dev), torch.arange(R, W - R, stride, device=dev), indexing="ij")
        uu, vv = uu.reshape(-1).float(), vv.reshape(-1).float()
        valid = invd[vv.long(), uu.long()] > 1e-6
        uu, vv = uu[valid], vv[valid]
        z0 = 1.0 / invd[vv.long(), uu.long()]
        ref = _sample(img_s, uu[:, None] + offs[None, :, 0], vv[:, None] + offs[None, :, 1], W, H)    # N,P,3
        refm = ref - ref.mean(1, keepdim=True)
        kstar = torch.ones_like(z0); conf = torch.zeros_like(z0, dtype=torch.bool)
        for s in range(0, len(z0), chunk):
            sl = slice(s, s + chunk); n = z0[sl].shape[0]
            E = torch.zeros(n, n_k, device=dev)
            for j, k in enumerate(ks):
                zk = (k * z0[sl])[:, None].expand(-1, offs.shape[0])
                Pw = _backproject(cam, uu[sl][:, None] + offs[None, :, 0], vv[sl][:, None] + offs[None, :, 1], zk, W, H)  # n,P,3
                per = []
                for c, im, Hc in chk:
                    u2, v2, zz = _cam_pix(c, Pw.reshape(-1, 3), W, Hc)
                    u2, v2, zz = u2.reshape(n, -1), v2.reshape(n, -1), zz.reshape(n, -1)
                    inside = (zz > 0.01).all(1) & (u2 >= 0).all(1) & (u2 < W - 1).all(1) & (v2 >= 0).all(1) & (v2 < Hc - 1).all(1)
                    val = _sample(im, u2, v2, W, Hc)
                    vm = val - val.mean(1, keepdim=True)
                    ncc = (refm[sl] * vm).sum((1, 2)) / torch.sqrt((refm[sl] ** 2).sum((1, 2)) * (vm ** 2).sum((1, 2)) + 1e-6)
                    per.append(torch.where(inside, (1 - ncc) / 2, torch.full_like(ncc, float("nan") if visible_only else 1.0)))
                per = torch.stack(per, 1)
                if visible_only:   # best `topk` fraction of the views where the patch is inside (at least 2)
                    fin = torch.isfinite(per); nvis = fin.sum(1)
                    ps = torch.sort(torch.where(fin, per, torch.full_like(per, float("inf"))), 1).values
                    m = torch.clamp(torch.round(topk * nvis.float()).long(), min=2, max=per.shape[1])
                    cs = torch.cumsum(torch.where(torch.isfinite(ps), ps, torch.zeros_like(ps)), 1)
                    E[:, j] = torch.where(nvis >= 2, cs.gather(1, (m - 1)[:, None])[:, 0] / m, torch.ones_like(m, dtype=torch.float32))
                else:
                    per = torch.sort(per, 1).values
                    m = max(1, int(round(topk * per.shape[1])))
                    E[:, j] = per[:, :m].mean(1)
            emin, jb = E.min(1)
            far = (torch.arange(n_k, device=dev)[None] - jb[:, None]).abs() >= 4
            e2 = torch.where(far, E, torch.full_like(E, float("inf"))).min(1).values
            kstar[sl] = ks[jb]; conf[sl] = (e2 - emin) > uniq
        if fill > 0 and conf.any() and (~conf).any():   # unjudged pixels: median log k* of judged pixels within `fill` px
            pc = torch.stack([uu[conf], vv[conf]], 1); lk = kstar[conf].log()
            q = torch.where(~conf)[0]
            for s0 in range(0, len(q), 2048):
                qq = q[s0:s0 + 2048]
                d = torch.cdist(torch.stack([uu[qq], vv[qq]], 1), pc)
                near = d <= fill; cnt = near.sum(1)
                med = torch.where(near, lk[None].expand(len(qq), -1), torch.full_like(d, float("nan"))).nanmedian(1).values
                ok = cnt >= 3
                kstar[qq[ok]] = med[ok].exp(); conf[qq[ok]] = True
        wrong = conf & (kstar.log().abs() > math.log(1.15))
        total_pix += len(z0); total_judged += int(conf.sum())
        # pixel maps (stride grid) for lookup
        kmap = torch.ones(H, W, device=dev); kmap[vv.long(), uu.long()] = torch.where(wrong, kstar, torch.ones_like(kstar))
        zmap = torch.zeros(H, W, device=dev); zmap[vv.long(), uu.long()] = z0
        # assign Gaussians on this view's surface (each Gaussian at most once: first view wins)
        u, v, z = _cam_pix(cam, X, W, H)
        ui = (torch.round((u - R) / stride) * stride + R).long(); vi = (torch.round((v - R) / stride) * stride + R).long()
        ins = (ui >= R) & (ui < W - R) & (vi >= R) & (vi < H - R) & (z > 0) & (opa > min_opacity) & (kfac == 1)
        ui, vi = ui.clamp(0, W - 1), vi.clamp(0, H - 1)
        zr = zmap[vi, ui]; kk = kmap[vi, ui]
        on_surf = ins & (zr > 0) & ((z - zr).abs() < 0.1 * zr) & (kk != 1)
        kfac[on_surf] = kk[on_surf]
        owner_center[on_surf] = cam.camera_center
        log(f"[stab_reloc] {cam.image_name}: judged {int(conf.sum())}/{len(z0)} px, wrong {int(wrong.sum())} "
            f"(k* median of wrong {kstar[wrong].median().item() if wrong.any() else 1:.2f}), Gaussians to move {int(on_surf.sum())}")
        total_move += int(on_surf.sum())
    mv = kfac != 1
    if mv.any():
        C = owner_center[mv]
        gaussians._xyz.data[mv] = C + kfac[mv, None] * (gaussians._xyz.data[mv] - C)
        gaussians._scaling.data[mv] += kfac[mv].log()[:, None]
    log(f"[stab_reloc] moved {total_move} of {X.shape[0]} Gaussians (judged {total_judged}/{total_pix} px, before fill) in {_time.time() - _t0:.1f}s")
    return total_move


@torch.no_grad()
def relocate_points(gaussians, pt, min_opacity=0.1, log=print, tmp_dir="/tmp", input_cams=None, render_fn=None, pipe=None, background=None):
    ""
    import importlib.util, os, time
    from pathlib import Path
    import numpy as np
    from plyfile import PlyData, PlyElement
    t0 = time.time()
    lite = os.environ.get("STAB_RELOC_PT_LITE") == "1"   
    spec = importlib.util.spec_from_file_location("init_reloc", Path(__file__).resolve().parents[1] / "classifier" / "init_reloc.py")
    ir = importlib.util.module_from_spec(spec); spec.loader.exec_module(ir)
    keep = gaussians.get_opacity.squeeze(1) > min_opacity
    surf = os.environ.get("STAB_RELOC_PT_SURF") == "1"   # only Gaussians on an input view's rendered surface
    if surf:
        on = _on_surface(gaussians, input_cams, render_fn, pipe, background)
        log(f"[stab_reloc point] on input-view surface: {int((on & keep).sum())}/{int(keep.sum())} (opacity > {min_opacity})")
        keep = keep & on
    sel = torch.where(keep)[0]
    X = gaussians._xyz.data[sel].cpu().numpy()
    arr = np.zeros(len(X), dtype=[(k, "f4") for k in ("x", "y", "z", "scale_0", "scale_1", "scale_2")])
    arr["x"], arr["y"], arr["z"] = X[:, 0], X[:, 1], X[:, 2]
    tmp = Path(tmp_dir) / f"_stab_reloc_pts_{os.getpid()}.ply"
    PlyData([PlyElement.describe(arr, "vertex")]).write(str(tmp))
    k, conf, src = ir.correct_init(tmp, pt["input_dir"], pt["scene"], pt["frame"], list(pt["inputs"]), pt["test"],
                                   return_k=True, log=lambda m: None,
                                   use_inputs=not lite, fill=0.0 if lite else 8.0)
    v = PlyData.read(str(tmp))["vertex"]
    Xn = torch.tensor(np.stack([v["x"], v["y"], v["z"]], 1), dtype=torch.float32, device=gaussians._xyz.device)
    tmp.unlink()
    mv = torch.tensor(conf & (np.abs(np.log(k)) > math.log(1.15)) & (src >= 0), device=sel.device)
    kk = torch.tensor(k, dtype=torch.float32, device=sel.device)
    idx = sel[mv]
    gaussians._xyz.data[idx] = Xn[mv]
    gaussians._scaling.data[idx] += kk[mv].log()[:, None]
    log(f"[stab_reloc point{' lite' if lite else ''}{' surf' if surf else ''}] judged {int(conf.sum())}/{len(sel)} (opacity > {min_opacity}), moved {int(mv.sum())} "
        f"of {gaussians._xyz.shape[0]}, k* median of moved {kk[mv].median().item() if mv.any() else 1:.2f}, {time.time() - t0:.1f}s")
    return int(mv.sum())


@torch.no_grad()
def _on_surface(gaussians, input_cams, render_fn, pipe, background, tol=0.1):
    """Gaussian centre within `tol` of the alpha-normalised rendered depth at its pixel, in the first input view
    where it projects inside the image (same first-view rule as init_reloc's source assignment)."""
    X = gaussians.get_xyz
    on = torch.zeros(X.shape[0], dtype=torch.bool, device=X.device)
    seen = torch.zeros_like(on)
    for c in input_cams:
        invd = render_fn(c, gaussians, pipe, background)["depth"].squeeze(0)
        acc = render_fn(c, gaussians, pipe, torch.zeros_like(background), override_color=torch.ones_like(X))["render"][0]
        H, W = invd.shape
        z = X @ c.world_view_transform[:3, 2] + c.world_view_transform[3, 2]
        q = torch.cat([X, torch.ones_like(X[:, :1])], 1) @ c.full_proj_transform
        u = ((q[:, 0] / q[:, 3] + 1) * W - 1) / 2; v = ((q[:, 1] / q[:, 3] + 1) * H - 1) / 2
        ins = (z > 0) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1) & ~seen
        ui, vi = u[ins].round().long(), v[ins].round().long()
        a = acc[vi, ui]
        zr = torch.where(a > 0.5, a / invd[vi, ui].clamp(min=1e-8), torch.full_like(a, float("inf")))
        idx = torch.where(ins)[0]
        on[idx] = (z[ins] - zr).abs() < tol * zr; seen[idx] = True
    return on
