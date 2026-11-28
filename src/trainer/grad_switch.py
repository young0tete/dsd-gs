""
import os
import numpy as np
import torch
from plyfile import PlyData, PlyElement


def _pass(gaussians, kf_cams, n_kf, render_fn, loss_fn, set_view, clear):
    ""
    N = gaussians.get_xyz.shape[0]
    acc = torch.zeros((n_kf, N, 3), device="cuda")
    sq = torch.zeros((n_kf, N), device="cuda")                       
    cnt = [0] * n_kf
    for cam, j in kf_cams:
        set_view(gaussians, j)
        img = render_fn(cam)
        loss = loss_fn(img, cam.original_image.cuda())
        g, = torch.autograd.grad(loss, gaussians._xyz)
        acc[j] += g
        sq[j] += g.pow(2).sum(1)
        cnt[j] += 1
    clear(gaussians)
    for j in range(n_kf):
        acc[j] /= max(cnt[j], 1)
        sq[j] /= max(cnt[j], 1)
    return acc, sq


def _s(G):
    ""
    return (G - G.mean(0, keepdim=True)).pow(2).sum((0, 2)).sqrt()


def _snr(G, Q):
    ""
    return _s(G) / (Q.sum(0).sqrt() + 1e-20)


def compute(gaussians, kf_cams, n_kf, render_fn, loss_fn, set_view, clear, out_npz):
    import time
    t0 = time.time()
    typ = gaussians._type.long().view(-1)
    st = torch.nonzero(typ == 0).view(-1)
    n_dyn = int((typ == 1).sum())
    blocks = [torch.nonzero(typ == 1 + j).view(-1) for j in range(n_kf)]
    
    
    n_dyn = min(len(b) for b in blocks)
    if os.environ.get("KF_SINGLE", "") not in ("", "0"):   
        n_dyn = 0
    blocks = [b[:n_dyn] for b in blocks]
    
    acc, sq = _pass(gaussians, kf_cams, n_kf, render_fn, loss_fn, set_view, clear)
    s_static = _s(acc[:, st]); r_static = _snr(acc[:, st], sq[:, st])
    
    with torch.no_grad():
        X = gaussians._xyz.data
        keep = X.clone()
        mean = torch.stack([X[b] for b in blocks]).mean(0)          # [n_dyn, 3]
        for b in blocks:
            X[b] = mean
    acc, sq = _pass(gaussians, kf_cams, n_kf, render_fn, loss_fn, set_view, clear)
    with torch.no_grad():
        gaussians._xyz.data.copy_(keep)
    G = torch.stack([acc[j, blocks[j]] for j in range(n_kf)])        # [n_kf, n_dyn, 3]
    s_dyn = _s(G)
    r_dyn = _snr(G, torch.stack([sq[j, blocks[j]] for j in range(n_kf)]))
    spread = torch.stack([keep[b] for b in blocks]).sub(mean[None]).norm(dim=-1).max(0).values
    np.savez(out_npz, s_static=s_static.cpu().numpy(), s_dyn=s_dyn.cpu().numpy(),
             r_static=r_static.cpu().numpy(), r_dyn=r_dyn.cpu().numpy(), static_rows=st.cpu().numpy(),
             copy_spread=spread.cpu().numpy())
    q = lambda x: [] if len(x) == 0 else [float(v) for v in torch.quantile(x[torch.randperm(len(x), device=x.device)[:200000]],
                                                    torch.tensor([0.5, 0.9, 0.99], device=x.device))]
    print(f"[grad_switch] static {len(st)} s 50/90/99% {q(s_static)}, dynamic {n_dyn} s 50/90/99% {q(s_dyn)}, "
          f"{time.time() - t0:.1f}s → {out_npz}", flush=True)
    return time.time() - t0


def apply(ply_path, scores_npz, lam: float, n_kf: int, vel_path=None, key="r", do_down=False, gate_fn=None):
    ""
    z = np.load(scores_npz)
    v = PlyData.read(str(ply_path))["vertex"].data.copy()
    typ = np.asarray(v["type"]).astype(int)
    blocks = [np.nonzero(typ == 1 + j)[0] for j in range(n_kf)]
    sc = z[f"{key}_static"]
    up = z["static_rows"][sc > lam]
    n_cand = int(len(up))
    if gate_fn is not None and len(up):   
        keep = gate_fn(np.stack([v[up][a] for a in ("x", "y", "z")], 1))
        
        hi = float(os.environ.get("KF_GRADSW_GATE_HI", "inf"))
        keep |= sc[sc > lam] > hi
        up = up[keep]
    down = np.nonzero(z[f"{key}_dyn"] <= lam)[0] if do_down else np.zeros(0, int)   
    new_copies = []
    _n_add = 1 if os.environ.get("KF_SINGLE", "") not in ("", "0") else n_kf   
    for j in range(_n_add):
        blk = v[up].copy(); blk["type"] = 1 + j; new_copies.append(blk)
    new_static = v[blocks[0][down]].copy()
    P = np.stack([np.stack([v[b[down]][a] for a in ("x", "y", "z")], 1) for b in blocks]).mean(0)
    new_static["x"], new_static["y"], new_static["z"] = P[:, 0], P[:, 1], P[:, 2]
    new_static["type"] = 0
    drop = np.zeros(len(v), bool); drop[up] = True
    for b in blocks:
        drop[b[down]] = True
    out = np.concatenate([v[~drop], new_static] + new_copies)
    PlyData([PlyElement.describe(out, "vertex")]).write(str(ply_path))
    if vel_path is not None and len(up):
        vz = dict(np.load(vel_path))
        xyz = np.stack([v[up][a] for a in ("x", "y", "z")], 1).astype(np.float32)
        vz["xyz"] = np.concatenate([vz["xyz"]] + [xyz] * _n_add)
        vz["vel"] = np.concatenate([vz["vel"], np.zeros((len(up) * _n_add, vz["vel"].shape[1]), vz["vel"].dtype)])
        vz["type"] = np.concatenate([vz["type"]] + [np.full(len(up), 1 + j, vz["type"].dtype) for j in range(_n_add)])
        np.savez(vel_path, **vz)
    info = dict(lam=lam, key=key, s1=int(len(up)), s1_candidates=n_cand, d1=int(len(down)), n_static=int((out["type"] == 0).sum()),
                n_dyn=int((out["type"] == 1).sum()))
    print(f"[grad_switch] λ={lam}: static→dynamic {info['s1']}, dynamic→static {info['d1']}, "
          f"now static {info['n_static']} / dynamic {info['n_dyn']} (× {n_kf} copies)", flush=True)
    return info
