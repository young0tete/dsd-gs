""
import importlib.util
import sys

import torch

ABS_THR = 8e-4
_R = None


def _diag():
    ""
    global _R
    if _R is None:
        import diff_gaussian_rasterization_diag as d
        import gaussian_renderer as gr
        prev = sys.modules.get("diff_gaussian_rasterization")
        sys.modules["diff_gaussian_rasterization"] = d
        try:
            spec = importlib.util.spec_from_file_location("gaussian_renderer_diag", gr.__file__)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
        finally:
            sys.modules["diff_gaussian_rasterization"] = prev
        _R = (m.render, d)
    return _R


def signals(g, cams, pipe, bg, lam, kf_set_view=None, kf_clear=None):
    ""
    from utils.loss_utils import l1_loss, ssim
    render, d = _diag()
    P = g.get_xyz.shape[0]
    z = lambda *s: torch.zeros(P, *s, device="cuda")
    in_n, in_d, U, nv, D, Dn, aM = z(), z(), z(3), z(), z(), z(), z()
    Uc, Uo = z(3), z()                                          
    buf = torch.zeros(P, 8, device="cuda")
    with torch.enable_grad():
        for cam in cams:
            if kf_set_view is not None:
                cam, j = cam; kf_set_view(g, j)
            buf.zero_(); d.set_diag(buf)
            r = render(cam, g, pipe, bg)
            gt = cam.original_image.cuda()
            loss = (1.0 - lam) * l1_loss(r["render"], gt) + lam * (1.0 - ssim(r["render"], gt))
            g3, gs = torch.autograd.grad(loss, [g._xyz, r["viewspace_points"]])
            d.set_diag(None)
            m2 = gs[:, :2].norm(dim=1); vis = r["radii"] > 0; on = buf[:, 3] >= 1.0
            in_n += m2; in_d += buf[:, 0]
            U += torch.where(on[:, None], g3 / g3.norm(dim=1, keepdim=True).clamp(min=1e-30), 0)
            nv += on.float(); D += torch.where(vis, m2, 0); Dn += vis.float(); aM += torch.where(vis, buf[:, 0], 0)
            c = buf[:, 4:7]
            Uc += torch.where(on[:, None], c / c.norm(dim=1, keepdim=True).clamp(min=1e-30), 0)
            Uo += torch.where(on, torch.sign(buf[:, 7]), 0)
    d.set_diag(None)
    if kf_clear is not None:
        kf_clear(g)
    n = nv.clamp(min=1)
    live = (nv >= 2) & (g.get_opacity[:, 0] > 0.05)
    if kf_set_view is not None:
        live = live & (g._type.long() > 0)
    return dict(pos_in=in_n / in_d.clamp(min=1e-30), pos_xu=U.norm(dim=1) / n, col_xu=Uc.norm(dim=1) / n, opa_xu=Uo.abs() / n, nview=nv, ncam=len(cams),
                absM=aM / Dn.clamp(min=1), live=live)


def apply(rule, g, sig, thr, clone_size=None):
    acc, den = g.xyz_gradient_accum[:, 0], g.denom[:, 0]
    cand = (acc / den.clamp(min=1)) >= thr
    live = sig["live"]
    if not live.any():
        return {"cand": int(cand.sum())}
    ti, tx = sig["pos_in"][live].median(), sig["pos_xu"][live].median()
    i, x = sig["pos_in"] >= ti, sig["pos_xu"] >= tx
    info = {"cand": int(cand.sum())}
    if rule in ("abs", "addB", "addD"):
        missed = live & ~cand & (sig["absM"] >= ABS_THR)
        if rule != "abs" and missed.any():
            mx = sig["pos_xu"][missed].median()
            missed = missed & ((sig["pos_xu"] >= mx) if rule == "addB" else (sig["pos_xu"] < mx))
        g.denom[missed] = g.denom[missed].clamp(min=1)
        g.xyz_gradient_accum[missed] = thr * g.denom[missed] * 1.0001
        info["added"] = int(missed.sum())
    elif rule == "noC_st":
        
        
        c_ = cand & i & ~x
        block = c_ & (g._type == 0)
        g.xyz_gradient_accum[block] = 0.0
        info["blocked"] = int(block.sum()); info["C"] = int(c_.sum())
    elif rule in ("noC_lv", "noC_hv"):
        
        
        
        c_ = cand & i & ~x
        lv = sig["nview"] < 0.75 * sig["ncam"]
        block = c_ & (lv if rule == "noC_lv" else ~lv)
        g.xyz_gradient_accum[block] = 0.0
        info["blocked"] = int(block.sum()); info["C"] = int(c_.sum())
    elif rule in ("noCc", "noCc_noClone", "noCc_rndClone"):
        
        
        
        n = sig["nview"].clamp(min=2); b = 1.0 / n.sqrt()
        xc = (sig["pos_xu"] - b) / (1.0 - b)
        xcm = xc >= xc[live].median()
        c_ = cand & i & ~xcm
        a_ = cand & i & xcm
        extra = torch.zeros_like(cand)
        if rule != "noCc":
            small = g.get_scaling.max(dim=1).values <= clone_size
            nb = int((a_ & small).sum())
            if rule == "noCc_noClone":
                extra = a_ & small
            else:
                idx = torch.where(a_)[0]; extra[idx[torch.randperm(len(idx), device="cuda")[:nb]]] = True
        block = c_ | extra
        g.xyz_gradient_accum[block] = 0.0
        info["blocked"] = int(block.sum()); info["blocked_A"] = int(extra.sum())
    elif rule in ("noCAcolOK", "noCAopaOK", "noCArnd"):
        
        
        
        c_ = cand & i & ~x
        a_ = cand & i & x
        if rule == "noCArnd":
            nb = int((a_ & (sig["opa_xu"] >= sig["opa_xu"][live].median())).sum()); idx = torch.where(a_)[0]
            extra = torch.zeros_like(cand); extra[idx[torch.randperm(len(idx), device="cuda")[:nb]]] = True
        else:
            k = "col_xu" if rule == "noCAcolOK" else "opa_xu"
            extra = a_ & (sig[k] >= sig[k][live].median())
        block = c_ | extra
        g.xyz_gradient_accum[block] = 0.0
        info["blocked"] = int(block.sum()); info["blocked_A"] = int(extra.sum())
    elif rule.startswith("noCp") or rule.startswith("noCA") or rule in ("joint", "rndJ"):
        
        
        L = lambda k, q=0.5: sig[k][live].quantile(q)
        if rule.startswith("noCp"):
            block = cand & i & (sig["pos_xu"] < L("pos_xu", int(rule[4:]) / 100))
        elif rule.startswith("noCA"):     
            k = "col_xu" if rule.startswith("noCAcol") else "opa_xu"
            q = int(rule[7:] or 50) / 100
            c_ = cand & i & (sig["pos_xu"] < L("pos_xu", q))
            block = c_ | (cand & i & ~c_ & (sig[k] < L(k)))
        else:
            J = (sig["pos_xu"] + sig["col_xu"] + sig["opa_xu"]) / 3
            block = cand & (J < J[live].median())
            if rule == "rndJ":
                nb = int(block.sum()); idx = torch.where(cand)[0]
                block = torch.zeros_like(cand); block[idx[torch.randperm(len(idx), device="cuda")[:nb]]] = True
        g.xyz_gradient_accum[block] = 0.0
        info["blocked"] = int(block.sum())
    elif rule in ("noA", "noC", "rndA"):
        qa, qc = cand & i & x, cand & i & ~x
        if rule == "noA":
            block = qa
        elif rule == "noC":
            block = qc
        else:
            idx = torch.where(cand)[0]
            block = torch.zeros_like(cand)
            block[idx[torch.randperm(len(idx), device="cuda")[: int(qa.sum())]]] = True
        g.xyz_gradient_accum[block] = 0.0
        info["blocked"] = int(block.sum())
    else:
        raise ValueError(f"unknown STAB_DENSIFY_RULE {rule}")
    return info


def big_split(g, radii, px, extent):
    ""
    big = g.max_radii2D > px
    n = int(big.sum())
    if n:
        g.tmp_radii = g.max_radii2D.clone()          
        g.densify_and_split(torch.where(big, 1.0, 0.0)[:, None], 0.5, extent)
        g.tmp_radii = None
    else:
        g.max_radii2D.zero_()
    return n


class Accum:
    ""

    def __init__(self):
        self.n = -1

    def _init(self, P):
        z = lambda *s: torch.zeros(P, *s, device="cuda")
        self.in_n, self.in_d, self.U, self.nv = z(), z(), z(3), z()
        self.buf = torch.zeros(P, 8, device="cuda")
        self.n = P

    def begin(self, g):
        P = g.get_xyz.shape[0]
        if P != self.n:
            self._init(P)
        self.buf.zero_()
        _diag()[1].set_diag(self.buf)

    def end(self, g, vs_grad):
        _diag()[1].set_diag(None)
        if vs_grad is None or g._xyz.grad is None:
            return
        on = self.buf[:, 3] >= 1.0
        g3 = g._xyz.grad.detach()
        self.in_n += vs_grad[:, :2].norm(dim=1)
        self.in_d += self.buf[:, 0]
        self.U += torch.where(on[:, None], g3 / g3.norm(dim=1, keepdim=True).clamp(min=1e-30), 0)
        self.nv += on.float()

    def signals(self, g):
        n = self.nv.clamp(min=1)
        return dict(pos_in=self.in_n / self.in_d.clamp(min=1e-30), pos_xu=self.U.norm(dim=1) / n, nview=self.nv,
                    live=(self.nv >= 2) & (g.get_opacity[:, 0] > 0.05))

    def reset(self):
        self.n = -1
