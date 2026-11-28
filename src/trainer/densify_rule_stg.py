""
import torch


class Acc:
    def __init__(self, on_thr=1.0):
        self.P = -1
        self.on_thr = on_thr          

    def _reset(self, P):
        z = lambda *s: torch.zeros(P, *s, device="cuda")
        self.P = P
        self.in_n, self.in_d, self.U, self.nv = z(), z(), z(3), z()
        self.W = z()                  
        self.Uo = z()                 
        self.Cst = z()                

    def on_prune(self, mask):
        ""
        if self.P != mask.shape[0]:
            return
        keep = ~mask
        for n in ("in_n", "in_d", "U", "nv", "W", "Uo", "Cst"):
            setattr(self, n, getattr(self, n)[keep])
        self.P = int(keep.sum())

    def add(self, g, idx, buf, vs_grad, radii=None):
        P = g.get_xyz.shape[0]
        if P != self.P:
            self._reset(P)
        g3 = g._xyz.grad
        if vs_grad is None or g3 is None:
            return
        ab = torch.zeros(P, device="cuda"); at = torch.zeros(P, device="cuda")
        ab[idx] = buf[:, 0]; at[idx] = buf[:, 1]
        self.in_n += vs_grad[:P, :2].norm(dim=1)
        self.in_d += ab
        on = at >= self.on_thr
        self.U += torch.where(on[:, None], g3 / g3.norm(dim=1, keepdim=True).clamp(min=1e-30), 0)
        self.nv += on.float()
        self.W += at
        if radii is not None:
            r = radii[:P].float()
            self.Cst += torch.where(r > 0, 3.14159265 * r * r / 256, 0)
        go = g._opacity.grad
        if go is not None:
            self.Uo += torch.where(on, torch.sign(go[:P, 0]), 0)

    def add_light(self, g, radii):
        ""
        P = g.get_xyz.shape[0]
        if P != self.P:
            self._reset(P)
        g3 = g._xyz.grad
        if g3 is None or radii is None:
            return
        on = radii[:P] > 0
        self.U += torch.where(on[:, None], g3 / g3.norm(dim=1, keepdim=True).clamp(min=1e-30), 0)
        self.nv += on.float()

    def apply(self, g, thr):
        P = g.get_xyz.shape[0]
        if P != self.P:
            return {"skipped": "size"}
        acc, den = g.xyz_gradient_accum[:, 0], g.denom[:, 0]
        cand = (acc / den.clamp(min=1)) >= thr
        live = (self.nv >= 2) & (g.get_opacity[:, 0] > 0.05)
        info = {"cand": int(cand.sum()), "live": int(live.sum())}
        if live.any():
            c_in = self.in_n / self.in_d.clamp(min=1e-30)
            c_xu = self.U.norm(dim=1) / self.nv.clamp(min=1)
            i, x = c_in >= c_in[live].median(), c_xu >= c_xu[live].median()
            block = cand & i & ~x
            g.xyz_gradient_accum[block] = 0.0
            info["blocked"] = int(block.sum())
        self.P = -1
        return info
