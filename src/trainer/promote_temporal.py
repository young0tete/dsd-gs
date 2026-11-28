""
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from plyfile import PlyData, PlyElement


@torch.no_grad()
def promote(stab_ply, input_dir, scene_name, frame_offset, test_cam, frames=(10, 20, 30, 40, 49),
            W=512, ctol=0.1, thr=0.5, min_opacity=0.1, log=print):
    t0 = time.time()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "classifier"))
    from convert_technicolor import load_technicolor_cameras
    cams = load_technicolor_cameras(Path(input_dir))
    train = [i for i in sorted(cams) if i != test_cam]
    dev = "cuda"
    ply = PlyData.read(str(stab_ply), mmap=False); v = ply["vertex"]
    X = torch.tensor(np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32), dtype=torch.float32, device=dev)
    col = torch.tensor(np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1).astype(np.float32), dtype=torch.float32, device=dev) * 0.28209479177387814 + 0.5
    col = col.clamp(0, 1)
    opa = torch.sigmoid(torch.tensor(np.array(v["opacity"], dtype=np.float32), dtype=torch.float32, device=dev))
    typ = np.asarray(v["type"]).copy()
    N = X.shape[0]
    H = int(round(W * cams[train[0]]["height"] / cams[train[0]]["width"]))

    def img(i, f):
        im = Image.open(Path(input_dir) / f"{scene_name}_undist_{frame_offset + f:05d}_{i:02d}.png").convert("RGB").resize((W, H), Image.BILINEAR)
        return torch.tensor(np.asarray(im, dtype=np.float32) / 255.0, device=dev)

    seen0 = torch.zeros(N, device=dev); match0 = torch.zeros(N, device=dev)
    seenT = torch.zeros(N, device=dev); matchT = torch.zeros(N, device=dev)
    for i in train:
        c = cams[i]
        R = torch.tensor(np.array(c["R_w2c"], dtype=np.float32), dtype=torch.float32, device=dev); T = torch.tensor(np.array(c["T_w2c"], dtype=np.float32), dtype=torch.float32, device=dev)
        P = X @ R.T + T; z = P[:, 2]
        u = (c["fx"] * P[:, 0] / z.clamp(min=1e-6) + c["cx"]) * W / c["width"]; vv = (c["fy"] * P[:, 1] / z.clamp(min=1e-6) + c["cy"]) * H / c["height"]
        ui, vi = u.long(), vv.long()
        ok = (z > 0.01) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        zb = torch.full((H * W,), float("inf"), device=dev)
        zb.scatter_reduce_(0, (vi[ok] * W + ui[ok]), z[ok], reduce="amin")
        zb = -F.max_pool2d(-zb.view(1, 1, H, W), 3, 1, 1).view(-1)
        vis = ok.clone(); vis[ok] = z[ok] <= zb[vi[ok] * W + ui[ok]] * 1.03
        idx = vi.clamp(0, H - 1) * W + ui.clamp(0, W - 1)
        g0 = img(i, 0).view(-1, 3)[idx]
        m0 = (g0 - col).abs().mean(1) < ctol
        seen0 += vis.float(); match0 += (vis & m0).float()
        for f in frames:
            gt = img(i, f).view(-1, 3)[idx]
            mt = (gt - col).abs().mean(1) < ctol
            seenT += (vis & m0).float(); matchT += (vis & m0 & mt).float()
    judged = (torch.tensor(typ == 0, device=dev)) & (opa > min_opacity) & (seen0 >= 4) & (match0 >= 0.5 * seen0) & (seenT > 0)
    ratio = matchT / seenT.clamp(min=1)
    prom = (judged & (ratio < thr)).cpu().numpy()
    typ[prom] = 1
    data = v.data.copy(); data["type"] = typ.astype(data["type"].dtype)
    out = Path(stab_ply).with_name("point_cloud_promoted.ply")
    PlyData([PlyElement.describe(data, "vertex")], text=ply.text, byte_order=ply.byte_order).write(str(out))
    log(f"[promote] static {int((np.asarray(v['type']) == 0).sum())}, judged {int(judged.sum())}, promoted to dynamic {int(prom.sum())} "
        f"(match ratio < {thr} over frames {list(frames)}), dynamic now {int((typ == 1).sum())} / {N}, {time.time() - t0:.1f}s -> {out}")
    return str(out)
