""
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from plyfile import PlyData, PlyElement


def _img(cam_dir: Path, f: int, size):
    p = cam_dir / f"{f}.png"
    if not p.exists():
        p = cam_dir / f"{f}.jpg"
    return np.asarray(Image.open(p).convert("RGB").resize((size[1], size[0]), Image.BILINEAR), dtype=np.float32) / 255


@torch.no_grad()
def relabel(ply_path, input_path, train_cams, input_cams, tracks, duration: int, do_s1=True, do_d1=False,
            size=(384, 512), med_step=20, noise_k=5.0, min_vis=3, vote=0.5, move_px=1.0, valid_min=0.8, out_npz=None):
    from concurrent.futures import ThreadPoolExecutor
    import importlib.util
    spec = importlib.util.spec_from_file_location("copy_flow", Path(__file__).resolve().parents[1] / "trainer" / "copy_flow.py")
    cf = importlib.util.module_from_spec(spec); spec.loader.exec_module(cf)
    t0 = time.time()
    v = PlyData.read(str(ply_path))["vertex"].data.copy()
    typ = np.asarray(v["type"]).copy()
    xyz = torch.from_numpy(np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)).cuda()
    opa = 1 / (1 + np.exp(-np.asarray(v["opacity"], dtype=np.float32)))
    occ = xyz[torch.from_numpy(opa > float(os.environ.get("KF_OCC_OPA", 0.1))).cuda()]   
    info = {}
    if do_s1:
        st = np.nonzero(typ == 0)[0]
        Xs = xyz[torch.from_numpy(st).cuda()]
        nvis = torch.zeros(len(st), device="cuda"); nchg = torch.zeros(len(st), device="cuda")
        frames = list(range(0, duration, med_step))

        def cam_change(cam):
            d = Path(input_path) / cam.image_name
            stack = np.stack([_img(d, f, size) for f in frames])
            dev = np.abs(stack[0] - np.median(stack, 0)).mean(2)
            return dev > noise_k * np.median(dev), float(np.median(dev))
        with ThreadPoolExecutor(8) as ex:
            chg = list(ex.map(cam_change, train_cams))
        for cam, (c, _) in zip(train_cams, chg):
            vis, ju, jv, *_ = cf._zbuffer_visible(Xs, cam, occ, size)
            cc = torch.from_numpy(c).cuda()[jv, ju]
            nvis += vis.float(); nchg += (vis & cc).float()
        sw = (nvis >= min_vis) & (nchg >= vote * nvis)
        idx = st[sw.cpu().numpy()]
        typ[idx] = 1
        info["s1"] = int(len(idx)); info["s1_noise_median"] = float(np.median([n for _, n in chg]))
        info["s1_idx"] = idx
    if do_d1:
        dy = np.nonzero(np.asarray(v["type"]) == 1)[0]              
        Xd = xyz[torch.from_numpy(dy).cuda()]
        ok_all = torch.ones(len(dy), dtype=torch.bool, device="cuda"); seen = torch.zeros(len(dy), dtype=torch.bool, device="cuda")
        for cam in input_cams:
            tr = tracks[cam.image_name]
            vis, ju, jv, *_ = cf._zbuffer_visible(Xd, cam, occ, tr["size"])
            pos = torch.from_numpy(tr["pos"]).cuda()[:, jv, ju]       # [T, N, 2]
            val = torch.from_numpy(tr["valid"]).cuda()[:, jv, ju]
            disp = (pos - pos[:1]).norm(dim=-1)
            mx = torch.where(val, disp, torch.zeros_like(disp)).max(0).values
            still = (val.float().mean(0) >= valid_min) & (mx < move_px)
            ok_all &= ~vis | still
            seen |= vis
        sw = seen & ok_all
        idx = dy[sw.cpu().numpy()]
        typ[idx] = 0
        info["d1"] = int(len(idx)); info["d1_idx"] = idx
    v["type"] = typ
    PlyData([PlyElement.describe(v, "vertex")]).write(str(ply_path))
    info["time_s"] = round(time.time() - t0, 1)
    print(f"[kf_relabel] S1 static→dynamic {info.get('s1', '-')}, D1 dynamic→static {info.get('d1', '-')}, "
          f"now static {int((typ == 0).sum())} / dynamic {int((typ == 1).sum())}, {info['time_s']}s", flush=True)
    if out_npz:
        np.savez(out_npz, s1_idx=info.get("s1_idx", np.zeros(0, int)), d1_idx=info.get("d1_idx", np.zeros(0, int)))
    return {k: val for k, val in info.items() if not k.endswith("_idx")}
