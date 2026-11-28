import os
""
import importlib.util
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from plyfile import PlyData, PlyElement

_spec = importlib.util.spec_from_file_location("copy_flow", Path(__file__).resolve().parents[1] / "trainer" / "copy_flow.py")
copy_flow = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(copy_flow)


def keyframes(p: int, duration: int):
    return [0] + list(range(p // 2, duration, p))


def simple_cams(cams_dict, names, principal_point=False):
    """init_reloc.load_colmap_txt_cameras dict → objects with the attributes copy_flow uses.
    principal_point=True (Technicolor): also pass the principal-point offset (cxr, cyr); default keeps it centred."""
    out = []
    for n in names:
        c = cams_dict[int(n[3:])]
        W2C = np.eye(4); W2C[:3, :3] = c["R_w2c"]; W2C[:3, 3] = c["T_w2c"]
        out.append(SimpleNamespace(
            image_name=n, image_width=int(c["width"]), image_height=int(c["height"]),
            FoVx=2 * np.arctan(c["width"] / (2 * c["fx"])), FoVy=2 * np.arctan(c["height"] / (2 * c["fy"])),
            world_view_transform=torch.tensor(W2C.T, dtype=torch.float32),
            cxr=(c["cx"] / c["width"] - 0.5) if principal_point else 0.0,
            cyr=(c["cy"] / c["height"] - 0.5) if principal_point else 0.0))
    return out


@torch.no_grad()
def build_kf_copies(init_ply, cams, tracks, frames_kf, duration: int, vel_path=None, vel_half: float = 5.0):
    ply = PlyData.read(str(init_ply))
    v = ply["vertex"].data
    typ = np.asarray(v["type"])
    dyn = np.nonzero(typ == 1)[0]
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
    opa = 1 / (1 + np.exp(-np.asarray(v["opacity"], dtype=np.float32)))
    X0 = torch.from_numpy(xyz[dyn]).cuda()
    all_xyz = torch.from_numpy(xyz[opa > float(os.environ.get("KF_OCC_OPA", 0.1))]).cuda()   
    fr, X, valid = copy_flow.track_positions(X0, cams, tracks, all_xyz)
    D = copy_flow.fill_from_neighbours(X0, X - X0[None], valid)
    if os.environ.get("KF_NO_FLOWPOS", "") not in ("", "0"):   
        D = torch.zeros_like(D); print("[kf_init] KF_NO_FLOWPOS: copies stay at frame-0 positions")
    rows = [v[typ == 0]]
    vel_xyz, vel_v, vel_t = [], [], []
    _single = os.environ.get("KF_SINGLE", "") not in ("", "0")   
    for j, f in enumerate(frames_kf):
        if _single and j > 0:
            continue
        blk = v[dyn].copy()
        Xj = (X0 + copy_flow._interp(fr, D, f)).cpu().numpy()
        blk["x"], blk["y"], blk["z"] = Xj[:, 0], Xj[:, 1], Xj[:, 2]
        blk["type"] = 1 + j
        rows.append(blk)
        if vel_path is not None:
            # flow velocity of copy j at its keyframe (same as copy_flow --copy_flow_vel), stored with the
            # pre-stabilizer position; the dynamic refiner hands it to the nearest stabilized Gaussian of copy j
            lo, hi = max(f - vel_half, fr[0]), min(f + vel_half, fr[-1])
            vj = (copy_flow._interp(fr, D, hi) - copy_flow._interp(fr, D, lo)) / ((hi - lo) / duration)
            vel_xyz.append(Xj); vel_v.append(vj.cpu().numpy()); vel_t.append(np.full(len(Xj), 1 + j))
        ti = int(np.clip(round(f / (fr[1] - fr[0])), 0, len(fr) - 1))
        print(f"[kf_init] keyframe {j} (frame {f}): tracked {valid[ti].float().mean().item():.2f}, "
              f"displacement median {copy_flow._interp(fr, D, f).norm(dim=1).median().item():.4f}")
    if vel_path is not None:
        np.savez(vel_path, xyz=np.concatenate(vel_xyz), vel=np.concatenate(vel_v), type=np.concatenate(vel_t))
        print(f"[kf_init] copy velocities → {vel_path}")
    out = np.concatenate(rows)
    PlyData([PlyElement.describe(out, "vertex")]).write(str(init_ply))
    print(f"[kf_init] {len(frames_kf)} keyframes {frames_kf}: {len(dyn)} dynamic × {len(frames_kf)} copies + "
          f"{int((typ == 0).sum())} static → {init_ply}")


@torch.no_grad()
def compute_kf_masks(input_path, cam_names, frames_kf, duration: int, size, thr: float, gap: int = 10, dilate: int = 3,
                     path_fn=None):
    from flowformer_utils import load_flowformer, compute_flow
    t0 = time.time()
    model = load_flowformer()
    H, W = size

    def load(cam, f):
        p = Path(path_fn(cam, f)) if path_fn is not None else Path(input_path) / cam / f"{f}.png"
        img = Image.open(p).convert("RGB").resize((W, H), Image.BILINEAR)
        return torch.from_numpy(np.asarray(img, dtype=np.float32)).permute(2, 0, 1)

    masks = {}
    k = 2 * dilate + 1
    for cam in cam_names:
        masks[cam] = {}
        for f in frames_kf[1:]:
            a = load(cam, f)
            m = np.zeros((H, W), bool)
            for g in (f + gap, f - gap):
                if 0 <= g < duration:
                    fl = compute_flow(model, a, load(cam, g))
                    m |= np.sqrt((fl ** 2).sum(-1)) > thr
            mt = torch.from_numpy(m)[None, None].float()
            m = torch.nn.functional.max_pool2d(mt, k, 1, dilate)[0, 0].numpy() > 0
            masks[cam][f] = m
    ratio = np.mean([m.mean() for d in masks.values() for m in d.values()])
    print(f"[kf_init] static-exclusion masks: {len(cam_names)} cams × {len(frames_kf) - 1} keyframes, "
          f"mean moving-pixel ratio {ratio:.3f}, {time.time() - t0:.1f}s")
    return masks
