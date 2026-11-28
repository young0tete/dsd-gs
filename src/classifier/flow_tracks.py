""
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def _load(cam_dir: Path, frame: int, size, path_fn=None):
    if path_fn is not None:                       # e.g. Technicolor flat files: path_fn(cam_name, local_frame)
        p = Path(path_fn(cam_dir.name, frame))
    else:
        p = cam_dir / f"{frame}.png"
        if not p.exists():
            p = cam_dir / f"{frame}.jpg"
    img = Image.open(p).convert("RGB").resize((size[1], size[0]), Image.BILINEAR)
    return torch.from_numpy(np.asarray(img, dtype=np.float32)).permute(2, 0, 1)   # [3, H, W] in [0, 255]


def _sample(field: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """field [H, W, 2], pos [H, W, 2] (x, y pixel) → bilinear field(pos) [H, W, 2]."""
    H, W = field.shape[:2]
    g = torch.stack([pos[..., 0] / (W - 1) * 2 - 1, pos[..., 1] / (H - 1) * 2 - 1], -1)[None]
    return F.grid_sample(field.permute(2, 0, 1)[None], g, mode="bilinear", align_corners=True)[0].permute(1, 2, 0)


@torch.no_grad()
def compute_tracks(input_path, cam_names, duration: int, step: int = 5, size=(507, 676), ff_model=None, path_fn=None):
    from flowformer_utils import load_flowformer, compute_flow
    t0 = time.time()
    model = ff_model or load_flowformer()
    H, W = size
    frames = list(range(0, duration, step))
    ys, xs = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    out = {}
    for cam in cam_names:
        cam_dir = Path(input_path) / cam
        pos = torch.zeros((len(frames), H, W, 2), device="cuda")
        valid = torch.zeros((len(frames), H, W), dtype=torch.bool, device="cuda")
        pos[0] = torch.stack([xs, ys], -1).cuda()
        valid[0] = True
        
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(8) as _ex:
            _imgs = list(_ex.map(lambda f: _load(cam_dir, f, size, path_fn), frames))
        prev = _imgs[0]
        for i in range(1, len(frames)):
            cur = _imgs[i]
            fw = torch.from_numpy(compute_flow(model, prev, cur)).cuda()    # [H, W, 2]
            bw = torch.from_numpy(compute_flow(model, cur, prev)).cuda()
            p = pos[i - 1]
            d = _sample(fw, p)
            q = p + d
            inb = (q[..., 0] >= 0) & (q[..., 0] <= W - 1) & (q[..., 1] >= 0) & (q[..., 1] <= H - 1)
            qc = torch.minimum(q.clamp(min=0), torch.tensor([W - 1.0, H - 1.0], device="cuda"))
            err = (d + _sample(bw, qc)).norm(dim=-1)
            pos[i] = q
            valid[i] = valid[i - 1] & inb & (err < 1.0 + 0.05 * d.norm(dim=-1))
            prev = cur
        out[cam] = {"frames": frames, "pos": pos.cpu().numpy(), "valid": valid.cpu().numpy(), "size": (H, W)}
        alive = valid.float().mean(dim=(1, 2)).cpu().numpy()
        print(f"[flow_tracks] {cam}: {len(frames)} frames (step {step}), valid fraction at frame "
              f"{frames[len(frames) // 2]} = {alive[len(frames) // 2]:.2f}, at frame {frames[-1]} = {alive[-1]:.2f}")
    print(f"[flow_tracks] done in {time.time() - t0:.1f}s")
    return out
