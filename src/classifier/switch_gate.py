""
import time
import numpy as np
from PIL import Image


def moving_maps(img_fn, cam_ids, duration: int, step: int = 10, thr: float = 0.1, size=None):
    ""
    out = {}
    rd = lambda p: Image.open(p).convert("RGB") if size is None else Image.open(p).convert("RGB").resize(size, Image.BILINEAR)
    for ci in cam_ids:
        g = np.stack([np.asarray(rd(img_fn(ci, f)), np.float32) / 255 for f in range(0, duration, step)])
        out[ci] = (np.abs(g - np.median(g, 0)).max(3) > thr).mean(0)
    return out


def photo_gate(xyz, cams: dict, maps: dict, frac: float = 0.2):
    ""
    keep = np.zeros(len(xyz), bool)
    for ci, m in maps.items():
        c = cams[ci]; sy, sx = m.shape[0] / c["height"], m.shape[1] / c["width"]     
        pc = xyz @ np.asarray(c["R_w2c"]).T + np.asarray(c["T_w2c"]); z = pc[:, 2]
        u = ((c["fx"] * pc[:, 0] / z + c["cx"]) * sx).astype(int); v = ((c["fy"] * pc[:, 1] / z + c["cy"]) * sy).astype(int)
        ok = (z > 0.05) & (u >= 0) & (u < m.shape[1]) & (v >= 0) & (v < m.shape[0])
        keep[ok] |= m[v[ok], u[ok]] > frac
    return keep


def technicolor_gate_fn(input_path, img_tmpl, img_offset, duration, cam_ids, step=10, thr=0.1, frac=0.2):
    ""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("convert_technicolor", Path(__file__).resolve().parent / "convert_technicolor.py")
    ct = importlib.util.module_from_spec(spec); spec.loader.exec_module(ct)
    cams = ct.load_technicolor_cameras(Path(input_path))
    img_fn = lambda ci, f: img_tmpl.format(frame=img_offset + f, cam=f"{ci:02d}")

    def fn(xyz):
        t0 = time.time()
        maps = moving_maps(img_fn, cam_ids, duration, step, thr)
        keep = photo_gate(np.asarray(xyz, np.float64), cams, maps, frac)
        print(f"[switch_gate] photo: cams {cam_ids}, kept {int(keep.sum())} / {len(keep)} candidates, {time.time() - t0:.1f}s", flush=True)
        return keep
    return fn


def dynerf_gate_fn(input_path, duration, cam_ids, tidx=0, step=10, thr=0.1, frac=0.2, down=4):
    ""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("init_reloc_g", Path(__file__).resolve().parent / "init_reloc.py")
    ir = importlib.util.module_from_spec(spec); spec.loader.exec_module(ir)
    cams = ir.load_colmap_txt_cameras(Path(input_path) / f"colmap_{tidx}" / "sparse" / "0")
    cam_ids = [c for c in cam_ids if c in cams and (Path(input_path) / f"cam{c:02d}").is_dir()]
    img_fn = lambda ci, f: str(Path(input_path) / f"cam{ci:02d}" / f"{f}.png")

    def fn(xyz):
        t0 = time.time()
        c0 = cams[cam_ids[0]]
        maps = moving_maps(img_fn, cam_ids, duration, step, thr, size=(int(c0["width"]) // down, int(c0["height"]) // down))
        keep = photo_gate(np.asarray(xyz, np.float64), cams, maps, frac)
        print(f"[switch_gate] photo (DyNeRF): cams {cam_ids}, kept {int(keep.sum())} / {len(keep)} candidates, {time.time() - t0:.1f}s", flush=True)
        return keep
    return fn
