""
import copy
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

_PROPS = ("get_xyz", "get_features", "get_features_dc", "get_features_rest", "get_scaling", "get_rotation")


def _stem(name):
    return os.path.splitext(name)[0]          # DyNeRF COLMAP image names carry ".png"


def build_cameras(train_cams, frames_kf, input_path, test_cam=None, img_tmpl=None, img_offset=0):
    """frame-0 train cameras → list of (camera, keyframe index j). Keyframe cameras reuse the pose, new image.
    The frame-0 list is kept as the stabilizer has it; the test camera is never added at other keyframes."""
    out = [(c, 0) for c in train_cams]
    for j, f in enumerate(frames_kf):
        if j == 0:
            continue
        for c in train_cams:
            if test_cam is not None and _stem(c.image_name) == test_cam:
                continue
            k = copy.copy(c)
            if img_tmpl is not None:          # Technicolor: flat files, e.g. "<dir>/Painter_undist_{frame:05d}_{cam}.png"
                p = img_tmpl.format(frame=img_offset + f, cam=_stem(c.image_name)[3:])
            else:
                p = f"{input_path}/colmap_{f}/images/{_stem(c.image_name)}.png"
            img = Image.open(p).convert("RGB").resize((c.image_width, c.image_height), Image.BILINEAR)
            k.original_image = (torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
                                .permute(2, 0, 1).to(c.original_image.device))
            k.kf_frame = f
            out.append((k, j))
    for c, _ in out[:len(train_cams)]:
        c.kf_frame = 0
    return out


def install(gaussians):
    """Patch the model class so that rendering honours gaussians._kf_vis (opacity mask) and
    gaussians._kf_detach_static (static rows detached)."""
    GM = type(gaussians)
    if getattr(GM, "_kf_patched", False):
        return
    orig = {n: getattr(GM, n) for n in _PROPS + ("get_opacity",)}

    def make(name):
        def f(self):
            val = orig[name].fget(self)
            m = getattr(self, "_kf_static_rows", None)
            if getattr(self, "_kf_detach_static", False) and m is not None:
                shape = (-1,) + (1,) * (val.dim() - 1)
                s = m.view(shape).to(val.dtype)
                val = val.detach() * s + val * (1 - s)
            if name == "get_opacity":
                vis = getattr(self, "_kf_vis", None)
                if vis is not None:
                    val = val * vis[:, None].to(val.dtype)
            return val
        return property(f)

    for n in orig:
        setattr(GM, n, make(n))
    GM._kf_patched = True


def set_view(gaussians, j):
    t = gaussians._type.long()
    gaussians._kf_static_rows = (t == 0)
    gaussians._kf_vis = (t == 0) | (t == 1 + j)


def clear(gaussians):
    gaussians._kf_vis = None
    gaussians._kf_detach_static = False


def load_mask(masks, cam, size):
    m = masks.get(_stem(cam.image_name), {}).get(cam.kf_frame)
    if m is None:
        return None
    mt = torch.from_numpy(m)[None, None].float().cuda()
    return F.interpolate(mt, size=size, mode="nearest")[0]          # [1, H, W]


def add_stats(gaussians, vs_list, vis, static_only_first=True):
    """Densification stats from one or two renders: static rows from the first, others from the sum."""
    g = vs_list[0].grad[:, :2].clone()
    if len(vs_list) > 1 and vs_list[1].grad is not None:
        dyn = ~gaussians._kf_static_rows
        g[dyn] += vs_list[1].grad[dyn, :2]
    gaussians.xyz_gradient_accum[vis] += torch.norm(g[vis], dim=-1, keepdim=True)
    gaussians.denom[vis] += 1
