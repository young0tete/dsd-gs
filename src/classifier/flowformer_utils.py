import sys
from pathlib import Path

# ── Path setup ─────────────────────────────────────────────────────────────────
# This file lives at  code/src/classifier/flowformer_utils.py
# FlowFormer repo  is at  code/thirdparty/FlowFormer-Official/
# Adding it to sys.path makes `from configs.xxx`, `from core.xxx`, `from utils.xxx`
# resolve against thirdparty/FlowFormer-Official/, exactly as in the original script.
_FLOWFORMER_ROOT = Path(__file__).resolve().parent.parent.parent / "thirdparty" / "FlowFormer-Official"
sys.path.insert(0, str(_FLOWFORMER_ROOT))
sys.path.insert(0, str(_FLOWFORMER_ROOT / "core"))  # for `from utils import ...`
# ───────────────────────────────────────────────────────────────────────────────

from PIL import Image
from glob import glob
import argparse
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from configs.submission import get_cfg
from core.utils.misc import process_cfg
import datasets
from utils import flow_viz
from utils import frame_utils
import cv2
import math
import os.path as osp

from core.FlowFormer import build_flowformer

from utils.utils import InputPadder, forward_interpolate
import itertools

def _quiet(*a, **k):   # messages not shown in the release
    pass


TRAIN_SIZE = [432, 960]
############################################################# hyper param
DIST_THRESHOLD = 0.5    # distance threshold
#############################################################

def compute_grid_indices(image_shape, patch_size=TRAIN_SIZE, min_overlap=20):
  if min_overlap >= TRAIN_SIZE[0] or min_overlap >= TRAIN_SIZE[1]:
    raise ValueError(
        f"Overlap should be less than size of patch (got {min_overlap}"
        f"for patch size {patch_size}).")
  if image_shape[0] == TRAIN_SIZE[0]:
    hs = list(range(0, image_shape[0], TRAIN_SIZE[0]))
  else:
    hs = list(range(0, image_shape[0], TRAIN_SIZE[0] - min_overlap))
  if image_shape[1] == TRAIN_SIZE[1]:
    ws = list(range(0, image_shape[1], TRAIN_SIZE[1]))
  else:
    ws = list(range(0, image_shape[1], TRAIN_SIZE[1] - min_overlap))

  # Make sure the final patch is flush with the image boundary
  hs[-1] = image_shape[0] - patch_size[0]
  ws[-1] = image_shape[1] - patch_size[1]
  return [(h, w) for h in hs for w in ws]

def compute_weight(hws, image_shape, patch_size=TRAIN_SIZE, sigma=1.0, wtype='gaussian'):
    patch_num = len(hws)
    h, w = torch.meshgrid(torch.arange(patch_size[0]), torch.arange(patch_size[1]))
    h, w = h / float(patch_size[0]), w / float(patch_size[1])
    c_h, c_w = 0.5, 0.5 
    h, w = h - c_h, w - c_w
    weights_hw = (h ** 2 + w ** 2) ** 0.5 / sigma
    denorm = 1 / (sigma * math.sqrt(2 * math.pi))
    weights_hw = denorm * torch.exp(-0.5 * (weights_hw) ** 2)

    weights = torch.zeros(1, patch_num, *image_shape)
    for idx, (h, w) in enumerate(hws):
        weights[:, idx, h:h+patch_size[0], w:w+patch_size[1]] = weights_hw
    weights = weights.cuda()
    patch_weights = []
    for idx, (h, w) in enumerate(hws):
        patch_weights.append(weights[:, idx:idx+1, h:h+patch_size[0], w:w+patch_size[1]])

    return patch_weights

def compute_flow(model, image1, image2, weights=None):
    # print(f"computing flow...")

    image_size = image1.shape[1:]

    image1, image2 = image1[None].cuda(), image2[None].cuda()

    hws = compute_grid_indices(image_size)
    if weights is None:     # no tile
        padder = InputPadder(image1.shape)
        image1, image2 = padder.pad(image1, image2)

        flow_pre, _ = model(image1, image2)

        flow_pre = padder.unpad(flow_pre)
        flow = flow_pre[0].permute(1, 2, 0).cpu().numpy()
    else:                   # tile
        flows = 0
        flow_count = 0

        for idx, (h, w) in enumerate(hws):
            image1_tile = image1[:, :, h:h+TRAIN_SIZE[0], w:w+TRAIN_SIZE[1]]
            image2_tile = image2[:, :, h:h+TRAIN_SIZE[0], w:w+TRAIN_SIZE[1]]    
            flow_pre, _ = model(image1_tile, image2_tile)
            padding = (w, image_size[1]-w-TRAIN_SIZE[1], h, image_size[0]-h-TRAIN_SIZE[0], 0, 0)
            flows += F.pad(flow_pre * weights[idx], padding)
            flow_count += F.pad(weights[idx], padding)

        flow_pre = flows / flow_count
        flow = flow_pre[0].permute(1, 2, 0).cpu().numpy()

    return flow

def compute_adaptive_image_size(image_size):
    target_size = TRAIN_SIZE
    scale0 = target_size[0] / image_size[0]
    scale1 = target_size[1] / image_size[1] 

    if scale0 > scale1:
        scale = scale0
    else:
        scale = scale1

    image_size = (int(image_size[1] * scale), int(image_size[0] * scale))

    return image_size

def prepare_image(root_dir, viz_root_dir, fn1, fn2, keep_size):
    # print(f"preparing image...")
    print(f"root dir = {root_dir}, fn = {fn1}")

    image1 = frame_utils.read_gen(osp.join(root_dir, fn1))
    image2 = frame_utils.read_gen(osp.join(root_dir, fn2))
    image1 = np.array(image1).astype(np.uint8)
    image2 = np.array(image2).astype(np.uint8)

    # Convert grayscale to RGB if needed
    if len(image1.shape) == 2:
        image1 = np.stack([image1, image1, image1], axis=-1)
    else:
        image1 = image1[..., :3]

    if len(image2.shape) == 2:
        image2 = np.stack([image2, image2, image2], axis=-1)
    else:
        image2 = image2[..., :3]
    if not keep_size:
        dsize = compute_adaptive_image_size(image1.shape[0:2])
        image1 = cv2.resize(image1, dsize=dsize, interpolation=cv2.INTER_CUBIC)
        image2 = cv2.resize(image2, dsize=dsize, interpolation=cv2.INTER_CUBIC)
    image1 = torch.from_numpy(image1).permute(2, 0, 1).float()
    image2 = torch.from_numpy(image2).permute(2, 0, 1).float()


    filename = osp.splitext(osp.basename(fn1))[0]

    # Create output directory if it doesn't exist
    if not osp.exists(viz_root_dir):
        os.makedirs(viz_root_dir)

    viz_fn = osp.join(viz_root_dir, filename + '.png')

    return image1, image2, viz_fn

def build_model():
    print(f"building  model...")
    cfg = get_cfg()
    model = torch.nn.DataParallel(build_flowformer(cfg))
    model.load_state_dict(torch.load(cfg.model))

    model.cuda()
    model.eval()

    return model


# ── Inference helpers (used by classifier.py) ─────────────────────────────────

_FF_CACHE = {}


def load_flowformer(ckpt_path=None, device="cuda"):
    """
    Load FlowFormer for inference.

    Args:
        ckpt_path: path to checkpoint (.pth). If None, uses the default
                   checkpoints/sintel.pth relative to the thirdparty directory.
        device:    torch device string.

    Returns:
        model (DataParallel-wrapped FlowFormer) in eval mode.
    """
    cfg = get_cfg()
    if ckpt_path is None:
        ckpt_path = str(_FLOWFORMER_ROOT / cfg.model)
    
    if (ckpt_path, str(device)) in _FF_CACHE:
        return _FF_CACHE[(ckpt_path, str(device))]
    model = torch.nn.DataParallel(build_flowformer(cfg))
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.to(device).eval()
    _quiet(f"[flowformer_utils] Loaded FlowFormer from {ckpt_path}")
    _FF_CACHE[(ckpt_path, str(device))] = model
    return model


@torch.no_grad()
def run_flowformer(model, images: torch.Tensor,
                   dist_threshold: float = DIST_THRESHOLD,
                   return_flows: bool = False):
    """
    Run FlowFormer on consecutive view pairs and return per-pixel binary masks.

    Args:
        model:          FlowFormer from load_flowformer
        images:         [B, V, 3, H, W]  float32 in [0, 1]
        dist_threshold: flow magnitude threshold for dynamic/static split
        return_flows:   if True, also return raw flows list [V-1][B] of [H,W,2] numpy

    Returns:
        binary_masks: [B, V, H, W]  float32  (1 = dynamic, 0 = static)
        raw_flows (optional): list of length V-1, each element is list of B [H,W,2] numpy arrays
    """
    B, V, C, H, W = images.shape
    images_255 = images * 255.0  # FlowFormer expects [0, 255]

    pair_masks = []  # length V-1
    pair_flows = []  # length V-1
    for v in range(V - 1):
        batch_masks = []
        batch_flows = []
        for b in range(B):
            img1 = images_255[b, v]       # [3, H, W]
            img2 = images_255[b, v + 1]   # [3, H, W]
            flow = compute_flow(model, img1, img2)          # [H, W, 2] numpy
            flow_dist = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
            binary = (flow_dist > dist_threshold).astype(np.float32)  # [H, W]
            batch_masks.append(torch.from_numpy(binary))
            batch_flows.append(flow)
        pair_masks.append(torch.stack(batch_masks, dim=0))  # [B, H, W]
        pair_flows.append(batch_flows)

    masks = torch.stack(pair_masks, dim=1)          # [B, V-1, H, W]
    masks = torch.cat([masks, masks[:, -1:]], dim=1) # [B, V,   H, W]  last view replicates

    if return_flows:
        return masks, pair_flows
    return masks


def flow_to_color_image(flow: np.ndarray) -> np.ndarray:
    """Convert [H, W, 2] optical flow numpy array to [H, W, 3] uint8 RGB."""
    return flow_viz.flow_to_image(flow)

def visualize_flow(root_dir, viz_root_dir, model, img_pairs, keep_size):
    weights = None
    print(f"Total image pairs to process: {len(img_pairs)}")
    for idx, img_pair in enumerate(img_pairs):
        fn1, fn2 = img_pair
        print(f"[{idx+1}/{len(img_pairs)}] processing {osp.basename(fn1)} -> {osp.basename(fn2)}...")

        image1, image2, viz_fn = prepare_image(root_dir, viz_root_dir, fn1, fn2, keep_size)
        flow = compute_flow(model, image1, image2, weights)

        # Binary classification: static vs dynamic
        # flow shape: (H, W, 2) where [:, :, 0] is x-axis movement, [:, :, 1] is y-axis movement
        flow_dist = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)

        # dynamic (magnitude > Threshold) -> white (255)
        # static (magnitude <= Threshold) -> black (0)
        binary_mask = (flow_dist > DIST_THRESHOLD).astype(np.uint8) * 255

        # Calculate pixel ratios
        total_pixels = binary_mask.size
        white_pixels = (binary_mask == 255).sum()
        black_pixels = (binary_mask == 0).sum()
        white_ratio = white_pixels / total_pixels * 100
        black_ratio = black_pixels / total_pixels * 100

        print(f"  -> Dynamic (white): {white_pixels}/{total_pixels} ({white_ratio:.2f}%)")
        print(f"  -> Static (black): {black_pixels}/{total_pixels} ({black_ratio:.2f}%)")

        cv2.imwrite(viz_fn, binary_mask)

def process_sintel(sintel_dir):
    img_pairs = []
    for scene in os.listdir(sintel_dir):
        dirname = osp.join(sintel_dir, scene)
        image_list = sorted(glob(osp.join(dirname, '*.png')))
        for i in range(len(image_list)-1):
            img_pairs.append((image_list[i], image_list[i+1]))

    return img_pairs

def process_dynerf(data_dir):
    img_pairs = []
    image_list = sorted(glob(osp.join(data_dir, '*.png')),
                       key=lambda x: int(osp.splitext(osp.basename(x))[0]))
    for i in range(len(image_list)-1):
        img_pairs.append((image_list[i], image_list[i+1]))

    return img_pairs

def generate_pairs(dirname, start_idx, end_idx):
    img_pairs = []
    for idx in range(start_idx, end_idx):
        img1 = osp.join(dirname, f'{idx:06}.png')
        img2 = osp.join(dirname, f'{idx+1:06}.png')
        # img1 = f'{idx:06}.png'
        # img2 = f'{idx+1:06}.png'
        img_pairs.append((img1, img2))

    return img_pairs

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--eval_type', default='sintel')
    parser.add_argument('--root_dir', default='.')
    parser.add_argument('--sintel_dir', default='datasets/Sintel/test/clean')
    parser.add_argument('--seq_dir', default='demo_data/mihoyo')
    parser.add_argument('--data_dir', default='data/dynerf/coffee_martini/cam00')
    parser.add_argument('--start_idx', type=int, default=1)     # starting index of the image sequence
    parser.add_argument('--end_idx', type=int, default=1200)    # ending index of the image sequence
    parser.add_argument('--viz_root_dir', default='outputs/flow_viz')
    parser.add_argument('--keep_size', action='store_true')     # keep the image size, or the image will be adaptively resized.

    args = parser.parse_args()

    root_dir = args.root_dir
    viz_root_dir = args.viz_root_dir

    model = build_model()

    if args.eval_type == 'sintel':
        img_pairs = process_sintel(args.sintel_dir)
    elif args.eval_type == 'seq':
        img_pairs = generate_pairs(args.seq_dir, args.start_idx, args.end_idx)
    elif args.eval_type == 'dynerf':
        img_pairs = process_dynerf(args.data_dir)
    with torch.no_grad():
        visualize_flow(root_dir, viz_root_dir, model, img_pairs, args.keep_size)