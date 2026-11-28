"""
Convert DyNeRF dataset to .torch chunk format compatible with depthsplat.

Usage:
    python -m src.scripts.convert_dynerf \
        --input_dir data/dynerf/coffee_martini \
        --output_dir data/dynerf_converted \
        --frame_idx 0 \
        --stage test

Input structure (DyNeRF / LLFF):
    coffee_martini/
        cam00/0.png, 1.png, ...
        cam01/0.png, 1.png, ...
        ...
        poses_bounds.npy  [N_cameras, 17]

Output structure (RE10K-compatible):
    output_dir/
        test/
            000000.torch
            index.json
"""

import argparse
import json
import sys
from io import BytesIO
from pathlib import Path
from typing import TypedDict

import numpy as np
import torch
from jaxtyping import Float, UInt8
from PIL import Image
from torch import Tensor
from tqdm import tqdm


class Example(TypedDict):
    key: str
    cameras: Float[Tensor, "camera 18"]
    images: list[UInt8[Tensor, "..."]]


def convert_llff_to_re10k_cameras(
    poses_bounds: np.ndarray,
) -> Float[Tensor, "camera 18"]:
    """Convert LLFF poses_bounds to RE10K 18-dim camera format.

    LLFF poses_bounds format:
        - [:, :15] -> 3x5 matrix [R|t|hwf] in [down, right, backwards] convention
        - [:, 15:17] -> [near, far]

    RE10K 18-dim camera format:
        - [0:4]: fx, fy, cx, cy (normalized intrinsics)
        - [4:6]: distortion coefficients (set to 0)
        - [6:18]: W2C 3x4 matrix (row-major flattened)
    """
    N = poses_bounds.shape[0]
    cameras = torch.zeros(N, 18, dtype=torch.float32)

    poses = poses_bounds[:, :15].reshape(N, 3, 5)

    for i in range(N):
        pose = poses[i]  # [3, 5]
        c2w_llff = pose[:, :4]  # [3, 4] in LLFF [down, right, backwards]
        H, W, focal = pose[:, 4]

        # Convert LLFF [down, right, backwards] to OpenCV [right, down, forward]
        c2w = np.zeros((3, 4), dtype=np.float64)
        c2w[:, 0] = c2w_llff[:, 1]   # right
        c2w[:, 1] = c2w_llff[:, 0]   # down
        c2w[:, 2] = -c2w_llff[:, 2]  # forward = -backwards
        c2w[:, 3] = c2w_llff[:, 3]   # translation

        # C2W -> W2C: [R^T | -R^T @ t]
        R = c2w[:, :3]
        t = c2w[:, 3]
        w2c = np.concatenate([R.T, (-R.T @ t).reshape(3, 1)], axis=1)

        # Normalized intrinsics
        cameras[i, 0] = focal / W   # fx
        cameras[i, 1] = focal / H   # fy
        cameras[i, 2] = 0.5         # cx
        cameras[i, 3] = 0.5         # cy
        # [4:6] = 0 (no distortion)
        cameras[i, 6:18] = torch.from_numpy(w2c.flatten().astype(np.float32))

    return cameras


def encode_image_as_jpeg(image_path: Path, quality: int = 95) -> UInt8[Tensor, " length"]:
    """Load an image and encode as JPEG bytes."""
    img = Image.open(image_path)
    buffer = BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    jpeg_bytes = buffer.getvalue()
    return torch.from_numpy(np.frombuffer(jpeg_bytes, dtype=np.uint8).copy())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert DyNeRF to .torch format")
    parser.add_argument(
        "--input_dir", type=str, required=True,
        help="DyNeRF scene directory (e.g., data/dynerf/coffee_martini)",
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Output directory for .torch files",
    )
    parser.add_argument(
        "--frame_idx", type=int, default=0,
        help="Frame index to use from each camera (default: 0)",
    )
    parser.add_argument(
        "--stage", type=str, default="test", choices=["train", "test"],
        help="Dataset stage (default: test)",
    )
    parser.add_argument(
        "--jpeg_quality", type=int, default=95,
        help="JPEG encoding quality (default: 95)",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    scene_name = input_dir.name

    print(f"Scene: {scene_name}")
    print(f"Frame index: {args.frame_idx}")

    # Find camera directories (sorted)
    cam_dirs = sorted(
        [d for d in input_dir.iterdir() if d.is_dir() and d.name.startswith("cam")]
    )
    print(f"Found {len(cam_dirs)} cameras: {[d.name for d in cam_dirs]}")

    # Load poses_bounds.npy
    poses_bounds_path = input_dir / "poses_bounds.npy"
    poses_bounds = np.load(poses_bounds_path)
    print(f"poses_bounds.npy shape: {poses_bounds.shape}")

    if len(cam_dirs) != poses_bounds.shape[0]:
        print(
            f"ERROR: camera count ({len(cam_dirs)}) != "
            f"poses_bounds rows ({poses_bounds.shape[0]})",
            file=sys.stderr,
        )
        sys.exit(1)

    # Convert camera parameters
    cameras = convert_llff_to_re10k_cameras(poses_bounds)

    # Load frame from each camera and encode as JPEG
    images = []
    for cam_dir in tqdm(cam_dirs, desc="Encoding images"):
        image_path = cam_dir / f"{args.frame_idx}.png"
        if not image_path.exists():
            image_path = cam_dir / f"{args.frame_idx}.jpg"
        if not image_path.exists():
            print(f"ERROR: image not found for {cam_dir.name}", file=sys.stderr)
            sys.exit(1)
        images.append(encode_image_as_jpeg(image_path, quality=args.jpeg_quality))

    # Build example
    example: Example = {
        "key": scene_name,
        "cameras": cameras,
        "images": images,
    }

    # Save chunk
    stage_dir = output_dir / args.stage
    stage_dir.mkdir(parents=True, exist_ok=True)

    chunk_path = stage_dir / "000000.torch"
    torch.save([example], chunk_path)
    print(f"Saved chunk: {chunk_path}")

    # Generate index.json
    index = {scene_name: "000000.torch"}
    index_path = stage_dir / "index.json"
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)
    print(f"Saved index: {index_path}")

    # Summary
    print(f"\nDone!")
    print(f"  Cameras: {cameras.shape}")
    print(f"  Images: {len(images)}")
    print(f"  Chunk size: {chunk_path.stat().st_size / 1e6:.2f} MB")
