#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import sys
from PIL import Image
from typing import NamedTuple
from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat, \
    read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary, read_points3D_text
from utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
import numpy as np
import json
from pathlib import Path
from plyfile import PlyData, PlyElement
from utils.sh_utils import SH2RGB
from scene.gaussian_model import BasicPointCloud

class CameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    depth_params: dict
    image_path: str
    image_name: str
    depth_path: str
    width: int
    height: int
    is_test: bool
    cxr: float = 0.0   # principal point offset (cu / width - 0.5); 0 = centred (all readers except Technicolor)
    cyr: float = 0.0   # (cv / height - 0.5)

class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: str
    is_nerf_synthetic: bool

def getNerfppNorm(cam_info):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []

    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1

    translate = -center

    return {"translate": translate, "radius": radius}

def readColmapCameras(cam_extrinsics, cam_intrinsics, depths_params, images_folder, depths_folder, test_cam_names_list):
    cam_infos = []
    for idx, key in enumerate(cam_extrinsics):
        sys.stdout.write('\r')
        # the exact output you're looking for:
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        sys.stdout.flush()

        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width

        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        if intr.model=="SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"

        n_remove = len(extr.name.split('.')[-1]) + 1
        depth_params = None
        if depths_params is not None:
            try:
                depth_params = depths_params[extr.name[:-n_remove]]
            except:
                print("\n", key, "not found in depths_params")

        image_path = os.path.join(images_folder, extr.name)
        image_name = extr.name
        depth_path = os.path.join(depths_folder, f"{extr.name[:-n_remove]}.png") if depths_folder != "" else ""

        cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, depth_params=depth_params,
                              image_path=image_path, image_name=image_name, depth_path=depth_path,
                              width=width, height=height, is_test=image_name in test_cam_names_list)
        cam_infos.append(cam_info)

    sys.stdout.write('\n')
    return cam_infos

def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
    normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    return BasicPointCloud(points=positions, colors=colors, normals=normals)

def storePly(path, xyz, rgb):
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    
    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)

def readColmapSceneInfo(path, images, depths, eval, train_test_exp, llffhold=8):
    try:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.bin")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.bin")
        cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
    except:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.txt")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.txt")
        cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

    depth_params_file = os.path.join(path, "sparse/0", "depth_params.json")
    ## if depth_params_file isnt there AND depths file is here -> throw error
    depths_params = None
    if depths != "":
        try:
            with open(depth_params_file, "r") as f:
                depths_params = json.load(f)
            all_scales = np.array([depths_params[key]["scale"] for key in depths_params])
            if (all_scales > 0).sum():
                med_scale = np.median(all_scales[all_scales > 0])
            else:
                med_scale = 0
            for key in depths_params:
                depths_params[key]["med_scale"] = med_scale

        except FileNotFoundError:
            print(f"Error: depth_params.json file not found at path '{depth_params_file}'.")
            sys.exit(1)
        except Exception as e:
            print(f"An unexpected error occurred when trying to open depth_params.json file: {e}")
            sys.exit(1)

    if eval:
        test_txt_path = os.path.join(path, "sparse/0", "test.txt")
        if os.path.exists(test_txt_path):
            with open(test_txt_path, 'r') as file:
                test_cam_names_list = [line.strip() for line in file]
        else:
            if "360" in path:
                llffhold = 8
            if llffhold:
                print("------------LLFF HOLD-------------")
                cam_names = [cam_extrinsics[cam_id].name for cam_id in cam_extrinsics]
                cam_names = sorted(cam_names)
                test_cam_names_list = [name for idx, name in enumerate(cam_names) if idx % llffhold == 0]
            else:
                test_cam_names_list = []
    else:
        test_cam_names_list = []

    reading_dir = "images" if images == None else images
    cam_infos_unsorted = readColmapCameras(
        cam_extrinsics=cam_extrinsics, cam_intrinsics=cam_intrinsics, depths_params=depths_params,
        images_folder=os.path.join(path, reading_dir), 
        depths_folder=os.path.join(path, depths) if depths != "" else "", test_cam_names_list=test_cam_names_list)
    cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : x.image_name)

    train_cam_infos = [c for c in cam_infos if train_test_exp or not c.is_test]
    test_cam_infos = [c for c in cam_infos if c.is_test]

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "sparse/0/points3D.ply")
    bin_path = os.path.join(path, "sparse/0/points3D.bin")
    txt_path = os.path.join(path, "sparse/0/points3D.txt")
    if not os.path.exists(ply_path):
        print("Converting point3d.bin to .ply, will happen only the first time you open the scene.")
        try:
            xyz, rgb, _ = read_points3D_binary(bin_path)
        except:
            xyz, rgb, _ = read_points3D_text(txt_path)
        storePly(ply_path, xyz, rgb)
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path,
                           is_nerf_synthetic=False)
    return scene_info

def readCamerasFromTransforms(path, transformsfile, depths_folder, white_background, is_test, extension=".png"):
    cam_infos = []

    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)
        fovx = contents["camera_angle_x"]

        frames = contents["frames"]
        for idx, frame in enumerate(frames):
            cam_name = os.path.join(path, frame["file_path"] + extension)

            # NeRF 'transform_matrix' is a camera-to-world transform
            c2w = np.array(frame["transform_matrix"])
            # change from OpenGL/Blender camera axes (Y up, Z back) to COLMAP (Y down, Z forward)
            c2w[:3, 1:3] *= -1

            # get the world-to-camera transform and set R, T
            w2c = np.linalg.inv(c2w)
            R = np.transpose(w2c[:3,:3])  # R is stored transposed due to 'glm' in CUDA code
            T = w2c[:3, 3]

            image_path = os.path.join(path, cam_name)
            image_name = Path(cam_name).stem
            image = Image.open(image_path)

            im_data = np.array(image.convert("RGBA"))

            bg = np.array([1,1,1]) if white_background else np.array([0, 0, 0])

            norm_data = im_data / 255.0
            arr = norm_data[:,:,:3] * norm_data[:, :, 3:4] + bg * (1 - norm_data[:, :, 3:4])
            image = Image.fromarray(np.array(arr*255.0, dtype=np.byte), "RGB")

            fovy = focal2fov(fov2focal(fovx, image.size[0]), image.size[1])
            FovY = fovy 
            FovX = fovx

            depth_path = os.path.join(depths_folder, f"{image_name}.png") if depths_folder != "" else ""

            cam_infos.append(CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX,
                            image_path=image_path, image_name=image_name,
                            width=image.size[0], height=image.size[1], depth_path=depth_path, depth_params=None, is_test=is_test))
            
    return cam_infos

def readNerfSyntheticInfo(path, white_background, depths, eval, extension=".png"):

    depths_folder=os.path.join(path, depths) if depths != "" else ""
    print("Reading Training Transforms")
    train_cam_infos = readCamerasFromTransforms(path, "transforms_train.json", depths_folder, white_background, False, extension)
    print("Reading Test Transforms")
    test_cam_infos = readCamerasFromTransforms(path, "transforms_test.json", depths_folder, white_background, True, extension)
    
    if not eval:
        train_cam_infos.extend(test_cam_infos)
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "points3d.ply")
    if not os.path.exists(ply_path):
        # Since this data set has no colmap data, we start with random points
        num_pts = 100_000
        print(f"Generating random point cloud ({num_pts})...")
        
        # We create random points inside the bounds of the synthetic Blender scenes
        xyz = np.random.random((num_pts, 3)) * 2.6 - 1.3
        shs = np.random.random((num_pts, 3)) / 255.0
        pcd = BasicPointCloud(points=xyz, colors=SH2RGB(shs), normals=np.zeros((num_pts, 3)))

        storePly(ply_path, xyz, SH2RGB(shs) * 255)
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path,
                           is_nerf_synthetic=True)
    return scene_info

def readHyperNerfSceneInfo(path, eval=False):
    """Load a HyperNeRF/Nerfies scene (dataset.json + camera/*.json + rgb/1x/)."""
    with open(os.path.join(path, "dataset.json")) as f:
        dataset = json.load(f)

    train_ids = dataset["train_ids"]
    val_ids   = dataset.get("val_ids", [])

    def _load_cam_info(uid, fid, is_test):
        with open(os.path.join(path, "camera", f"{fid}.json")) as f:
            cam = json.load(f)
        R_w2c = np.array(cam["orientation"], dtype=np.float64)
        pos   = np.array(cam["position"],    dtype=np.float64)
        R = R_w2c.T                    # C2W rotation (getWorld2View2 transposes back)
        T = -(R_w2c @ pos)             # W2C translation
        img_W, img_H = cam["image_size"]
        focal = cam["focal_length"]
        pa    = cam["pixel_aspect_ratio"]
        FovX  = focal2fov(focal,      img_W)
        FovY  = focal2fov(focal * pa, img_H)
        # principal point (opt-in, HYPERNERF_FIX_PP=1): this stage used to ignore it while DepthSplat init
        # and the STG dynamic stage use it (3dprinter cy 719/1920, chicken cx 696/1072 are far off centre).
        _pp = os.environ.get("HYPERNERF_FIX_PP") == "1"
        cx, cy = cam["principal_point"]
        return CameraInfo(
            uid=uid, R=R, T=T, FovY=FovY, FovX=FovX,
            cxr=(cx / img_W - 0.5) if _pp else 0.0, cyr=(cy / img_H - 0.5) if _pp else 0.0,
            depth_params=None,
            image_path=os.path.join(path, "rgb", "2x", f"{fid}.png"),
            image_name=fid,
            depth_path="", width=img_W // 2, height=img_H // 2,
            is_test=is_test,
        )

    train_cams = [_load_cam_info(i,   fid, False) for i, fid in enumerate(train_ids)]
    test_cams  = [_load_cam_info(i + len(train_ids), fid, True)
                  for i, fid in enumerate(val_ids)]

    nerf_normalization = getNerfppNorm(train_cams + test_cams)

    ply_path = os.path.join(path, "points3D_downsample2.ply")
    pcd = fetchPly(ply_path) if os.path.exists(ply_path) else None

    return SceneInfo(
        point_cloud=pcd,
        train_cameras=train_cams,
        test_cameras=test_cams,
        nerf_normalization=nerf_normalization,
        ply_path=ply_path,
        is_nerf_synthetic=False,
    )


def readTechnicolorSceneInfo(path, images, eval=False):
    """Load a Technicolor scene (cameras_parameters.txt + flat <scene>_undist_*.png).

    No COLMAP data involved: intrinsics/extrinsics come straight from the
    dataset's own calibration file (already in COLMAP world-to-camera
    convention), and images are already undistorted. This reader is only used
    by the 3DGS "stabilizer" stage, which trains on a single reference frame
    per camera (the dynamic, multi-frame STG stage has its own equivalent
    reader in thirdparty/SpacetimeGaussians).

    `images` carries the scene's absolute reference-frame number as a string
    (repurposed field; see optimization_technicolor.py which sets
    gaussians["images"] = str(frame_offset)).
    """
    scene_name = os.path.basename(os.path.normpath(path))
    abs_frame  = int(images)
    TEST_CAM_IDX = 10  # Technicolor convention: cam10 held out (see script/pre_technicolor.py)

    with open(os.path.join(path, "cameras_parameters.txt")) as f:
        lines = [ln for ln in f.read().splitlines() if ln.strip()]

    cam_infos = []
    for cam_idx, line in enumerate(lines[1:]):  # skip header comment
        vals = [float(v) for v in line.split()]
        f_, cu, cv = vals[0], vals[1], vals[2]
        qvec = np.array(vals[5:9])   # qw, qx, qy, qz — world-to-camera
        tvec = np.array(vals[9:12])  # world-to-camera translation

        width, height = 2048, 1088
        R = np.transpose(qvec2rotmat(qvec))
        T = tvec
        FovY = focal2fov(f_, height)
        FovX = focal2fov(f_, width)

        image_name = f"cam{cam_idx:02d}"
        image_path = os.path.join(path, f"{scene_name}_undist_{abs_frame:05d}_{cam_idx:02d}.png")

        cam_infos.append(CameraInfo(
            uid=cam_idx, R=R, T=T, FovY=FovY, FovX=FovX, depth_params=None,
            image_path=image_path, image_name=image_name, depth_path="",
            width=width, height=height,
            is_test=(eval and cam_idx == TEST_CAM_IDX),
            # Technicolor principal points are off-centre by up to ~40px at full res. Ignoring them
            # (the original behaviour) misaligns the views against each other in the stabilizer;
            # the STG dynamic stage already uses them (same cxr/cyr convention).
            cxr=cu / width - 0.5, cyr=cv / height - 0.5,
        ))

    cam_infos = sorted(cam_infos, key=lambda c: c.image_name)
    train_cam_infos = [c for c in cam_infos if not c.is_test]
    test_cam_infos  = [c for c in cam_infos if c.is_test]

    nerf_normalization = getNerfppNorm(train_cam_infos)
    # Scene extent override (set by optimization_technicolor.py, --scene_extent init_depth). The 4x4 rig
    # spans ~0.2 m while the scene is ~5 m away, so the camera-spread radius (~0.16) makes the position lr,
    # percent_dense and the world-size prune far too small and the stabilizer cannot fit (train PSNR ~16).
    _ext = os.environ.get("TECHNICOLOR_EXTENT")
    if _ext:
        print(f"[technicolor] extent override {nerf_normalization['radius']:.4f} -> {float(_ext)}")
        nerf_normalization["radius"] = float(_ext)

    # No COLMAP point cloud is available (DepthSplat provides the actual init
    # via init_ply_path); cache a small random point cloud once, same fallback
    # readNerfSyntheticInfo uses for COLMAP-less (Blender) scenes.
    ply_path = os.path.join(path, "_technicolor_init_points.ply")
    if not os.path.exists(ply_path):
        num_pts = 10_000
        xyz = np.random.random((num_pts, 3)) * 2.0 - 1.0
        shs = np.random.random((num_pts, 3)) / 255.0
        storePly(ply_path, xyz, SH2RGB(shs) * 255)
    try:
        pcd = fetchPly(ply_path)
    except Exception:
        pcd = None

    return SceneInfo(point_cloud=pcd,
                      train_cameras=train_cam_infos,
                      test_cameras=test_cam_infos,
                      nerf_normalization=nerf_normalization,
                      ply_path=ply_path,
                      is_nerf_synthetic=False)


sceneLoadTypeCallbacks = {
    "Colmap":      readColmapSceneInfo,
    "Blender":     readNerfSyntheticInfo,
    "HyperNeRF":   readHyperNerfSceneInfo,
    "Technicolor": readTechnicolorSceneInfo,
}