"""COLMAP reconstruction of one frame with the camera poses provided by the dataset.

The test camera is excluded (cam10 on Technicolor, cam00 on Neural 3D).
Steps: SIFT extraction, exhaustive matching, triangulation with the fixed provided poses (sparse),
and, in dense mode, undistortion, patch-match stereo and stereo fusion.

Outputs in <out_dir>:
    sparse.ply          sparse points (both modes), used for Emergent-Content Seeding at keyframes
    dense/fused.ply     dense points (dense mode only), used to initialize the first frame
    timing.json         time of each step

Usage:
    python tools/colmap_known_poses.py <scene_dir> <frame> <out_dir> [dense|sparse]

<frame> is the frame index of the image files. On Technicolor it includes the frame offset of the scene
(e.g. frame_offset + 15 for the keyframe at 15). Requires pycolmap built with CUDA for patch-match stereo.
"""
import sys, json, time, os
from pathlib import Path
import numpy as np
import pycolmap
pycolmap.logging.minloglevel = 2   # COLMAP messages: errors only

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "classifier"))
from convert_technicolor import load_technicolor_cameras
from init_reloc import load_colmap_txt_cameras

scene_dir, ff, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
mode = sys.argv[4] if len(sys.argv) > 4 else "dense"
scene = scene_dir.name
if (out / "timing.json").exists():
    print(f"[colmap] {scene} frame {ff}: already done", flush=True); sys.exit(0)

# Neural 3D scenes are prepared by Spacetime Gaussians (colmap_<frame>/images, colmap_0/sparse/0 with the provided poses).
# Technicolor scenes hold <scene>_undist_<frame>_<cam>.png and cameras_parameters.txt.
N3D = (scene_dir / "colmap_0" / "sparse" / "0").exists()
if N3D:
    cams = load_colmap_txt_cameras(scene_dir / "colmap_0" / "sparse" / "0"); test_cam = 0   # fixed rig, same poses for all frames
else:
    cams = load_technicolor_cameras(scene_dir); test_cam = 10
ids = [i for i in sorted(cams) if i != test_cam]
img_dir = out / "images"; img_dir.mkdir(parents=True, exist_ok=True)
for i in ids:
    src = scene_dir / f"colmap_{ff}" / "images" / f"cam{i:02d}.png" if N3D else scene_dir / f"{scene}_undist_{ff:05d}_{i:02d}.png"
    dst = img_dir / f"cam{i:02d}.png"
    if not dst.exists():
        os.symlink(src.resolve(), dst)
names = [f"cam{i:02d}.png" for i in ids]
db = out / "database.db"; T = {}; t0 = time.time()

t = time.time()
pycolmap.extract_features(db, img_dir, image_names=names, camera_mode=pycolmap.CameraMode.PER_IMAGE,
                          reader_options=pycolmap.ImageReaderOptions(camera_model="PINHOLE"))
T["feature_extraction_s"] = time.time() - t
t = time.time(); pycolmap.match_exhaustive(db); T["matching_s"] = time.time() - t

# Reconstruction with the provided intrinsics and poses (image and camera ids from the database), then triangulation.
t = time.time()
dbh = pycolmap.Database.open(str(db))
rec = pycolmap.Reconstruction()
for im in dbh.read_all_images():
    i = int(Path(im.name).stem[3:]); c = cams[i]
    cam = dbh.read_camera(im.camera_id); cam.model = pycolmap.CameraModelId.PINHOLE
    cam.width, cam.height = c["width"], c["height"]; cam.params = [c["fx"], c["fy"], c["cx"], c["cy"]]
    dbh.update_camera(cam); rec.add_camera_with_trivial_rig(cam)
    img = pycolmap.Image(name=im.name, camera_id=im.camera_id, image_id=im.image_id)
    pose = pycolmap.Rigid3d(rotation=pycolmap.Rotation3d(np.asarray(c["R_w2c"], float)), translation=np.asarray(c["T_w2c"], float))
    rec.add_image_with_trivial_frame(img, pose)
dbh.close()
sp = out / "sparse"; sp.mkdir(exist_ok=True)
rec = pycolmap.triangulate_points(rec, db, img_dir, sp)
T["triangulation_s"] = time.time() - t; T["sparse_points"] = rec.num_points3D()
rec.export_PLY(str(out / "sparse.ply"))

if mode == "dense":
    t = time.time(); dn = out / "dense"
    # Neural 3D: dense reconstruction at 1352 px width, as for the baselines.
    pycolmap.undistort_images(dn, sp, img_dir,
                              undistort_options=pycolmap.UndistortCameraOptions(max_image_size=1352) if N3D else pycolmap.UndistortCameraOptions())
    T["undistort_s"] = time.time() - t
    t = time.time(); pycolmap.patch_match_stereo(dn); T["patch_match_s"] = time.time() - t
    t = time.time(); fused = pycolmap.stereo_fusion(dn / "fused.ply", dn, output_type="PLY"); T["fusion_s"] = time.time() - t
    T["dense_points"] = fused.num_points3D() if hasattr(fused, "num_points3D") else -1
T["total_s"] = time.time() - t0
json.dump(T, open(out / "timing.json", "w"), indent=1)
# remove the COLMAP workspace (about 0.9 GB per dense frame); DSD-GS reads only fused.ply and sparse.ply
import shutil
for p in (out / "images", out / "sparse", out / "dense" / "images", out / "dense" / "stereo", out / "dense" / "sparse"):
    shutil.rmtree(p, ignore_errors=True)
for p in (out / "database.db", out / "dense" / "fused.ply.vis", out / "dense" / "run-colmap-geometric.sh", out / "dense" / "run-colmap-photometric.sh"):
    p.unlink(missing_ok=True)
n = f"{T['dense_points']:,} dense points" if mode == "dense" else f"{T['sparse_points']:,} sparse points"
print(f"[colmap] {scene} frame {ff} ({mode}): {n}, {T['total_s']:.0f}s", flush=True)
