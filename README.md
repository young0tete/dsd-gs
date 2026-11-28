# DSD-GS: Snapshot Dynamic-Static Decomposition of Gaussian Splatting for Efficient Dynamic Scene Reconstruction and Fast Rendering

[Youngtae Han](https://young0tete.github.io/), Youngmin Yi

Department of Artificial Intelligence Engineering, Sogang University

[[Project Page]](https://young0tete.github.io/dsd-gs/) [[arXiv]](https://arxiv.org/abs/2605.30863)

![DSD-GS teaser](assets/teaser.jpg)

*Left:* DSD-GS caches the rendering of the frozen static Gaussians once per camera and, at each time *t*, rasterizes only the dynamic Gaussians over the cache. *Right:* PSNR versus total train time, including initialization, on Neural 3D. Video comparisons with the baselines are on the [project page](https://young0tete.github.io/dsd-gs/).

DSD-GS freezes and caches the static Gaussians before dynamic optimization, reduces the rendering cost by regularizing tile coverage and visible duration, and corrects feed-forward depth instead of removing it. It trains 3–4× faster and renders 4–5× faster than Spacetime Gaussians at comparable quality.

## Code layout

- `optimization_technicolor.py`, `optimization.py`: training on Technicolor and Neural 3D Video.
- `render.py`: evaluation on the test camera (PSNR / SSIM / LPIPS and rendering speed).
- `src/classifier/`: snapshot stage (feed-forward initialization, COLMAP initialization `colmap_init.py`, flow labeling, Multi-View Ray Relocation `init_reloc.py`, flow trajectories `flow_tracks.py`, keyframe propagation `kf_init.py`, Emergent-Content Seeding `kf_disocc.py`, D→S correction `kf_relabel.py`).
- `src/trainer/`: dynamic training (Static-Caching Rasterization, Render-Cost Regularization in `_stg_utils.py`, S→D correction `grad_switch.py`, keyframe training `kf_stab.py`).
- `thirdparty/SpacetimeGaussians/thirdparty/gaussian_splatting/submodules/`: CUDA rasterizers. `forward_lite_bgimg*` and `gaussian_rasterization_ch3_bgimg*` composite the dynamic Gaussians over a cached static image (Static-Caching Rasterization). The `_dz` variants add the optional depth test of the occlusion-aware compositing (Appendix E.4).
- `tools/colmap_known_poses.py`: COLMAP reconstruction of one frame with the camera poses provided by the dataset.
- `config/`: per-benchmark settings.
- `run_technicolor.sh`, `run_neural3d.sh`: the settings used in the paper. They use COLMAP initialization by default; `INIT=ff` gives the main results (see [Initialization](#initialization)).

## Setup

1. Python 3.10 and PyTorch with CUDA (tested with Python 3.10.12, PyTorch 2.9.1 + CUDA 12.8, mmcv 2.2.0, and an RTX 5090). Install the requirements of Spacetime Gaussians, DepthSplat, and FlowFormer (see their READMEs in `thirdparty/`), and `mmcv` as required by Spacetime Gaussians.
2. Build the CUDA extensions in `thirdparty/SpacetimeGaussians/thirdparty/gaussian_splatting/submodules/` with `pip install <submodule>`.
3. For COLMAP initialization, install `pycolmap` built with CUDA (patch-match stereo runs on the GPU). The script uses the recent pycolmap API and was tested with pycolmap 4.2.1.
4. Pretrained weights (not included). They are needed for both initializations, since flow labeling uses FlowFormer.
   - DepthSplat checkpoint `depthsplat-gs-base-re10kdl3dv-448x768-randview2-6-f8ddd845.pth` from the official DepthSplat release, placed in `pretrained/`.
   - FlowFormer Sintel checkpoint `sintel.pth` from the official FlowFormer release, placed in `thirdparty/FlowFormer-Official/checkpoints/`.

## Data

- **Neural 3D Video.** Prepare each scene with the script of Spacetime Gaussians, `python thirdparty/SpacetimeGaussians/script/pre_n3d.py --videopath <scene> --startframe 0 --endframe 300`. Each scene folder then holds `colmap_<frame>/images/camXX.png` and the provided poses in `colmap_0/sparse/0`. Convert this model to text with `colmap model_converter --input_path <scene>/colmap_0/sparse/0 --output_path <scene>/colmap_0/sparse/0 --output_type TXT`, since our loaders read `cameras.txt` and `images.txt`.
- **Technicolor.** We use the full-length sequences. Each scene folder holds the undistorted images `<scene>_undist_<frame>_<cam>.png` and `cameras_parameters.txt` of the dataset.

Only the camera poses provided by the datasets are used. The test camera (cam00 on Neural 3D, cam10 on Technicolor) is excluded from initialization and training.

## Running

```
bash run_technicolor.sh <technicolor_root> <output_root> [scenes...]
bash run_neural3d.sh <neural3d_root> <output_root> [scenes...]
```

Each script runs COLMAP on the first frame and the keyframes (COLMAP initialization only), the snapshot stage (10K iterations), dynamic expansion and keyframe training (3K iterations), dynamic training (20K iterations), and evaluation on the test camera. Each scene folder `<output_root>/<scene>/` then holds

- `point_cloud/final/`: the trained static and dynamic Gaussians (`static_point_cloud.ply`, `dynamic_point_cloud.ply`),
- `model_config.json`: the settings and training times of the run,
- `eval_results.json`, `eval_per_frames.json`: test-camera metrics, averaged and per frame,
- `images/renders/`, `images/gt/`: rendered and ground-truth test frames.

The snapshot stage writes `<output_root>/stab/<scene>/point_cloud/final/`, which the dynamic stage starts from. Intermediate files are removed at the end of each run. Set `KEEP_INTERMEDIATE=1` to keep them.

## Initialization

The snapshot stage supports two initializations, chosen with the `INIT` variable. Everything else (flow labeling, label correction, keyframe propagation, dynamic training) is the same.

### COLMAP initialization (default, `INIT=colmap`)

```
bash run_technicolor.sh <technicolor_root> <output_root>
bash run_neural3d.sh <neural3d_root> <output_root>
```

1. `tools/colmap_known_poses.py` reconstructs the first frame densely and every keyframe (frames 15, 45, 75, ...) sparsely, with the provided poses. The results go to `<output_root>/colmap/<scene>/f<frame>/` (set `COLMAP_DIR` to change it). Finished frames are skipped when the script is run again.
2. The dense points of the first frame (`dense/fused.ply`) replace the feed-forward Gaussians. Each point is labeled static or dynamic by projecting it into the flow masks of the input views.
3. Emergent-Content Seeding adds the sparse COLMAP points of each keyframe (`sparse.ply`) that fall in newly revealed regions, instead of running DepthSplat.

Multi-View Ray Relocation is not applied to the COLMAP points. This setting corresponds to the "Ours (D0)" rows of the paper.

### Feed-forward initialization (`INIT=ff`)

```
INIT=ff bash run_technicolor.sh <technicolor_root> <output_root>
INIT=ff bash run_neural3d.sh <neural3d_root> <output_root>
```

DepthSplat predicts Gaussians from the four input views of the first frame, and Multi-View Ray Relocation (`--init_reloc`) corrects their depths. Emergent-Content Seeding also runs DepthSplat at each keyframe. No COLMAP reconstruction is needed. This setting gives the main results of the paper.

### Other options

- Flow threshold. A Gaussian is labeled dynamic when its optical flow exceeds `classifier_ths_ratio` (in `config/`) times the image width at the initialization resolution, i.e. 0.3 px at 256 px on Technicolor and 0.6 px at 512 px on Neural 3D. The threshold therefore scales with `--init_resolution` on other datasets. `--classifier_ths <px>` sets it directly.
- Occlusion-aware compositing (Appendix E.4) is shown as a commented command in `run_technicolor.sh`.

## Running on other datasets

The feed-forward initialization and the flow labeling run on downsampled input views, set with `--init_resolution <H> <W>`. We use 384 × 512 on Neural 3D (native 2028 × 2704, trained at 1014 × 1352) and 136 × 256 on Technicolor (native 1088 × 2048). On a new dataset, downsample the input views to a similar level, about 256–512 px wide with the native aspect ratio kept. Inputs are padded to a multiple of 32 internally, so any size works. The flow threshold follows the chosen width through `classifier_ths_ratio` (see above).

## License

This project builds on 3D Gaussian Splatting, and the Static-Caching rasterizers are modified from its CUDA rasterizer. It is therefore released under the Gaussian-Splatting License (non-commercial research use only, see `LICENSE.md`). Third-party components keep their own licenses in `thirdparty/` (Spacetime Gaussians and DepthSplat under MIT, FlowFormer under Apache-2.0).

## Acknowledgements

This code builds on [Spacetime Gaussians](https://github.com/oppo-us-research/SpacetimeGaussians), [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), [DepthSplat](https://github.com/cvg/depthsplat), and [FlowFormer](https://github.com/drinkingcoder/FlowFormer-Official). Their licenses are in `thirdparty/`.

## Citation

```bibtex
@misc{han2026dsdgs,
  title         = {DSD-GS: Dynamic-Static Decomposition of Gaussian Splatting for Efficient and High-Fidelity Dynamic Scene Reconstruction},
  author        = {Youngtae Han and Sung-hwan Han and Youngmin Yi},
  year          = {2026},
  eprint        = {2605.30863},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2605.30863}
}
```
