#!/bin/bash
# DSD-GS on Technicolor (full-length sequences, test camera cam10).
# Usage: [INIT=colmap|ff] bash run_technicolor.sh <technicolor_root> <output_root> [scenes...]
#   INIT=colmap (default): dense COLMAP on the first frame, sparse COLMAP at keyframes for Emergent-Content Seeding.
#   INIT=ff: feed-forward initialization (DepthSplat) with Multi-View Ray Relocation, no COLMAP.
DATA=${1:?technicolor root}; OUT=${2:?output root}; shift 2
SCENES=${@:-"Birthday Fabien Painter Theater Train"}
INIT=${INIT:-colmap}
COLMAP_DIR=${COLMAP_DIR:-$OUT/colmap}   # COLMAP results, <COLMAP_DIR>/<scene>/f<frame>/
export PYTORCH_ALLOC_CONF=expandable_segments:True
# Multi-View Ray Relocation
export INIT_RELOC_FILL=0 INIT_RELOC_UNIQ=0.1
# Flow trajectories, label correction (D->S threshold 2.27 px, S->D lambda_eta 0.4), Emergent-Content Seeding
export FT_STEP=15 KF_RELABEL=d1 KF_D1_MOVE=2.27 KF_D1_VALID=0.5 KF_GRADSW=apply KF_GRADSW_KEY=r KF_GRADSW_LAM=0.4 \
       KF_DISOCC=1 KF_DISOCC_MIN=0.005 KF_DISOCC_STRIDE=2
# Render-Cost Regularization: lambda_c = 0.003 from iteration 3500
CR="0.003,3500,dg"
declare -A OFF=([Birthday]=1 [Fabien]=1 [Painter]=0 [Theater]=1 [Train]=1)
declare -A DUR=([Birthday]=304 [Fabien]=200 [Painter]=372 [Theater]=391 [Train]=340)
case $INIT in
  colmap) INIT_ARGS="--colmap_init" ;;   # depth correction is not applied to COLMAP points
  ff)     INIT_ARGS="--init_reloc" ;;
  *) echo "INIT must be colmap or ff"; exit 1 ;;
esac
S1="--classifier_interval 10 --static_cache_1pass --scene_extent init_depth --fix_pad_intrinsics --stablizer_resolution 1 \
 --dynamic_refiner_resolution 1 --render_resolution 1 $INIT_ARGS --init_resolution 136 256 \
 --stablizer_iter 10000 --dynamic_copy 30 --dynamic_cull"
S2="--inherit_tcenter --kf_stab --kf_after_stab 3000 --kf_flow_vel --kf_track_size 272 512 --no_EMS_activate"
RENDER="--static_cache_1pass --temporal_cull 10"
for s in $SCENES; do
  if [ $INIT = colmap ]; then
    # 0) COLMAP with the provided poses: dense on the first frame, sparse at every keyframe (15, 45, 75, ...)
    python tools/colmap_known_poses.py $DATA/$s ${OFF[$s]} $COLMAP_DIR/$s/f$(printf %05d ${OFF[$s]}) dense
    for ((f = 15; f < ${DUR[$s]}; f += 30)); do
      python tools/colmap_known_poses.py $DATA/$s $((OFF[$s] + f)) $COLMAP_DIR/$s/f$(printf %05d $((OFF[$s] + f))) sparse
    done
    export COLMAP_INIT_PLY=$COLMAP_DIR/$s/f$(printf %05d ${OFF[$s]})/dense/fused.ply
    export KF_DISOCC_COLMAP=$COLMAP_DIR/$s KF_DISOCC_COLMAP_FILE=sparse.ply
  fi
  # 1) snapshot stage (initialization, flow labels, Snapshot Training)
  python optimization_technicolor.py --input_path $DATA/$s --output_path $OUT/stab --frame_offset ${OFF[$s]} \
      --duration ${DUR[$s]} $S1 --dynamic_iter 0
  # 2) dynamic expansion and dynamic training
  STG_COSTREG=$CR python optimization_technicolor.py --input_path $DATA/$s --output_path $OUT --frame_offset ${OFF[$s]} \
      --duration ${DUR[$s]} $S1 $S2 --reuse_stab_dir $OUT/stab/$s/point_cloud/final
  # 3) evaluation on the test camera
  python render.py --model_path $OUT/$s $RENDER
  # Optional occlusion-aware compositing (Appendix E.4), applied at rendering:
  # RENDER_DEPTH_SCR_DZ=1 DEPTH_SCR_F0GATE=0.8 DEPTH_SCR_TAU=0.02 DEPTH_SCR_EPS=0.03 DEPTH_SCR_AS=0.5 DEPTH_SCR_CV=0.2 DEPTH_SCR_FG=0.2 \
  #   python render.py --model_path $OUT/$s $RENDER
done
