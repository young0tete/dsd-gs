#!/bin/bash
# DSD-GS on Neural 3D Video (test camera cam00, excluded from initialization and training).
# Usage: [INIT=colmap|ff] bash run_neural3d.sh <neural3d_root> <output_root> [scenes...]
#   INIT=colmap (default): dense COLMAP on the first frame, sparse COLMAP at keyframes for Emergent-Content Seeding.
#   INIT=ff: feed-forward initialization (DepthSplat) with Multi-View Ray Relocation, no COLMAP.
DATA=${1:?neural3d root}; OUT=${2:?output root}; shift 2
SCENES=${@:-"coffee_martini cook_spinach cut_roasted_beef flame_salmon flame_steak sear_steak"}
INIT=${INIT:-colmap}
COLMAP_DIR=${COLMAP_DIR:-$OUT/colmap}   # COLMAP results, <COLMAP_DIR>/<scene>/f<frame>/
export PYTORCH_ALLOC_CONF=expandable_segments:True
export INIT_RELOC_FILL=0 INIT_RELOC_UNIQ=0.1 FT_SIZE=384,512
export FT_STEP=15 KF_RELABEL=d1 KF_D1_MOVE=2.27 KF_D1_VALID=0.5 KF_GRADSW=apply KF_GRADSW_KEY=r KF_GRADSW_LAM=0.4 \
       KF_DISOCC=1 KF_DISOCC_MIN=0.005 KF_DISOCC_STRIDE=2
CR="0.003,3500,dg"
DS="--vnum 4 --init_resolution 384 512"
RENDER="--static_cache_1pass --temporal_cull 10"
for s in $SCENES; do
  case $INIT in
    colmap)
      # 0) COLMAP with the provided poses: dense on the first frame, sparse at every keyframe (15, 45, ..., 285)
      python tools/colmap_known_poses.py $DATA/$s 0 $COLMAP_DIR/$s/f00000 dense
      for ((f = 15; f < 300; f += 30)); do
        python tools/colmap_known_poses.py $DATA/$s $f $COLMAP_DIR/$s/f$(printf %05d $f) sparse
      done
      export KF_DISOCC_COLMAP=$COLMAP_DIR/$s KF_DISOCC_COLMAP_FILE=sparse.ply
      INIT1="--colmap_init --colmap_init_ply $COLMAP_DIR/$s/f00000/dense/fused.ply"; INIT2=$INIT1 ;;
    ff) INIT1="--init_reloc"; INIT2="" ;;
    *) echo "INIT must be colmap or ff"; exit 1 ;;
  esac
  # 1) snapshot stage (initialization, flow labels, Snapshot Training)
  python optimization.py --input_path $DATA/$s --output_path $OUT/stab --static_cache_1pass --stab_exclude_test \
      --stablizer_iter 10000 --dynamic_iter 0 $INIT1 $DS
  # 2) dynamic expansion and dynamic training
  STG_COSTREG=$CR python optimization.py --input_path $DATA/$s --output_path $OUT --static_cache_1pass \
      --stablizer_iter 10000 --reuse_stab_dir $OUT/stab/$s/point_cloud/final --dynamic_copy 30 --dynamic_cull \
      --inherit_tcenter --kf_stab --kf_after_stab 3000 --kf_flow_vel --stab_exclude_test $INIT2 $DS
  # 3) evaluation on the test camera
  python render.py --model_path $OUT/$s $RENDER
done
