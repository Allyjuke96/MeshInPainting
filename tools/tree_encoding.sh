#!/bin/bash
# TreeMeshGPT tree encoding on our backbone, TWO BRACKS APPEATED.
# Because two arms. Tree encoding needs variety meshes: one
# oriented edge cannot appear twice. Measured the 05/11/2025 on
# 1018 training mesh:
# - variety as they are: 0 (0%)
# - after trimesh.repair.fix_winding:            392   (38,5%)
# - with minimum pruning (--repair_manifold): 1018   (100%)
# The dominant cause is inconsistent winding (100 repeated edges out of 103
# of median), and pruning removes faces that re-use a oriented edge
# The pruning must be done AFTER the quantization: it is the fusion of
# vertices to create part of the repeated edges.
# WHAT POTATION IS COSTED, and should be reported in the results:
# - lost faces: 10.5% median, 13.9% mean, maximum 92.7%
# - 279 meshes out of 1018 do not lose anything, 497 are below 10%
# - EBRDAGLIO changes: faces for top 5,58 to 5,25, components
# Connected from 3.0 to 2.0 (the pruning removes overlapping shells)
# So the faces per vertex of these two run are to be compared with 5.25,
# NOT with 5.61 of the other models of the project. Put them in the same
# table without saying it would be a false comparison.
# The pruning has passed to both variants: changes the target, and two
# encoding on different targets do not compare. Verified the 05/11: i due
# arms load the STESS 1018 mesh, 0 of difference.
# The two arms, everything else identical:
# arm A  output/alb_tree  tree encoding (--tree_encoding_enabled)
# arm B  output/alb_amt     AMT                  (--manifold_only)
# What you earn in context positions, measured: AMT costs 4.55 tokens
# The tree 2.50 steps, that is 1.82x less. Of those 2.50 only 1.48
# They issue a summit, 0.93 are arrests: one third of the cost serves to close
# This 1.82x explains the speed gap against TreeMeshGPT
# (1.50x), which we did not know how to explain before.
# 500 EPOCHES, not 300, and both ZERO arms. From scratch is the choice
# right: a warm start would favor AMT, because the existing weights have been
# trained on AMT. And 500 because measured on spec_joint, our only
# run from scratch: the window at ~300 epochs against the true end gives faces for
# 3.46 vs 4.49 (p=0.0007), major component 43 vs 66
# (p=0.005), IOU 33 versus 50 (p<0.0001); 11 out of 12 metrics better at the end,
# 9 significant. After the time 300 the ascent was still ongoing (IOU
# The shaft arm applies TWO roofs, not one: 1790 AMT tokens and 1700 steps.
# Without the first, the two arms would see different sets, because AMT is the
# bond that binds (maximum remaining 1561 tokens versus 722 steps).
# Conditioning to POINTS and not to sketch, for two reasons: TreeMeshGPT works
# Cloud, then the external comparison is on the same mode; and branch
# dots does not build RADIO, that the 05/11 It did not load (torch.hub, 504).
# in points, remain 1791; 1700 leaves margin for the Augmentation, which changes the
# quantization and therefore length.
# -- around the time 100:
# 1. Compare A with B on the distribution of three checkpoints each, not on
# Final weights: 04/11 the final checkpoint of spec_joint was his
# in three, and reading it alone produced two conclusions
# Wrong in a row.
# 2. decide sides for vertex and higher component in absolute value.
# The CD does not enter: coefficient of variation 38% and correlation nothing with
# All seven metrics of topology.
# 3. If A does not beat B on either, encoding does not carry topology and
# Only savings in positions remain, which is already known for calculation: in
# That case closes and returns 1.82x as negative result.
set -e
cd /mnt/ssd1/claudia/MeshPad/MeshInPainting
export PYTHONPATH="/mnt/ssd1/claudia/MeshPad/MeshInPainting/third_party/MeshAnythingV2:/mnt/ssd1/claudia/MeshPad/MeshInPainting/third_party"
PY=/home/alcor/miniconda3/envs/meshpad/bin/python3.10
ACC=/home/alcor/miniconda3/envs/meshpad/bin/accelerate

# Common to the two arms: change only --tree_encoding_enabled/--manifold_only, the roof
# (visit steps against AMT tokens) and folder.
shared=(
  --data_root ../../processed_dataset_real
  --dataset obj_folder_dataset --cond_mode point_cloud
  --face_limit_exclusive 300 --select balanced --max_per_class 60 --min_per_class 8 --seed 0
  --repair_manifold
  --batchsize_per_gpu 4 --gradient_accumulation_steps 2
  --max_epoch 1000 --base_lr 1e-4 --final_lr 1e-6
  --log_every 20 --eval_every_iteration 1280
)

arm () {          # $1 folder, remainder: additional arguments
  local DST="$1"; shift
  if [ -f "$DST/addition.pth" ]; then echo "[skip] $DST exists"; return 0; fi
  echo "=== $DST  $(date +%H:%M) ==="
  $ACC launch --mixed_precision bf16 train_addition.py \
    --checkpoint_dir "$DST" "${shared[@]}" "$@" &
  local TP=$!
  while [ ! -d "$DST" ]; do sleep 20; done
  sleep 120
  $PY cleaner.py --folder_path "$DST" > "tools/cleaner_$(basename $DST).log" 2>&1 &
  local CP=$!
  wait $TP
  kill $CP 2>/dev/null || true
  echo "=== $DST completed $(date +%H:%M) ==="
}

# Arm A: tree encoding. The first boot controls all meshes and
# write tools/tree_manifold.csv; the next ones read it. The cache is
# related to pruning: changing --repair_manifold It must be deleted.
arm output/alb_tree_long --tree_encoding_enabled --max_steps 1700 \
  --validation_script tools/validate_checkpoint.py --validation_classes tools/classes32.txt --validation_count 30 \
  --pretrained_transformer_weights output/alb_tree/addition.pth \
  --pretrained_speculator_weights  output/alb_tree/speculator.pth

# Arm B: AMT on the same meshes. Reuse the cache of the variety.
arm output/alb_amt_long --manifold_only --max_token 1790 \
  --validation_script tools/validate_checkpoint.py --validation_classes tools/classes32.txt --validation_count 30 \
  --pretrained_transformer_weights output/alb_amt/addition.pth \
  --pretrained_speculator_weights  output/alb_amt/speculator.pth

echo "=== both runs completed $(date +%H:%M) ==="
echo "Comparison: bash tools/compare_tree_encoding.sh"
