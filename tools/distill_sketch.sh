#!/bin/bash
# ss_ctrl more sequence level distillation from MeshAnything V2.
# Twin of ss_ctrl (compare_scheduled_sampling_training.sh, arm ss_max=0): same warm start from
# long_1020, same hyperparameters, same 1020 real meshes.
# to the train are added 356 meshes of the master already filtered for point_cloud_dist
# (distillation_data/ma2), with the sketch rendered in flight by the master's mesh.
# Nothing to regenerate.
# On the same level as ITERATIONS with ss_ctrl (12,800 steps from 8 mesh), not of epochs,
# for the same reason as distillation_finetune.sh.
# The comparison starts at the end of training (compare_ss_distillation.sh).
# tmux new -s ssdist
set -e
cd /mnt/ssd1/claudia/MeshPad/MeshInPainting
export PYTHONPATH="/mnt/ssd1/claudia/MeshPad/MeshInPainting/third_party/MeshAnythingV2:/mnt/ssd1/claudia/MeshPad/MeshInPainting/third_party"
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
PY=/home/alcor/miniconda3/envs/meshpad/bin/python3.10
ACC=/home/alcor/miniconda3/envs/meshpad/bin/accelerate
SRC=output/long_1020
DST=output/ss_dist
DIST=distillation_data/ma2

N_DIST=$(find $DIST/train -name '*.obj' | wc -l)
# ss_ctrl has not --max_token, then holds 1020 real (point_cloud_ft Keeps 1018)
N_REFERENCE=1020
EPOCHS=$(( (12800 * 8 + (N_REFERENCE + N_DIST) / 2) / (N_REFERENCE + N_DIST) ))
if [ "$N_DIST" -ne 356 ]; then
  echo "ERROR: in $DIST There are $N_DIST mesh instead of 356 point_cloud_dist"; exit 1
fi

if [ -f "$DST/addition.pth" ]; then
  echo "[skip] $DST exists"
else
  echo "=== training $DST  warm start from $SRC  $N_REFERENCE reference + $N_DIST distilled meshes -> $EPOCHS epochs  $(date +%d/%m\ %H:%M)"
  $ACC launch --mixed_precision bf16 train_addition.py \
    --data_root ../../processed_dataset_real --checkpoint_dir $DST \
    --dataset obj_folder_dataset --cond_mode sketch \
    --face_limit_exclusive 300 --select balanced --max_per_class 60 --min_per_class 8 --seed 0 \
    --distill_root $DIST \
    --batchsize_per_gpu 4 --gradient_accumulation_steps 2 \
    --max_epoch $EPOCHS --base_lr 3e-5 --final_lr 1e-6 \
    --ss_max 0.0 \
    --log_every 20 --eval_every_iteration 1280 \
    --validation_script tools/validate_checkpoint.py --validation_classes tools/classes32.txt --validation_count 12 \
    --pretrained_transformer_weights $SRC/addition.pth \
    --pretrained_speculator_weights  $SRC/speculator.pth &
  TP=$!
  while [ ! -d "$DST" ]; do sleep 20; done
  sleep 120
  $PY cleaner.py --folder_path $DST > tools/cleaner_ss_dist.log 2>&1 &
  CP=$!
  wait $TP
  kill $CP 2>/dev/null
  echo "=== $DST completed $(date +%d/%m\ %H:%M)"
fi

bash tools/compare_ss_distillation.sh
