#!/bin/bash
# Cloud conditioning instead of sketches, equal to everything else.
# The decoder starts from ss_ctrl: can already speak the language of meshes, it is new
# only the conditioning interface. The point encoder is the public one
# by MeshAnything V2, frozen -- same status as RADIO in the sketch branch:
# third-party stuff, pretrained, never touched by training.
# RADIO is not even built: 2486 MiB of saved weights, the model
# from 804.5 M to 367.9 M total parameters (152.6 M trains, as before).
# It's about isolating a variable -- what the model sees -- keeping it fixed
# Decoder, data, tokenization, budget. No one compares:
# MeshAnything only makes clouds, MeshPad just sketches.
# then the mesh budget drops from 1849 to 1791. Without this, the meshes
# The longer the position chart would be.
cd /mnt/ssd1/claudia/MeshPad/MeshInPainting
export PYTHONPATH="/mnt/ssd1/claudia/MeshPad/MeshInPainting/third_party/MeshAnythingV2:/mnt/ssd1/claudia/MeshPad/MeshInPainting/third_party"
PY=/home/alcor/miniconda3/envs/meshpad/bin/python3.10
ACC=/home/alcor/miniconda3/envs/meshpad/bin/accelerate
SRC=output/ss_ctrl
DST=output/point_cloud_ft

if [ -f "$DST/addition.pth" ]; then echo "[skip] $DST exists"; exit 0; fi
echo "=== $DST  warm start from $SRC  $(date +%H:%M) ==="
$ACC launch --mixed_precision bf16 train_addition.py \
  --data_root ../../processed_dataset_real --checkpoint_dir $DST \
  --dataset obj_folder_dataset --cond_mode point_cloud \
  --face_limit_exclusive 300 --select balanced --max_per_class 60 --min_per_class 8 --seed 0 \
  --max_token 1790 \
  --batchsize_per_gpu 4 --gradient_accumulation_steps 2 \
  --max_epoch 300 --base_lr 1e-4 --final_lr 1e-6 \
  --log_every 20 --eval_every_iteration 1280 \
  --validation_script tools/validate_checkpoint.py --validation_classes tools/classes32.txt --validation_count 12 \
  --pretrained_transformer_weights $SRC/addition.pth \
  --pretrained_speculator_weights  $SRC/speculator.pth &
TP=$!
while [ ! -d "$DST" ]; do sleep 20; done
sleep 120
$PY cleaner.py --folder_path $DST > tools/cleaner_point_cloud.log 2>&1 &
CP=$!
wait $TP
kill $CP 2>/dev/null
echo "=== $DST completed $(date +%H:%M) ==="
