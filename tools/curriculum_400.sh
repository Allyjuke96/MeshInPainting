#!/bin/bash
# Curriculum on complexity: from the roof of 300 faces to that of 400.
# A single variable changes compared to ss_ctrl: `face_limit_exclusive• 300 to 400.
# The cap per class remains 60, because raising it would add mesh only to
# seven classes that already reach it -- those with plenty of meshes
# simple, which are also what the model does best -- and
# It would recompose the distribution (classes 30.4 -> 27.3 to cap 100).
# The cap is the thing that did the job: without, table and chair alone
# That would be 60% of the training.
# The selection is "curriculum" not "balanced": with "balanced" the
# Refishing from the new basin would save only 66% of the already used meshes,
# In other words, it would be a partial change of dataset disguised as a resume.
# classes to the roof give 20 of 60 seats to the 300-400 band and fill the
# rest preferring the meshes already in use: 1272 mesh, 405 from the new band
# (31.8%), 849 of the 1020 stored (83%).
# air conditioning, and the limit on the FACE does not predict length in tokens
# (a 400-sided mesh can reach 2702). Without the filter, a mesh on
# 250 sends out the position chart.
cd /mnt/ssd1/claudia/MeshPad/MeshInPainting
export PYTHONPATH="/mnt/ssd1/claudia/MeshPad/MeshInPainting/third_party/MeshAnythingV2:/mnt/ssd1/claudia/MeshPad/MeshInPainting/third_party"
PY=/home/alcor/miniconda3/envs/meshpad/bin/python3.10
ACC=/home/alcor/miniconda3/envs/meshpad/bin/accelerate
SRC=output/ss_ctrl
DST=output/curr_400

if [ -f "$DST/addition.pth" ]; then echo "[skip] $DST exists already"; exit 0; fi
echo "=== $DST  warm start from $SRC  $(date +%H:%M) ==="
$ACC launch --mixed_precision bf16 train_addition.py \
  --data_root ../../processed_dataset_real --checkpoint_dir $DST \
  --dataset obj_folder_dataset --cond_mode sketch \
  --face_limit_exclusive 400 --select curriculum --max_per_class 60 --min_per_class 8 --seed 0 \
  --base_face_threshold 300 --band_quota 20 --base_manifest tools/base_1020.txt \
  --max_token 1800 \
  --batchsize_per_gpu 4 --gradient_accumulation_steps 2 \
  --max_epoch 200 --base_lr 3e-5 --final_lr 1e-6 \
  --log_every 20 --eval_every_iteration 1600 \
  --validation_script tools/validate_checkpoint.py --validation_classes tools/classes32.txt --validation_count 12 \
  --validation_face_limit 300 --validation_band 300:400 \
  --pretrained_transformer_weights $SRC/addition.pth \
  --pretrained_speculator_weights  $SRC/speculator.pth &
TP=$!
while [ ! -d "$DST" ]; do sleep 20; done
sleep 120
$PY cleaner.py --folder_path $DST > tools/cleaner_curr400.log 2>&1 &
CP=$!
wait $TP
kill $CP 2>/dev/null
echo "=== $DST completed $(date +%H:%M) ==="
