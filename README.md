# MeshInPainting

MeshInPainting generates triangle meshes from sketches. The reference model, **`ss_ctrl`**, uses a RADIO sketch encoder, AMT mesh tokens and greedy decoding. The reference weights in `output/ss_ctrl/` were last updated on **21 October 2026**.

## Installation

Run the Bash commands below from the project root on Linux. The reference environment uses Python 3.10, PyTorch 2.6 with CUDA 12.4, and an NVIDIA driver with EGL support for headless sketch rendering.

```bash
conda create -n meshpad python=3.10 pip -y
conda activate meshpad
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Training uses utilities from MeshAnythingV2 and the FMS speculator implementation. In a fresh checkout, fetch the following source dependencies. An existing installation with these directories populated can skip this step.

```bash
mkdir -p third_party
fetch_library() {
    if [ ! -d "third_party/$1" ]; then
        git clone "$2" "third_party/$1" && git -C "third_party/$1" checkout "$3"
    fi
}
fetch_library MeshAnythingV2 https://github.com/buaacyw/MeshAnythingV2.git 461d3b6ed750ab3443281b2e4a0e30e8ee98097e
fetch_library fms https://github.com/foundation-model-stack/foundation-model-stack.git 48001ac8a578072801ea3626dad8b649e733e797
fetch_library fms_extras https://github.com/foundation-model-stack/fms-extras.git 16339f7c82255983d20dabf4807d124133be1d1c
```

Set these variables in each new shell. For the sketch models, Torch Hub downloads the RADIO `radio_v2.5-h` encoder on first use. Offline runs require a populated Torch Hub cache.

```bash
export PYTHONPATH="$PWD:$PWD/third_party/MeshAnythingV2:$PWD/third_party/fms:$PWD/third_party/fms_extras${PYTHONPATH:+:$PYTHONPATH}"
export PYOPENGL_PLATFORM=egl
export DATA_ROOT=../../processed_dataset_real
```

Set `DATA_ROOT` to your triangulated OBJ dataset, with files under `train/<class>/.../*.obj` and `val/<class>/.../*.obj`. The full dataset is stored outside Git.

### Download the model weights

The [shared Google Drive folder](https://drive.google.com/drive/folders/1S_DeUNLXBwVqcBWwds-QkvBrrX1ZUQl7?usp=drive_link) contains two subfolders, `ss_ctrl/` and `spec_long/`. Copy the subfolder for the model you want to use into `output/`. For inference, place the matching `args.yaml` alongside the weights.

| Drive subfolder | Local directory | Required weight files |
| --- | --- | --- |
| `ss_ctrl/` (model without a speculator) | `output/ss_ctrl/` | `addition.pth` |
| `spec_long/` (model with a jointly trained speculator) | `output/spec_long/` | `addition.pth`, `speculator.pth` |

Point-cloud checkpoint: [Download the `spec_point_cloud_cong` weights from Google Drive](https://drive.google.com/drive/folders/1WW4mzXnNpmFq1FFyuL2MgClk4CKbvMoR?usp=drive_link).

## 1. Select a class-balanced dataset of meshes with up to 300 faces

```bash
python -m meshpad.dataset.balanced_subset \
    --data_root "$DATA_ROOT" --split train --max_faces 300 \
    --min_per_class 8 --max_per_class 60 --seed 0 > train_balanced_300.txt
```

The selector counts face records in each OBJ, keeps meshes with **300 faces or fewer**, drops classes with fewer than eight eligible objects, and samples up to 60 objects per remaining class. The manifest contains one path per line relative to `DATA_ROOT`. Use `--split val` and a different output filename to inspect validation.

Training applies the same selection directly to each split. On the project's `processed_dataset_real` dataset this selects **1,026 training objects and 384 validation objects**.

## 2. Train the sketch model from the reference weights

```bash
accelerate launch --num_machines 1 --num_processes 1 --mixed_precision fp16 train_addition.py \
    --data_root "$DATA_ROOT" --dataset obj_folder_dataset --cond_mode sketch \
    --select balanced --max_faces 300 --max_per_class 60 --min_per_class 8 --seed 0 \
    --pretrained_transformer_weights output/ss_ctrl/addition.pth \
    --checkpoint_dir output/ss_ctrl_finetune \
    --precision fp16 --batchsize_per_gpu 4 --gradient_accumulation_steps 2 \
    --max_epoch 100 --base_lr 3e-5 --final_lr 1e-6 --ss_max 0 \
    --log_every 20 --eval_every_iteration 1280
```

Fine-tuning loads the decoder from `addition.pth`, starts a new optimizer and learning-rate schedule, and saves the new weights to `output/ss_ctrl_finetune/`. The historical run used a strict face cutoff. To reproduce its selection exactly, use `--face_limit_exclusive 300` in place of `--max_faces 300`.

## 3. Generate meshes with the checkpoint for the model without a speculator

```bash
python generate_meshes.py \
    --weights output/ss_ctrl/addition.pth --data_root "$DATA_ROOT" \
    --split val --max_faces 300 --seed 0 --limit 8 --max_images 3 \
    --out demo/outputs/ss_ctrl_val
```

Inference reads the architecture and class quotas from `args.yaml`, renders sketches of the selected validation objects, and exports each successful prediction as `00_gen.obj`, `01_gen.obj`, and so on. It also saves the input sketch, reference rendering and predicted rendering for the first three objects. Greedy inference uses `addition.pth` alone. To test the fine-tuned weights, set `--weights output/ss_ctrl_finetune/addition.pth` and choose a fresh output directory.

## Train and generate with the joint sketch model (`spec_long`)

`spec_long` uses sketches and trains the decoder and speculator together. The original run started from `spec_joint`. Its checkpoint is the one used for the warm-start column in `COMPARISON_long_a.png`.

### Continue training from the saved `spec_long` weights

Run this from the project root after the installation steps above. It loads both sets of weights, starts a new optimizer and learning-rate schedule, and writes checkpoints to a separate directory. The historical dataset selection used fewer than 300 faces and at most 1,800 AMT tokens per mesh.

```bash
accelerate launch --num_machines 1 --num_processes 1 --mixed_precision fp16 train_addition.py \
    --data_root "$DATA_ROOT" --dataset obj_folder_dataset --cond_mode sketch \
    --select balanced --face_limit_exclusive 300 --max_token 1800 \
    --min_per_class 8 --max_per_class 60 --seed 0 \
    --pretrained_transformer_weights output/spec_long/addition.pth \
    --pretrained_speculator_weights output/spec_long/speculator.pth \
    --joint_speculator --lr_scale_speculator 5.0 \
    --checkpoint_dir output/spec_long_finetune \
    --precision fp16 --batchsize_per_gpu 4 --gradient_accumulation_steps 2 \
    --max_epoch 500 --base_lr 3e-5 --final_lr 1e-6 --ss_max 0 \
    --log_every 20 --eval_every_iteration 1280
```

`--max_epoch` sets the budget for this new run. To start from the same weights as the original `spec_long` run, point both `--pretrained_*` arguments at the corresponding files in `output/spec_joint/`.

### Generate meshes with the saved decoder and speculator

Keep `args.yaml`, `addition.pth` and `speculator.pth` together in `output/spec_long/`. The command below uses greedy decoding with the speculator predicting Y and Z. It writes up to eight validation meshes and previews for the first three objects.

```bash
MESHPAD_SPECULATOR=1 python generate_meshes.py \
    --weights output/spec_long/addition.pth \
    --speculator output/spec_long/speculator.pth \
    --data_root "$DATA_ROOT" --split val --seed 0 --limit 8 --max_images 3 \
    --out demo/outputs/spec_long_val
```

To evaluate your fine-tuned model with the same generation command, use both weight files from `output/spec_long_finetune/` and a fresh output directory.

## Generate meshes with the joint point-cloud model (`spec_point_cloud_cong`)

This MeshInPainting variant conditions its compact decoder on a point cloud using the frozen encoder from MeshAnything V2. The decoder and the Y/Z speculator were initialized from `spec_joint` and trained together on point clouds.

[Download the point-cloud model weights](https://drive.google.com/drive/folders/1WW4mzXnNpmFq1FFyuL2MgClk4CKbvMoR?usp=drive_link) and arrange the required files under the project root as shown below.

| Local directory | Files |
| --- | --- |
| `output/spec_point_cloud_cong/` | The matching `args.yaml`, `addition.pth` and `speculator.pth` from the point-cloud run |
| `external_weights/` | `point_encoder_ma2.pth`, the point-encoder weights extracted from the MeshAnything V2 checkpoint |

After completing the Linux setup above, run the following command from the project root. `DATA_ROOT` points to the triangulated OBJ dataset. The generator samples 8,192 surface points with their normals from each selected mesh in the validation split. The saved `args.yaml` selects `cond_mode: point_cloud`.

```bash
MESHPAD_SPECULATOR=1 python generate_meshes.py \
    --weights output/spec_point_cloud_cong/addition.pth \
    --speculator output/spec_point_cloud_cong/speculator.pth \
    --data_root "$DATA_ROOT" --split val --seed 0 --limit 8 --max_images 0 \
    --out demo/outputs/spec_point_cloud_cong_val
```

This runs greedy decoding with the speculator predicting Y and Z. Each successful prediction is written to the output directory as `00_gen.obj`, `01_gen.obj`, and so on.

## Evaluation and other experiments

Evaluate the eight predictions against their references with the same split and face limit:

```bash
python evaluate_meshes.py --folder demo/outputs/ss_ctrl_val \
    --args output/ss_ctrl/args.yaml --data_root "$DATA_ROOT" \
    --split val --max_faces 300 --n 8 --out demo/outputs/ss_ctrl_val/metrics.csv
```

| Experiment | Script | Outcome |
| --- | --- | --- |
| Distillation | `tools/distill_sketch.sh` | Distillation did not produce satisfactory results. |
| Curriculum up to 400 faces | `tools/curriculum_400.sh` | Increasing mesh complexity did not improve the result. |
| Point-cloud conditioning | `tools/point_cloud_finetune.sh` | Point-cloud input did not improve overall results over sketches. |
| TreeMeshGPT-style tree encoding | `tools/tree_encoding.sh` | Tree encoding did not improve on AMT. |

These experiment scripts use paths from the original training machine. External model comparisons are optional. See [COMMANDS.md](COMMANDS.md) for validation, profiling and comparison commands.


## Acknowledgement

Thanks to the following repositories for inspirations and code bases.

* [MeshAnythingV2](https://github.com/buaacyw/MeshAnythingV2)
* [RADIO](https://github.com/NVlabs/RADIO)
* [foundation-model-stack](https://github.com/foundation-model-stack/foundation-model-stack)
* [Gradio](https://github.com/gradio-app/gradio)
* [three.js](https://github.com/mrdoob/three.js)
* [MeshPad](https://github.com/DerKleineLi/meshpad-release)


