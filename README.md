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

Set these variables in each new shell. Torch Hub downloads the RADIO `radio_v2.5-h` encoder on first use. Offline runs require a populated Torch Hub cache.

```bash
export PYTHONPATH="$PWD:$PWD/third_party/MeshAnythingV2:$PWD/third_party/fms:$PWD/third_party/fms_extras${PYTHONPATH:+:$PYTHONPATH}"
export PYOPENGL_PLATFORM=egl
export DATA_ROOT=../../processed_dataset_real
```

Set `DATA_ROOT` to your triangulated OBJ dataset, with files under `train/<class>/.../*.obj` and `val/<class>/.../*.obj`. The full dataset and trained weights are stored outside Git. Place `args.yaml`, `addition.pth` and `speculator.pth` together in `output/ss_ctrl/`.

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
    --pretrained_speculator_weights output/ss_ctrl/speculator.pth \
    --checkpoint_dir output/ss_ctrl_finetune \
    --precision fp16 --batchsize_per_gpu 4 --gradient_accumulation_steps 2 \
    --max_epoch 100 --base_lr 3e-5 --final_lr 1e-6 --ss_max 0 \
    --log_every 20 --eval_every_iteration 1280
```

Fine-tuning initializes both networks from the October checkpoint, starts a new optimizer and learning-rate schedule, and saves the new weights to `output/ss_ctrl_finetune/`. The historical run used a strict face cutoff. To reproduce its selection exactly, use `--face_limit_exclusive 300` in place of `--max_faces 300`.

## 3. Generate meshes with the October checkpoint

```bash
python generate_meshes.py \
    --weights output/ss_ctrl/addition.pth --data_root "$DATA_ROOT" \
    --split val --max_faces 300 --seed 0 --limit 8 --max_images 3 \
    --out demo/outputs/ss_ctrl_val
```

Inference reads the architecture and class quotas from `args.yaml`, renders sketches of the selected validation objects, and exports each successful prediction as `00_gen.obj`, `01_gen.obj`, and so on. It also saves the input sketch, reference rendering and predicted rendering for the first three objects. Greedy inference uses `addition.pth` alone. To test the fine-tuned weights, set `--weights output/ss_ctrl_finetune/addition.pth` and choose a fresh output directory.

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

## License

The code is released under the Automotive Development Public Non-Commercial License v1.0.

## Acknowledgement

Thanks to the following repositories for inspirations and code bases.

* [MeshAnythingV2](https://github.com/buaacyw/MeshAnythingV2)
* [RADIO](https://github.com/NVlabs/RADIO)
* [foundation-model-stack](https://github.com/foundation-model-stack/foundation-model-stack)
* [Gradio](https://github.com/gradio-app/gradio)
* [three.js](https://github.com/mrdoob/three.js)

Special thanks to the authors of [MeshAnythingV2](https://github.com/buaacyw/MeshAnythingV2) for kindly allowing us to adapt their code for this release.

## BibTeX
```
@article{li2025meshpad,
  title={MeshPad: Interactive Sketch Conditioned Artist-Reminiscent Mesh Generation and Editing},
  author={Li, Haoxuan and Erkoc, Ziya and Li, Lei and Sirigatti, Daniele and Rozov, Vladyslav and Dai, Angela and Nie{\ss}ner, Matthias},
  journal={arXiv preprint arXiv:2503.01425},
  year={2025}
}
```