<p align="center">
  <h3 align="center"><strong>MeshPad: Interactive Sketch-Conditioned Artist-Reminiscent <br> Mesh Generation and Editing</strong></h3>

<p align="center">
    <a href="https://niessnerlab.org/members/haoxuan_li/profile.html">Haoxuan
                                    Li</a><sup>1</sup>,
    <a href="https://ziyaerkoc.com/">Ziya Erkoc</a><sup>1</sup>,
    <a href="https://craigleili.github.io/">Lei Li</a><sup>1,3</sup>,
    <a href="https://de.linkedin.com/in/dsirigatti">Daniele Sirigatti</a><sup>2</sup>,
    <a href="https://de.linkedin.com/in/vladislav-rosov">Vladislav Rosov</a><sup>2</sup>,
    <a href="https://www.3dunderstanding.org/index.html">Angela Dai</a><sup>1</sup>,
    <a href="https://www.niessnerlab.org/">Matthias Nießner</a><sup>1</sup>
    <br>
    <sup>1</sup>Technical University of Munich,
    <sup>2</sup>AUDI AG,
    <sup>3</sup>University of Virginia
</p>

<div align="center">

<a href='https://arxiv.org/abs/2503.01425'><img src='https://img.shields.io/badge/arXiv-2503.01425-b31b1b.svg'></a> &nbsp;&nbsp;&nbsp;&nbsp;
 <a href='https://derkleineli.github.io/meshpad/'><img src='https://img.shields.io/badge/Project-Page-Green'></a> &nbsp;&nbsp;&nbsp;&nbsp;
<a href="https://drive.google.com/drive/folders/15_na99w0ujwA-62SmhlZQs7Yra8woSYg?usp=sharing"><img src="https://img.shields.io/badge/Weights-GoogleDrive-blue?logo=google%20drive"></a> &nbsp;&nbsp;&nbsp;&nbsp;
<a href="https://www.youtube.com/watch?v=_T6UTGTMZ1E"><img src="https://img.shields.io/badge/Video-YouTube-red?logo=youtube"></a>

</div>

<p align="center">
    <!-- <video id="teaser" autoplay muted loop playsinline height="100%">
        <source src="./readme/teaser.mp4" type="video/mp4">
    </video> -->
</p>


## Contents
- [Contents](#contents)
- [Environment Setup](#environment-setup)
- [Usage](#usage)
- [Acknowledgement](#acknowledgement)
- [BibTeX](#bibtex)

## Environment Setup
1. Clone our repo and create conda environment
```
conda create -n meshpad python==3.10.13 -y
conda activate meshpad
pip install torch==2.1.1 torchvision==0.16.1 torchaudio==2.1.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```
2. Add submodules to python's working directory:
```
./third_party/fms-extras
./third_party/foundation-model-stack
./third_party/MeshAnythingV2
```
3. Download weights from <a href="https://drive.google.com/drive/folders/15_na99w0ujwA-62SmhlZQs7Yra8woSYg?usp=sharing"><img src="https://img.shields.io/badge/Weights-GoogleDrive-blue?logo=google%20drive"></a> and put under `pretrained`.

## Usage

### You need a (virtual) display to run the code
```bash
# skip this if you have a physical display.
DISPLAY_PORT=1001
Xvfb :$DISPLAY_PORT -screen 0 1024x768x24 &
export DISPLAY=:$DISPLAY_PORT
```

### Gradio Demo
Start the gradio app with the command:
```bash
python demo/gradio_demo.py
```
It is recommended to use a tablet or a sketchpad to edit the sketch.

### Training addition and deletion networks
To train the networks on your data, first implement a dataset module and put under `meshpad/dataset`. We provide a sample dataset implementation in `meshpad/dataset/obj_folder_dataset.py`. Then run the following commands to train, the weights are initialized from our pre-trained checkpoints.

```bash
# addition network training
accelerate launch --multi_gpu \
    train_addition.py \
    --checkpoint_dir <output_dir_name> \
    --batchsize_per_gpu 7 \
    --gradient_accumulation_steps 2 \
    --dataset <your_dataset_implementation> \
    --data_root <your_dataset_dir>

# deletion network training
accelerate launch --multi_gpu \
    train_deletion.py \
    --checkpoint_dir <output_dir_name> \
    --batchsize_per_gpu 8 \
    --gradient_accumulation_steps 1 \
    --dataset <your_dataset_implementation> \
    --data_root <your_dataset_dir>
```

We provide a dummy dataset in `data/dummy`. Run the following commands to test the training code:
```bash
python train_addition.py
python train_deletion.py
```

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