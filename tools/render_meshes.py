"""Make comparison JPGs for a folder of already produced generations.

It serves when the generation was launched with --max_images 0: the .obj are there,
no images. Rebuilds the dataset in the same order (index in the name of
file is the index in ds) and renders ground truth and generation from the same camera
fixed used by generate_mesh_comparison_overfit, so the prospectuses are comparable.

    export PYOPENGL_PLATFORM=egl
    python tools/render_meshes.py --weights output/_g_revolution/addition.pth \
        --folder demo/outputs/SHAPE_INFO_revolution --split val
"""

import argparse
import importlib
import sys
from pathlib import Path

# launched as tools/render_meshes.py: sys.path[0] is tools/, not root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import trimesh
from PIL import Image
from torch.utils.data._utils.collate import default_collate

from generate_meshes import normals_to_image
from meshpad.engine_addition import FIXED_VIEW_ANGLES, make_view_kwargs, postprocess_data_dict
from meshpad.utils.auto_load_model import read_args_file
from meshpad.utils.pyrender_sketch import angle2location, init_renderer

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--folder", required=True)
ap.add_argument("--split", default="val")
a = ap.parse_args()

args = read_args_file(Path(a.weights).parent / "args.yaml")
args.fixed_view = True
out = Path(a.folder)

ds = importlib.import_module(f"meshpad.dataset.{args.dataset}").Dataset(args, split_set=a.split)
renderer = init_renderer()
location = angle2location(*FIXED_VIEW_ANGLES)
view = make_view_kwargs(args)

indices = sorted(int(p.name[:2]) for p in out.glob("*_gen.obj"))
print(f"[*] {len(indices)} mesh to render in {out}")

for i in indices:
    batch = default_collate([ds[i]])
    batch = postprocess_data_dict(batch, ds, renderer, generation_prob=0.0, **view)
    gt = ds.get_mesh(batch["vertices"][0].cpu().numpy(), batch["faces"][0].cpu().numpy())
    normals_to_image(gt, renderer, location).save(out / f"{i:02d}_gt.jpg", quality=88)
    gm = trimesh.load(out / f"{i:02d}_gen.obj", process=False)
    normals_to_image(gm, renderer, location).save(out / f"{i:02d}_gen.jpg", quality=88)
    print(f"  [{i:02d}] {ds.names[i][:18]:<18} gt {len(gt.faces):5d} | gen {len(gm.faces):5d}")

print(f"\nimages in {out}")
