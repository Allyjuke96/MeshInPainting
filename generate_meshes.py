"""Generate meshes and optional reference views from a dataset split."""

import argparse
import importlib
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image
from torch.utils.data._utils.collate import default_collate

from meshpad.engine_addition import FIXED_VIEW_ANGLES, make_view_kwargs, postprocess_data_dict
from meshpad.utils.auto_load_model import load_add_model, load_tree_model, read_args_file
from meshpad.utils.pyrender_sketch import angle2location, init_renderer, render_depth_and_normals


def normals_to_image(mesh, renderer, location, size=224):
    """Regular mesh-shaded renderer on white background."""
    try:
        m = mesh.copy()
        v = np.asarray(m.vertices)
        bounds = np.array([v.min(axis=0), v.max(axis=0)])
        centroid = (bounds[0] + bounds[1]) / 2
        diag = np.linalg.norm(bounds[1] - bounds[0])
        m.vertices = (v - centroid) / (diag + 1e-9)
        depth, normal, _, _ = render_depth_and_normals(m, renderer, location)
    except Exception as e:
        print(f"      Rendering failed: {e}")
        return Image.new("RGB", (size, size), (255, 255, 255))

    n = np.asarray(normal, dtype=np.float32)
    if n.ndim == 2:
        n = np.stack([n] * 3, axis=-1)
    if n.min() < -0.01:                       # [-1,1] to [0,1]
        n = n * 0.5 + 0.5
    n = np.clip(n, 0, 1)
    bg = np.asarray(depth) <= 1e-3
    n[bg] = 1.0
    img = Image.fromarray((n * 255).astype(np.uint8), mode="RGB")
    return img.resize((size, size), Image.LANCZOS)


def mesh_from_generation(coords):
    """[nf, 3, 3] continue -> trimesh, with the same cleanliness as the demo."""
    valid = torch.all(~torch.isnan(coords.reshape((-1, 9))), dim=1)
    coords = coords[valid]
    if len(coords) == 0:
        return None
    verts = coords.reshape(-1, 3).float().cpu().numpy()
    faces = np.arange(len(verts)).reshape(-1, 3)
    m = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    m.merge_vertices()
    m.update_faces(m.nondegenerate_faces())
    m.remove_unreferenced_vertices()
    try:
        m.fix_normals()
    except Exception:
        pass
    return m if len(m.faces) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data_root", help="Override the dataset path saved in args.yaml")
    ap.add_argument("--max_faces", type=int, help="Override the saved face limit (inclusive)")
    ap.add_argument("--speculator", default=None,
                    help="Matching speculator weights for joint-head models.")
    ap.add_argument("--tree", action="store_true",
                    help="Force tree decoding, normally inferred from the checkpoint configuration.")
    ap.add_argument("--max_steps", type=int, default=1700,
                    help="Maximum number of tree traversal steps.")
    ap.add_argument("--out", default="demo/outputs/overfit_comparison")
    ap.add_argument("--limit", type=int, default=None, help="Maximum number of objects to generate.")
    # ADD split: The script was born for overfitting, so it only looked at the train. For an
    # honest demonstration you need the test, where the model has not memorized.
    ap.add_argument("--split", default="train", choices=["train", "val", "test"],
                    help="Dataset split to use.")
    # camera: with fixed_view=false make_view_kwargs returns {} and the sketch comes from a
    # random chamber, while gt and generation are rendered by FIXED_VIEW_ANGLES. Visual
    # comparison becomes unreadable. By default here we force the fixed camera.
    ap.add_argument("--random_cam", action="store_true",
                    help="Use a randomly sampled camera.")
    # sample Originally generation is greety: MeshPadAdd.generate enters the branch with
    # do_sample=False (top_k and top_p are past but inert). If the distribution of the model has
    # collapsed on the most frequent bins (0, 1, 64, 127), the greedy falls in the first step
    # and does not come out anymore. With --sample we pass kwargs, then you enter the branch
    # that forwards **kwargs to HuggingFace and the sampling becomes really active.
    ap.add_argument("--sample", action="store_true",
                    help="Sample output tokens instead of greedy decoding.")
    # class choice The itera range(n) script on ordered routes, so without filter always ping
    # the first synset in numerical order: 02691156, aircraft, which are 1.8% of the train and
    # are made of thin surfaces and curves. With --classes you evaluate what the model really
    # saw (34.7% tables, 17.2% chairs).
    ap.add_argument("--classes", default=None, type=str,
                    help="Comma-separated ShapeNet class IDs.")
    # Image limit With 30 meshes per class, PNG/JPGs become hundreds and fill the disk without
    # serving anything: metrics read .objs, not images. The export of the.obj remains ALWAYS
    # active, only the renders are limited.
    ap.add_argument("--max_images", default=3, type=int,
                    help="Save preview images for the first N objects. Zero writes OBJ files only.")
    ap.add_argument("--seed", type=int, default=None,
                    help="Random seed for repeatable inputs and sampling.")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--top_p", type=float, default=0.95)
    # Repeatable input postprocess_data_dict applies Augment_sketch if it is not told
    # Augment=False: elastic deformation and random affine, each with a probability of 0.25.
    # Here it was not turned off, so each evaluation saw a different sketch for about half of
    # the objects (0.75^2 = 56% intact). Now it's off;
    ap.add_argument("--augment_sketch", action="store_true",
                    help="Enable random sketch augmentation.")
    # The point cloud (--cond_mode points) is also randomly sampled at each call. With
    # --input_cache the first use saves sketches and clouds of each object, subsequent uses read
    # them: all models evaluated with the same cache see exactly the same inputs.
    ap.add_argument("--input_cache", default=None,
                    help="Directory for storing and loading rendered inputs.")
    a = ap.parse_args()

    # The default is still "train": this script was created for visual inspection and is not a
    # dangerous entry point. But generating from the test consumes the retained set as measured
    # above, so even here use must be announced and recorded. See meshpad/utils/split_guard.py.
    from meshpad.utils.split_guard import announce
    announce(a.split, reason=f"generation in {a.out}", weights=a.weights)

    ckpt = Path(a.weights)
    args = read_args_file(ckpt.parent / "args.yaml")
    outdir = Path(a.out).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    if a.seed is not None:
        import random as _r
        _r.seed(a.seed); np.random.seed(a.seed)
        torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
        print(f"Seed fixed at {a.seed}")

    # The tree encoding has a model and a generated() of its own: the stack visit is not the
    # generated() of HuggingFace. All the rest of the dataset, render, obj export path, metrics
    # -- remains the same, so comparisons are comparable to those of other models.
    _tree = bool(getattr(a, "tree", False)) or bool(getattr(args, "tree_encoding_enabled", False))
    model = load_tree_model(a.weights) if _tree else load_add_model(a.weights)
    if _tree:
        print("Tree decoding uses a stack and runs one forward pass per step.")
    _spec = None
    if a.speculator:
        from meshpad.utils.auto_load_model import load_speculator
        _spec = load_speculator(a.speculator)
        _spec = _spec.float().cuda().eval()
        print(f"Loaded speculator from {a.speculator}")
    model = model.float().cuda()
    model.eval()

    # The filter classes must be applied BEFORE building the Dataset: the loader reads
    # args.classes in its __init___, not later.
    if a.data_root is not None:
        args.data_root = a.data_root
    if a.max_faces is not None:
        args.max_faces = a.max_faces
    if a.classes:
        args.classes = a.classes
    ds = importlib.import_module(f"meshpad.dataset.{args.dataset}").Dataset(args, split_set=a.split)
    renderer = init_renderer()
    location = angle2location(*FIXED_VIEW_ANGLES)
    # Without this, with fixed_view=false the sketch comes from a random room different from
    # that with which we render gt and generation.
    if not a.random_cam:
        args.fixed_view = True
    view = make_view_kwargs(args)

    n = len(ds) if a.limit is None else min(a.limit, len(ds))
    print(f"[*] {n} mesh, fixed camera {'active' if view else 'off'}\n")
    cache = None
    if a.input_cache:
        cache = Path(a.input_cache); cache.mkdir(parents=True, exist_ok=True)
        print(f"[*] Input cache: {cache} ({len(list(cache.glob('*.pt')))} already saved)")
    print(f"[*] Sketch augmentation: {'ACTIVE' if a.augment_sketch else 'disabled'}")

    rows = []
    for i in range(n):
        t0 = time.time()
        batch = default_collate([ds[i]])
        batch = postprocess_data_dict(batch, ds, renderer, generation_prob=0.0,
                                      augment=a.augment_sketch, **view)
        if cache is not None:
            f = cache / f"{i:02d}.pt"
            if f.exists():
                c = torch.load(f, map_location="cpu", weights_only=True)
                if c["name"] != ds.names[i]:
                    raise SystemExit(f"cache {f}: contains {c['name']}, expected {ds.names[i]}")
                batch["image"] = c["image"]
                if "point_cloud" in c:
                    batch["point_cloud"] = c["point_cloud"]
                if "point_cloud" in batch and "point_cloud" not in c:
                    raise SystemExit(f"Cache entry {f} was created by a sketch model and has no point cloud")
            else:
                c = {"name": ds.names[i], "image": batch["image"].cpu()}
                if "point_cloud" in batch:
                    c["point_cloud"] = batch["point_cloud"].cpu()
                torch.save(c, f)
        batch = {k: (v.cuda() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

        save_result_img = i < a.max_images

        # 1. sketch in input, exactly the tensioner that sees the model
        if save_result_img:
            img = batch["image"][0].cpu().numpy().transpose(1, 2, 0)
            Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(outdir / f"{i:02d}_input.png")

        # 2. ground truth, same room. The mesh is still used for face count and metrics, so it
        # is always built: you only skip the render.
        gt = ds.get_mesh(batch["vertices"][0].cpu().numpy(), batch["faces"][0].cpu().numpy())
        if save_result_img:
            normals_to_image(gt, renderer, location).save(outdir / f"{i:02d}_gt.jpg", quality=88)

        # 3. Generation Without kwargs you enter the greeny branch (do_sample=False); with
        # --sample you pass from the branch that forwards **kwargs, activating the sample.
        gen_kwargs = {}
        if a.sample:
            gen_kwargs = dict(do_sample=True, temperature=a.temperature,
                              top_k=a.top_k, top_p=a.top_p)
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if _tree:
                    _out = model.generate(batch, max_steps=a.max_steps,
                                          **gen_kwargs)
                    # same form [1, nf, 3, 3] expected mesh_from_generation
                    gen = torch.as_tensor(_out["face_count"], dtype=torch.float32)[None]
                    _steps = _out["steps"]
                else:
                    gen = model.generate(batch, speculator=_spec, **gen_kwargs)
        gm = mesh_from_generation(gen[0])
        ok = gm is not None
        if ok:
            # Obj exports ALWAYS: it is the only metric input
            gm.export(outdir / f"{i:02d}_gen.obj")
            if save_result_img:
                normals_to_image(gm, renderer, location).save(outdir / f"{i:02d}_gen.jpg", quality=88)
        elif save_result_img:
            Image.new("RGB", (224, 224), (255, 255, 255)).save(outdir / f"{i:02d}_gen.jpg")

        nf_gt, nf_gen = len(gt.faces), (len(gm.faces) if ok else 0)
        rows.append((i, ds.names[i], nf_gt, nf_gen, ok))
        print(f"  [{i:02d}] {ds.names[i][:18]:<18} gt {nf_gt:5d} faces "
              f"gen {nf_gen:5d} faces {'ok' if ok else 'EMPTY'} | {time.time()-t0:5.1f}s")

    print(f"\n{'idx':>3} {'item_name':<20} {'face_count gt':>9} {'face_count gen':>10} {'ratio':>9}")
    for i, item_name, g, p, ok in rows:
        r = f"{p/g*100:7.1f}%" if g else "     n/d"
        print(f"{i:>3} {item_name[:20]:<20} {g:9d} {p:10d} {r:>9}")
    val = [p / g for _, _, g, p, ok in rows if ok and g]
    if val:
        print(f"\nValid generated meshes: {sum(1 for r in rows if r[4])}/{len(rows)}")
        print(f"Mean face-count ratio: {np.mean(val)*100:.1f}%")
    print(f"\nimages in {outdir}")


if __name__ == "__main__":
    main()
