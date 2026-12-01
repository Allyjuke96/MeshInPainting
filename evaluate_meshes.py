# Copyright (c) 2026.
"""Evaluation of a frozen model on a split, with log of the use of the test.

**How to use the test without burning it.** The two acts are separated on purpose:

  1. Generate python generate_meshes.py --split val --classes ... \\
                            --weights output/RUN/addition.pth --outdir demo/outputs/name
  2. measure python evaluate_meshes.py --folder demo/outputs/name \\
                            --args output/RUN/args.yaml --split val --class_id ...

The costly (generate) and irreversible step (use the whole
(retained) remain distinct, and each passes from the guard: use the test
requires to write it twice, and twice ends in TEST_USAGE.csv.

**Because CD and IOU are not enough.**Measured on 24/09/2026: generated meshes are
~180 components disconnected instead of a surface, with the largest component
5% against 96% of the real. Chamfer, IOU, LPIPS, CLIP and FID score points
on a surface and **does not distinguish a single area from one hundred and eighty
They say where the geometry is, never if it's together.
calculate also connected components, the largest component share and
continuity of the stripes.
"""

import argparse
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))
# third_party is not installed as a package and path_injector.py doesn't work (it builds pointed
# names instead of paths), so it should be added here.
sys.path.insert(0, str(ROOT_DIR / "third_party" / "MeshAnythingV2"))
sys.path.insert(0, str(ROOT_DIR / "third_party"))

import numpy as np
import torch
import trimesh
import yaml
from meshpad.utils.checkpoint_config import read_args_file
from PIL import Image
from scipy.spatial import cKDTree

from meshpad.dataset.obj_folder_dataset import Dataset
from meshpad.utils.pyrender_sketch import angle2location, init_renderer, render_depth_and_normals
from meshpad.engine_addition import FIXED_VIEW_ANGLES
from meshpad.utils.split_guard import announce

NS, PITCH = 5000, 1 / 16


# geometric
def chamfer(a, b):
    pa, _ = trimesh.sample.sample_surface(a, NS)
    pb, _ = trimesh.sample.sample_surface(b, NS)
    return (np.mean(cKDTree(pb).query(pa)[0] ** 2)
            + np.mean(cKDTree(pa).query(pb)[0] ** 2)) * 1000


def iou_voxel(a, b):
    pa, _ = trimesh.sample.sample_surface(a, NS * 2)
    pb, _ = trimesh.sample.sample_surface(b, NS * 2)
    ka = set(map(tuple, np.floor(pa / PITCH).astype(int)))
    kb = set(map(tuple, np.floor(pb / PITCH).astype(int)))
    u = len(ka | kb)
    return 100.0 * len(ka & kb) / u if u else 0.0


# ------------------------------------------------------------- topologiche
class _UF:
    def __init__(s, n): s.p = list(range(n))
    def f(s, x):
        while s.p[x] != x:
            s.p[x] = s.p[s.p[x]]; x = s.p[x]
        return x
    def u(s, a, b):
        ra, rb = s.f(a), s.f(b)
        if ra != rb: s.p[ra] = rb


def strips_from_sequence(seq, separator=128, bos=129, eos=130, pad=-1):
    """Average length of the stripes of a ground truth, from AMT tokens.

    A strip is the stretch between two separators: the first three vertices form
    a triangle, each next vertex adds one. It's the only way
    correct to measure the stripes of a real mesh, because order of
    generation lives in tokens and NOT in .obj file, where the order of faces
    is the arbitrary one with which they were written.
    """
    lengths, buf, n_vert = [], [], 0

    def close_group():
        nonlocal n_vert
        if n_vert >= 3:
            lengths.append(n_vert - 2)
        n_vert = 0

    for t in seq:
        t = int(t)
        if t == pad or t == eos:
            break
        if t == bos:
            continue
        if t == separator:
            close_group(); buf = []; continue
        buf.append(t)
        if len(buf) == 3:
            buf = []; n_vert += 1
    close_group()
    return float(np.mean(lengths)) if lengths else None


def topology(mesh, valid_order=True):
    """Connected components by edge, after exact union of the coincident vertices.

    Merge is required: generated meshes are saved with process=False,
    then two stripes touching each other have duplicate vertices and would result
    Disconnect. Measured: the union moves the count only by 2%, but without
    Checking the number would not be defensible.

    `valid_orderIt says if the order of faces in the file is that of
    generation. It is for GENERATE meshes, because the.obj is written of
    followed by the token stream. For a TRUTH GROUP read from disk NO, and the
    strip statistics would mean nothing: measured on real meshes
    would give ~1,2 against 4,57 true, making the ground truth look more
    fragmented generations. valid_order=False stripes don't
    calculate and use strips_from_sequence() on tokens.
    Components and share of the major do NOT depend on the order: remain valid
    either way.
    """
    V = np.asarray(mesh.vertices)
    F = np.asarray(mesh.faces)
    if len(F) < 2:
        return dict(components=len(F), largest_share=1.0 if len(F) else 0.0,
                    largest_abs=len(F), triangles_isolated=len(F),
                    mean_strip_length=(float(len(F)) if valid_order else None))
    field_keys = np.rint((V + 0.5) * 127).astype(np.int64)
    _, inv = np.unique(field_keys, axis=0, return_inverse=True)
    Fm = inv[F]
    ok = (Fm[:, 0] != Fm[:, 1]) & (Fm[:, 1] != Fm[:, 2]) & (Fm[:, 0] != Fm[:, 2])
    Fm = Fm[ok]
    if len(Fm) < 2:
        return dict(components=len(Fm), largest_share=0.0,
                    largest_abs=len(Fm), triangles_isolated=len(Fm),
                    mean_strip_length=(float(len(Fm)) if valid_order else None))

    uf, edge_id = _UF(len(Fm)), {}
    for i, t in enumerate(Fm):
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            k = (min(a, b), max(a, b))
            if k in edge_id: uf.u(i, edge_id[k])
            else: edge_id[k] = i
    from collections import Counter
    groups = Counter(uf.f(i) for i in range(len(Fm)))
    isolated = sum(1 for v in groups.values() if v == 1)

    # stripes: lines of consecutive faces adjacent to edges
    def sp(t): return {(min(t[0],t[1]),max(t[0],t[1])),
                       (min(t[1],t[2]),max(t[1],t[2])),
                       (min(t[0],t[2]),max(t[0],t[2]))}
    strips = None
    if valid_order:
        lengths, current = [], 1
        for i in range(1, len(Fm)):
            if sp(Fm[i]) & sp(Fm[i - 1]): current += 1
            else: lengths.append(current); current = 1
        lengths.append(current)
        strips = float(np.mean(lengths))

    return dict(components=len(groups),
                largest_share=max(groups.values()) / len(Fm),
                # ABSOLUTE dimension of the major component: the share is a ratio and remains
                # firm when the numerator and denominator grow together, hiding just the
                # improvement that you see with the eye. See comparison 150 vs 500 epochs.
                largest_abs=max(groups.values()),
                triangles_isolated=isolated,
                mean_strip_length=strips)


# ------------------------------------------------------------------ render
def render_item(mesh, renderer, location, size=224):
    try:
        m = mesh.copy(); v = np.asarray(m.vertices)
        b = np.array([v.min(0), v.max(0)]); c = (b[0] + b[1]) / 2
        m.vertices = (v - c) / (np.linalg.norm(b[1] - b[0]) + 1e-9)
        depth, normal, _, _ = render_depth_and_normals(m, renderer, location)
    except Exception:
        return Image.new("RGB", (size, size), (255, 255, 255))
    n = np.asarray(normal, dtype=np.float32)
    if n.ndim == 2: n = np.stack([n] * 3, -1)
    if n.min() < -0.01: n = n * 0.5 + 0.5
    n = np.clip(n, 0, 1); n[np.asarray(depth) <= 1e-3] = 1.0
    return Image.fromarray((n * 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)


# readable names of ShapeNet synsets present on this dataset. Without this the CSV only carries
# the numerical id and must be crossed by hand at each reading.
CLASS_NAMES = {
    "02691156": "airplane", "02747177": "trash_bin", "02773838": "bag",
    "02801938": "basket", "02808440": "bathtub", "02818832": "bed",
    "02828884": "bench", "02843684": "birdhouse",
    "02871439": "bookshelf", "02876657": "bottle", "02880940": "bowl",
    "02924116": "bus", "02933112": "cabinet", "02942699": "camera",
    "02946921": "can", "02954340": "cap", "02958343": "car",
    "02992529": "cellphone", "03001627": "chair", "03046257": "clock",
    "03085013": "keyboard", "03207941": "dishwasher", "03211117": "display",
    "03261776": "earphones", "03325088": "faucet", "03337140": "file_cabinet",
    "03467517": "guitar", "03513137": "helmet", "03593526": "jar",
    "03624134": "knife", "03636649": "lamp", "03642806": "laptop",
    "03691459": "loudspeaker", "03710193": "mailbox",
    "03759954": "microphone", "03761084": "microwave",
    "03790512": "motorcycle", "03797390": "mug", "03928116": "piano",
    "03938244": "pillow", "03948459": "pistol", "03991062": "flowerpot",
    "04004475": "printer", "04074963": "remote_control", "04090263": "rifle",
    "04099429": "rocket", "04225987": "skateboard", "04256520": "sofa",
    "04330267": "stove", "04379243": "table", "04401088": "telephone",
    "04460130": "tower", "04468005": "train", "04530566": "watercraft",
    "04554684": "washer",
}


def class_of(ds, i, fallback=None):
    """Class id of mesh i, taken from the path in the dataset.

    It's because with a multi-class filter the topic --class_id contains
    the entire list: writing it on each line makes the CSV unreadable and does not say
    on which class the line has been calculated.
    """
    try:
        return ds.obj_paths[i].relative_to(ds.data_root).parts[0]
    except Exception:
        return (fallback or "all")


def name_of(ds, i):
    """Object id. In ShapeNet each file is called model_normalized.obj,
    So the stem doesn't identify anything. The id is the folder that contains it."""
    try:
        # <split>/<synset>/<id object>/modelels/model_normalized.obj
        rel = ds.obj_paths[i].relative_to(ds.data_root).parts
        return rel[1] if len(rel) > 1 else ds.obj_paths[i].stem
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", required=True,
                    help="generated mesh folder (NN_gen.obj)")
    ap.add_argument("--args", required=True,
                    help="args.yaml of the run that produced them")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"],
                    help="split from which to read the ground truth. "
                         "the set retained and is noted in TEST_USAGE.csv")
    ap.add_argument("--class_id", default=None, help="class id ShapeNet, if filtered")
    ap.add_argument("--n", type=int, default=30, help="how many indices to examine")
    ap.add_argument("--max_faces", type=int, help="Override the saved face limit (inclusive)")
    ap.add_argument("--data_root", default="../../processed_dataset_real")
    ap.add_argument("--out", default=None, help="Output CSV")
    ap.add_argument("--perceptual", action="store_true",
                    help="calculates also LPIPS, CLIP and FID (Requires free GPU)")
    a = ap.parse_args()

    announce(a.split, reason=f"final evaluation of {a.folder}", weights=a.args)

    cfg = read_args_file(a.args)
    if a.max_faces is not None:
        cfg.max_faces = a.max_faces
    cfg.data_root = a.data_root
    cfg.no_aug = True
    cfg.classes = a.class_id
    ds = Dataset(cfg, a.split)

    renderer = init_renderer()
    location = angle2location(*FIXED_VIEW_ANGLES)

    lp = cm = cp = None
    if a.perceptual:
        import lpips
        from transformers import CLIPProcessor, CLIPModel
        lp = lpips.LPIPS(net="vgg").cuda().eval()
        cp = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        cm = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").cuda().eval()
        import torchvision.transforms as T
        tl = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                        T.Normalize((.5,) * 3, (.5,) * 3)])

    rows, IG, IT = [], [], []
    for i in range(a.n):
        p = Path(a.folder) / f"{i:02d}_gen.obj"
        if not p.exists():
            continue
        try:
            gen = trimesh.load(str(p), force="mesh", process=False)
            if not len(gen.faces):
                continue
            d = ds[i]
            v, f = d["vertices"], d["faces"]
            gt = trimesh.Trimesh(vertices=v[v[:, 0] != -1],
                                 faces=f[f[:, 0] != -1], process=False)
        except Exception as e:
            print(f"  [{i}♪ Jumped ♪ {type(e).__name__}")
            continue

        # The generated has the order of generation in the file; the ground truth does not: its
        # stripes count on tokens, not on the faces of the.obj.
        tg = topology(gen, valid_order=True)
        tt = topology(gt, valid_order=False)
        reference_strips = strips_from_sequence(d["sequence"])
        r = {
            "folder": Path(a.folder).name, "split": a.split,
            "class_id": class_of(ds, i, a.class_id),
            "class_name": CLASS_NAMES.get(class_of(ds, i, a.class_id), "?"),
            "item_name": name_of(ds, i), "index": i,
            "cd": round(chamfer(gen, gt), 4),
            "iou": round(iou_voxel(gen, gt), 4),
            "generated_faces": len(gen.faces), "reference_faces": len(gt.faces),
            "components_gen": tg["components"], "components_gt": tt["components"],
            "largest_abs_gen": tg["largest_abs"],
            "largest_abs_gt": tt["largest_abs"],
            "share_largest_gen": round(tg["largest_share"], 4),
            "share_largest_gt": round(tt["largest_share"], 4),
            "isolated_gen": tg["triangles_isolated"],
            "strips_gen": round(tg["mean_strip_length"], 3) if tg["mean_strip_length"] else "",
            "reference_strips": round(reference_strips, 3) if reference_strips else "",
            "lpips": "", "clip": "",
        }
        if a.perceptual:
            ig, it = render_item(gen, renderer, location), render_item(gt, renderer, location)
            IG.append(ig); IT.append(it)
            with torch.no_grad():
                r["lpips"] = round(lp(tl(ig).unsqueeze(0).cuda(),
                                      tl(it).unsqueeze(0).cuda()).item(), 4)
                inp = cp(images=[ig, it], return_tensors="pt").to("cuda")
                ft = cm.get_image_features(**inp)
                ft = ft / ft.norm(dim=-1, keepdim=True)
                r["clip"] = round(float(ft[0] @ ft[1].T), 4)
        rows.append(r)

    if not rows:
        print("No valid mesh: nothing to write.")
        return

    fid = ""
    if a.perceptual and len(IG) >= 2:
        from torchmetrics.image.fid import FrechetInceptionDistance
        import torchvision.transforms as T
        tf = T.Compose([T.Resize((299, 299)), T.PILToTensor()])
        m = FrechetInceptionDistance(feature=2048, normalize=True).cuda()
        m.update(torch.stack([tf(x) for x in IT]).cuda(), real=True)
        m.update(torch.stack([tf(x) for x in IG]).cuda(), real=False)
        fid = round(float(m.compute().item()), 2)

    med = lambda k: float(np.median([x[k] for x in rows if x[k] != ""]))
    # DEFECTED CORRECT on 29/09: the synthesis was born from dict(rows[0]) and then updated only
    # the mediated keys. The other faces - gen, gt, isolate_gen faces - remained those of the
    # FIRST mesh, presented as if they were aggregate. Plausible and false numbers. Now you
    # median all the numerical columns and the remaining ones empty instead of lying.
    summary = {k: "" for k in rows[0]}
    for k in ("folder", "split"):   # the class varies by line: the median summary leaves this field empty
        summary[k] = rows[0][k]
    for k in ("generated_faces", "reference_faces", "isolated_gen", "largest_abs_gen", "largest_abs_gt"):
        if k in rows[0]:
            summary[k] = round(med(k), 1)
    summary.update({"index": "MEDIAN_VALUE", "cd": round(med("cd"), 4),
                    "iou": round(med("iou"), 4),
                    "components_gen": round(med("components_gen"), 1),
                    "components_gt": round(med("components_gt"), 1),
                    "share_largest_gen": round(med("share_largest_gen"), 4),
                    "share_largest_gt": round(med("share_largest_gt"), 4),
                    "strips_gen": round(med("strips_gen"), 3),
                    "reference_strips": round(med("reference_strips"), 3),
                    "lpips": round(med("lpips"), 4) if a.perceptual else "",
                    "clip": round(med("clip"), 4) if a.perceptual else ""})

    out = a.out or str(ROOT_DIR / "metrics_csv" /
                       f"{Path(a.folder).name}__{a.split}.csv")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) + ["fid"]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            r["fid"] = ""
            w.writerow(r)
        summary["fid"] = fid
        w.writerow(summary)

    print(f"\n  n={len(rows)}  split={a.split}")
    print(f"  Median CD {summary['cd']:.2f}   IoU {summary['iou']:.2f}%")
    print(f"  components generated {summary['components_gen']}  against real {summary['components_gt']}")
    print(f"  major component  {summary['share_largest_gen']*100:.1f}% vs.  {summary['share_largest_gt']*100:.1f}%")
    print(f"  strips      {summary['strips_gen']}  versus  {summary['reference_strips']}")
    if a.perceptual:
        print(f"  LPIPS {summary['lpips']}  CLIP {summary['clip']}  FID {fid}")
    print(f"\n  written in {out}")


if __name__ == "__main__":
    main()
