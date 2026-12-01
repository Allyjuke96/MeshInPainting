"""Resource profile of the two models, with the same meter.

Measure what a paper must declare: parameters (total, training,
frozen), peak inference GPU memory, mesh time, token per second
and an estimate of FLOPs. The estimate is declared as such: for a decoder
autogressive value ~2N per parameter per token generated, neglecting the
quadratic term of attention, which at these lengths (< 2000 token) weighs
The encoder counts only once.

Protocol: batch 1, one mesh at a time, only the generation is timed,
the first --discard_item Throw in because they pay for kernel compilation.

    python tools/profile_resources.py --model_name ours --n 20
    python tools/profile_resources.py --model_name ma2    --n 20
"""
import argparse, importlib, json, os, sys, time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "third_party" / "MeshAnythingV2"))

import numpy as np
import torch
import trimesh

from meshpad.utils.auto_load_model import read_args_file
from meshpad.utils.data_utils import normalize_vertices

ap = argparse.ArgumentParser()
ap.add_argument("--model_name", choices=["ours", "ma2"], required=True)
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--discard_item", type=int, default=3)
ap.add_argument("--out", default=None)
ap.add_argument("--weights", default="output/ss_ctrl/addition.pth",
                help="which addition.pth profile (only --model_name Ours)")
ap.add_argument("--speculator", default=None,
                help="speculator.pth: Y and Z leave the speculator instead of "
                     "decoder (one forward per summit instead of three). "
                     "trained with --joint_speculator, where the head of the decoder "
                     "on Y and Z has never received gradient.")
a = ap.parse_args()

args = read_args_file("output/ss_ctrl/args.yaml")
args.augment = False
args.classes = (ROOT_DIR / "tools" / "classes32.txt").read_text().strip()
args.select = "balanced"; args.max_per_class = 2; args.min_per_class = 1
args.max_samples = None; args.face_limit_exclusive = 300; args.min_faces = 0; args.max_token = 0
ds = importlib.import_module(f"meshpad.dataset.{args.dataset}").Dataset(args, split_set="val")


def tally(model):
    per_block = {}
    for n, p in model.named_parameters():
        per_block[n.split(".")[0]] = per_block.get(n.split(".")[0], 0) + p.numel()
    tot = sum(per_block.values())
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return tot, frozen, dict(sorted(per_block.items(), key=lambda x: -x[1]))


torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
if a.model_name == "ours":
    from meshpad.engine_addition import make_view_kwargs, postprocess_data_dict
    from meshpad.utils.pyrender_sketch import init_renderer
    from torch.utils.data._utils.collate import default_collate
    from meshpad.utils.auto_load_model import load_add_model
    args.fixed_view = True
    model = load_add_model(a.weights).float().cuda().eval()
    _spec = None
    if a.speculator:
        from meshpad.utils.auto_load_model import load_speculator
        os.environ["MESHPAD_SPECULATOR"] = "1"
        _spec = load_speculator(a.speculator).float().cuda().eval()
        print(f"Speculator active by {a.speculator}")
    renderer = init_renderer(); view = make_view_kwargs(args)
    # the generator is what self-progressive work does; the vision tower spins once
    tot, cong, blocks = tally(model)
    n_decoder = blocks.get("transformer", 0)
else:
    import transformers.modeling_utils as _tmu
    _tmu.PreTrainedModel.to_bettertransformer = lambda self, *x, **k: self
    from MeshAnything.models.meshanything_v2 import MeshAnythingV2
    _cwd = os.getcwd()
    try:
        os.chdir(ROOT_DIR / "third_party" / "MeshAnythingV2")
        model = MeshAnythingV2.from_pretrained(str((ROOT_DIR / "external_weights" / "meshanything_v2").resolve()))
    finally:
        os.chdir(_cwd)
    model = model.cuda().eval()
    tot, cong, blocks = tally(model)
    n_decoder = blocks.get("transformer", 0)

print(f"\n=== {a.model_name} ===")
print(f"total parameters      {tot/1e6:8.1f} M")
print(f"  frozen           {cong/1e6:8.1f} M")
print(f"  trainable        {(tot-cong)/1e6:8.1f} M")
print(f"  decoder autoregr.   {n_decoder/1e6:8.1f} M")
for k, v in list(blocks.items())[:6]:
    print(f"    {k:<24} {v/1e6:8.1f} M")
after_loading = torch.cuda.memory_allocated() / 2**20
print(f"GPU memory after weight loading: {after_loading:.0f} MiB")


def point_cloud_data(m, n=8192):
    point_cloud, idx = m.sample(n, return_index=True)
    normals = m.face_normals[idx]
    bb = np.array([point_cloud.min(axis=0), point_cloud.max(axis=0)])
    point_cloud = point_cloud - (bb[0] + bb[1])[None, :] / 2
    point_cloud = point_cloud / np.abs(point_cloud).max() * 0.9995
    return np.concatenate([point_cloud, normals], axis=-1, dtype=np.float16)


torch.cuda.reset_peak_memory_stats()
rows = []
for i in range(min(a.n + a.discard_item, len(ds))):
    try:
        if a.model_name == "ours":
            batch = default_collate([ds[i]])
            batch = postprocess_data_dict(batch, ds, renderer, generation_prob=0.0, **view)
            batch = {k: (v.cuda() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            torch.cuda.synchronize(); t0 = time.perf_counter()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                gen = model.generate(batch, speculator=_spec)
            torch.cuda.synchronize(); dt = time.perf_counter() - t0
            seq = batch.get("gen_sequence")
            n_tok = int((seq[0] != -1).sum()) if seq is not None else 0
            n_face_count = int(torch.all(~torch.isnan(gen[0].reshape(-1, 9)), dim=1).sum())
        else:
            m = trimesh.load(ds.obj_paths[i], force="mesh")
            v, f = ds.sort_vertices_and_faces(normalize_vertices(m.vertices), m.faces)
            if v is None: continue
            pc = torch.from_numpy(point_cloud_data(trimesh.Trimesh(vertices=v, faces=f, process=False))).unsqueeze(0).cuda()
            torch.cuda.synchronize(); t0 = time.perf_counter()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                gen = model(pc, sampling=False)
            torch.cuda.synchronize(); dt = time.perf_counter() - t0
            n_face_count = int(torch.all(~torch.isnan(gen[0].reshape(-1, 9)), dim=1).sum())
            n_tok = n_face_count * 9 // 2          # estimate: AMT costs ~4,5 tokens per face
    except Exception as e:
        print(f"  [{i}] error {type(e).__name__}: {e}"); continue
    if i >= a.discard_item:
        rows.append((dt, n_tok, n_face_count))
        print(f"  [{i-a.discard_item:02d}] {dt:6.2f} s  {n_tok:5d} token  {n_face_count:4d} face_count")

peak = torch.cuda.max_memory_allocated() / 2**20
t = np.array([r[0] for r in rows]); tok = np.array([r[1] for r in rows], float)
fa = np.array([r[2] for r in rows], float)
ris = dict(model_name=a.model_name, n=len(rows),
           par_tot_M=round(tot/1e6, 1), par_frozen_M=round(cong/1e6, 1),
           par_trainable_M=round((tot-cong)/1e6, 1), par_decoder_M=round(n_decoder/1e6, 1),
           gpu_weights_MiB=round(after_loading), gpu_peak_MiB=round(peak),
           sec_per_mesh=round(float(np.median(t)), 2),
           token_s=round(float(np.median(tok/t)), 1),
           median_faces=round(float(np.median(fa))),
           gflops_per_mesh=round(float(2 * n_decoder * np.median(tok) / 1e9), 1),
           weights=a.weights, speculator=a.speculator,
           sec_per_face=round(float(np.median(t / np.maximum(fa, 1))), 3))
print(f"\n  Peak GPU memory   {peak:8.0f} MiB")
print(f"  time per mesh         {np.median(t):8.2f} s  (average {t.mean():.2f})")
print(f"  token per second       {np.median(tok/t):8.1f}")
print(f"  Mesh faces         {np.median(fa):8.0f}")
print(f"  seconds per face     {ris['sec_per_face']:8.3f}")
print(f"  Estimated GFLOPs per mesh    {ris['gflops_per_mesh']:8.1f}  (2N per token on the decoder)")
if a.out:
    Path(a.out).write_text(json.dumps(ris, indent=2))
    print(f"  -> {a.out}")
