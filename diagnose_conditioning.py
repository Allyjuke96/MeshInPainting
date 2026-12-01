"""
Where you lose the image signal.

Ablation has shown that permuting sketches does not change loss.
script looks inside the air conditioning path to figure out where
the information disappears:

  1. RADIO distinguishes objects? -> cosine similarity between the original features
  2. Do the projections keep it? -> same measure after cond_proj + vision_norm
  3. Are the stairs compatible? -> Embedded image standard vs token mesh

Usage (from MeshInPainting folder, env conda meshpad):

    export PYOPENGL_PLATFORM=egl
    python diagnose_conditioning.py --weights output/train_08_10-28-09/addition.pth
"""

import argparse
import importlib
from pathlib import Path

import torch

from meshpad.engine_addition import make_view_kwargs, postprocess_data_dict
from meshpad.utils.auto_load_model import load_add_model, read_args_file
from meshpad.utils.pyrender_sketch import init_renderer


def offdiag_cos(x):
    """Cosine average similiarity between different samples. x: [B, D]."""
    x = torch.nn.functional.normalize(x.float(), dim=-1)
    sim = x @ x.T
    b = sim.shape[0]
    off = sim[~torch.eye(b, dtype=torch.bool, device=sim.device)]
    return off.mean().item(), off.min().item(), off.max().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--split", default="val", choices=["train", "val", "test"],
                    help="as a light split. "
                         "and is noted in TEST_USAGE.csv")
    a = ap.parse_args()

    from meshpad.utils.split_guard import announce
    announce(a.split, reason="diagnosis of conditioning", weights=a.weights)

    ckpt = Path(a.weights)
    args = read_args_file(ckpt.parent / "args.yaml")

    model = load_add_model(a.weights)
    model = model.float().cuda()
    model.eval()

    dataset = importlib.import_module(f"meshpad.dataset.{args.dataset}").Dataset(
        args, split_set=a.split
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=a.batch_size, shuffle=False, drop_last=True, num_workers=2
    )
    renderer = init_renderer()

    batch = next(iter(loader))
    batch = postprocess_data_dict(batch, dataset, renderer,
                                  generation_prob=args.generation_prob,
                                  **make_view_kwargs(args))
    image = batch["image"].cuda()

    print(f"\nimages: {tuple(image.shape)}  range [{image.min():.2f}, {image.max():.2f}]")
    # How much pixels differ between them? (baseline: if the images were equal, the features
    # should also be, and the test would say nothing)
    m, lo, hi = offdiag_cos(image.flatten(1))
    print(f"  1. PIXEL raw so average {m:.4f}  [{lo:.4f}, {hi:.4f}]")

    with torch.no_grad():
        g, s = model.vision_tower(image)
        print(f"  RADIO -> global {tuple(g.shape)}  spatial {tuple(s.shape)}")
        m, lo, hi = offdiag_cos(s.flatten(1).float())
        print(f"  2. RADIO FEATURES so average {m:.4f}  [{lo:.4f}, {hi:.4f}]")

        enc = model.process_image(image=image)          # [B, 199, 768]
        m, lo, hi = offdiag_cos(enc.flatten(1))
        print(f"  3. AFTER cond_proj+norm cosine mean {m:.4f}  [{lo:.4f}, {hi:.4f}]")

        # scale: are the image embeds comparable to those of token mesh?
        ids = batch["id_sequence"][:, :64].clamp(0, 15).cuda().long()
        seq = batch["sequence"][:, :64].clamp(0, 127).cuda().long() + 3
        tok = model.transformer.model.embed_tokens(seq)
        pos = model.transformer.token_embed_positions(input_ids=seq, face_ids=ids)
        mesh_emb = tok + pos

        n_img = enc.norm(dim=-1).mean().item()
        n_mesh = mesh_emb.norm(dim=-1).mean().item()
        print(f"\n  4. SCALE average standard for tokens:")
        print(f"       embed image {n_img:8.3f}")
        print(f"       embed mesh     {n_mesh:8.3f}   -> ratio {n_img/max(n_mesh,1e-9):.1f}x")

    print("\n--- read ---")
    print("So ~1.00 = the samples are indistinguishable at that point of the path.")
    print("The first point where similarity spatters at ~1 is where the signal dies.")


if __name__ == "__main__":
    main()
