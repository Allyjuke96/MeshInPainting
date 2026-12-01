"""
Ablation on visual conditioning.

Question: The LLM is using the sketch, or it's just predicting the margins of
dataset?

Method: the loss on a batch is calculated under three conditions, equal to the whole
rest (same meshes, same sketches, same pattern, no training):

  1. CORRECT - every mesh with its own sketch
  2. PERMUTED - each mesh with the sketch of another batch mesh
  3. WHITE - none sketch (white uniform image)

If the loss doesn't get worse from 1 to 2 and 3, the model is ignoring
the image and plateau is not a problem of capacity.

Usage (from MeshInPainting folder, with the env conda meshpad active):

    export PYOPENGL_PLATFORM=egl
    python image_ablation.py --weights output/train_08_10-28-09/addition.pth

"""

import argparse
import importlib

import torch
import torch.nn.functional as F

from meshpad.engine_addition import compute_loss_and_acc, make_view_kwargs, postprocess_data_dict
from meshpad.utils.auto_load_model import load_add_model, load_speculator, read_args_file
from meshpad.utils.pyrender_sketch import init_renderer

from pathlib import Path


# same categories used in compute_loss_and_acc
X_IDS = [4, 7, 10, 13]
Y_IDS = [5, 8, 11, 14]
Z_IDS = [6, 9, 12, 15]
SEPARATOR_ID = 131


def per_axis_stats(pred_for_loss, label, face_label):
    """Cross-entropy and accuracy separated by format / X / Y / Z."""
    logits = pred_for_loss.float()
    is_geom = (label >= 3) & (label < SEPARATOR_ID)
    masks = {
        "fmt": (label == SEPARATOR_ID) | (label == 1) | (label == 0),
        "X": torch.isin(face_label, torch.tensor(X_IDS, device=face_label.device)) & is_geom,
        "Y": torch.isin(face_label, torch.tensor(Y_IDS, device=face_label.device)) & is_geom,
        "Z": torch.isin(face_label, torch.tensor(Z_IDS, device=face_label.device)) & is_geom,
    }
    loss_mask = masks["fmt"] | is_geom

    safe = label.clone()
    safe[(safe >= logits.size(-1)) | (~loss_mask)] = 0
    ce = F.cross_entropy(logits.permute(0, 2, 1), safe, reduction="none")
    correct = (logits.argmax(dim=-1) == label).float()

    out = {}
    for name, m in masks.items():
        m = m & loss_mask
        n = m.sum()
        if n == 0:
            out[name] = (float("nan"), float("nan"), 0)
        else:
            out[name] = ((ce * m).sum().item() / n.item(),
                         (correct * m).sum().item() / n.item(),
                         int(n.item()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="path of addition.pth")
    ap.add_argument("--spec_weights", default=None,
                    help="speculator.pth; if absent you look next to the weights")
    ap.add_argument("--batches", type=int, default=4, help="how many batch mediating")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--split", default="val", choices=["train", "val", "test"],
                    help="as a light split. "
                         "and is noted in TEST_USAGE.csv")
    args_cli = ap.parse_args()

    from meshpad.utils.split_guard import announce
    announce(args_cli.split,
             reason="ablation on the conditioning image",
             weights=args_cli.weights)

    free, total = torch.cuda.mem_get_info()
    print(f"[*] Free GPU: {free/2**30:.1f} GB on {total/2**30:.1f} GB")
    if free < 5 * 2**30:
        print("    !! Less than 5 GB free: if there is a training in progress you risk an OOM.")

    ckpt = Path(args_cli.weights)
    args = read_args_file(ckpt.parent / "args.yaml")
    print(f"[*] Config of the run: dataset={args.dataset} classes={getattr(args, 'classes', None)}")

    # model_name
    model = load_add_model(args_cli.weights)
    model = model.float().cuda()   # load_add_model ago .half(): back to fp32 + autocast
    model.eval()                   # N.B.: don't chain, MeshPadBase.train() returns self only after the fix

    spec_path = args_cli.spec_weights or str(ckpt.parent / "speculator.pth")
    speculator = load_speculator(spec_path).cuda()
    speculator.eval()

    # records
    dataset = importlib.import_module(f"meshpad.dataset.{args.dataset}").Dataset(
        args, split_set=args_cli.split
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args_cli.batch_size, shuffle=False,
        drop_last=True, num_workers=2,
    )
    renderer = init_renderer()

    conditions = ["corrected", "permutato", "white"]
    totals = {c: {k: [0.0, 0.0] for k in ["fmt", "X", "Y", "Z"]} for c in conditions}
    loss_tot = {c: [] for c in conditions}
    n_done = 0

    for batch in loader:
        if n_done >= args_cli.batches:
            break
        batch = postprocess_data_dict(batch, dataset, renderer,
                                      generation_prob=args.generation_prob,
                                  **make_view_kwargs(args))
        batch = {k: (v.cuda() if isinstance(v, torch.Tensor) else v)
                 for k, v in batch.items()}
        img = batch["image"]
        if img.shape[0] < 2:
            print("    batch too small to permutate, jump")
            continue

        variants = {
            "corrected": img,
            # roll of 1: each mesh receives the sketch of the previous
            "permutato": torch.roll(img, shifts=1, dims=0),
            "white": torch.ones_like(img),
        }

        for cond, image in variants.items():
            batch["image"] = image
            with torch.no_grad():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(batch, with_speculator=True)
                    res = compute_loss_and_acc(args, out, speculator)
            loss, _, _, _, _, _, _, _, label, face_label, pred_for_loss = res
            loss_tot[cond].append(loss.item())
            for k, (ce, acc, n) in per_axis_stats(pred_for_loss, label, face_label).items():
                if n:
                    totals[cond][k][0] += ce
                    totals[cond][k][1] += acc

        batch["image"] = img
        n_done += 1
        print(f"    batch {n_done}/{args_cli.batches} done")

    if n_done == 0:
        print("No elaborate batches.")
        return

    def avg(c, k, i):
        return totals[c][k][i] / n_done

    print(f"\n=== ABLATION ON THE PACKAGING ({n_done} batch from {args_cli.batch_size}, split {args_cli.split}) ===\n")
    print(f"{'condition':<12} {'loss':>8} | {'CE_X':>7} {'acc_X':>7} | {'CE_Y':>7} {'acc_Y':>7} | {'CE_fmt':>7}")
    print("-" * 74)
    for c in conditions:
        lt = sum(loss_tot[c]) / len(loss_tot[c])
        print(f"{c:<12} {lt:8.4f} | {avg(c,'X',0):7.4f} {avg(c,'X',1)*100:6.2f}% | "
              f"{avg(c,'Y',0):7.4f} {avg(c,'Y',1)*100:6.2f}% | {avg(c,'fmt',0):7.4f}")

    base = sum(loss_tot["corrected"]) / n_done
    print("\n--- verdict ---")
    for c in ["permutato", "white"]:
        d = sum(loss_tot[c]) / n_done - base
        dx = avg(c, "X", 0) - avg("corrected", "X", 0)
        print(f"{c:<10} loss {d:+.4f} ({d/base*100:+.2f}%) | CE_X {dx:+.4f}")
    worse = max(sum(loss_tot[c]) / n_done - base for c in ["permutato", "white"])
    if worse < 0.01 * base:
        print("\n=> The model ignores the image: the loss does not change by removing or")
        print("   The plateau is not a capacity limit, but it's not an option.")
        print("   is the path of conditioning that does not bring information.")
    elif worse < 0.10 * base:
        print("\n=> The conditioning affects very little (<10%).")
        print("   almost everything on the margins of Tokenization.")
    else:
        print("\n=> The US model image: breaking the conditioning worsens the")
        print("   loss in a net way. The ceiling is to be searched elsewhere (capacity or")
        print("   formulation of the task).")


if __name__ == "__main__":
    main()
