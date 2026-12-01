"""N-shaped table columns with a numerical summary line in the head.

Generalize table3: Columns are described from command line, each
with its folder and its CSV, so you can compare more than
two models or more conditions of the same model.
"""
import argparse, csv
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.image import imread

ap = argparse.ArgumentParser()
ap.add_argument("--gt", required=True, help="folder to take _gt.jpg from")
ap.add_argument("--columns", required=True,
                help="label of the folder (s) separated by ';'")
ap.add_argument("--indices", required=True)
ap.add_argument("--metric", default="f/v")
ap.add_argument("--title_text", required=True)
ap.add_argument("--subtitle", default="")
ap.add_argument("--out", required=True)
a = ap.parse_args()

SURF, INK, INK2, ALL = "#fcfcfb", "#0b0b0b", "#52514e", "#9c2a1f"
col = []
for spec in a.columns.split(";"):
    eti, cart, c = spec.split("|")
    col.append((eti, Path(cart), {r["index"]: r for r in csv.DictReader(open(c))}))
idx = [int(x) for x in a.indices.split(",")]
dgt = Path(a.gt)
rows = len(idx); nc = 1 + len(col)
# proportional head: with many lines a fixed margin crushes title and subtitle one on the other
alt = 2.35 * rows + 1.5
fig, ax = plt.subplots(rows, nc, figsize=(2.25 * nc, alt), facecolor=SURF)
ax = ax.reshape(rows, nc)
for b in ax.flat:
    b.set_axis_off(); b.set_facecolor(SURF)
for r, i in enumerate(idx):
    ax[r, 0].imshow(imread(dgt / f"{i:02d}_gt.jpg")); ax[r, 0].set_axis_off()
    if r == 0:
        ax[r, 0].set_title("reference", fontsize=9.5, color=INK, weight="bold", pad=7)
    gtf = next((v[str(i)]["reference_faces"] for _, _, v in col if str(i) in v), "")
    ax[r, 0].text(0.0, -0.06, f"[{i:02d}]  {gtf} face_count", transform=ax[r, 0].transAxes,
                  fontsize=7.5, color=INK, weight="bold", va="top")
    for k, (eti, cart, records) in enumerate(col):
        b = ax[r, k + 1]
        f = cart / f"{i:02d}_gen.jpg"
        if f.exists():
            b.imshow(imread(f))
        b.set_axis_off()
        if r == 0:
            b.set_title(eti, fontsize=9.5, color=INK, weight="bold", pad=7)
        s = records.get(str(i))
        if s:
            v = float(s[a.metric if a.metric in s else "iou"])
            red = v > 10
            b.text(0.5, -0.06,
                   f"{a.metric} {v:.1f}" + (" ⚠" if red else "") +
                   f" · {s['components_gen']} comp · {s['generated_faces']} face_count",
                   transform=b.transAxes, fontsize=7, color=(ALL if red else INK2),
                   weight=("bold" if red else "normal"), va="top", ha="center")
fig.suptitle(a.title_text, fontsize=13, color=INK, y=1 - 0.32 / alt)
if a.subtitle:
    fig.text(0.5, 1 - 0.95 / alt, a.subtitle, ha="center", va="top",
             fontsize=8.5, color=INK2, linespacing=1.5)
fig.subplots_adjust(left=.008, right=.992, top=min(0.95, 1 - 1.75 / alt),
                    bottom=.40 / alt, wspace=.04, hspace=.30)
fig.savefig(a.out, dpi=135, facecolor=SURF)
print("lines:", rows, "->", a.out)
