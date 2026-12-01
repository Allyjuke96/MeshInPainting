"""Three-column chart. Same objects, same room.

Headers are passed with --tags: the third column is not necessarily
a sampling, may be a second model."""
import argparse, csv
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.image import imread

ap = argparse.ArgumentParser()
ap.add_argument("--greedy", required=True); ap.add_argument("--sampled", required=True)
ap.add_argument("--tags", default="real;greedy;sampled",
                help="Separate entries with semicolons. Labels may contain commas.")
ap.add_argument("--metric", default="IoU", help="how to call the first number")
ap.add_argument("--csv_greedy", required=True); ap.add_argument("--csv_sampled", required=True)
ap.add_argument("--indices", required=True, help="es. 1,3,4,7,9,10")
ap.add_argument("--title_text", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()

G = {r["index"]: r for r in csv.DictReader(open(a.csv_greedy))}
C = {r["index"]: r for r in csv.DictReader(open(a.csv_sampled))}
idx = [int(x) for x in a.indices.split(",")]
dg, dc = Path(a.greedy), Path(a.sampled)
SURF, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
rows = len(idx)
alt = 2.6 * rows
fig, ax = plt.subplots(rows, 3, figsize=(7.2, alt), facecolor=SURF)
ax = ax.reshape(rows, 3)
for b in ax.flat:
    b.set_axis_off(); b.set_facecolor(SURF)
for r, i in enumerate(idx):
    g, c = G[str(i)], C[str(i)]
    _et = (a.tags.split(";") + ["", "", ""])[:3]
    for col, (f, t) in enumerate([(dg / f"{i:02d}_gt.jpg", _et[0]),
                                  (dg / f"{i:02d}_gen.jpg", _et[1]),
                                  (dc / f"{i:02d}_gen.jpg", _et[2])]):
        ax[r, col].imshow(imread(f)); ax[r, col].set_axis_off()
        if r == 0:
            ax[r, col].set_title(t, fontsize=10, color=INK, weight="bold", pad=6)
    ax[r, 0].text(0.0, -0.07, f"[{i:02d}]  {g['reference_faces']} face_count",
                  transform=ax[r, 0].transAxes, fontsize=8, color=INK, weight="bold", va="top")
    for col, s in [(1, g), (2, c)]:
        ax[r, col].text(0.5, -0.07,
                        f"{a.metric} {float(s['iou']):.1f} · {s['components_gen']} comp · {s['generated_faces']} face_count",
                        transform=ax[r, col].transAxes, fontsize=7.5, color=INK2,
                        va="top", ha="center")
fig.suptitle(a.title_text, fontsize=12.5, color=INK, y=1 - 0.22 / alt)
fig.subplots_adjust(left=.01, right=.99, top=min(0.93, 1 - 0.80 / alt),
                    bottom=.45 / alt, wspace=.04, hspace=.34)
fig.savefig(a.out, dpi=135, facecolor=SURF)
print("lines:", rows, "->", a.out)
