#!/bin/bash
# Comparison of the two encoding variants, on the same 63 validation meshes.
# Generate and measure both variants: alb_tree (tree encoding) and alb_amt (AMT
# on the same meshes). The previous version of this file quoted the arm
# AMT between the columns but didn't generate it, so the prospectus would come out
# with an empty column.
# Neither of them speculated, so nothing --speculator and nothing
# MESHPAD_SPECULATOR: they are both head only, and the tree branch is
# recognizes from tree_encoding_enabled in args.yaml.
# The table of contents also includes spec_point_cloud_cong, MeshAnything V2, TreeMeshGPT e
# FastMesh. spec_point_cloud_cong sees all 1018 meshes NOT pruned,
# therefore it is not paired with the two arms; it is in the table as a reference,
# Not for comparison.
set -e
cd /mnt/ssd1/claudia/MeshPad/MeshInPainting
export PYTHONPATH="/mnt/ssd1/claudia/MeshPad/MeshInPainting/third_party/MeshAnythingV2:/mnt/ssd1/claudia/MeshPad/MeshInPainting/third_party"
export PYOPENGL_PLATFORM=egl
PY=/home/alcor/miniconda3/envs/meshpad/bin/python3.10
CL="$(cat tools/classes32.txt)"
# Under 63 meshes, prospects are jumping: fixed indices would not exist.
LIMIT=${LIMIT:-63}

arm () {   # $1 run, $2 destination, $3 item_name del csv
  local SRC=output/$1 M=output/_m_$1 OUT=demo/outputs/$2
  if [ ! -f "$SRC/addition.pth" ]; then echo "[skip] $SRC does not exist yet"; return 1; fi
  echo "=== $1 -> $2  $(date +%H:%M)"
  # same 63 meshes on which all other models are measured.
  # (repair_manifold) is inherited from args.yaml and that's what training has
  # used: changing it here would change the target.
  $PY -c "
import yaml, os
a = yaml.safe_load(open('$SRC/args.yaml'))
a.update(classes=open('tools/classes32.txt').read().strip(), select='balanced',
         max_per_class=2, min_per_class=1, max_samples=None, no_aug=True,
         min_faces=0, face_limit_exclusive=300, max_token=0)
os.makedirs('$M', exist_ok=True)
yaml.safe_dump(a, open('$M/args.yaml','w'))
"
  ln -sf "$(realpath $SRC/addition.pth)" $M/addition.pth
  $PY generate_meshes.py --weights $M/addition.pth --max_steps 1700 \
    --out $OUT --split val --classes "$CL" --limit $LIMIT --max_images 0 2>&1 \
    | grep -E "Valid generated meshes|Mean face-count ratio|Tree decoding|Error|error" || true
  $PY tools/render_meshes.py --weights $M/addition.pth --folder $OUT --split val 2>&1 | tail -1
  FOLDER=$OUT name=$3 ARGS=$M/args.yaml $PY - <<'PYEOF'
import csv, os, sys, numpy as np, trimesh, importlib
from pathlib import Path
sys.path.insert(0, ".")
from evaluate_meshes import topology, CLASS_NAMES
from meshpad.utils.auto_load_model import read_args_file
MA = {int(r["index"]): r for r in csv.DictReader(open("metrics_csv/MA2_topology.csv"))}
OUT = Path(os.environ["FOLDER"]); name = os.environ["name"]

# Check object identity against the MeshAnything validation index.
args = read_args_file(os.environ["ARGS"]); args.augment = False
ds = importlib.import_module(f"meshpad.dataset.{args.dataset}").Dataset(args, split_set="val")
class_id = lambda i: str(ds.obj_paths[i]).split("/val/")[1].split("/")[0]
differences = [i for i in MA if i >= len(ds) or class_id(i) != MA[i]["class_id"]]
if differences:
    sys.exit(f"ERROR: indices not aligned with MA2 on {differences[:10]}")

def row_data(p, i, cl):
    m = trimesh.load(p, process=False)
    V, F = np.asarray(m.vertices), np.asarray(m.faces)
    t = topology(m)
    fv = 3.0 * len(F) / max(len(np.unique(np.rint((V + 0.5) * 127).astype(int), axis=0)), 1)
    return dict(index=i, class_id=cl, class_name=CLASS_NAMES.get(cl, cl),
                iou=round(fv, 2), components_gen=t["components"], generated_faces=len(F),
                reference_faces=MA[i]["reference_faces"], largest_abs_gen=t["largest_abs"])

R = [row_data(p, int(p.name[:2]), MA[int(p.name[:2])]["class_id"])
     for p in sorted(OUT.glob("*_gen.obj")) if int(p.name[:2]) in MA]
with open(f"metrics_csv/{name}.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(R[0].keys())); w.writeheader()
    for r in R: w.writerow(r)
print(f"{name} {len(R)} rows")
PYEOF
}

arm alb_tree MATCH_alb      CONF_alb
arm alb_amt    MATCH_alb_amt  CONF_alb_amt

echo "=== summary and paired test  $(date +%H:%M)"
$PY - <<'PYEOF'
import csv, numpy as np
from pathlib import Path
from scipy.stats import wilcoxon
MA = {int(r["index"]): r for r in csv.DictReader(open("metrics_csv/MA2_topology.csv"))}
input_sources = [("tree, 1018 mesh pruned", "CONF_alb"),
         ("AMT, same meshes pruned",  "CONF_alb_amt"),
         ("spec_point_cloud_cong (reference)", "CONF_joint_point_speculator"),
         ("MeshAnything V2",          "CONF_ma2"),
         ("TreeMeshGPT",              "CONF_treemeshgpt"),
         ("FastMesh",                 "CONF_fastmesh_cleaned")]
D = {}
for n, f in input_sources:
    p = Path(f"metrics_csv/{f}.csv")
    if p.exists():
        D[n] = {int(r["index"]): r for r in csv.DictReader(open(p))}
com = sorted(set.intersection(*[set(v) for v in D.values()]))
print(f"\n{len(com)} common objects{'':12s} f/v   comp  face_count  largest  face_count/reference")
for n, _ in input_sources:
    if n not in D: continue
    g = lambda k: np.median([float(D[n][i][k]) for i in com])
    rf = np.median([float(D[n][i]["generated_faces"]) / float(MA[i]["reference_faces"]) for i in com])
    print(f"  {n:<30} {g('iou'):5.2f} {g('components_gen'):5.1f} "
          f"{g('generated_faces'):6.0f} {g('largest_abs_gen'):5.0f}  {rf:5.2f}")
print(f"  {'ground truth':<30} {5.61:5.2f} {1.0:5.1f} "
      f"{np.median([float(MA[i]['reference_faces']) for i in com]):6.0f}")

A, B = "tree, 1018 mesh pruned", "AMT, same meshes pruned"
if A in D and B in D:
    print(f"\n=== tree versus AMT, paired on {len(com)} objects")
    for k, et, d in [("iou","face incidence per vertex",1),("components_gen","components",-1),
                     ("generated_faces","face_count",1),("largest_abs_gen","major component",1)]:
        a = np.array([float(D[A][i][k]) for i in com])
        b = np.array([float(D[B][i][k]) for i in com])
        w, p = wilcoxon(a, b)
        v = int(np.sum((a-b)*d > 0)); l = int(np.sum((a-b)*d < 0))
        outcome = "tree" if (np.median(a)-np.median(b))*d > 0 else "AMT"
        print(f"  {et:<22} {np.median(a):6.2f} vs {np.median(b):6.2f}  "
              f"wins {v:2d} losses {l:2d} even {len(com)-v-l:2d}  "
              f"p={p:.4f}{'  *' if p<0.05 else '  '} {outcome}")
PYEOF

if [ "$LIMIT" -lt 63 ]; then echo "=== smoke test with LIMIT=$LIMIT: skipping comparison grids"; exit 0; fi
echo "=== comparison_grids  $(date +%H:%M)"
COLUMNS="tree|demo/outputs/MATCH_alb|metrics_csv/CONF_alb.csv"
COLUMNS="$COLUMNS;AMT, same meshes|demo/outputs/MATCH_alb_amt|metrics_csv/CONF_alb_amt.csv"
COLUMNS="$COLUMNS;MeshAnything V2|demo/outputs/MA2|metrics_csv/CONF_ma2.csv"
COLUMNS="$COLUMNS;TreeMeshGPT|demo/outputs/TMG7|metrics_csv/CONF_treemeshgpt.csv"
COLUMNS="$COLUMNS;FastMesh|demo/outputs/FM1K_pul|metrics_csv/CONF_fastmesh_cleaned.csv"
for pair in "0,3,6,9,12,15,18,21:a:first part" "24,27,30,33,36,39,42,45:b:second part" "48,51,54,57,60,62,1,4:c:third part"; do
  IDX="${pair%%:*}"; rest="${pair#*:}"; L="${rest%%:*}"; T="${rest#*:}"
  $PY tools/comparison_grid_n.py --gt demo/outputs/MATCH_alb --columns "$COLUMNS" \
    --indices "$IDX" --metric "f/v" \
    --title_text "Tree encoding versus AMT on the same meshes -- $T (reference 5,61)" \
    --subtitle "Greedy decoding on 63 validation meshes. Red marks face incidence above 10." \
    --out metrics_csv/COMPARISON_alb_$L.png
done
echo "=== done  $(date +%H:%M)"
