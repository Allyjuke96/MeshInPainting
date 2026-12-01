#!/bin/bash
# Comparison of ss_dist (sketch + distillation) with ss_ctrl, same recipe as
# compare_distillation.sh: Greedy on the same 63 meshes as MeshAnything.
# ss_ctrl REGENERING with this same pipeline (MATCH_ss_ctrl_r): its
# older generations come from a procedure of which there is no script, and the
# comparison must only change the model. CONF_ours.csv remains as verification:
# in greedy the two generations of ss_ctrl They should coincide.
set -e
cd /mnt/ssd1/claudia/MeshPad/MeshInPainting
export PYTHONPATH="/mnt/ssd1/claudia/MeshPad/MeshInPainting/third_party/MeshAnythingV2:/mnt/ssd1/claudia/MeshPad/MeshInPainting/third_party"
export PYOPENGL_PLATFORM=egl
PY=/home/alcor/miniconda3/envs/meshpad/bin/python3.10

for item_name in ss_dist ss_ctrl; do
  SRC=output/$item_name; M=output/_mc_$item_name; OUT=demo/outputs/MATCH_${item_name}_r
  [ $item_name = ss_dist ] && OUT=demo/outputs/MATCH_ss_dist
  echo "=== $item_name: evaluation arguments  $(date +%H:%M)"
  $PY -c "
import yaml, os
a=yaml.safe_load(open('$SRC/args.yaml'))
a.update(classes=open('tools/classes32.txt').read().strip(), select='balanced',
         max_per_class=2, min_per_class=1, max_samples=None, no_aug=True,
         min_faces=0, face_limit_exclusive=300, max_token=0)
os.makedirs('$M', exist_ok=True)
yaml.safe_dump(a, open('$M/args.yaml','w'))
"
  ln -sf $(realpath $SRC/addition.pth) $M/addition.pth
  ln -sf $(realpath $SRC/speculator.pth) $M/speculator.pth
  echo "=== $item_name: generation greedy  $(date +%H:%M)"
  $PY generate_meshes.py --weights $M/addition.pth --out $OUT --split val \
    --classes "$(cat tools/classes32.txt)" --limit 63 --max_images 0 2>&1 | tail -3
  echo "=== $item_name: render  $(date +%H:%M)"
  $PY tools/render_meshes.py --weights $M/addition.pth --folder $OUT --split val 2>&1 | tail -2
done

echo "=== metrics  $(date +%H:%M)"
$PY - <<'PY'
import csv, numpy as np, trimesh, sys, importlib
from pathlib import Path
from scipy.stats import wilcoxon
sys.path.insert(0,".")
from evaluate_meshes import topology, CLASS_NAMES
from meshpad.utils.auto_load_model import read_args_file
MA={int(r["index"]):r for r in csv.DictReader(open("metrics_csv/MA2_topology.csv"))}

def row_data(p,i,cl):
    m=trimesh.load(p,process=False); V,F=np.asarray(m.vertices),np.asarray(m.faces)
    t=topology(m)
    fv=3.0*len(F)/max(len(np.unique(np.rint((V+0.5)*127).astype(int),axis=0)),1)
    return dict(index=i, class_id=cl, class_name=CLASS_NAMES.get(cl,cl),
                iou=round(fv,2),   # the press brochure 'iou': here we put face_count/vertex
                components_gen=t["components"], generated_faces=len(F),
                reference_faces=MA[i]["reference_faces"], largest_abs_gen=t["largest_abs"])

for item_name, out, csvout in [("ss_dist","MATCH_ss_dist","CONF_ss_dist.csv"),
                          ("ss_ctrl","MATCH_ss_ctrl_r","CONF_ss_ctrl_r.csv")]:
    # the indices must indicate the same objects as MA2
    args=read_args_file(f"output/_mc_{item_name}/args.yaml"); args.augment=False
    ds=importlib.import_module(f"meshpad.dataset.{args.dataset}").Dataset(args, split_set="val")
    class_id=lambda i: str(ds.obj_paths[i]).split("/val/")[1].split("/")[0]
    differences=[i for i in MA if i>=len(ds) or class_id(i)!=MA[i]["class_id"]]
    if differences:
        sys.exit(f"ERROR {item_name}: indices not aligned with MA2 on {differences[:10]}")
    R=[row_data(p,int(p.name[:2]),MA[int(p.name[:2])]["class_id"])
       for p in sorted(Path("demo/outputs",out).glob("*_gen.obj")) if int(p.name[:2]) in MA]
    with open(f"metrics_csv/{csvout}","w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=list(R[0].keys())); w.writeheader()
        for r in R: w.writerow(r)
    print(f"{csvout} {len(R)} rows")

L=lambda f:{int(r["index"]):r for r in csv.DictReader(open(f"metrics_csv/{f}"))}
D,C,V=L("CONF_ss_dist.csv"),L("CONF_ss_ctrl_r.csv"),L("CONF_ours.csv")
P,F,B=L("CONF_dist.csv"),L("CONF_point_cloud.csv"),L("CONF_ma2.csv")
identical_count=sum(C[i]["generated_faces"]==V[i]["generated_faces"] and C[i]["components_gen"]==V[i]["components_gen"] for i in C if i in V)
print(f"\nverify: ss_ctrl regenerate coincides with CONF_ours on {identical_count}/{len(C)} objects")

com=sorted(set(D)&set(C)&set(P)&set(F)&set(B))
print(f"\n{len(com)} common objects               f/v    comp face gen/reference  fragmented")
for item_name,X in [("ss_dist (sketch + 356 MA2)",D),("ss_ctrl (sketch, regenerated)",C),
               ("point_cloud_dist (cloud + 356 MA2)",P),("point_cloud_ft (cloud)",F),("MeshAnything V2",B)]:
    fv=np.median([float(X[i]["iou"]) for i in com])
    cp=np.median([float(X[i]["components_gen"]) for i in com])
    rf=np.median([float(X[i]["generated_faces"])/float(MA[i]["reference_faces"]) for i in com])
    fr=sum(int(X[i]["components_gen"])>=10 for i in com)
    print(f"  {item_name:<30} {fv:5.2f}  {cp:5.1f}   {rf:5.2f}            {fr}")

print("\nss_dist versus ss_ctrl, paired (Wilcoxon on non-nothing differences)")
for k,et in [("iou","f/v"),("components_gen","components")]:
    d=np.array([float(D[i][k])-float(C[i][k]) for i in com]); nz=d[d!=0]
    p=wilcoxon(nz).pvalue if len(nz) else float("nan")
    print(f"  {et:<11} dist>ctrl {int((d>0).sum())}  dist<ctrl {int((d<0).sum())}  even {int((d==0).sum())}  p={p:.3f}")
PY

echo "=== comparison_grids  $(date +%H:%M)"
for pair in "0,3,6,9,12,15,18,21,24,27,30,33:a:" "36,39,42,45,48,51,54,57,60,62,1,4:b:, second half"; do
  IDX="${pair%%:*}"; rest="${pair#*:}"; L="${rest%%:*}"; T="${rest#*:}"
  $PY tools/comparison_grid3.py --greedy demo/outputs/MATCH_ss_dist --sampled demo/outputs/MA2 \
    --csv_greedy metrics_csv/CONF_ss_dist.csv --csv_sampled metrics_csv/CONF_ma2.csv \
    --indices "$IDX" \
    --tags "reference;ours distilled (sketch);MeshAnything V2 (point_cloud)" \
    --metric "f/v" \
    --title_text "Same held-out objects$T — face incidence per vertex, reference 5,61" \
    --out metrics_csv/COMPARISON_ss_dist_ma2_$L.png
done
echo "=== done  $(date +%H:%M)"
