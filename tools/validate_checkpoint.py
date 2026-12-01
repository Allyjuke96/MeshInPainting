"""Validation inside the training cycle: at each checkpoint the training is
Pause training, generate held-out meshes, measure them, update plots and clean up the generated files.

It's the project and not the scratchpad: /tmp is emptied at each restart.

In addition to the metrics of evaluate_meshes calculate the two numbers that have a target
known on the ground truth, and it is for those that exist this file:
  - face per vertex: 5,90 real, 3,62 in the current model
  - reuse of the vertices: 62% real (measured on the path of the stripes)
"""
import argparse, csv, os, shutil, subprocess, sys, time, yaml
from pathlib import Path

BASE = Path("/mnt/ssd1/claudia/MeshPad/MeshInPainting")
PY = "/home/alcor/miniconda3/envs/meshpad/bin/python3.10"
sys.path.insert(0, str(BASE / "tools"))

METRICS = {
    "faces_per_vertex": ("Faces per summit (real 5.90)", "up"),
    "largest_abs_gen": ("Larger connected component (faces)", "up"),
    "cd":               ("Chamfer distance (average)", "down"),
    "iou":              ("Volume I %", "up"),
    "generated_faces":        ("Facts generated", "up"),
    "components_gen":   ("Related components", "down"),
    "share_largest_gen": ("Share of the major component", "up"),
    "isolated_gen":      ("Isolated triangles", "down"),
    "strips_gen":      ("Average length of strips", "up"),
    "lpips":            ("LPIPS (perceptive)", "down"),
    "clip":             ("CLIP image similarity", "up"),
    "fid":              ("FID (untrustworthy with 12 mesh)", "down"),
}


def faces_per_vertex(folder):
    """Median of 3*face_count/vertices distinct on generated meshes.

    It is the direct measure of the defect: the ground truth stands at 5,90, i.e. every
    The top is touched by six faces; the model stands at 3.62 because it creates a
    The new summit instead of reusing what is already there.
    """
    import numpy as np, trimesh, statistics as st
    v = []
    for p in sorted(Path(folder).glob("*_gen.obj")):
        try:
            m = trimesh.load(p, process=False)
            V, F = np.asarray(m.vertices), np.asarray(m.faces)
            if len(F) < 2:
                continue
            uniq = np.unique(np.rint((V + 0.5) * 127).astype(int), axis=0)
            v.append(3.0 * len(F) / max(len(uniq), 1))
        except Exception:
            pass
    return st.median(v) if v else ""


def prepare_snapshot(source_item, snap, class_ids, cap, smallest,
                     face_limit_exclusive=None, min_faces=None):
    """Link to weights plus a args.yaml calibrated on the VALIDATION SET.

    `face_limit_exclusive`/`min_facesThey are needed when the training changes the band of
    complexity: without override the validator would inherit the new roof and
    targets would change under the feet, making the curve unmatchable
    with all the previous historian.
    """
    shutil.rmtree(snap, ignore_errors=True)
    snap.mkdir(parents=True, exist_ok=True)
    for f in ("addition.pth", "speculator.pth"):
        # A tree run (--tok_tree) does not have a speculator: a link to a file that is not there
        # would remain pending and would make the opener fail. You jump instead of creating it.
        _src = (Path(source_item) / f).resolve()
        if _src.exists():
            (snap / f).symlink_to(_src)
    a = yaml.safe_load(open(Path(source_item) / "args.yaml"))
    a.update(classes=class_ids, select="balanced", max_per_class=cap,
             min_per_class=smallest, max_samples=None, no_aug=True)
    if face_limit_exclusive is not None: a["face_limit_exclusive"] = int(face_limit_exclusive)
    if min_faces is not None: a["min_faces"] = int(min_faces)
    yaml.safe_dump(a, open(snap / "args.yaml", "w"))


def validate_once(source_item, snap, out, class_ids, n, cap, smallest, save_result=False, split="val",
                    face_limit_exclusive=None, min_faces=None):
    prepare_snapshot(source_item, snap, class_ids, cap, smallest, face_limit_exclusive, min_faces)
    env = dict(os.environ)
    env["PYOPENGL_PLATFORM"] = "egl"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONPATH"] = f"{BASE}/third_party/MeshAnythingV2:{BASE}/third_party"
    # SEPARATE WITNESS RUN (--speculator_joint) There the loss on Y and Z comes out of the logit
    # of the speculator, then the head of the decoder on those positions does not receive
    # gradient: generate with only decoder measures half model. Measured on the checkpoint of 80
    # epoch of spec_conjoint: 4.5 faces and CD 157 without speculator, 23.5 faces and CD 67
    # with. Without this block the curve would follow a non-existent pattern.
    _separate_heads = bool(yaml.safe_load(open(Path(snap) / "args.yaml"))
                           .get("joint_speculator", False))
    _extra = []
    if _separate_heads:
        env["MESHPAD_SPECULATOR"] = "1"
        _extra = ["--speculator", str(snap / "speculator.pth")]

    g = subprocess.run([PY, "generate_meshes.py",
                        "--weights", str(snap / "addition.pth"), *_extra,
                        "--out", str(out), "--split", split, "--classes", class_ids,
                        "--limit", str(n), "--sample", "--seed", "0",
                        "--max_images", str(n if save_result else 0)],
                       cwd=BASE, env=env, capture_output=True, text=True, timeout=5400)
    produced = len(list(Path(out).glob("*_gen.obj"))) if Path(out).exists() else 0
    if produced == 0:
        return None, f"failed generation: {g.stderr.strip()[-300:]}"
    tmpcsv = snap / "metrics.csv"
    subprocess.run([PY, "evaluate_meshes.py", "--folder", str(out),
                    "--args", str(snap / "args.yaml"), "--split", split,
                    "--class_id", class_ids, "--n", str(n), "--perceptual",
                    "--out", str(tmpcsv)],
                   cwd=BASE, env=env, capture_output=True, text=True, timeout=5400)
    if not tmpcsv.exists():
        return None, "metrics failed"
    rows = list(csv.DictReader(open(tmpcsv)))
    individual = [r for r in rows if r["index"] != "MEDIAN_VALUE"]
    agg = next((r for r in rows if r["index"] == "MEDIAN_VALUE"), {})
    if not individual:
        return None, "no line for mesh"
    out_m = {}
    for k in METRICS:
        if k == "fid":
            out_m[k] = agg.get(k, ""); continue
        if k == "faces_per_vertex":
            continue
        vals = []
        for r in individual:
            try: vals.append(float(r[k]))
            except (ValueError, KeyError, TypeError): pass
        out_m[k] = round(sum(vals) / len(vals), 4) if vals else ""
    out_m["faces_per_vertex"] = faces_per_vertex(out)
    return out_m, f"{produced} mesh, average on {len(individual)}"


def update_csv(history, step, epoch_index, med, n):
    new_item = not Path(history).exists()
    fields = ["step", "epoch_index", "n_mesh"] + list(METRICS)
    with open(history, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new_item: w.writeheader()
        r = {"step": step, "epoch_index": epoch_index, "n_mesh": n}
        r.update({k: med.get(k, "") for k in METRICS})
        w.writerow(r)


def plot_results(history, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(history)))
    Path(folder).mkdir(parents=True, exist_ok=True)
    SURF, INK, INK2, LINE_COLOR = "#fcfcfb", "#0b0b0b", "#52514e", "#2a78d6"
    processed = 0
    for k, (tag, direction) in METRICS.items():
        xs, ys = [], []
        for r in rows:
            try: ys.append(float(r[k])); xs.append(float(r["epoch_index"]))
            except (ValueError, KeyError, TypeError): pass
        if not xs: continue
        fig, ax = plt.subplots(figsize=(7.2, 4.0), facecolor=SURF)
        ax.set_facecolor(SURF)
        ax.plot(xs, ys, "-o", color=LINE_COLOR, linewidth=2, markersize=5,
                markerfacecolor=SURF, markeredgewidth=1.6)
        mi = (min(range(len(ys)), key=lambda i: ys[i]) if direction == "down"
              else max(range(len(ys)), key=lambda i: ys[i]))
        ax.plot([xs[mi]], [ys[mi]], "o", color="#eb6834", markersize=9, zorder=5)
        ax.set_title(tag, fontsize=12, color=INK, loc="left", pad=10)
        ax.set_xlabel("epoch_index", fontsize=9, color=INK2)
        ax.text(1.0, 1.02,
                f"mean for validation · better if {'higher' if direction=='up' else 'lower'}"
                f" · {len(xs)} better points {ys[mi]:.4g} a ep {xs[mi]:.0f}",
                transform=ax.transAxes, ha="right", fontsize=8, color=INK2)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"): ax.spines[sp].set_color("#d8d7d0")
        ax.tick_params(colors=INK2, labelsize=8.5)
        ax.grid(axis="y", color="#ecece6", linewidth=0.8); ax.set_axisbelow(True)
        fig.tight_layout()
        fig.savefig(Path(folder) / f"val_{k}.png", dpi=140, facecolor=SURF)
        plt.close(fig); processed += 1
    return processed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--run", required=True)
    ap.add_argument("--class_ids", default=None)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--epoch_index", type=float, required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--cap", type=int, default=1)
    ap.add_argument("--min", dest="smallest", type=int, default=1)
    ap.add_argument("--face_limit_exclusive", type=int, default=None,
                    help="face limit of the EBRDAGLI, independent from that of the training")
    ap.add_argument("--min_faces", type=int, default=None,
                    help="flooring of targets' faces: with --min_faces 300 --face_limit_exclusive 400 "
                         "is measured only the new belt of the curriculum")
    ap.add_argument("--tag", default="",
                    help="suffix for historian and graphics, so two validations on the same "
                         "run do not mix")
    a = ap.parse_args()

    run = Path(a.run)
    if not run.is_absolute(): run = BASE / run
    et = f"_{a.tag}" if a.tag else ""
    # With separate heads the generation uses the speculator: it is another size, goes into its
    # own file instead of continuing the old column.
    if not a.tag and yaml.safe_load(open(run / "args.yaml")).get("joint_speculator", False):
        et = "_spec"
    history = BASE / "metrics_csv" / f"VAL_{run.name}{et}__history.csv"
    charts = BASE / "metrics_csv" / f"VAL_{run.name}{et}_charts"
    snap = BASE / "output" / f"_snap_{run.name}{et}"
    out = BASE / "demo" / "outputs" / f"_VAL_{run.name}{et}"
    class_ids = (Path(a.class_ids).read_text().strip() if a.class_ids
              else (yaml.safe_load(open(run / "args.yaml")).get("classes") or ""))

    if history.exists():
        if a.step in {int(r["step"]) for r in csv.DictReader(open(history))}:
            print(f"step {a.step} already validated"); return
    t0 = time.time()
    try:
        med, note = validate_once(run, snap, out, class_ids, a.n, a.cap, a.smallest,
                                    face_limit_exclusive=a.face_limit_exclusive, min_faces=a.min_faces)
    except Exception as e:
        med, note = None, f"exception: {type(e).__name__} {e}"
    if med:
        update_csv(history, a.step, round(a.epoch_index, 1), med, a.n)
        ng = plot_results(history, charts)
        print(f"step {a.step} (ep {a.epoch_index:.0f}) OK, {note} | "
              f"face_count/vertex={med.get('faces_per_vertex')} "
              f"major={med.get('largest_abs_gen')} cd={med.get('cd')} "
              f"-> {ng} graphs, {time.time()-t0:.0f}s")
    else:
        print(f"step {a.step} FAILURE: {note} ({time.time()-t0:.0f}s)")
    shutil.rmtree(out, ignore_errors=True)
    shutil.rmtree(snap, ignore_errors=True)


if __name__ == "__main__":
    main()
