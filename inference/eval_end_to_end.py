"""
End-to-end validation: the full pipeline on whole validation scans, no ground-truth crops.

The training metrics (s2_mse_full 0.522 mm, ctx_E1_full 0.538 mm) use crops cut from the TRUE tooth
labels. In real use the crops come from a model, so this script compares the two real pipelines:

  baseline + stage1 crops   Stage 1 TeethGNN tooth masks -> crop -> TeethDETR baseline (s2_mse_full)
  E1 + mask crops           E1 tooth-query masks -> crop -> E1 landmarks (ctx_E1_full)

and the two crossed controls (to separate "better crops" from "better landmark model"):

  E1 + stage1 crops, baseline + mask crops

Validation scans are already in the dataset frame, so no alignment is applied (same for every method).
Crops: largest connected piece of the predicted tooth faces (>= --min-crop-faces), resampled to ~10,000
faces (adjust_mesh_faces), exactly as in infer_scan.py. Read-out: argmax (as in training); E1 also integral.

Matching (same for every method, independent of tooth numbers): Hungarian assignment between predicted
teeth and ground-truth teeth on the distance between the centroids of their 5 landmarks; a pair counts
only if that distance is < --match-mm. Unmatched ground-truth teeth = missed, unmatched predictions =
extra. For E1 + mask crops the tooth number from the mask is also checked (label accuracy).

Metrics: tooth recall / extra teeth, mean / median / within 1 and 2 mm over matched landmarks, per
landmark, "within 1 mm of ALL ground-truth landmarks" (missed teeth count as failures), and the same
per dentition type (first 2 characters of the scan name).

Per-scan raw predictions go to <out>/raw/<scan>.json, so an interrupted run resumes where it stopped.

Usage:
  python eval_end_to_end.py --device cuda
  python eval_end_to_end.py --summarise-only
"""
import sys
import json
import time
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import infer_scan as inf                                  # noqa: E402  (also puts training/ on the path)
import train_landmarks as tl                              # noqa: E402
from train_landmarks import TeethDETR, calc_features      # noqa: E402

LM = inf.LM
METHODS = [("baseline", "stage1"), ("E1", "mask"), ("E1", "stage1"), ("baseline", "mask")]


def load_baseline(run, which, device):
    ckpt = torch.load(tl.RUNS_DIR / run / f"{which}_stage2.pth", map_location="cpu", weights_only=False)
    model = TeethDETR(SimpleNamespace(**ckpt["config"]["model"]))
    model.prob_out[-1] = torch.nn.Conv1d(64, 6, kernel_size=1)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Baseline: {run}, {which} checkpoint, epoch {ckpt['epoch']}")
    return model.to(device).eval()


@torch.no_grad()
def baseline_landmarks(model, mesh, crop, device, rng):
    """Same inputs as ToothStage2Dataset: centred crop (10,000 faces) + whole jaw (9,998 faces) + crop mean."""
    v = np.asarray(crop.vertices, np.float32)
    f = np.asarray(crop.faces)
    mean = v.mean(0)
    n = len(f)
    sel = rng.permutation(n)
    sel = sel[:tl.NUM_POINTS] if n >= tl.NUM_POINTS else np.concatenate([sel, rng.choice(n, tl.NUM_POINTS - n)])
    f1 = calc_features(torch.from_numpy(v - mean), torch.from_numpy(f[sel]))[None].to(device)
    gids = rng.choice(len(mesh.faces), tl.NUM_POINTS_SEG, replace=False)
    f2 = calc_features(torch.tensor(mesh.vertices, dtype=torch.float32),
                       torch.tensor(mesh.faces[gids]))[None].to(device)
    probs, heats, _ = model(f1, f2, torch.from_numpy(mean)[None].to(device))
    p = torch.softmax(probs[0].float(), -1)
    xyz = f1[0, :3].float()
    out = np.zeros((5, 3))
    for c in range(5):
        q = int(p[:, c + 1].argmax())
        out[c] = xyz[:, int(heats[0, q].argmax())].cpu().numpy()
    return out + mean


def ground_truth(scan, excluded_teeth):
    gt = {}
    for path in sorted((tl.ANNOT_DIR / scan).glob("*.json")):
        if (scan, path.stem) in excluded_teeth:
            continue
        ann = {it["class"]: it["coord"] for it in json.load(open(path))}
        if set(ann) == set(LM):
            gt[int(path.stem)] = np.array([ann[n] for n in LM], float)
    return gt


def predict_scan(scan, models, cli, device):
    stage1, e1, cfg, base = models
    rng = np.random.default_rng(cli.seed)
    jaw = "upper" if scan.endswith("upper") else "lower"
    fdi_list = inf.UPPER_FDI if jaw == "upper" else inf.LOWER_FDI
    mesh = inf.read_mesh(tl.MESH_DIR / f"{scan}.vtp")

    crops = {"stage1": [], "mask": []}
    boxes, _, _, _ = inf.run_stage1(stage1, mesh, device, rng)
    for b in boxes:
        piece = inf.largest_piece(mesh, b)
        if piece is not None and len(piece.faces) >= cli.min_crop_faces:
            crops["stage1"].append((None, piece))
    jd, probs = inf.encode_jaw(e1, mesh, jaw, device, rng, cli.samplings)
    presence = torch.sigmoid(jd["presence_logits"][0].float()).cpu().numpy()
    best = probs.argmax(0)
    face_pos = np.where((probs.max(0) > 0.5) & (presence[best] > 0.5), best, -1)
    for k in range(16):
        if presence[k] > 0.5:
            piece = inf.largest_piece(mesh, face_pos == k)
            if piece is not None and len(piece.faces) >= cli.min_crop_faces:
                crops["mask"].append((k, piece))

    raw = {"scan": scan, "jaw": jaw, "stage1_boxes": len(boxes),
           "e1_present": [fdi_list[k] for k in range(16) if presence[k] > 0.5]}
    for source, items in crops.items():
        teeth = []
        for k, piece in items:
            crop = inf.adjust_mesh_faces(piece)
            r = inf.landmarks_for_crop(e1, cfg, jd, crop, device, rng)
            pos = int(r["pick"].argmax()) if k is None else k
            entry = {"label": fdi_list[pos], "crop_faces": int(len(piece.faces)),
                     "E1_argmax": r["argmax"].round(4).tolist(), "E1_integral": r["integral"].round(4).tolist()}
            try:
                entry["baseline_argmax"] = baseline_landmarks(base, mesh, crop, device, rng).round(4).tolist()
            except Exception as e:                      # e.g. the model's DBSCAN finds no cluster
                entry["baseline_error"] = repr(e)
            teeth.append(entry)
        raw[source] = teeth
    return raw


# --------------------------------------------------
# scoring
# --------------------------------------------------
def match(pred, gt, thr):
    """pred: list of (5,3); gt: dict fdi -> (5,3). Returns [(pred index, fdi)]."""
    if not pred or not gt:
        return []
    fdis = list(gt)
    pc = np.array([p.mean(0) for p in pred])
    gc = np.array([gt[f].mean(0) for f in fdis])
    d = np.linalg.norm(pc[:, None] - gc[None], axis=-1)
    rows, cols = linear_sum_assignment(d)
    return [(r, fdis[c]) for r, c in zip(rows, cols) if d[r, c] < thr]


def score(raws, gts, model, source, readout, thr):
    key = f"{model}_{readout}"
    per_type = {}
    rows = []
    for raw in raws:
        scan = raw["scan"]
        gt = gts[scan]
        teeth = [t for t in raw[source] if key in t]
        pred = [np.array(t[key]) for t in teeth]
        m = match(pred, gt, thr)
        errs = [np.linalg.norm(pred[i] - gt[f], axis=1) for i, f in m]
        label_ok = [teeth[i]["label"] == f for i, f in m]
        rows.append({"scan": scan, "type": scan[:2], "gt": len(gt), "pred": len(pred), "matched": len(m),
                     "errs": np.array(errs).reshape(-1, 5), "label_ok": label_ok})
    def agg(rs):
        e = np.concatenate([r["errs"] for r in rs]) if rs else np.zeros((0, 5))
        n_gt, n_pred, n_m = sum(r["gt"] for r in rs), sum(r["pred"] for r in rs), sum(r["matched"] for r in rs)
        lab = sum((r["label_ok"] for r in rs), [])
        out = {"scans": len(rs), "gt_teeth": n_gt, "pred_teeth": n_pred, "matched": n_m,
               "recall": n_m / max(n_gt, 1), "extra": n_pred - n_m,
               "mean_mm": float(e.mean()) if e.size else None,
               "median_mm": float(np.median(e)) if e.size else None,
               "pck1": float((e <= 1).mean()) if e.size else None,
               "pck2": float((e <= 2).mean()) if e.size else None,
               "pck1_all_gt": float((e <= 1).sum() / max(5 * n_gt, 1)),
               "label_acc": float(np.mean(lab)) if lab else None}
        for c, n in enumerate(LM):
            out[n] = float(e[:, c].mean()) if e.size else None
        return out
    res = {"all": agg(rows)}
    for t in sorted({r["type"] for r in rows}):
        res[t] = agg([r for r in rows if r["type"] == t])
    return res


def summarise(out_dir, scans, excluded_teeth, thr):
    raws = []
    for s in scans:
        p = out_dir / "raw" / f"{s}.json"
        if p.exists():
            raws.append(json.load(open(p)))
    gts = {r["scan"]: ground_truth(r["scan"], excluded_teeth) for r in raws}
    combos = [("baseline", "stage1", "argmax"), ("E1", "mask", "argmax"), ("E1", "mask", "integral"),
              ("E1", "stage1", "argmax"), ("baseline", "mask", "argmax")]
    results = {f"{m} + {s} crops ({r})": score(raws, gts, m, s, r, thr) for m, s, r in combos}
    json.dump(results, open(out_dir / "summary.json", "w"), indent=2)

    print(f"\nEnd-to-end validation: {len(raws)} scans, match threshold {thr} mm\n")
    hdr = f"{'method':38s} {'recall':>7s} {'extra':>6s} {'mean':>6s} {'median':>7s} {'<=1mm':>6s} {'<=2mm':>6s} {'<=1mm/allGT':>11s} " \
          + " ".join(f"{n[:4]:>5s}" for n in LM) + f" {'label':>6s}"
    print(hdr)
    for name, r in results.items():
        a = r["all"]
        lab = f"{a['label_acc']:.3f}" if a["label_acc"] is not None and "mask" in name and "E1" in name else "   -"
        print(f"{name:38s} {a['recall']:7.3f} {a['extra']:6d} {a['mean_mm']:6.3f} {a['median_mm']:7.3f} "
              f"{a['pck1']:6.3f} {a['pck2']:6.3f} {a['pck1_all_gt']:11.3f} "
              + " ".join(f"{a[n]:5.2f}" for n in LM) + f" {lab:>6s}")
    types = sorted({k for r in results.values() for k in r if k != "all"})
    print("\nPer dentition type: mean error mm (recall)")
    print(f"{'method':38s} " + " ".join(f"{t:>13s}" for t in types))
    for name, r in results.items():
        cells = []
        for t in types:
            a = r.get(t)
            cells.append(f"{a['mean_mm']:.3f} ({a['recall']:.2f})" if a and a["mean_mm"] is not None else "-")
        print(f"{name:38s} " + " ".join(f"{c:>13s}" for c in cells))
    print("        scans per type: " + ", ".join(f"{t}: {results[next(iter(results))][t]['scans']}" for t in types))
    print(f"\nwritten {out_dir / 'summary.json'}")


def main():
    ap = argparse.ArgumentParser(description="End-to-end validation of baseline vs E1 pipelines")
    ap.add_argument("--baseline-run", default="s2_mse_full")
    ap.add_argument("--e1-run", default="ctx_E1_full")
    ap.add_argument("--checkpoint", choices=["best", "last"], default="best")
    ap.add_argument("--samplings", type=int, default=4)
    ap.add_argument("--min-crop-faces", type=int, default=300)
    ap.add_argument("--match-mm", type=float, default=4.0)
    ap.add_argument("--max-scans", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=str(tl.REPO_ROOT / "results" / "end_to_end"))
    ap.add_argument("--summarise-only", action="store_true")
    cli = ap.parse_args()

    out_dir = Path(cli.out_dir)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    ex = json.load(open(tl.EXCLUSIONS_FILE))
    excluded_scans = set(ex["excluded_scans"])
    excluded_teeth = {(t["scan_id"], t["tooth"]) for t in ex["excluded_teeth"]}
    scans = [s for s in tl.read_split("val") if s not in excluded_scans and (tl.MESH_DIR / f"{s}.vtp").exists()]
    scans = scans[:cli.max_scans] if cli.max_scans else scans

    if not cli.summarise_only:
        device = torch.device(cli.device)
        torch.manual_seed(cli.seed)
        stage1 = inf.load_stage1(device)
        e1, cfg = inf.load_stage2(cli.e1_run, cli.checkpoint, device)
        base = load_baseline(cli.baseline_run, cli.checkpoint, device)
        t_all = time.time()
        todo = [s for s in scans if not (out_dir / "raw" / f"{s}.json").exists()]
        print(f"{len(scans)} validation scans, {len(scans) - len(todo)} already done, device {device}")
        for i, s in enumerate(todo, 1):
            t0 = time.time()
            raw = predict_scan(s, (stage1, e1, cfg, base), cli, device)
            json.dump(raw, open(out_dir / "raw" / f"{s}.json", "w"))
            n_fail = sum("baseline_error" in t for src in ("stage1", "mask") for t in raw[src])
            el = time.time() - t_all
            print(f"[{i}/{len(todo)}] {s}: stage1 crops {len(raw['stage1'])}, mask crops {len(raw['mask'])}"
                  + (f", baseline failed on {n_fail}" if n_fail else "")
                  + f" | {time.time() - t0:.0f} s | eta {el / i * (len(todo) - i) / 60:.0f} min", flush=True)
    summarise(out_dir, scans, excluded_teeth, cli.match_mm)


if __name__ == "__main__":
    main()
