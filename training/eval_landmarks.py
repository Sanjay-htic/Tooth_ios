"""Stage 2 failure analysis: run one or more trained checkpoints on the
validation set (same face sampling as training validation) and report

  * landmark error with several decodings (argmax face vs weighted average
    of the faces around the peak) and an ensemble of all checkpoints,
  * error per tooth type and landmark,
  * every landmark wrong by > 2 mm sorted into a cause,
  * how well the model's DBSCAN step isolates the current tooth in the jaw
    (cluster count, purity, recall) and how that relates to the error,
  * images of the worst teeth for each checkpoint.

Nothing is trained or changed. Output: <data>/stage2_results/analysis/<name>/

Example:
  python eval_landmarks.py --runs s2_mse_300 s2_awing_wm_300
"""
import csv
import json
import time
import argparse
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN
from vtk import vtkXMLPolyDataReader
from vtk.util.numpy_support import vtk_to_numpy

import train_landmarks as tl
import models.teethdetr as teethdetr
import matplotlib.pyplot as plt

LM = tl.LANDMARK_ORDER
UPPER_MAPPING = {i + 1: t for i, t in enumerate([18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28])}
LOWER_MAPPING = {i + 1: t for i, t in enumerate([38, 37, 36, 35, 34, 33, 32, 31, 41, 42, 43, 44, 45, 46, 47, 48])}
TOOTH_TYPES = ["incisor", "canine", "premolar", "molar"]
FAIL_MM = 2.0
# Peak decodings: (name, radius mm around the argmax face, threshold as fraction of the peak)
SOFT = [("soft_r1_t50", 1.0, 0.5), ("soft_r2_t50", 2.0, 0.5), ("soft_r2_t0", 2.0, 0.0)]
DECODINGS = ["argmax"] + [s[0] for s in SOFT]


def tooth_type(fdi):
    d = int(fdi) % 10
    return "incisor" if d <= 2 else "canine" if d == 3 else "premolar" if d <= 5 else "molar"


# --------------------------------------------------
# DBSCAN step of TeethDETR, re-implemented to record what it does
# (same computation as models/teethdetr.py: cluster_faces)
# --------------------------------------------------
DBSCAN_LOG = {}


def make_cluster_faces(eps, min_samples):
    def cluster_faces(feat2, p, offsets, vs_mean, device):
        B = p.shape[0]
        p_cpu = p.reshape(-1, 3).detach().cpu().numpy()
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit(p_cpu).labels_
        clusters = [np.where(labels == l)[0] for l in np.unique(labels) if l != -1]
        DBSCAN_LOG.clear()
        DBSCAN_LOG.update(n_clusters=len(clusters), noise=float((labels == -1).mean()), chosen=None)
        if not clusters:
            return torch.zeros(B, feat2.shape[1], 1), -1
        centres = np.asarray([p_cpu[c].mean(axis=0) for c in clusters])
        feats = torch.stack([feat2[0, :, torch.as_tensor(c, device=feat2.device)].mean(-1) for c in clusters], -1)
        d = cdist(centres, vs_mean[0].detach().cpu().numpy().reshape(1, -1))[:, 0]
        idx = int(np.argmin(d))
        DBSCAN_LOG.update(chosen=clusters[idx], chosen_dist=float(d[idx]))
        return feats.unsqueeze(0).to(device), torch.tensor([idx], device=device)
    return cluster_faces


@lru_cache(maxsize=8)
def global_fdi_labels(scan):
    reader = vtkXMLPolyDataReader()
    reader.SetFileName(str(tl.MESH_DIR / f"{scan}.vtp"))
    reader.Update()
    lab = vtk_to_numpy(reader.GetOutput().GetCellData().GetArray("Label")).astype(np.int64)
    mapping = UPPER_MAPPING if scan.endswith("_upper") else LOWER_MAPPING
    return np.array([mapping.get(int(v), 0) for v in range(lab.max() + 1)])[lab]


def global_ids_for(idx, n_crop_faces, n_global_faces):
    """Replays the validation RNG of ToothStage2Dataset.__getitem__."""
    rng = np.random.default_rng(idx)
    rng.permutation(n_crop_faces)
    if n_crop_faces < tl.NUM_POINTS:
        rng.choice(n_crop_faces, tl.NUM_POINTS - n_crop_faces)
    return rng.choice(n_global_faces, tl.NUM_POINTS_SEG, replace=False)


def crop_boundary_tree(crop_path, vs_mean):
    vertices, faces = tl.read_vtp(str(crop_path))
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = np.unique(uniq[counts == 1])
    if len(boundary) == 0:
        return None
    return cKDTree(vertices[boundary] - vs_mean)


class Indexed(Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return (i, *self.ds[i])


# --------------------------------------------------
# DECODING
# --------------------------------------------------
def decode(h, centres, tree=None):
    """h: (N,) heat of the chosen query, centres: (N,3). Returns dict name -> point."""
    f = int(np.argmax(h))
    peak = h[f]
    out = {"argmax": centres[f]}
    tree = tree or cKDTree(centres)
    for name, r, t in SOFT:
        near = np.asarray(tree.query_ball_point(centres[f], r))
        w = np.clip(h[near] - t * peak, 0, None)
        out[name] = centres[f] if w.sum() <= 0 else (w[:, None] * centres[near]).sum(0) / w.sum()
    return out, f, peak


def load_model(run, which):
    ckpt = torch.load(tl.RUNS_DIR / run / f"{which}_stage2.pth", map_location="cpu", weights_only=False)
    args = SimpleNamespace(**ckpt["config"]["model"])
    model = teethdetr.TeethDETR(args)
    model.prob_out[-1] = nn.Conv1d(64, 6, kernel_size=1)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"{run}: {which} checkpoint from epoch {ckpt['epoch']} "
          f"(val mean {ckpt.get('val_metrics', {}).get('err_mm/mean', float('nan')):.4f} mm)")
    return model.to(tl.DEVICE).eval()


# --------------------------------------------------
# SUMMARY HELPERS
# --------------------------------------------------
def stats(e):
    e = np.asarray(e, dtype=float)
    if len(e) == 0:
        return "n=0"
    return (f"mean {e.mean():.3f} | median {np.median(e):.3f} | <=1mm {100 * (e <= 1).mean():5.1f}% "
            f"| <=2mm {100 * (e <= 2).mean():5.1f}% | >2mm {100 * (e > 2).mean():4.1f}% | n={len(e)}")


def stats_dict(e):
    e = np.asarray(e, dtype=float)
    return {"mean": float(e.mean()), "median": float(np.median(e)), "pck1": float((e <= 1).mean()),
            "pck2": float((e <= 2).mean()), "fail_gt2": float((e > 2).mean()), "n": int(len(e))}


def main():
    ap = argparse.ArgumentParser(description="Stage 2 failure analysis")
    ap.add_argument("--runs", nargs="+", required=True, help="run folder names under stage2_results/runs")
    ap.add_argument("--checkpoint", choices=["best", "last"], default="best")
    ap.add_argument("--max-val-scans", type=int, default=0)
    ap.add_argument("--eps", type=float, default=1.05, help="DBSCAN eps at evaluation (trained with 1.05)")
    ap.add_argument("--min-samples", type=int, default=30, help="DBSCAN min_samples (trained with 30)")
    ap.add_argument("--num-worst", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--name", default=None)
    cli = ap.parse_args()

    tl.set_seed(tl.SEED)
    teethdetr.cluster_faces = make_cluster_faces(cli.eps, cli.min_samples)
    name = cli.name or time.strftime("eval_%Y%m%d_%H%M%S")
    out_dir = tl.OUTPUT_DIR / "analysis" / name
    (out_dir / "worst").mkdir(parents=True, exist_ok=True)
    amp = not cli.no_amp and tl.DEVICE.type == "cuda"

    ex = json.load(open(tl.EXCLUSIONS_FILE))
    excluded_scans = set(ex["excluded_scans"])
    excluded_teeth = {(t["scan_id"], t["tooth"]) for t in ex["excluded_teeth"]}
    available = {p.name for p in tl.CROP_DIR.iterdir() if p.is_dir()}
    val_scans = [s for s in tl.read_split("val") if s in available and s not in excluded_scans]
    if cli.max_val_scans:
        val_scans = val_scans[:cli.max_val_scans]
    ds = tl.ToothStage2Dataset(val_scans, False, excluded_teeth)
    loader = DataLoader(Indexed(ds), batch_size=1, shuffle=False, num_workers=cli.workers,
                        persistent_workers=cli.workers > 0, pin_memory=True)

    names = cli.runs
    models = {r: load_model(r, cli.checkpoint) for r in names}
    matcher_crit = tl.Stage2Criterion("mse").to(tl.DEVICE)     # only its Hungarian matcher is used
    print(f"DBSCAN eps {cli.eps}, min_samples {cli.min_samples} | AMP {amp} | output {out_dir}")

    rows, sample_max = [], {r: [] for r in names}
    start = time.time()
    checked_ids = False
    with torch.no_grad():
        for step, batch in enumerate(loader, 1):
            idx = int(batch[0])
            features1, features2, gt_heat, labels, gt_offsets, vs_mean, landmarks = [t.to(tl.DEVICE) for t in batch[1:]]
            rec = ds.records[idx]
            centres = features1[0, :3].float().cpu().numpy().T
            gt = landmarks[0].cpu().numpy()
            vsm = vs_mean[0].cpu().numpy()
            tree = cKDTree(centres)
            btree = crop_boundary_tree(rec["crop"], vsm)
            gt_edge = btree.query(gt)[0] if btree else np.full(5, np.nan)
            gt_face = tree.query(gt)[1]                       # sampled face closest to each true landmark

            # global sample face labels (for DBSCAN purity / recall)
            gv, gf = tl.read_vtp(str(rec["full_mesh"]))
            n_crop = len(tl.read_vtp(str(rec["crop"]))[1])
            gids = global_ids_for(idx, n_crop, len(gf))
            if not checked_ids:
                assert np.allclose(gv[gf[gids]].mean(1), features2[0, :3].cpu().numpy().T, atol=1e-4), "global ids replay failed"
                checked_ids = True
            gl = global_fdi_labels(rec["scan"])[gids]
            tooth = int(rec["tooth"])
            n_tooth_faces = int((gl == tooth).sum())
            n_teeth_sample = len(np.unique(gl[gl > 0]))

            per_model = {}
            for r, model in models.items():
                with torch.autocast(device_type=tl.DEVICE.type, dtype=torch.float16, enabled=amp):
                    probs, heats, _ = model(features1, features2, vs_mean)
                probs, heats = probs.float(), heats.float()
                db = dict(DBSCAN_LOG)
                _, _, _, indices = matcher_crit(probs, labels, heats, gt_heat)
                src, tgt = [t.numpy() for t in indices[0]]
                matched = {int(t): int(s) for s, t in zip(src, tgt)}
                p = torch.softmax(probs[0], -1).cpu().numpy()
                H = heats[0].cpu().numpy()
                chosen = db.get("chosen")
                if chosen is not None:
                    cl = gl[chosen]
                    purity = float((cl == tooth).mean())
                    recall = float((cl == tooth).sum() / max(n_tooth_faces, 1))
                    vals, cnt = np.unique(cl, return_counts=True)
                    dominant = int(vals[cnt.argmax()])
                else:
                    purity = recall = np.nan
                    dominant = -1
                per_model[r] = dict(p=p, H=H, matched=matched, db=db, purity=purity, recall=recall, dominant=dominant,
                                    fallback=db["n_clusters"] <= 6 or chosen is None)

            ens_h = {}
            for c in range(5):
                hs = [per_model[r]["H"][int(per_model[r]["p"][:, c + 1].argmax())] for r in names]
                ens_h[c] = np.mean(hs, axis=0)

            for r in names:
                sample_max[r].append((0.0, idx))
            for c, lname in enumerate(LM):
                row = {"idx": idx, "scan": rec["scan"], "tooth": rec["tooth"], "type": tooth_type(tooth),
                       "jaw": "upper" if rec["scan"].endswith("_upper") else "lower", "landmark": lname,
                       "gt_edge_mm": float(gt_edge[c]), "n_teeth_in_sample": n_teeth_sample}
                for r in names:
                    m = per_model[r]
                    q = int(m["p"][:, c + 1].argmax())
                    h = m["H"][q]
                    pts, f, peak = decode(h, centres, tree)
                    errs = {k: float(np.linalg.norm(v - gt[c])) for k, v in pts.items()}
                    e = errs["argmax"]
                    # cause of a failure (> 2 mm), checked in this order
                    other = [k for k in range(5) if k != c]
                    d_other = np.linalg.norm(gt[other] - pts["argmax"], axis=1)
                    pred_edge = float(btree.query(pts["argmax"])[0]) if btree else np.nan
                    h_at_gt = float(h[gt_face[c]])
                    cause = ""
                    if e > FAIL_MM:
                        if q != m["matched"].get(c, q):
                            cause = "query_mixup"
                        elif d_other.min() < min(e, 1.5):
                            cause = f"swap_{LM[other[int(d_other.argmin())]]}"
                        elif h_at_gt >= 0.5 * peak:
                            cause = "two_peaks"
                        elif pred_edge < 0.5:
                            # true landmark also on the edge (typical for M/D contact points)?
                            cause = "along_edge" if gt_edge[c] < 0.5 else "drift_to_edge"
                        else:
                            cause = "other"
                    row.update({f"{r}:err_{k}": v for k, v in errs.items()})
                    row.update({f"{r}:peak": float(peak), f"{r}:n_half": int((h >= 0.5 * peak).sum()),
                                f"{r}:h_at_gt_rel": h_at_gt / max(peak, 1e-6),
                                f"{r}:pred_edge_mm": pred_edge, f"{r}:cause": cause,
                                f"{r}:db_clusters": m["db"]["n_clusters"], f"{r}:db_noise": m["db"]["noise"],
                                f"{r}:db_fallback": int(m["fallback"]), f"{r}:db_purity": m["purity"],
                                f"{r}:db_recall": m["recall"], f"{r}:db_dominant": m["dominant"],
                                f"{r}:db_chosen_dist": m["db"].get("chosen_dist", np.nan)})
                    s, i = sample_max[r][-1]
                    sample_max[r][-1] = (max(s, e), i)
                pts, _, _ = decode(ens_h[c], centres, tree)
                row.update({f"ensemble:err_{k}": float(np.linalg.norm(v - gt[c])) for k, v in pts.items()})
                rows.append(row)
            if step % 100 == 0 or step == len(loader):
                el = time.time() - start
                msg = " | ".join(f"{r} {np.mean([x[f'{r}:err_argmax'] for x in rows]):.3f}" for r in names)
                print(f"{step}/{len(loader)} | mean argmax err: {msg} | {el:.0f}s, ~{el / step * (len(loader) - step) / 60:.0f} min left", flush=True)

    # ---------------- save table ----------------
    keys = list(rows[0].keys())
    with open(out_dir / "per_landmark.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    # ---------------- summary ----------------
    col = lambda k: np.array([x[k] for x in rows])
    lm_col = col("landmark")
    type_col = col("type")
    lines, summary = [], {"runs": names, "checkpoint": cli.checkpoint, "eps": cli.eps,
                          "min_samples": cli.min_samples, "teeth": len(ds), "landmarks": len(rows)}
    P = lines.append
    P(f"Validation teeth: {len(ds)} | landmarks: {len(rows)} | DBSCAN eps {cli.eps}, min_samples {cli.min_samples}\n")
    P("== 1. Overall error by decoding ==")
    for r in names + ["ensemble"]:
        for k in DECODINGS:
            e = col(f"{r}:err_{k}")
            P(f"{r:18s} {k:12s} {stats(e)}")
            summary[f"{r}/{k}"] = stats_dict(e)
        P("")
    P("== 2. Mean error (argmax) per landmark and tooth type ==")
    header = f"{'':18s} {'type':9s} " + " ".join(f"{n:>8s}" for n in LM) + "      all  >2mm%"
    P(header)
    for r in names:
        for t in TOOTH_TYPES + ["all"]:
            sel = np.ones(len(rows), bool) if t == "all" else type_col == t
            e = col(f"{r}:err_argmax")
            vals = " ".join(f"{e[sel & (lm_col == n)].mean():8.3f}" for n in LM)
            P(f"{r:18s} {t:9s} {vals} {e[sel].mean():8.3f} {100 * (e[sel] > FAIL_MM).mean():6.1f}")
        P("")
    P("== 3. Failures (> 2 mm, argmax) by cause ==")
    for r in names:
        causes = col(f"{r}:cause")
        fails = causes[causes != ""]
        P(f"{r}: {len(fails)} failures ({100 * len(fails) / len(rows):.1f}% of landmarks)")
        u, cnt = np.unique(fails, return_counts=True)
        for k, n in sorted(zip(u, cnt), key=lambda z: -z[1]):
            P(f"    {k:18s} {n:5d}  ({100 * n / max(len(fails), 1):4.1f}%)")
        for n in LM:
            P(f"    {n:9s} failures: {int(((causes != '') & (lm_col == n)).sum())}")
        summary[f"{r}/causes"] = {k: int(n) for k, n in zip(u, cnt)}
    if len(names) == 2:
        a, b = [col(f"{r}:err_argmax") > FAIL_MM for r in names]
        P(f"Overlap: both fail {int((a & b).sum())} | only {names[0]} {int((a & ~b).sum())} | only {names[1]} {int((~a & b).sum())}")
        ea, eb = col(f"{names[0]}:err_argmax"), col(f"{names[1]}:err_argmax")
        P(f"Best-of-both (oracle choice per landmark): {stats(np.minimum(ea, eb))}")
        summary["overlap"] = {"both": int((a & b).sum()), "only_" + names[0]: int((a & ~b).sum()),
                              "only_" + names[1]: int((~a & b).sum())}
    P("")
    P("== 4. Heat-map shape ==")
    for r in names:
        P(f"{r:18s} peak {col(f'{r}:peak').mean():.3f} | faces above half peak: median {np.median(col(f'{r}:n_half')):.0f}, "
          f"mean {col(f'{r}:n_half').mean():.0f} | heat at true landmark / peak: median {np.median(col(f'{r}:h_at_gt_rel')):.2f}")
    P("")
    P("== 5. DBSCAN step (global jaw context) ==")
    first = np.array([x["landmark"] == LM[0] for x in rows])            # one row per tooth
    for r in names:
        ncl = col(f"{r}:db_clusters")[first]
        nte = col("n_teeth_in_sample")[first]
        pur = col(f"{r}:db_purity")[first].astype(float)
        rec_ = col(f"{r}:db_recall")[first].astype(float)
        fb = col(f"{r}:db_fallback")[first]
        dom = col(f"{r}:db_dominant")[first]
        tooth_ids = col("tooth")[first].astype(int)
        e_tooth = col(f"{r}:err_argmax").reshape(-1, 5).mean(1)
        P(f"{r}: clusters per jaw median {np.median(ncl):.0f} (teeth in jaw median {np.median(nte):.0f}); "
          f"fallback (<=6 clusters, no global context) {100 * fb.mean():.1f}% of teeth")
        P(f"    chosen cluster is mostly this tooth: {100 * np.mean(dom == tooth_ids):.1f}% | "
          f"purity median {np.nanmedian(pur):.2f}, <0.5 for {100 * np.mean(pur < 0.5):.1f}% | "
          f"recall median {np.nanmedian(rec_):.2f}, <0.5 for {100 * np.mean(rec_ < 0.5):.1f}%")
        good = (dom == tooth_ids) & (pur >= 0.8) & (rec_ >= 0.8)
        P(f"    tooth mean error when cluster clean (purity & recall >= 0.8, {good.sum()} teeth): {e_tooth[good].mean():.3f} mm"
          f" | otherwise ({(~good).sum()} teeth): {e_tooth[~good].mean():.3f} mm")
        summary[f"{r}/dbscan"] = {"clusters_median": float(np.median(ncl)), "fallback": float(fb.mean()),
                                  "dominant_correct": float(np.mean(dom == tooth_ids)),
                                  "clean_teeth": int(good.sum()), "err_clean": float(e_tooth[good].mean()),
                                  "err_not_clean": float(e_tooth[~good].mean()) if (~good).any() else None}
    P("")
    P("== 6. Mesial / Distal error vs distance of the true landmark from the crop edge ==")
    ge = col("gt_edge_mm")
    bins = [0, 0.25, 0.5, 1.0, 2.0, 99]
    for n in ["Mesial", "Distal"]:
        sel = lm_col == n
        P(f"  {n}: " + " | ".join(
            f"{bins[i]}-{bins[i + 1] if bins[i + 1] < 99 else 'inf'} mm: {100 * np.mean(sel & (ge >= bins[i]) & (ge < bins[i + 1])) / max(np.mean(sel), 1e-9):4.1f}% of pts" for i in range(len(bins) - 1)))
        for r in names:
            e = col(f"{r}:err_argmax")
            P(f"    {r:18s} " + " | ".join(
                f"{e[sel & (ge >= bins[i]) & (ge < bins[i + 1])].mean():.2f}" if (sel & (ge >= bins[i]) & (ge < bins[i + 1])).any() else "  - "
                for i in range(len(bins) - 1)))
    text = "\n".join(lines)
    print("\n" + text)
    (out_dir / "summary.txt").write_text(text)
    json.dump(summary, open(out_dir / "summary.json", "w"), indent=2)

    # ---------------- figures ----------------
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for r in names + ["ensemble"]:
        for k, ls in (("argmax", "-"), ("soft_r2_t50", "--")):
            e = np.sort(col(f"{r}:err_{k}"))
            ax[0].plot(e, np.arange(1, len(e) + 1) / len(e), ls, label=f"{r} {k}")
            ax[1].plot(e, 1 - np.arange(1, len(e) + 1) / len(e), ls, label=f"{r} {k}")
    ax[0].set(xlim=(0, 3), xlabel="error (mm)", ylabel="fraction of landmarks <= error", title="Error CDF")
    ax[1].set(xlim=(1, 15), yscale="log", xlabel="error (mm)", ylabel="fraction > error", title="Tail (log scale)")
    for a in ax:
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "error_cdf.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(TOOTH_TYPES), figsize=(16, 4), sharey=True)
    width = 0.8 / len(names)
    for a, t in zip(axes, TOOTH_TYPES):
        for j, r in enumerate(names):
            e = col(f"{r}:err_argmax")
            a.bar(np.arange(5) + j * width, [e[(type_col == t) & (lm_col == n)].mean() for n in LM], width, label=r)
        a.set_xticks(np.arange(5) + width * (len(names) - 1) / 2, [n[0] for n in LM])
        a.set_title(f"{t} ({int(np.sum((type_col == t) & (lm_col == LM[0])))} teeth)")
        a.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("mean error (mm)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "error_by_tooth_type.png", dpi=130)
    plt.close(fig)

    # ---------------- worst teeth ----------------
    with torch.no_grad():
        for r in names:
            worst = sorted(sample_max[r], reverse=True)[:cli.num_worst]
            for rank, (emax, i) in enumerate(worst, 1):
                f1, f2, gh, lab, _, vm, lmk = [t.unsqueeze(0).to(tl.DEVICE) for t in ds[i]]
                with torch.autocast(device_type=tl.DEVICE.type, dtype=torch.float16, enabled=amp):
                    probs, heats, _ = models[r](f1, f2, vm)
                probs, heats = probs.float(), heats.float()
                p = torch.softmax(probs[0], -1)
                queries = [int(p[:, c + 1].argmax()) for c in range(5)]
                rr = [x for x in rows if x["idx"] == i]
                rec = ds.records[i]
                title = (f"{r} | worst #{rank}: {rec['scan']} tooth {rec['tooth']} | "
                         + ", ".join(f"{x['landmark'][0]} {x[f'{r}:err_argmax']:.1f}mm{'(' + x[f'{r}:cause'] + ')' if x[f'{r}:cause'] else ''}" for x in rr)
                         + f"\nDBSCAN: {rr[0][f'{r}:db_clusters']} clusters, chosen cluster purity {rr[0][f'{r}:db_purity']:.2f}, "
                           f"recall {rr[0][f'{r}:db_recall']:.2f}, mostly tooth {rr[0][f'{r}:db_dominant']}")
                fig = tl.draw_heatmaps(f1, gh, heats, queries, lmk, title)
                fig.savefig(out_dir / "worst" / f"{r}_{rank:02d}_{rec['scan']}_t{rec['tooth']}.png", dpi=110)
                plt.close(fig)
    print(f"\nSaved: {out_dir}")


if __name__ == "__main__":
    main()
