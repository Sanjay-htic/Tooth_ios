"""Evaluation of the learned-tooth-context runs (E1-E4) against the baseline.

For every run on the full validation set:
  1. landmark error, argmax face and integral read-out (= soft_r2_t50 of the
     Step A analysis), next to the baseline numbers from Step A
  2. mean error per landmark and tooth type
  3. failures (> 2 mm) sorted into causes, same rules as eval_landmarks.py
     (query_mixup only exists for the query heads of E1/E2)
  4. tooth-context module: tooth-mask IoU, presence accuracy, soft-pick
     accuracy and weight on the true tooth, error when the pick is right/wrong,
     distance between the predicted and true tooth centre
  5. mesial/distal error against distance of the true point from the crop edge

Output: <data>/stage2_results/analysis/<name>/ (summary.txt, summary.json,
per_landmark.csv, error_cdf.png)

Example:
  python eval_context.py --runs ctx_E1_300 ctx_E2_300 ctx_E3_300 ctx_E4_300 --name ctx_E1_E4
"""
import csv
import json
import time
import argparse
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt

import train_landmarks as tl
from eval_landmarks import crop_boundary_tree, tooth_type, stats, stats_dict, TOOTH_TYPES, FAIL_MM
from context_model import TeethDETRContext, integral_decode, argmax_decode, N_POSITIONS
from train_context import JawTeethDataset, JawGroupSampler, select_heats

LM = tl.LANDMARK_ORDER
DEVICE = tl.DEVICE
BASELINE_SUMMARY = tl.REPO_ROOT / "results" / "stepA_mse_vs_awing" / "summary.json"
BASELINE_RUN = "s2_mse_300"
DECODINGS = ["argmax", "integral"]


def load_run(run, which):
    ckpt = torch.load(tl.RUNS_DIR / run / f"{which}_stage2.pth", map_location="cpu", weights_only=False)
    conf = ckpt["config"]
    cfg = conf["cfg"]
    model = TeethDETRContext(SimpleNamespace(**conf["model"]), arch_dir=cfg["arch_dir"],
                             fixed_heads=cfg["fixed_heads"], tau=cfg["tau"])
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"{run}: {conf['exp']} | {which} checkpoint, epoch {ckpt['epoch']}")
    return model.to(DEVICE).eval(), cfg, conf


def main():
    ap = argparse.ArgumentParser(description="Evaluate learned-tooth-context runs (E1-E4)")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--checkpoint", choices=["best", "last"], default="best")
    ap.add_argument("--max-val-scans", type=int, default=0)
    ap.add_argument("--teeth-per-jaw", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--name", default=None)
    cli = ap.parse_args()
    tl.set_seed(tl.SEED)
    amp = not cli.no_amp and DEVICE.type == "cuda"
    name = cli.name or time.strftime("ctx_eval_%Y%m%d_%H%M%S")
    out_dir = tl.OUTPUT_DIR / "analysis" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    ex = json.load(open(tl.EXCLUSIONS_FILE))
    excluded_scans = set(ex["excluded_scans"])
    excluded_teeth = {(t["scan_id"], t["tooth"]) for t in ex["excluded_teeth"]}
    available = {p.name for p in tl.CROP_DIR.iterdir() if p.is_dir()}
    val_scans = [s for s in tl.read_split("val") if s in available and s not in excluded_scans]
    if cli.max_val_scans:
        val_scans = val_scans[:cli.max_val_scans]
    ds = JawTeethDataset(val_scans, excluded_teeth, False)
    loader = DataLoader(ds, sampler=JawGroupSampler(ds, cli.teeth_per_jaw, shuffle=False, seed=tl.SEED),
                        batch_size=None, num_workers=cli.workers, persistent_workers=cli.workers > 0, pin_memory=True)
    runs = {r: load_run(r, cli.checkpoint) for r in cli.runs}
    criterion = tl.Stage2Criterion("mse").to(DEVICE)       # Hungarian matcher, for query_mixup

    rows, teeth = [], []
    start = time.time()
    with torch.no_grad():
        for step, b in enumerate(loader, 1):
            b = {k: v.to(DEVICE) for k, v in b.items()}
            T = b["features1"].shape[0]
            xyz = b["features1"][:, :3]
            per_run = {}
            for r, (model, cfg, _) in runs.items():
                with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=amp):
                    jaw = model.encode_jaw(b["features2"][None], b["jaw_type"][None])
                    out = model(b["features1"], b["centres"], jaw, torch.zeros(T, dtype=torch.long, device=DEVICE))
                if cfg["fixed_heads"]:
                    heats, matched_ok = out["heats"].float(), np.ones((T, 5), bool)
                else:
                    heats, q = select_heats(out, False)
                    heats = heats.float()
                    labels = torch.tensor([[tl.CLASS_IDS[x] for x in LM]] * T, device=DEVICE)
                    _, _, _, idx = criterion(out["probs"].float(), labels, out["heats"].float(), b["gt_heat"])
                    matched_ok = np.zeros((T, 5), bool)
                    for t, (src, tgt) in enumerate(idx):
                        m = {int(j): int(i) for i, j in zip(src, tgt)}
                        matched_ok[t] = [m.get(c, -1) == int(q[t, c]) for c in range(5)]
                # tooth-context diagnostics (per jaw, per tooth)
                logits = jaw["mask_logits"][0].float()
                target = b["jaw_pos"][None] == torch.arange(N_POSITIONS, device=DEVICE)[:, None]
                present = target.any(-1)
                pm = torch.sigmoid(logits) > 0.5
                iou = ((pm & target).sum(-1).float() / (pm | target).sum(-1).clamp_min(1).float())
                a = torch.softmax(out["pick_logits"].float(), -1)
                tp = b["tooth_pos"]
                true_centroid = torch.stack([b["features2"][:3, b["jaw_pos"] == int(p)].float().mean(-1) for p in tp])
                per_run[r] = dict(
                    heats=heats.cpu().numpy(), matched_ok=matched_ok,
                    pred_int=integral_decode(heats, xyz).cpu().numpy(), pred_arg=argmax_decode(heats, xyz).cpu().numpy(),
                    iou=iou[tp].cpu().numpy(), pres_acc=float(((jaw["presence_logits"][0] > 0) == present).float().mean()),
                    pick_ok=(a.argmax(-1) == tp).cpu().numpy(), pick_w=a.gather(1, tp[:, None])[:, 0].cpu().numpy(),
                    centroid_err=(jaw["centroids"][0][tp] - true_centroid).norm(dim=-1).cpu().numpy())
            for t in range(T):
                rid = int(b["rec_ids"][t])
                rec = ds.records[rid]
                centres = xyz[t].float().cpu().numpy().T
                gt = b["landmarks"][t].cpu().numpy()
                tree = cKDTree(centres)
                btree = crop_boundary_tree(rec["crop"], b["centres"][t].cpu().numpy())
                gt_edge = btree.query(gt)[0] if btree else np.full(5, np.nan)
                gt_face = tree.query(gt)[1]
                tooth_row = {"scan": rec["scan"], "tooth": rec["tooth"], "type": tooth_type(rec["tooth"])}
                for r, m in per_run.items():
                    tooth_row.update({f"{r}:iou": float(m["iou"][t]), f"{r}:pick_ok": bool(m["pick_ok"][t]),
                                      f"{r}:pick_w": float(m["pick_w"][t]), f"{r}:centroid_err": float(m["centroid_err"][t]),
                                      f"{r}:pres_acc": m["pres_acc"]})
                errs_tooth = {r: [] for r in per_run}
                for c, lname in enumerate(LM):
                    row = {"scan": rec["scan"], "tooth": rec["tooth"], "type": tooth_type(rec["tooth"]),
                           "jaw": "upper" if rec["scan"].endswith("_upper") else "lower", "landmark": lname,
                           "gt_edge_mm": float(gt_edge[c])}
                    for r, m in per_run.items():
                        h = m["heats"][t, c]
                        p_arg, p_int = m["pred_arg"][t, c], m["pred_int"][t, c]
                        e_arg, e_int = float(np.linalg.norm(p_arg - gt[c])), float(np.linalg.norm(p_int - gt[c]))
                        peak = float(h.max())
                        other = [k for k in range(5) if k != c]
                        d_other = np.linalg.norm(gt[other] - p_arg, axis=1)
                        pred_edge = float(btree.query(p_arg)[0]) if btree else np.nan
                        cause = ""
                        if e_arg > FAIL_MM:
                            if not m["matched_ok"][t, c]:
                                cause = "query_mixup"
                            elif d_other.min() < min(e_arg, 1.5):
                                cause = f"swap_{LM[other[int(d_other.argmin())]]}"
                            elif float(h[gt_face[c]]) >= 0.5 * peak:
                                cause = "two_peaks"
                            elif pred_edge < 0.5:
                                cause = "along_edge" if gt_edge[c] < 0.5 else "drift_to_edge"
                            else:
                                cause = "other"
                        row.update({f"{r}:err_argmax": e_arg, f"{r}:err_integral": e_int, f"{r}:peak": peak,
                                    f"{r}:cause": cause, f"{r}:pick_ok": bool(m["pick_ok"][t])})
                        errs_tooth[r].append(e_arg)
                    rows.append(row)
                for r in per_run:
                    tooth_row[f"{r}:err"] = float(np.mean(errs_tooth[r]))
                teeth.append(tooth_row)
            if step % 100 == 0 or step == len(loader):
                el = time.time() - start
                msg = " | ".join(f"{r} {np.mean([x[f'{r}:err_argmax'] for x in rows]):.3f}" for r in runs)
                print(f"{step}/{len(loader)} | mean argmax err: {msg} | {el:.0f}s", flush=True)

    with open(out_dir / "per_landmark.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    col = lambda k, src=rows: np.array([x[k] for x in src])
    lm_col, type_col = col("landmark"), col("type")
    names = list(runs)
    summary = {"runs": names, "checkpoint": cli.checkpoint, "teeth": len(teeth), "landmarks": len(rows)}
    lines = []
    P = lines.append
    P(f"Validation teeth: {len(teeth)} | landmarks: {len(rows)} | checkpoint: {cli.checkpoint}\n")

    P("== 1. Overall error (baseline from Step A: same validation teeth, integral = soft_r2_t50) ==")
    if BASELINE_SUMMARY.exists():
        base = json.load(open(BASELINE_SUMMARY))
        for k, bk in (("argmax", "argmax"), ("integral", "soft_r2_t50")):
            s = base.get(f"{BASELINE_RUN}/{bk}")
            if s:
                P(f"{'baseline ' + BASELINE_RUN:24s} {k:9s} mean {s['mean']:.3f} | median {s['median']:.3f} | "
                  f"<=1mm {100 * s['pck1']:5.1f}% | <=2mm {100 * s['pck2']:5.1f}% | >2mm {100 * s['fail_gt2']:4.1f}% | n={s['n']}")
        summary["baseline"] = {k: base.get(f"{BASELINE_RUN}/{bk}") for k, bk in (("argmax", "argmax"), ("integral", "soft_r2_t50"))}
    for r in names:
        for k in DECODINGS:
            e = col(f"{r}:err_{k}")
            P(f"{r:24s} {k:9s} {stats(e)}")
            summary[f"{r}/{k}"] = stats_dict(e)
    P("")

    P("== 2. Mean error (argmax) per landmark and tooth type ==")
    P(f"{'':24s} {'type':9s} " + " ".join(f"{n:>8s}" for n in LM) + "      all  >2mm%")
    for r in names:
        e = col(f"{r}:err_argmax")
        for t in TOOTH_TYPES + ["all"]:
            sel = np.ones(len(rows), bool) if t == "all" else type_col == t
            P(f"{r:24s} {t:9s} " + " ".join(f"{e[sel & (lm_col == n)].mean():8.3f}" for n in LM)
              + f" {e[sel].mean():8.3f} {100 * (e[sel] > FAIL_MM).mean():6.1f}")
        summary[f"{r}/per_landmark"] = {n: float(e[lm_col == n].mean()) for n in LM}
        P("")

    P("== 3. Failures (> 2 mm, argmax) by cause ==")
    for r in names:
        causes = col(f"{r}:cause")
        fails = causes[causes != ""]
        P(f"{r}: {len(fails)} failures ({100 * len(fails) / len(rows):.1f}% of landmarks)")
        u, cnt = np.unique(fails, return_counts=True)
        for k, n in sorted(zip(u, cnt), key=lambda z: -z[1]):
            P(f"    {k:18s} {n:5d}  ({100 * n / max(len(fails), 1):4.1f}%)")
        wrong_side = int(sum(n for k, n in zip(u, cnt) if k in ("swap_Facial", "swap_Lingual", "swap_Mesial", "swap_Distal")))
        P(f"    wrong side of the tooth (swaps with M/D/F/L): {wrong_side}")
        summary[f"{r}/causes"] = {k: int(n) for k, n in zip(u, cnt)}
    P("")

    P("== 4. Tooth-context module (replaces DBSCAN) ==")
    for r in names:
        iou, ok, pw = col(f"{r}:iou", teeth), col(f"{r}:pick_ok", teeth).astype(bool), col(f"{r}:pick_w", teeth)
        ce, pa, te = col(f"{r}:centroid_err", teeth), col(f"{r}:pres_acc", teeth), col(f"{r}:err", teeth)
        P(f"{r}: tooth-mask IoU of the current tooth: mean {iou.mean():.3f}, median {np.median(iou):.3f}, <0.5 for {100 * (iou < 0.5).mean():.1f}%")
        P(f"    presence accuracy {100 * pa.mean():.1f}% | predicted vs true tooth centre: median {np.median(ce):.2f} mm, >2 mm for {100 * (ce > 2).mean():.1f}%")
        P(f"    soft pick: right tooth {100 * ok.mean():.1f}% | weight on right tooth: mean {pw.mean():.3f}, median {np.median(pw):.3f}")
        P(f"    tooth mean error when pick right ({ok.sum()} teeth): {te[ok].mean():.3f} mm"
          + (f" | when wrong ({(~ok).sum()} teeth): {te[~ok].mean():.3f} mm" if (~ok).any() else ""))
        summary[f"{r}/context"] = {"mask_iou_mean": float(iou.mean()), "presence_acc": float(pa.mean()),
                                   "centroid_err_median": float(np.median(ce)), "pick_acc": float(ok.mean()),
                                   "pick_weight_mean": float(pw.mean()), "err_pick_right": float(te[ok].mean()),
                                   "err_pick_wrong": float(te[~ok].mean()) if (~ok).any() else None}
    P("")

    P("== 5. Mesial / Distal error vs distance of the true landmark from the crop edge ==")
    ge = col("gt_edge_mm")
    bins = [0, 0.25, 0.5, 1.0, 2.0, 99]
    for n in ["Mesial", "Distal"]:
        sel = lm_col == n
        P(f"  {n}: bins " + " | ".join(f"{bins[i]}-{bins[i + 1] if bins[i + 1] < 99 else 'inf'} mm" for i in range(len(bins) - 1)))
        for r in names:
            e = col(f"{r}:err_argmax")
            P(f"    {r:22s} " + " | ".join(
                f"{e[sel & (ge >= bins[i]) & (ge < bins[i + 1])].mean():.2f}" if (sel & (ge >= bins[i]) & (ge < bins[i + 1])).any() else "  - "
                for i in range(len(bins) - 1)))
    text = "\n".join(lines)
    print("\n" + text)
    (out_dir / "summary.txt").write_text(text)
    json.dump(summary, open(out_dir / "summary.json", "w"), indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for r in names:
        for k, ls in (("argmax", "-"), ("integral", "--")):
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
    print(f"\nSaved: {out_dir}")


if __name__ == "__main__":
    main()
