"""For every failed landmark (>2 mm): is the prediction on the wrong side of the tooth?
M/D: side along the GT mesial->distal axis; F/L: side along the GT facial->lingual axis."""
import os, sys, csv, json
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "training"))
import train_landmarks as tl
import eval_landmarks as ev
import models.teethdetr as td
td.cluster_faces = ev.make_cluster_faces(1.05, 30)
out = tl.OUTPUT_DIR / "analysis" / "stepA_mse_vs_awing"
rows = list(csv.DictReader(open(out / "per_landmark.csv")))
runs = ["s2_mse_300", "s2_awing_wm_300"]
fail_idx = sorted({int(r["idx"]) for r in rows if any(float(r[f"{m}:err_argmax"]) > 2 for m in runs)})
ex = json.load(open(tl.EXCLUSIONS_FILE))
avail = {p.name for p in tl.CROP_DIR.iterdir() if p.is_dir()}
val = [s for s in tl.read_split("val") if s in avail and s not in set(ex["excluded_scans"])]
ds = tl.ToothStage2Dataset(val, False, {(t["scan_id"], t["tooth"]) for t in ex["excluded_teeth"]})
models = {r: ev.load_model(r, "best") for r in runs}
pair = {0: 1, 1: 0, 3: 4, 4: 3}       # M<->D, F<->L
res = {r: {n: [0, 0, 0] for n in tl.LANDMARK_ORDER} for r in runs}   # [fails, wrong side, ...]
height = {r: [] for r in runs}
with torch.no_grad():
    for k, i in enumerate(fail_idx):
        f1, f2, gh, lab, _, vm, lm = [t.unsqueeze(0).to(tl.DEVICE) for t in ds[i]]
        C = f1[0, :3].float().cpu().numpy().T; G = lm[0].cpu().numpy()
        for r, m in models.items():
            with torch.autocast("cuda", dtype=torch.float16):
                pr, ht, _ = m(f1, f2, vm)
            p = torch.softmax(pr[0].float(), -1).cpu().numpy(); H = ht[0].float().cpu().numpy()
            for c, n in enumerate(tl.LANDMARK_ORDER):
                q = int(p[:, c + 1].argmax()); x = C[int(H[q].argmax())]
                if np.linalg.norm(x - G[c]) <= 2: continue
                res[r][n][0] += 1
                if c in pair:
                    o = pair[c]; axis = G[c] - G[o]; mid = (G[c] + G[o]) / 2
                    if np.dot(x - mid, axis) < 0: res[r][n][1] += 1
        if k % 50 == 0: print(k, len(fail_idx), flush=True)
for r in runs:
    print(r)
    for n, (f, w, _) in res[r].items():
        print(f"  {n:8s} failures {f:4d}" + (f" | on the wrong side of the tooth: {w:4d} ({100*w/max(f,1):.0f}%)" if n != "Cusp" else ""))
