"""
Landmark inference on new intra-oral scans: Stage 1 (TeethGNN) + Stage 2 (learned tooth context, E1-E4).

Steps for each jaw scan (.ply / .stl / .obj / .vtp):
  1. Align to the IOSLandmarks-1k frame (x = left-right, y = front(-) to back(+), z = vertical,
     crowns of the upper jaw pointing -z, lower +z) with a rigid rotation (no mirroring) and a shift
     to the dataset's mean jaw position. The inverse is applied to every output.
  2. Resample to the training meshes' resolution (mean face area ~0.042 mm^2, VTK quadric decimation).
  3. Stage 1 TeethGNN on 9,998 sampled faces: tooth boxes (class-agnostic instances), kept if p > 0.5,
     duplicates resolved (overlap > 0.3), >= 120 faces; mapped to all faces by nearest neighbour.
  4. Stage 2 jaw side (encode_jaw): 16 tooth-position masks + presence, averaged over several face
     samplings and mapped to all faces -> per-face tooth position (FDI).
  5. Tooth crops, two sources:
       mask   : faces of one predicted tooth (Stage 2 mask), largest piece -> ~10,000 faces.
                Same kind of crop as in training (crops were cut from the true tooth labels).
       stage1 : faces inside one Stage 1 box (the official ToothLDNet inference crop); its tooth
                number comes from the soft pick.
  6. Stage 2 tooth side: soft pick + heads -> 5 landmarks per tooth (argmax and integral read-out).

Outputs in <out-dir>/<scan name>/ (coordinates in the ORIGINAL scan frame, mm):
  landmarks_<source>.json, landmarks_<source>.mrk.json (3D Slicer, LPS = file coordinates),
  landmarks_<source>.ply (scan + coloured spheres), overview.png, summary.json

Check on a dataset scan with known landmarks (the scan is treated like a new one, then compared):
  python infer_scan.py --inputs <dataset>/meshes/meshes/00_0d54de809034_lower.vtp --annotations <dataset>/annotations/annotations/json

Usage:
  python infer_scan.py --inputs "D:/.../NADHA UpperJawScan.ply" "D:/.../NADHA LowerJawScan.ply" --run ctx_E1_full
"""
import sys
import json
import time
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "training"))
sys.path.insert(0, str(HERE.parent / "preprocessing"))

import train_landmarks as tl                                      # noqa: E402
from train_landmarks import calc_features                         # noqa: E402
from context_model import TeethDETRContext, integral_decode, argmax_decode   # noqa: E402
from generate_tooth_crops import adjust_mesh_faces, quadric_decimate          # noqa: E402

LM = ["Mesial", "Distal", "Cusp", "Facial", "Lingual"]
LM_RGB = {"Mesial": (214, 39, 40), "Distal": (31, 119, 180), "Cusp": (44, 160, 44),
          "Facial": (255, 127, 14), "Lingual": (148, 103, 189)}
UPPER_FDI = [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28]
LOWER_FDI = [38, 37, 36, 35, 34, 33, 32, 31, 41, 42, 43, 44, 45, 46, 47, 48]
# Mean jaw position in the training meshes (vertex mean, mm), measured on 40 training scans.
DATASET_MEAN = {"upper": np.array([0.0, -6.5, 8.8]), "lower": np.array([0.9, -5.0, -4.8])}
DATASET_FACE_AREA = 0.042          # mm^2, mean face area of the training meshes
STAGE1_CKPT = tl.ROOT / "ToothLDNet_training_data" / "runs" / "stage1_run1" / "best_teethgnn_localization.pth"


# --------------------------------------------------
# models
# --------------------------------------------------
def import_teethgnn():
    """TeethGNN lives in Tooth_location__train, whose 'models'/'utils' packages clash with TeethLand_train's."""
    loc = str(tl.REPO / "Tooth_location__train")
    clash = ("models", "utils", "data")
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k.split(".")[0] in clash}
    sys.path.insert(0, loc)
    try:
        from models.teethgnn import TeethGNN
    finally:
        sys.path.remove(loc)
        for k in [k for k in sys.modules if k.split(".")[0] in clash]:
            del sys.modules[k]
        sys.modules.update(saved)
    return TeethGNN


def load_stage1(device):
    ckpt = torch.load(STAGE1_CKPT, map_location="cpu", weights_only=False)
    model = import_teethgnn()(SimpleNamespace(**ckpt["config"]))
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Stage 1: {STAGE1_CKPT.parent.name}, epoch {ckpt['epoch']}")
    return model.to(device).eval()


def load_stage2(run, which, device):
    ckpt = torch.load(tl.RUNS_DIR / run / f"{which}_stage2.pth", map_location="cpu", weights_only=False)
    conf = ckpt["config"]
    cfg = conf["cfg"]
    model = TeethDETRContext(SimpleNamespace(**conf["model"]), arch_dir=cfg["arch_dir"],
                             fixed_heads=cfg["fixed_heads"], tau=cfg["tau"])
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Stage 2: {run} ({conf['exp']}), {which} checkpoint, epoch {ckpt['epoch']}")
    return model.to(device).eval(), cfg


# --------------------------------------------------
# mesh i/o and alignment
# --------------------------------------------------
def read_mesh(path):
    path = Path(path)
    if path.suffix.lower() == ".vtp":
        v, f = tl.read_vtp(str(path))
        return trimesh.Trimesh(v.astype(np.float64), f, process=False)
    m = trimesh.load(str(path), process=False)
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(list(m.geometry.values()))
    return m


def jaw_of(path, forced):
    if forced:
        return forced
    name = Path(path).stem.lower()
    if "upper" in name or "maxill" in name:
        return "upper"
    if "lower" in name or "mandib" in name:
        return "lower"
    raise ValueError(f"Cannot tell upper/lower from the file name {path}; pass --jaw")


def alignment(mesh, jaw):
    """Rotation R (rows = new x, y, z axes in scan coordinates), centre c and shift t:
    aligned = (p - c) @ R.T + t. Proper rotation (det +1), so left/right is preserved.
    Checked on 83 training meshes (already in this frame): median 3.8 deg from identity, none > 20 deg."""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    c = v.mean(0)
    fc, fn, fa = mesh.triangles_center, mesh.face_normals, mesh.area_faces
    # vertical axis = least-variance direction of the (area-weighted) surface
    w = fa / fa.sum()
    mu = (fc * w[:, None]).sum(0)
    ax = np.linalg.eigh(((fc - mu) * w[:, None]).T @ (fc - mu))[1][:, 0]
    # crown end: faces in the end slab face outward along the axis (cusps); the cut gum edge does not
    h = (fc - mu) @ ax
    lo, hi = np.quantile(h, [0.08, 0.92])
    out_hi = ((fn[h >= hi] @ ax) * fa[h >= hi]).sum() / fa[h >= hi].sum()
    out_lo = ((fn[h <= lo] @ -ax) * fa[h <= lo]).sum() / fa[h <= lo].sum()
    occlusal = ax if out_hi > out_lo else -ax
    z = -occlusal if jaw == "upper" else occlusal          # upper crowns face -z, lower +z
    # back (+y) = the open side of the horseshoe, seen in the crown half (no palate)
    hh = (fc - mu) @ occlusal
    crown = hh >= np.median(hh)
    a = np.cross(z, [1.0, 0, 0]) if abs(z[0]) < 0.9 else np.cross(z, [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(z, a)
    q = np.stack([(fc[crown] - mu) @ a, (fc[crown] - mu) @ b], 1)
    q -= (q.max(0) + q.min(0)) / 2
    hist, _ = np.histogram(np.arctan2(q[:, 1], q[:, 0]), bins=72, range=(-np.pi, np.pi), weights=fa[crown])
    empty = np.concatenate([hist <= 0.15 * hist.mean()] * 2)
    best = run = end = 0
    for i, e in enumerate(empty):
        run = run + 1 if e else 0
        if run > best:
            best, end = run, i
    best = min(best, 72)
    g = -np.pi + ((end - best / 2 + 0.5) % 72) * (2 * np.pi / 72)
    y = np.cos(g) * a + np.sin(g) * b
    x = np.cross(y, z)
    return np.stack([x, y, z]), c, DATASET_MEAN[jaw]


def to_aligned(p, R, c, t):
    return (p - c) @ R.T + t


def to_scan(p, R, c, t):
    return (p - t) @ R + c


def resample(mesh):
    target = int(round(mesh.area / DATASET_FACE_AREA))
    if len(mesh.faces) > 1.15 * target:
        mesh = quadric_decimate(mesh, target)
    return trimesh.Trimesh(np.asarray(mesh.vertices, np.float32).astype(np.float64), mesh.faces, process=False)


# --------------------------------------------------
# stage 1
# --------------------------------------------------
@torch.no_grad()
def run_stage1(model, mesh, device, rng, n_points=9998, p_thr=0.5, dup=0.3, min_faces=120):
    ids = rng.choice(len(mesh.faces), n_points, replace=len(mesh.faces) < n_points)
    x = calc_features(torch.tensor(mesh.vertices, dtype=torch.float32), torch.tensor(mesh.faces[ids]))
    masks, probs, offsets = model(x[None].to(device))
    q = masks.shape[1]
    p = torch.softmax(probs[0].float(), -1)[:, 1].cpu().numpy()
    fg = (torch.softmax(masks[0].float().view(q, 2, -1), 1)[:, 1] > 0.5).cpu().numpy()
    kept = []
    for i in np.argsort(-p):
        if p[i] <= p_thr or fg[i].sum() < min_faces:
            continue
        if any((fg[i] & fg[j]).sum() > dup * min(fg[i].sum(), fg[j].sum()) for j in kept):
            continue
        kept.append(i)
    # nearest sampled face for every face of the mesh
    _, nn_ = cKDTree(mesh.triangles_center[ids]).query(mesh.triangles_center, k=1)
    boxes = [fg[i][nn_] for i in kept]
    return boxes, p[kept], offsets[0].cpu().numpy().T, ids


# --------------------------------------------------
# stage 2
# --------------------------------------------------
@torch.no_grad()
def encode_jaw(model, mesh, jaw, device, rng, n_samplings=4):
    """Jaw dict of the first sampling (used for the soft pick) and per-face mask probabilities
    (16, F) averaged over n_samplings face samplings."""
    jt = torch.tensor([0 if jaw == "upper" else 1], device=device)
    v = torch.tensor(mesh.vertices, dtype=torch.float32)
    centres = mesh.triangles_center
    acc = np.zeros((16, len(mesh.faces)), np.float32)
    first = None
    for s in range(n_samplings):
        gids = rng.choice(len(mesh.faces), tl.NUM_POINTS_SEG, replace=False)
        jd = model.encode_jaw(calc_features(v, torch.tensor(mesh.faces[gids]))[None].to(device), jt)
        prob = torch.sigmoid(jd["mask_logits"][0].float()).cpu().numpy()          # 16, N2
        _, nn_ = cKDTree(centres[gids]).query(centres, k=3)
        acc += prob[:, nn_].mean(-1)
        if first is None:
            first = jd
    return first, acc / n_samplings


def largest_piece(mesh, face_mask):
    if face_mask.sum() == 0:
        return None
    sub = trimesh.Trimesh(mesh.vertices, mesh.faces[face_mask], process=False)
    sub.remove_unreferenced_vertices()
    pieces = sub.split(only_watertight=False)
    return max(pieces, key=lambda m: len(m.faces)) if len(pieces) > 1 else sub


@torch.no_grad()
def landmarks_for_crop(model, cfg, jaw_dict, crop, device, rng):
    v = np.asarray(crop.vertices, np.float32)
    f = np.asarray(crop.faces)
    mean = v.mean(0)
    n = len(f)
    sel = rng.permutation(n)
    sel = sel[:tl.NUM_POINTS] if n >= tl.NUM_POINTS else np.concatenate([sel, rng.choice(n, tl.NUM_POINTS - n)])
    f1 = calc_features(torch.from_numpy(v - mean), torch.from_numpy(f[sel]))[None].to(device)
    centre = torch.from_numpy(mean)[None].to(device)
    out = model(f1, centre, jaw_dict, torch.zeros(1, dtype=torch.long, device=device))
    if cfg["fixed_heads"]:
        heats, conf = out["heats"].float(), None
    else:
        p = torch.softmax(out["probs"].float(), -1)                                # 1,M,6
        q = p[:, :, 1:].argmax(1)                                                  # 1,5
        heats = torch.gather(out["heats"].float(), 1, q[..., None].expand(-1, -1, out["heats"].shape[-1]))
        conf = p[0, q[0], torch.arange(1, 6, device=device)].cpu().numpy()        # class prob per landmark
    xyz = f1[:, :3]
    arg = argmax_decode(heats, xyz)[0].cpu().numpy() + mean
    integ = integral_decode(heats, xyz)[0].cpu().numpy() + mean
    pick = torch.softmax(out["pick_logits"][0].float(), -1).cpu().numpy()
    return {"argmax": arg, "integral": integ, "peak": heats[0].max(-1).values.cpu().numpy(),
            "class_prob": conf, "pick": pick, "centre": mean}


# --------------------------------------------------
# outputs
# --------------------------------------------------
def write_outputs(out_dir, source, teeth, mesh_scan, R, c, t, readout):
    rows = []
    for tooth in teeth:
        lm = to_scan(tooth[readout], R, c, t)
        rows.append({"fdi": tooth["fdi"], "pick_weight": round(float(tooth["pick_weight"]), 3),
                     "crop_faces": tooth["crop_faces"],
                     "landmarks": {n: [round(float(x), 4) for x in lm[i]] for i, n in enumerate(LM)},
                     "heat_peak": {n: round(float(tooth["peak"][i]), 3) for i, n in enumerate(LM)},
                     **({"class_prob": {n: round(float(tooth["class_prob"][i]), 3) for i, n in enumerate(LM)}}
                        if tooth["class_prob"] is not None else {})})
    json.dump({"crop_source": source, "readout": readout, "frame": "original scan coordinates (mm)",
               "teeth": rows}, open(out_dir / f"landmarks_{source}.json", "w"), indent=2)
    points = [{"label": f"{r['fdi']}_{n}", "position": r["landmarks"][n], "description": n}
              for r in rows for n in LM]
    json.dump({"@schema": "https://raw.githubusercontent.com/slicer/slicer/main/Modules/Loadable/Markups/"
                          "Resources/Schema/markups-schema-v1.0.3.json#",
               "markups": [{"type": "Fiducial", "coordinateSystem": "LPS", "coordinateUnits": "mm",
                            "controlPoints": points}]},
              open(out_dir / f"landmarks_{source}.mrk.json", "w"), indent=2)
    spheres = []
    for r in rows:
        for n in LM:
            s = trimesh.creation.icosphere(subdivisions=2, radius=0.4)
            s.apply_translation(r["landmarks"][n])
            s.visual.vertex_colors = (*LM_RGB[n], 255)
            spheres.append(s)
    scan = mesh_scan.copy()
    scan.visual.vertex_colors = (205, 205, 205, 255)
    trimesh.util.concatenate([scan] + spheres).export(out_dir / f"landmarks_{source}.ply")
    return rows


def overview(out_dir, name, mesh_al, face_pos, fdi_list, boxes, teeth_mask, teeth_s1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap("tab20")
    rng = np.random.default_rng(0)
    ids = rng.choice(len(mesh_al.faces), min(40000, len(mesh_al.faces)), replace=False)
    pts = mesh_al.triangles_center[ids]
    fig, ax = plt.subplots(1, 3, figsize=(21, 7.5))
    # stage 1 boxes
    col = np.full((len(ids), 4), (0.85, 0.85, 0.85, 1.0))
    for i, b in enumerate(boxes):
        col[b[ids]] = cmap(i % 20)
    ax[0].scatter(pts[:, 0], pts[:, 1], c=col, s=1.2, linewidths=0)
    ax[0].set_title(f"Stage 1 tooth boxes: {len(boxes)} found")
    # stage 2 masks
    col = np.full((len(ids), 4), (0.85, 0.85, 0.85, 1.0))
    fp = face_pos[ids]
    col[fp >= 0] = cmap(fp[fp >= 0] % 20)
    ax[1].scatter(pts[:, 0], pts[:, 1], c=col, s=1.2, linewidths=0)
    for k in np.unique(face_pos[face_pos >= 0]):
        cen = mesh_al.triangles_center[face_pos == k].mean(0)
        ax[1].text(cen[0], cen[1], str(fdi_list[k]), ha="center", va="center", fontsize=10, weight="bold",
                   bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.75, lw=0))
    ax[1].set_title(f"Stage 2 tooth masks (FDI): {len(np.unique(face_pos[face_pos >= 0]))} teeth")
    # landmarks
    ax[2].scatter(pts[:, 0], pts[:, 1], c="#d0d0d0", s=1.0, linewidths=0)
    for tooth in teeth_mask:
        for i, n in enumerate(LM):
            p = tooth["integral"][i]
            ax[2].scatter(p[0], p[1], color=np.array(LM_RGB[n]) / 255, s=22, edgecolors="k", linewidths=0.4)
    for tooth in teeth_s1:
        for i, n in enumerate(LM):
            p = tooth["integral"][i]
            ax[2].scatter(p[0], p[1], color=np.array(LM_RGB[n]) / 255, s=22, marker="x", linewidths=0.9)
    for n in LM:
        ax[2].scatter([], [], color=np.array(LM_RGB[n]) / 255, s=22, label=n)
    ax[2].legend(loc="lower center", ncol=5, fontsize=9, frameon=False)
    ax[2].set_title("Landmarks: dots = mask crops, crosses = Stage 1 box crops")
    for a in ax:
        a.set_aspect("equal")
        a.invert_yaxis()                       # front (-y) at the top
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle(f"{name} — occlusal view in the training frame (front at top)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "overview.png", dpi=110)
    plt.close(fig)


def compare_annotations(ann_dir, scan_name, teeth, R, c, t, readout):
    path = Path(ann_dir) / f"{scan_name}.json"
    if not path.exists():
        return None
    gt = {}
    for it in json.load(open(path))["landmarks"]:
        gt[(int(str(it["label_id"]).split("_")[0]), it["class"])] = np.array(it["coord"], float)
    errs = []
    for tooth in teeth:
        lm = to_scan(tooth[readout], R, c, t)
        for i, n in enumerate(LM):
            if (tooth["fdi"], n) in gt:
                errs.append(float(np.linalg.norm(lm[i] - gt[(tooth["fdi"], n)])))
    n_gt_teeth = len({k[0] for k in gt})
    return {"teeth_gt": n_gt_teeth, "teeth_matched": len({t_["fdi"] for t_ in teeth if any((t_["fdi"], n) in gt for n in LM)}),
            "mean_mm": float(np.mean(errs)) if errs else None, "median_mm": float(np.median(errs)) if errs else None,
            "within_1mm": float(np.mean(np.array(errs) < 1)) if errs else None, "n": len(errs)}


# --------------------------------------------------
# main
# --------------------------------------------------
def process(path, cli, stage1, stage2, cfg, device):
    t0 = time.time()
    jaw = jaw_of(path, cli.jaw)
    fdi_list = UPPER_FDI if jaw == "upper" else LOWER_FDI
    name = Path(path).stem.replace(" ", "_")
    out_dir = Path(cli.out_dir) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cli.seed)
    print(f"\n=== {Path(path).name} ({jaw} jaw) ===")

    scan = read_mesh(path)
    R, c, t = alignment(scan, jaw)
    al = trimesh.Trimesh(to_aligned(np.asarray(scan.vertices, np.float64), R, c, t), scan.faces, process=False)
    al = resample(al)
    print(f"faces: scan {len(scan.faces):,} -> resampled {len(al.faces):,} | "
          f"extent after alignment (mm): {np.round(al.extents, 1).tolist()}")

    boxes, box_p, _, _ = run_stage1(stage1, al, device, rng)
    print(f"Stage 1: {len(boxes)} tooth boxes (p = {np.round(box_p, 2).tolist()})")

    jd, probs = encode_jaw(stage2, al, jaw, device, rng, cli.samplings)
    presence = torch.sigmoid(jd["presence_logits"][0].float()).cpu().numpy()
    best = probs.argmax(0)
    face_pos = np.where((probs.max(0) > 0.5) & (presence[best] > 0.5), best, -1)
    present = [k for k in range(16) if presence[k] > 0.5]
    print(f"Stage 2 masks: {len(present)} teeth present: {[fdi_list[k] for k in present]}")
    absent = [fdi_list[k] for k in range(16) if presence[k] <= 0.5]
    print(f"               absent: {absent}")

    results = {}
    for source in cli.crops:
        crops = []
        if source == "mask":
            for k in present:
                piece = largest_piece(al, face_pos == k)
                if piece is not None and len(piece.faces) >= cli.min_crop_faces:
                    crops.append((k, piece))
        else:
            for b in boxes:
                piece = largest_piece(al, b)
                if piece is not None and len(piece.faces) >= cli.min_crop_faces:
                    crops.append((None, piece))
        teeth = []
        for k, piece in crops:
            n_raw = len(piece.faces)
            crop = adjust_mesh_faces(piece)
            r = landmarks_for_crop(stage2, cfg, jd, crop, device, rng)
            pos = int(r["pick"].argmax()) if k is None else k
            r.update({"fdi": fdi_list[pos], "position": pos, "pick_weight": float(r["pick"][pos]),
                      "pick_top": fdi_list[int(r["pick"].argmax())], "crop_faces": n_raw})
            teeth.append(r)
        # Stage 1 boxes can repeat a tooth number: keep the one with the highest pick weight
        if source == "stage1":
            byf = {}
            for r in teeth:
                if r["fdi"] not in byf or r["pick_weight"] > byf[r["fdi"]]["pick_weight"]:
                    byf[r["fdi"]] = r
            dropped = len(teeth) - len(byf)
            teeth = sorted(byf.values(), key=lambda r: r["position"])
            if dropped:
                print(f"  stage1 crops: {dropped} box(es) dropped (same tooth number as another box)")
        results[source] = teeth
        write_outputs(out_dir, source, teeth, scan, R, c, t, cli.readout)
        low = [r["fdi"] for r in teeth if r["pick_weight"] < 0.9]
        print(f"  {source:6s} crops: {len(teeth)} teeth | soft pick weight < 0.9 on: {low or 'none'}")

    overview(out_dir, Path(path).name, al, face_pos, fdi_list, boxes,
             results.get("mask", []), results.get("stage1", []))

    summary = {"scan": str(path), "jaw": jaw, "run": cli.run, "readout": cli.readout,
               "alignment": {"R_rows_xyz": R.round(5).tolist(), "scan_centre": c.round(4).tolist(),
                             "shift": t.tolist()},
               "faces_scan": int(len(scan.faces)), "faces_resampled": int(len(al.faces)),
               "stage1_boxes": len(boxes),
               "stage2_present": [fdi_list[k] for k in present],
               "stage2_presence": {fdi_list[k]: round(float(presence[k]), 3) for k in range(16)}}
    if "mask" in results and "stage1" in results:
        a = {r["fdi"]: r for r in results["mask"]}
        diffs = {}
        for r in results["stage1"]:
            if r["fdi"] in a:
                diffs[r["fdi"]] = round(float(np.linalg.norm(r[cli.readout] - a[r["fdi"]][cli.readout], axis=1).mean()), 3)
        summary["mask_vs_stage1_mean_mm"] = diffs
        if diffs:
            print(f"  mask vs stage1 crops, mean landmark distance: {np.mean(list(diffs.values())):.2f} mm "
                  f"(max {max(diffs.values()):.2f} mm on tooth {max(diffs, key=diffs.get)})")
    if cli.annotations:
        summary["vs_annotations"] = {s: compare_annotations(cli.annotations, Path(path).stem, results[s], R, c, t, cli.readout)
                                     for s in results}
        for s, v in summary["vs_annotations"].items():
            if v:
                print(f"  vs annotations [{s}]: {v['teeth_matched']}/{v['teeth_gt']} teeth, "
                      f"mean {v['mean_mm']:.3f} mm, median {v['median_mm']:.3f} mm, within 1 mm {v['within_1mm']:.3f}")
    json.dump(summary, open(out_dir / "summary.json", "w"), indent=2)
    print(f"  outputs: {out_dir}  ({time.time() - t0:.0f} s)")
    return summary


def main():
    ap = argparse.ArgumentParser(description="Stage 1 + Stage 2 landmark inference on new intra-oral scans")
    ap.add_argument("--inputs", nargs="+", required=True, help=".ply/.stl/.obj/.vtp jaw scans")
    ap.add_argument("--run", default="ctx_E1_full", help="Stage 2 run folder under stage2_results/runs")
    ap.add_argument("--checkpoint", choices=["best", "last"], default="best")
    ap.add_argument("--jaw", choices=["upper", "lower"], default=None, help="override; else from the file name")
    ap.add_argument("--crops", nargs="+", choices=["mask", "stage1"], default=["mask", "stage1"])
    ap.add_argument("--readout", choices=["integral", "argmax"], default="integral")
    ap.add_argument("--samplings", type=int, default=4, help="face samplings averaged for the Stage 2 masks")
    ap.add_argument("--min-crop-faces", type=int, default=300)
    ap.add_argument("--device", default="cpu", help="cpu (default, leaves the GPU to training) or cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=None, help="default: <folder of the first input>/predicted_landmarks_<run>")
    ap.add_argument("--annotations", default=None, help="folder of IOSLandmarks-1k JSON files, for checking")
    cli = ap.parse_args()
    cli.out_dir = cli.out_dir or str(Path(cli.inputs[0]).parent / f"predicted_landmarks_{cli.run}")
    device = torch.device(cli.device)
    torch.manual_seed(cli.seed)
    stage1 = load_stage1(device)
    stage2, cfg = load_stage2(cli.run, cli.checkpoint, device)
    for p in cli.inputs:
        process(p, cli, stage1, stage2, cfg, device)


if __name__ == "__main__":
    main()
