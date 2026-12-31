"""
Ground-truth reference images from IOSLandmarks-1k (annotated scans), for checking predictions by eye.

  gt_normal_jaws.png      a complete jaw (type 00), upper and lower, all 5 landmarks per tooth
  gt_tooth_types.png      one tooth of each type (incisor ... third molar), upper and lower,
                          occlusal and facial close-ups with the 5 landmarks
  gt_dentition_types.png  complete, with wisdom teeth, 2 missing, 4+ missing

Landmarks (labels_schema.json): m mesial, d distal, c cusp, f facial gingival, l lingual gingival.
Usage:  python render_gt_reference.py [--out <folder>]
"""
import sys
import json
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "training"))
import train_landmarks as tl                     # noqa: E402
from train_context import read_labels            # noqa: E402

ANN_DIR = tl.ROOT / "annotations" / "annotations" / "json"
LM = ["Mesial", "Distal", "Cusp", "Facial", "Lingual"]
LM_COL = {"Mesial": "#d62728", "Distal": "#1f77b4", "Cusp": "#2ca02c", "Facial": "#ff7f0e", "Lingual": "#9467bd"}
LM_DEF = {"Mesial": "contact point toward the midline",
          "Distal": "contact point away from the midline",
          "Cusp": "cusp tip (incisal point on front teeth)",
          "Facial": "gingival point, cheek/lip side",
          "Lingual": "gingival point, tongue/palate side"}
UPPER = [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28]
LOWER = [38, 37, 36, 35, 34, 33, 32, 31, 41, 42, 43, 44, 45, 46, 47, 48]
GUM = np.array([0.93, 0.74, 0.74])
ENAMEL = [np.array([0.98, 0.96, 0.89]), np.array([0.90, 0.92, 0.97])]   # alternate so neighbours separate


def load(scan):
    path = tl.MESH_DIR / f"{scan}.vtp"
    v, f = tl.read_vtp(str(path))
    lab = read_labels(str(path))
    fdi = UPPER if scan.endswith("upper") else LOWER
    face_fdi = np.where(lab > 0, np.array([0] + fdi)[np.clip(lab, 0, 16)], 0)
    lms = {}
    for it in json.load(open(ANN_DIR / f"{scan}.json"))["landmarks"]:
        t = int(str(it["label_id"]).split("_")[0])
        lms.setdefault(t, {})[it["class"]] = np.array(it["coord"], float)
    return v.astype(float), f, face_fdi, lms


def draw_mesh(ax, v, f, face_col, h_axis, v_axis, toward_cam):
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    light = toward_cam + 0.35 * v_axis
    light /= np.linalg.norm(light)
    shade = 0.30 + 0.70 * np.abs(n @ light)
    col = np.clip(face_col * shade[:, None], 0, 1)
    xy = np.stack([tri @ h_axis, tri @ v_axis], -1)
    order = np.argsort(tri.mean(1) @ toward_cam)                 # far first, near last
    ax.add_collection(PolyCollection(xy[order], facecolors=col[order], edgecolors="none", antialiased=False))
    ax.set_xlim(xy[..., 0].min() - 1, xy[..., 0].max() + 1)
    ax.set_ylim(xy[..., 1].min() - 1, xy[..., 1].max() + 1)
    ax.set_aspect("equal")
    ax.axis("off")


def face_colours(face_fdi):
    col = np.tile(GUM, (len(face_fdi), 1))
    for t in np.unique(face_fdi[face_fdi > 0]):
        col[face_fdi == t] = ENAMEL[(t % 10 + t // 10) % 2]
    return col


def draw_landmarks(ax, pts, h_axis, v_axis, size=26):
    for n, p in pts.items():
        ax.scatter(p @ h_axis, p @ v_axis, s=size, color=LM_COL[n], edgecolors="k", linewidths=0.5, zorder=5)


def occlusal(ax, scan, title, label_teeth=True, size=22):
    v, f, face_fdi, lms = load(scan)
    upper = scan.endswith("upper")
    X, Y, Z = np.eye(3)
    # front (-y) at the top, patient's right on the left (dental chart convention)
    draw_mesh(ax, v, f, face_colours(face_fdi), X, -Y, -Z if upper else Z)
    for t, pts in lms.items():
        draw_landmarks(ax, pts, X, -Y, size)
    if label_teeth:
        centre = v.mean(0)
        for t in np.unique(face_fdi[face_fdi > 0]):
            c = v[f[face_fdi == t]].mean((0, 1))
            d = (c - centre)[:2]
            d = d / (np.linalg.norm(d) + 1e-9)
            p = c[:2] + d * 7.5
            ax.text(p[0], -p[1], str(t), ha="center", va="center", fontsize=9, weight="bold")
        ax.set_xlim(ax.get_xlim()[0] - 6, ax.get_xlim()[1] + 6)
        ax.set_ylim(ax.get_ylim()[0] - 6, ax.get_ylim()[1] + 6)
    ax.set_title(title, fontsize=12)
    return v, f, face_fdi, lms


def legend(fig, y=0.02, defs=True):
    handles = [Line2D([], [], marker="o", ls="", markersize=9, markerfacecolor=LM_COL[n], markeredgecolor="k",
                      label=f"{n}: {LM_DEF[n]}" if defs else n) for n in LM]
    fig.legend(handles=handles, loc="lower center", ncol=3 if defs else 5, fontsize=10.5, frameon=False,
               bbox_to_anchor=(0.5, y))


# --------------------------------------------------
def fig_normal(out, case):
    fig, ax = plt.subplots(1, 2, figsize=(18, 9.5))
    occlusal(ax[0], f"{case}_upper", f"Upper jaw, occlusal view  ({case}_upper)")
    occlusal(ax[1], f"{case}_lower", f"Lower jaw, occlusal view  ({case}_lower)")
    fig.suptitle("Ground truth: complete dentition (type 00, 14 teeth per jaw, no wisdom teeth) — 5 landmarks per tooth\n"
                 "Front at the top; patient's right on the left (dental chart view)", fontsize=14)
    legend(fig)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.12, wspace=0.03)
    fig.savefig(out / "gt_normal_jaws.png", dpi=120)
    plt.close(fig)


def tooth_views(ax_occ, ax_fac, scan, tooth, v, f, face_fdi, lms):
    upper = scan.endswith("upper")
    sel = face_fdi == tooth
    # tooth + 1.5 mm of surrounding surface for context
    tc = v[f[sel]].mean((0, 1))
    fc = v[f].mean(1)
    near = np.linalg.norm(fc - tc, axis=1) < 9
    keep = sel | (near & (face_fdi == 0))
    sub_f, sub_fdi = f[keep], face_fdi[keep]
    col = np.where((sub_fdi == tooth)[:, None], ENAMEL[0], np.where((sub_fdi == 0)[:, None], GUM, 0.82))
    Z = np.array([0.0, 0, 1])
    r = tc - v.mean(0)
    r[2] = 0
    r /= np.linalg.norm(r)                                  # outward = facial
    t = np.cross(Z, r)
    pts = lms.get(tooth, {})
    if "Mesial" in pts and "Distal" in pts and (pts["Mesial"] - pts["Distal"]) @ t < 0:
        t = -t                                              # mesial on the right
    draw_mesh(ax_occ, v, sub_f, col, t, r, -Z if upper else Z)
    draw_landmarks(ax_occ, pts, t, r, 46)
    draw_mesh(ax_fac, v, sub_f, col, t, Z, r)
    draw_landmarks(ax_fac, pts, t, Z, 46)


def fig_tooth_types(out, case):
    names = ["Central incisor", "Lateral incisor", "Canine", "1st premolar", "2nd premolar",
             "1st molar", "2nd molar", "3rd molar (wisdom)"]
    up, lo = load(f"{case}_upper"), load(f"{case}_lower")
    fig, ax = plt.subplots(8, 4, figsize=(14, 30))
    for i, name in enumerate(names):
        tu, tlw = 11 + i, 41 + i
        tooth_views(ax[i, 0], ax[i, 1], f"{case}_upper", tu, *up)
        tooth_views(ax[i, 2], ax[i, 3], f"{case}_lower", tlw, *lo)
        ax[i, 0].set_title(f"{name} — {tu} occlusal", fontsize=10.5)
        ax[i, 1].set_title(f"{tu} facial (cheek side)", fontsize=10.5)
        ax[i, 2].set_title(f"{name} — {tlw} occlusal", fontsize=10.5)
        ax[i, 3].set_title(f"{tlw} facial (cheek side)", fontsize=10.5)
    fig.suptitle(f"Ground truth by tooth type ({case}, upper left two columns, lower right two columns)\n"
                 "Occlusal: facial side at the top. All views: mesial side on the right. "
                 "Tooth = cream, gum = pink, neighbours = grey", fontsize=13)
    legend(fig, y=0.003)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.955, bottom=0.03, hspace=0.18, wspace=0.03)
    fig.savefig(out / "gt_tooth_types.png", dpi=100)
    plt.close(fig)


def fig_dentition(out, examples):
    fig, ax = plt.subplots(2, 2, figsize=(17, 17))
    for a, (scan, what) in zip(ax.flat, examples):
        fdi = UPPER if scan.endswith("upper") else LOWER
        _, _, face_fdi, lms = occlusal(a, scan, "", size=18)
        present = set(lms)
        missing = [t for t in fdi if t not in present and t % 10 != 8]
        wisdom = [t for t in fdi if t in present and t % 10 == 8]
        a.set_title(f"{what}\n{scan}: {len(present)} teeth | wisdom: {wisdom or 'none'} | missing: {missing or 'none'}",
                    fontsize=11.5)
    fig.suptitle("Ground truth by dentition type: landmarks exist only for teeth present in the scan (5 per tooth)",
                 fontsize=14)
    legend(fig, defs=False)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.05, hspace=0.12, wspace=0.03)
    fig.savefig(out / "gt_dentition_types.png", dpi=110)
    plt.close(fig)


def has_all(scan, teeth):
    p = ANN_DIR / f"{scan}.json"
    if not p.exists() or not (tl.MESH_DIR / f"{scan}.vtp").exists():
        return False
    got = {int(str(it["label_id"]).split("_")[0]) for it in json.load(open(p))["landmarks"]}
    return set(teeth) <= got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "results" / "gt_reference"))
    ap.add_argument("--normal", default="00_0d54de809034")
    cli = ap.parse_args()
    out = Path(cli.out)
    out.mkdir(parents=True, exist_ok=True)
    scans = tl.read_split("val") + tl.read_split("train")

    fig_normal(out, cli.normal)
    print("written gt_normal_jaws.png")

    # a type-10 case with all 16 teeth in both jaws
    case = next(s[:-6] for s in scans if s.startswith("10_") and s.endswith("_upper")
                and has_all(s, UPPER) and has_all(s[:-6] + "_lower", LOWER))
    fig_tooth_types(out, case)
    print("written gt_tooth_types.png  (case", case + ")")

    pick = lambda pre, jaw: next(s for s in scans if s.startswith(pre) and s.endswith(jaw) and has_all(s, []))
    examples = [(f"{cli.normal}_upper", "Type 00: complete, no wisdom teeth"),
                (pick("10_", "_upper"), "Type 10: wisdom teeth present"),
                (pick("02_", "_lower"), "Type 02: two teeth missing"),
                (pick("04_", "_upper"), "Type 04: four or more teeth missing")]
    fig_dentition(out, examples)
    print("written gt_dentition_types.png", [e[0] for e in examples])
    print("folder:", out)


if __name__ == "__main__":
    main()
