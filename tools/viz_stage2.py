"""Visualise Stage 2 preprocessing: crop in jaw, crop surface + landmarks,
geodesic distance, heat-maps. Usage: python viz_stage2.py <scan> <out.png> tooth1 tooth2 ..."""
import os
import sys, json
import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

BASE = os.environ.get("TOOTHLD_DATA_ROOT", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "dataset", "dataset")))
COL = {"m": "#d62728", "d": "#1f77b4", "c": "#2ca02c", "f": "#ff7f0e", "l": "#9467bd"}
NAME = {"m": "Mesial", "d": "Distal", "c": "Cusp", "f": "Facial", "l": "Lingual"}


def read(path, labels=False):
    r = vtk.vtkXMLPolyDataReader(); r.SetFileName(path); r.Update(); m = r.GetOutput()
    v = vtk_to_numpy(m.GetPoints().GetData()).astype(np.float64)
    f = vtk_to_numpy(m.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    lab = vtk_to_numpy(m.GetCellData().GetArray("Label")) if labels else None
    return v, f, lab


def basis(view_dir, up_hint):
    z = view_dir / np.linalg.norm(view_dir)
    x = np.cross(up_hint, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])


def draw(ax, v, f, R, values=None, cmap=None, vmin=None, vmax=None, shade=True):
    p = v @ R.T
    tri = p[f]
    depth = tri[:, :, 2].mean(1)
    order = np.argsort(depth)          # far first (painter's algorithm)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    light = np.clip(np.abs(n[:, 2]), 0.25, 1.0)
    if values is None:
        rgb = np.ones((len(f), 3)) * 0.92
    else:
        rgb = plt.get_cmap(cmap)(np.clip((values - vmin) / (vmax - vmin), 0, 1))[:, :3]
    if shade:
        rgb = rgb * (0.35 + 0.65 * light[:, None])
    pc = PolyCollection(tri[order, :, :2], facecolors=rgb[order], edgecolors="none")
    ax.add_collection(pc)
    ax.set_xlim(p[:, 0].min() - 0.5, p[:, 0].max() + 0.5)
    ax.set_ylim(p[:, 1].min() - 0.5, p[:, 1].max() + 0.5)
    ax.set_aspect("equal"); ax.axis("off")
    return pc


def marks(ax, lms, R, keys="mdcfl", size=40):
    for k, xyz in zip("mdcfl", lms):
        if k in keys:
            q = xyz @ R.T
            ax.scatter(q[0], q[1], s=size, c=COL[k], edgecolors="k", linewidths=0.6, zorder=5)


scan, out, teeth = sys.argv[1], sys.argv[2], sys.argv[3:]
jv, jf, jl = read(f"{BASE}/meshes/meshes/{scan}.vtp", labels=True)
jc = jv[jf].mean(1)
# jaw occlusal direction = smallest principal axis of the arch
mu = jc.mean(0); _, _, vt = np.linalg.svd(jc - mu, full_matrices=False)
occl = vt[2]
crops_summary = json.load(open(f"{BASE}/tooth_crops_paper/{scan}/crop_summary.json"))

fig, axes = plt.subplots(len(teeth), 5, figsize=(22, 4.4 * len(teeth)))
axes = np.atleast_2d(axes)
for row, tooth in zip(axes, teeth):
    cv, cf, _ = read(f"{BASE}/tooth_crops_paper/{scan}/tooth_{tooth}.vtp")
    g = np.load(f"{BASE}/tooth_geodesic_distances_paper/{scan}/tooth_{tooth}_geodesic.npz")
    h = np.load(f"{BASE}/tooth_geodesic_heatmaps_paper/{scan}/tooth_{tooth}_heatmaps.npz")
    dist, heat, lms = g["distances"], h["heatmaps"], g["landmark_coordinates"].astype(np.float64)
    centre = cv.mean(0)
    # orient occlusal axis to point from tooth centre towards the cusp
    up = occl if np.dot(lms[2] - centre, occl) > 0 else -occl
    R_occ = basis(up, lms[0] - lms[1])                      # top view, mesial-distal horizontal
    facial_dir = lms[3] - lms[4]; facial_dir -= np.dot(facial_dir, up) * up
    R_fac = basis(facial_dir, up)                           # side view from facial

    # 1. crop inside jaw (top view)
    ax = row[0]
    R_jaw = basis(up, vt[0])
    label_id = crops_summary[tooth]["label"]
    vals = np.where(jl == label_id, 1.0, 0.0)
    draw(ax, jv, jf, R_jaw, values=vals, cmap="Reds", vmin=-0.6, vmax=1.3)
    ax.set_title(f"{scan}\ntooth {tooth} in full jaw ({len(jf):,} faces)", fontsize=10)

    # 2. crop surface + landmarks
    ax = row[1]
    draw(ax, cv, cf, R_occ)
    marks(ax, lms, R_occ)
    s = crops_summary[tooth]
    ax.set_title(f"Crop: {s['original_faces']:,} -> {len(cf):,} faces\n(top view, 5 landmarks)", fontsize=10)

    # 3. geodesic distance to cusp
    ax = row[2]
    d = dist[:, 2]
    pc = draw(ax, cv, cf, R_occ, values=d, cmap="viridis_r", vmin=0, vmax=np.nanmax(d))
    marks(ax, lms, R_occ, keys="c")
    sm = plt.cm.ScalarMappable(cmap="viridis_r", norm=plt.Normalize(0, np.nanmax(d)))
    fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.02, label="mm")
    ax.set_title(f"Geodesic distance to Cusp\n(max {np.nanmax(d):.1f} mm along surface)", fontsize=10)

    # 4. heat-maps, top view (max over 5 landmarks, coloured per landmark)
    for ax, R, title, keys in ((row[3], R_occ, "Heat-maps (sigma 0.75 mm), top view", "mdc"),
                               (row[4], R_fac, "Heat-maps, facial side view", "mdcf")):
        idx = heat.argmax(1); peak = heat.max(1)
        base = np.ones((len(cf), 3)) * 0.92
        lm_rgb = np.array([matplotlib.colors.to_rgb(COL[k]) for k in "mdcfl"])[idx]
        rgb = base * (1 - peak[:, None]) + lm_rgb * peak[:, None]
        p = cv @ R.T; tri = p[cf]; order = np.argsort(tri[:, :, 2].mean(1))
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        rgb = rgb * (0.35 + 0.65 * np.clip(np.abs(n[:, 2]), 0.25, 1))[:, None]
        ax.add_collection(PolyCollection(tri[order, :, :2], facecolors=rgb[order], edgecolors="none"))
        ax.set_xlim(p[:, 0].min() - .5, p[:, 0].max() + .5); ax.set_ylim(p[:, 1].min() - .5, p[:, 1].max() + .5)
        ax.set_aspect("equal"); ax.axis("off")
        marks(ax, lms, R, keys=keys, size=18)
        ax.set_title(title + "\nfaces with H>0.5: " + ", ".join(f"{k.upper()} {int((heat[:, i] > .5).sum())}" for i, k in enumerate("mdcfl")), fontsize=9)

handles = [plt.Line2D([], [], marker="o", ls="", markerfacecolor=COL[k], markeredgecolor="k", label=NAME[k]) for k in "mdcfl"]
fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=11, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(out, dpi=80)
print("saved", out)
