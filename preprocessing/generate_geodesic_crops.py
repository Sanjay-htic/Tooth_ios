"""Stage 2 preprocessing (3/3): geodesic distances on the tooth crops.

For each crop (tooth_crops_paper) with a landmark file (tooth_landmark_json),
build a graph whose nodes are the crop vertices plus the face centres
(edges: triangle edges + centre-to-corner links, Euclidean lengths, as in
generate_geodesic_all_scans.py), snap every landmark to its nearest crop
vertex and run Dijkstra. The distance at each face-centre node is the
geodesic distance (mm) from that face to the landmark.

Output, one file per tooth, in the format heatmaps.py / train_landmarks.py read:
    <BASE>/tooth_geodesic_distances_paper/<scan>/tooth_<FDI>_geodesic.npz
        distances            (N_faces, 5) float32, columns m, d, c, f, l
        face_indices         (N_faces,)   crop face index
        face_centres         (N_faces, 3) float32, crop face centres
        landmark_names       ["m", "d", "c", "f", "l"]
        landmark_coordinates (5, 3)
        snap_distances       (5,)  landmark -> nearest crop vertex, mm (QC)
    <BASE>/tooth_geodesic_distances_paper/<scan>/geodesic_summary.json

Resumable: scans with geodesic_summary.json are skipped.
Usage:  python generate_geodesic_crops.py [--workers 12] [--scans id1 ...]
"""
import os
import glob
import json
import argparse
import traceback
from multiprocessing import Pool

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

# Dataset root: <workspace>/dataset/dataset, the workspace being the folder
# that holds this repo (override with TOOTHLD_DATA_ROOT).
BASE = os.environ.get(
    "TOOTHLD_DATA_ROOT",
    os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "dataset", "dataset"
    ))
)
CROP_DIR = os.path.join(BASE, "tooth_crops_paper")
LANDMARK_DIR = os.path.join(BASE, "tooth_landmark_json")
OUTPUT_DIR = os.path.join(BASE, "tooth_geodesic_distances_paper")

LANDMARK_KEYS = ["m", "d", "c", "f", "l"]
KEY_TO_CLASS = {"m": "Mesial", "d": "Distal", "c": "Cusp", "f": "Facial", "l": "Lingual"}


def read_crop(path):
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(path)
    reader.Update()
    poly = reader.GetOutput()
    # float32 exactly as train_landmarks.py reads them, so face centres match.
    vertices = vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float32)
    faces = vtk_to_numpy(poly.GetPolys().GetConnectivityArray()).reshape(-1, 3).astype(np.int64)
    return vertices, faces


def crop_geodesic(vertices, faces, landmarks):
    n_v, n_f = len(vertices), len(faces)
    v64 = vertices.astype(np.float64)
    centres64 = v64[faces].mean(axis=1)
    face_nodes = n_v + np.arange(n_f)
    # centre <-> corner links
    rows = [np.repeat(face_nodes, 3)]
    cols = [faces.reshape(-1)]
    w = [np.linalg.norm(np.repeat(centres64, 3, axis=0) - v64[faces.reshape(-1)], axis=1)]
    # triangle edges
    for a, b in ((0, 1), (1, 2), (2, 0)):
        rows.append(faces[:, a])
        cols.append(faces[:, b])
        w.append(np.linalg.norm(v64[faces[:, a]] - v64[faces[:, b]], axis=1))
    rows, cols, w = np.concatenate(rows), np.concatenate(cols), np.concatenate(w)
    graph = coo_matrix((w, (rows, cols)), shape=(n_v + n_f, n_v + n_f)).tocsr()
    snap, sources = cKDTree(v64).query(landmarks)
    dist = dijkstra(graph, directed=False, indices=sources.astype(np.int64))
    return dist[:, n_v:].T.astype(np.float32), snap.astype(np.float32)


def process_scan(scan_id):
    out_dir = os.path.join(OUTPUT_DIR, scan_id)
    summary_path = os.path.join(out_dir, "geodesic_summary.json")
    if os.path.exists(summary_path):
        return scan_id, "skipped", None
    try:
        os.makedirs(out_dir, exist_ok=True)
        summary = {}
        for crop_path in sorted(glob.glob(os.path.join(CROP_DIR, scan_id, "tooth_*.vtp"))):
            tooth = os.path.basename(crop_path)[len("tooth_"):-len(".vtp")]
            lm_path = os.path.join(LANDMARK_DIR, scan_id, f"{tooth}.json")
            if not os.path.exists(lm_path):
                continue
            with open(lm_path) as f:
                by_class = {r["class"]: r["coord"] for r in json.load(f)}
            landmarks = np.array([by_class[KEY_TO_CLASS[k]] for k in LANDMARK_KEYS], dtype=np.float64)
            vertices, faces = read_crop(crop_path)
            distances, snap = crop_geodesic(vertices, faces, landmarks)
            centres = vertices[faces].mean(axis=1)   # float32, same as training script
            np.savez_compressed(
                os.path.join(out_dir, f"tooth_{tooth}_geodesic.npz"),
                distances=distances,
                face_indices=np.arange(len(faces), dtype=np.int32),
                face_centres=centres.astype(np.float32),
                landmark_names=np.array(LANDMARK_KEYS),
                landmark_coordinates=landmarks.astype(np.float32),
                snap_distances=snap,
            )
            finite = np.isfinite(distances)
            summary[tooth] = {
                "faces": int(len(faces)),
                "unreachable_faces": int((~finite).any(axis=1).sum()),
                "max_distance_mm": float(distances[finite].max()) if finite.any() else None,
                "snap_distance_mm": {KEY_TO_CLASS[k]: float(s) for k, s in zip(LANDMARK_KEYS, snap)},
            }
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        return scan_id, "ok", summary
    except Exception:
        return scan_id, "failed", traceback.format_exc(limit=3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--scans", nargs="*", default=None)
    args = parser.parse_args()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    scans = args.scans or sorted(d for d in os.listdir(CROP_DIR)
                                 if os.path.isdir(os.path.join(CROP_DIR, d)))
    print("=" * 60)
    print("STAGE 2 - GEODESIC DISTANCES ON CROPS | scans:", len(scans), "| workers:", args.workers)
    print("=" * 60)
    counts = {"ok": 0, "skipped": 0, "failed": 0}
    teeth, snaps, unreachable = 0, [], 0
    failures = []
    with Pool(args.workers) as pool:
        for i, (scan_id, status, info) in enumerate(pool.imap_unordered(process_scan, scans), 1):
            counts[status] += 1
            if status == "ok":
                teeth += len(info)
                for t in info.values():
                    snaps.extend(t["snap_distance_mm"].values())
                    unreachable += t["unreachable_faces"] > 0
            elif status == "failed":
                failures.append({"scan_id": scan_id, "error": info})
                print("FAILED:", scan_id, info.strip().splitlines()[-1])
            if i % 50 == 0 or i == len(scans):
                print(f"Progress {i}/{len(scans)} | {counts} | teeth: {teeth}", flush=True)
    snaps = np.array(snaps) if snaps else np.zeros(1)
    report = {
        "counts": counts,
        "teeth_this_run": teeth,
        "teeth_with_unreachable_faces": int(unreachable),
        "snap_distance_mm": {"median": float(np.median(snaps)), "p95": float(np.percentile(snaps, 95)),
                             "p99": float(np.percentile(snaps, 99)), "max": float(snaps.max()),
                             "over_1mm": int((snaps > 1).sum())},
        "failures": failures,
    }
    with open(os.path.join(OUTPUT_DIR, "geodesic_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("GEODESIC COMPLETED:", json.dumps({k: v for k, v in report.items() if k != "failures"}))


if __name__ == "__main__":
    main()
