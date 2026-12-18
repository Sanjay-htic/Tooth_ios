"""Stage 2 preprocessing (1/3): per-tooth crop meshes.

For every scan and every labelled tooth, cut the faces whose per-face
"Label" equals that tooth, keep the largest connected piece, and resample
it to ~10,000 faces exactly like the official ToothLDNet crop
(inference/scripts/functions.py: adjust_mesh_faces):
    > 10,000 faces -> quadric decimation to 10,000
    < 10,000 faces -> midpoint subdivision until >= 10,000, then decimation
Decimation uses VTK (vtkQuadricDecimation); trimesh's decimator produced
~5-9 % zero-area faces. Zero-area / duplicate faces are removed afterwards.

Output (coordinates stay in the original scan frame, mm, float32):
    <BASE>/tooth_crops_paper/<scan>/tooth_<FDI>.vtp
    <BASE>/tooth_crops_paper/<scan>/crop_summary.json

Resumable: scans that already have crop_summary.json are skipped.
Usage:  python generate_tooth_crops.py [--workers 12] [--scans id1 id2 ...]
"""
import os
import glob
import json
import argparse
import traceback
from multiprocessing import Pool

import numpy as np
import trimesh
import vtk
from vtk.util.numpy_support import vtk_to_numpy, numpy_to_vtk, numpy_to_vtkIdTypeArray

# Dataset root: <workspace>/dataset/dataset, the workspace being the folder
# that holds this repo (override with TOOTHLD_DATA_ROOT).
BASE = os.environ.get(
    "TOOTHLD_DATA_ROOT",
    os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "dataset", "dataset"
    ))
)
MESH_DIR = os.path.join(BASE, "meshes", "meshes")
OUTPUT_DIR = os.path.join(BASE, "tooth_crops_paper")

TARGET_FACES = 10000

# Mesh "Label" value -> FDI tooth number (same as generate_bounding_boxes.py).
UPPER_MAPPING = {1: 18, 2: 17, 3: 16, 4: 15, 5: 14, 6: 13, 7: 12, 8: 11,
                 9: 21, 10: 22, 11: 23, 12: 24, 13: 25, 14: 26, 15: 27, 16: 28}
LOWER_MAPPING = {1: 38, 2: 37, 3: 36, 4: 35, 5: 34, 6: 33, 7: 32, 8: 31,
                 9: 41, 10: 42, 11: 43, 12: 44, 13: 45, 14: 46, 15: 47, 16: 48}


def read_mesh(path):
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(path)
    reader.Update()
    mesh = reader.GetOutput()
    vertices = vtk_to_numpy(mesh.GetPoints().GetData()).astype(np.float64)
    polys = mesh.GetPolys()
    offsets = vtk_to_numpy(polys.GetOffsetsArray())
    if not np.all(np.diff(offsets) == 3):
        raise ValueError("Mesh contains non-triangular faces")
    faces = vtk_to_numpy(polys.GetConnectivityArray()).reshape(-1, 3).astype(np.int64)
    label_array = mesh.GetCellData().GetArray("Label")
    if label_array is None:
        raise ValueError("CellData array 'Label' not found")
    labels = vtk_to_numpy(label_array).astype(np.int64)
    return vertices, faces, labels


def to_polydata(vertices, faces):
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(vertices, dtype=np.float64), deep=True))
    cells = vtk.vtkCellArray()
    offsets = np.arange(0, 3 * len(faces) + 1, 3, dtype=np.int64)
    cells.SetData(numpy_to_vtkIdTypeArray(offsets, deep=True),
                  numpy_to_vtkIdTypeArray(np.ascontiguousarray(faces.reshape(-1), dtype=np.int64), deep=True))
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)
    return poly


def quadric_decimate(mesh, target_face_count):
    """VTK quadric decimation. trimesh's decimator (fast_simplification)
    left ~5-9 % zero-area faces on these crops; VTK leaves none."""
    decimate = vtk.vtkQuadricDecimation()
    decimate.SetInputData(to_polydata(mesh.vertices, mesh.faces))
    decimate.SetTargetReduction(1.0 - target_face_count / len(mesh.faces))
    decimate.VolumePreservationOn()
    decimate.Update()
    out = decimate.GetOutput()
    vertices = vtk_to_numpy(out.GetPoints().GetData()).astype(np.float64)
    faces = vtk_to_numpy(out.GetPolys().GetConnectivityArray()).reshape(-1, 3).astype(np.int64)
    return trimesh.Trimesh(vertices, faces, process=False)


# Sliver removal. Original scan faces: median ~0.016 mm^2, none below 1e-4 mm^2.
# VTK decimation leaves ~1.3 % needle triangles (min angle < 1 deg, area < 1e-4
# mm^2) whose normals are numerically unstable; they are removed (~130 faces
# per crop, area lost is negligible). The training dataset pads to 10,000.
MIN_FACE_AREA = 1e-4    # mm^2
MIN_FACE_ANGLE = 1.0    # degrees


def clean(mesh):
    """Merge coincident vertices (at the float32 precision the crop is saved
    in), then drop slivers, duplicate faces and unused vertices."""
    mesh = trimesh.Trimesh(np.asarray(mesh.vertices, dtype=np.float32).astype(np.float64),
                           np.asarray(mesh.faces), process=False)
    mesh.merge_vertices(digits_vertex=6)
    faces = np.asarray(mesh.faces)
    distinct = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    with np.errstate(invalid="ignore", divide="ignore"):
        min_angle = np.degrees(np.nan_to_num(mesh.face_angles.min(axis=1)))
    keep = distinct & (mesh.area_faces > MIN_FACE_AREA) & (min_angle > MIN_FACE_ANGLE)
    _, first = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    unique = np.zeros(len(faces), dtype=bool)
    unique[first] = True
    mesh.update_faces(keep & unique)
    mesh.remove_unreferenced_vertices()
    return mesh


def adjust_mesh_faces(mesh, target_face_count=TARGET_FACES):
    """Official ToothLDNet resampling to ~target_face_count faces."""
    if len(mesh.faces) > target_face_count:
        mesh = quadric_decimate(mesh, target_face_count)
    elif len(mesh.faces) < target_face_count:
        while len(mesh.faces) < target_face_count:
            mesh = mesh.subdivide()
        if len(mesh.faces) > target_face_count:
            mesh = quadric_decimate(mesh, target_face_count)
    return clean(mesh)


def write_vtp(path, vertices, faces):
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(vertices, dtype=np.float32), deep=True))
    cells = vtk.vtkCellArray()
    offsets = np.arange(0, 3 * len(faces) + 1, 3, dtype=np.int64)
    cells.SetData(numpy_to_vtkIdTypeArray(offsets, deep=True),
                  numpy_to_vtkIdTypeArray(faces.reshape(-1).astype(np.int64), deep=True))
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(path)
    writer.SetInputData(poly)
    writer.SetDataModeToBinary()
    if writer.Write() != 1:
        raise RuntimeError("VTP writing failed: " + path)


def process_scan(scan_id):
    summary_path = os.path.join(OUTPUT_DIR, scan_id, "crop_summary.json")
    if os.path.exists(summary_path):
        return scan_id, "skipped", None
    try:
        mapping = UPPER_MAPPING if scan_id.endswith("_upper") else LOWER_MAPPING
        vertices, faces, labels = read_mesh(os.path.join(MESH_DIR, scan_id + ".vtp"))
        out_dir = os.path.join(OUTPUT_DIR, scan_id)
        os.makedirs(out_dir, exist_ok=True)
        summary = {}
        for label, fdi in mapping.items():
            tooth_faces = faces[labels == label]
            if len(tooth_faces) == 0:
                continue
            tooth = trimesh.Trimesh(vertices, tooth_faces, process=False)
            tooth.remove_unreferenced_vertices()
            pieces = tooth.split(only_watertight=False)
            if len(pieces) > 1:
                tooth = max(pieces, key=lambda p: len(p.faces))
            kept = len(tooth.faces)
            crop = adjust_mesh_faces(tooth)
            write_vtp(os.path.join(out_dir, f"tooth_{fdi}.vtp"),
                      np.asarray(crop.vertices), np.asarray(crop.faces))
            summary[str(fdi)] = {
                "label": int(label),
                "original_faces": int(len(tooth_faces)),
                "components": int(len(pieces)),
                "faces_dropped_small_components": int(len(tooth_faces) - kept),
                "crop_faces": int(len(crop.faces)),
                "crop_vertices": int(len(crop.vertices)),
            }
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        return scan_id, "ok", len(summary)
    except Exception:
        return scan_id, "failed", traceback.format_exc(limit=3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--scans", nargs="*", default=None)
    args = parser.parse_args()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    scans = args.scans or [os.path.splitext(os.path.basename(p))[0]
                           for p in sorted(glob.glob(os.path.join(MESH_DIR, "*.vtp")))]
    print("=" * 60)
    print("STAGE 2 - TOOTH CROPS  | scans:", len(scans), "| workers:", args.workers)
    print("=" * 60)
    counts = {"ok": 0, "skipped": 0, "failed": 0}
    teeth = 0
    failures = []
    with Pool(args.workers) as pool:
        for i, (scan_id, status, info) in enumerate(pool.imap_unordered(process_scan, scans), 1):
            counts[status] += 1
            if status == "ok":
                teeth += info
            elif status == "failed":
                failures.append({"scan_id": scan_id, "error": info})
                print("FAILED:", scan_id, info.strip().splitlines()[-1])
            if i % 50 == 0 or i == len(scans):
                print(f"Progress {i}/{len(scans)} | {counts} | teeth cropped: {teeth}", flush=True)
    with open(os.path.join(OUTPUT_DIR, "crop_report.json"), "w") as f:
        json.dump({"counts": counts, "teeth_cropped_this_run": teeth, "failures": failures}, f, indent=2)
    print("CROPS COMPLETED:", counts, "| output:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
