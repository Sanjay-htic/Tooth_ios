
import os
import re
import csv
import json
import traceback
import numpy as np
import vtk

from vtk.util.numpy_support import vtk_to_numpy
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


# ============================================================
# 1. PATHS
# ============================================================

# Dataset root: <workspace>/dataset/dataset, the workspace being the folder
# that holds this repo (override with TOOTHLD_DATA_ROOT).
BASE = os.environ.get(
    "TOOTHLD_DATA_ROOT",
    os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "dataset", "dataset"
    ))
)

MESH_DIR = os.path.join(BASE, "meshes", "meshes")
FCSV_DIR = os.path.join(BASE, "annotations", "annotations", "fcsv")
BOX_DIR = os.path.join(BASE, "tooth_ROI_boxes")

OUTPUT_DIR = os.path.join(BASE, "tooth_geodesic_distances")
os.makedirs(OUTPUT_DIR, exist_ok=True)

LANDMARK_ORDER = ["m", "d", "c", "f", "l"]

LANDMARK_NAMES = {
    "m": "Mesial",
    "d": "Distal",
    "c": "Cusp",
    "f": "Facial",
    "l": "Lingual"
}


# ============================================================
# 2. READ FCSV LANDMARKS
# ============================================================

def read_fcsv(path):

    with open(path, "r", newline="") as f:
        lines = f.readlines()

    columns = None

    for line in lines:
        if line.startswith("# columns"):
            columns = [
                x.strip()
                for x in line.split("=", 1)[1].strip().split(",")
            ]
            break

    if columns is None:
        raise ValueError("FCSV columns header not found")

    landmarks = {}

    aliases = {
        "m": ["mesial"],
        "d": ["distal"],
        "c": ["cusp"],
        "f": ["facial"],
        "l": ["lingual", "inner", "outer"]
    }

    for line in lines:

        if not line.strip() or line.startswith("#"):
            continue

        values = next(csv.reader([line]))

        if len(values) < len(columns):
            continue

        row = dict(zip(columns, values))

        label_text = "_".join(
            str(row.get(field, ""))
            for field in ["label", "desc", "id"]
        ).lower()

        tooth_match = re.search(
            r"(?<!\d)(1[1-8]|2[1-8]|3[1-8]|4[1-8])(?!\d)",
            label_text
        )

        if tooth_match is None:
            continue

        tooth_id = tooth_match.group(1)

        landmark_key = None

        for key, names in aliases.items():

            if any(
                re.search(
                    r"(?<![a-z])" + name + r"(?![a-z])",
                    label_text
                )
                for name in names
            ):
                landmark_key = key
                break

        # Fallback for short suffixes such as 37_m or 37-m
        if landmark_key is None:

            tokens = re.split(r"[^a-z0-9]+", label_text)

            for token in reversed(tokens):
                if token in LANDMARK_ORDER:
                    landmark_key = token
                    break

        if landmark_key is None:
            continue

        landmarks.setdefault(tooth_id, {})[landmark_key] = np.array(
            [
                float(row["x"]),
                float(row["y"]),
                float(row["z"])
            ],
            dtype=np.float64
        )

    return landmarks


# ============================================================
# 3. READ VTP MESH
# ============================================================

def read_mesh(path):

    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(path)
    reader.Update()

    mesh = vtk.vtkPolyData()
    mesh.DeepCopy(reader.GetOutput())

    if mesh.GetNumberOfCells() == 0:
        raise ValueError("Mesh contains no cells")

    label_array = mesh.GetCellData().GetArray("Label")

    if label_array is None:
        raise ValueError("CellData array 'Label' not found")

    points = vtk_to_numpy(
        mesh.GetPoints().GetData()
    ).astype(np.float64)

    labels = vtk_to_numpy(
        label_array
    ).astype(np.int32)

    return mesh, points, labels


# ============================================================
# 4. CALCULATE GEODESIC DISTANCES FOR ONE TOOTH
# ============================================================

def calculate_tooth_geodesic(
    points,
    mesh,
    labels,
    tooth_label,
    landmark_coordinates
):

    # Select only faces belonging to this tooth
    face_indices = np.where(labels == tooth_label)[0]

    if len(face_indices) == 0:
        raise ValueError(
            f"No faces found for tooth label {tooth_label}"
        )

    tooth_faces = []
    vertex_set = set()

    for face_index in face_indices:

        cell = mesh.GetCell(int(face_index))

        if cell.GetNumberOfPoints() != 3:
            raise ValueError(
                f"Non-triangular face at cell {face_index}"
            )

        face_vertices = [
            int(cell.GetPointId(i))
            for i in range(3)
        ]

        tooth_faces.append(face_vertices)
        vertex_set.update(face_vertices)

    # Create local vertex indexing for this tooth
    global_vertex_ids = np.array(
        sorted(vertex_set),
        dtype=np.int64
    )

    global_to_local = {
        int(gid): local_id
        for local_id, gid in enumerate(global_vertex_ids)
    }

    tooth_points = points[global_vertex_ids]

    n_vertices = len(global_vertex_ids)
    n_faces = len(tooth_faces)

    # Calculate face centroids
    face_centres = np.array([
        points[face].mean(axis=0)
        for face in tooth_faces
    ])

    # Graph nodes:
    # First: tooth vertices
    # Next: tooth face centroids

    rows = []
    cols = []
    weights = []

    for face_local_index, face_global in enumerate(tooth_faces):

        local_vertices = [
            global_to_local[v]
            for v in face_global
        ]

        face_node = n_vertices + face_local_index

        # Connect face centroid to its three vertices
        for vertex_id in local_vertices:

            dist = np.linalg.norm(
                face_centres[face_local_index]
                - tooth_points[vertex_id]
            )

            rows.extend([face_node, vertex_id])
            cols.extend([vertex_id, face_node])
            weights.extend([dist, dist])

        # Connect triangle boundary edges
        edge_pairs = [
            (local_vertices[0], local_vertices[1]),
            (local_vertices[1], local_vertices[2]),
            (local_vertices[2], local_vertices[0])
        ]

        for a, b in edge_pairs:

            dist = np.linalg.norm(
                tooth_points[a] - tooth_points[b]
            )

            rows.extend([a, b])
            cols.extend([b, a])
            weights.extend([dist, dist])

    n_nodes = n_vertices + n_faces

    graph = coo_matrix(
        (weights, (rows, cols)),
        shape=(n_nodes, n_nodes)
    ).tocsr()

    # Nearest vertex searched ONLY within this tooth
    tree = cKDTree(tooth_points)

    distance_columns = []
    unreachable_summary = {}

    for landmark_key in LANDMARK_ORDER:

        landmark_point = landmark_coordinates[landmark_key]

        _, nearest_vertex = tree.query(landmark_point)

        # Dijkstra from nearest tooth vertex
        distances = dijkstra(
            graph,
            directed=False,
            indices=int(nearest_vertex)
        )

        # Extract distances at face-centre nodes
        face_distances = distances[
            n_vertices:n_vertices + n_faces
        ]

        # Count unreachable faces
        unreachable = int(
            np.sum(~np.isfinite(face_distances))
        )

        unreachable_summary[landmark_key] = unreachable

        if unreachable > 0:

            print(
                f"      WARNING: Landmark "
                f"{LANDMARK_NAMES[landmark_key]}: "
                f"{unreachable}/{n_faces} faces unreachable"
            )

        distance_columns.append(face_distances)

    distance_array = np.column_stack(
        distance_columns
    ).astype(np.float32)

    return (
        face_indices,
        distance_array,
        unreachable_summary
    )


# ============================================================
# 5. PROCESS ONE SCAN
# ============================================================

def process_scan(scan_id):

    mesh_path = os.path.join(
        MESH_DIR, scan_id + ".vtp"
    )

    fcsv_path = os.path.join(
        FCSV_DIR, scan_id + ".fcsv"
    )

    box_path = os.path.join(
        BOX_DIR, scan_id, "boundary_box.json"
    )

    for path in [mesh_path, fcsv_path, box_path]:

        if not os.path.exists(path):
            raise FileNotFoundError(path)

    mesh, points, labels = read_mesh(mesh_path)

    landmarks = read_fcsv(fcsv_path)

    with open(box_path, "r") as f:
        box_data = json.load(f)

    results = {}
    summary = {}

    for tooth_id, tooth_info in box_data["teeth"].items():

        tooth_label = int(tooth_info["label"])

        if tooth_id not in landmarks:
            raise ValueError(
                f"Missing landmarks for tooth {tooth_id}"
            )

        tooth_landmarks = landmarks[tooth_id]

        missing = [
            key for key in LANDMARK_ORDER
            if key not in tooth_landmarks
        ]

        if missing:
            raise ValueError(
                f"Tooth {tooth_id}: missing landmarks {missing}"
            )

        (
            face_indices,
            distances,
            unreachable_summary
        ) = calculate_tooth_geodesic(
            points,
            mesh,
            labels,
            tooth_label,
            tooth_landmarks
        )

        # Save arrays
        results[f"tooth_{tooth_id}_distances"] = distances

        results[f"tooth_{tooth_id}_face_indices"] = (
            face_indices.astype(np.int32)
        )

        results[f"tooth_{tooth_id}_landmark_coordinates"] = (
            np.array(
                [tooth_landmarks[k] for k in LANDMARK_ORDER],
                dtype=np.float32
            )
        )

        # Maximum and minimum of finite distances only
        finite_values = distances[np.isfinite(distances)]

        if len(finite_values) > 0:
            maximum_distance = float(finite_values.max())
            minimum_distance = float(finite_values.min())
        else:
            maximum_distance = None
            minimum_distance = None

        summary[tooth_id] = {
            "label": tooth_label,
            "number_of_faces": int(len(face_indices)),
            "distance_shape": list(distances.shape),
            "landmark_order": [
                LANDMARK_NAMES[k] for k in LANDMARK_ORDER
            ],
            "minimum_distance_mm": minimum_distance,
            "maximum_distance_mm": maximum_distance,
            "unreachable_faces_per_landmark": {
                LANDMARK_NAMES[k]: unreachable_summary[k]
                for k in LANDMARK_ORDER
            }
        }

        print(
            f"    Tooth {tooth_id}: "
            f"{len(face_indices)} faces, "
            f"shape {distances.shape}"
        )

    # Save scan outputs
    scan_output = os.path.join(
        OUTPUT_DIR, scan_id
    )

    os.makedirs(scan_output, exist_ok=True)

    npz_path = os.path.join(
        scan_output,
        "geodesic_distances.npz"
    )

    summary_path = os.path.join(
        scan_output,
        "geodesic_summary.json"
    )

    # Write temporary files first, then replace final files
    temp_npz_path = npz_path + ".tmp.npz"
    temp_summary_path = summary_path + ".tmp"

    np.savez_compressed(
        temp_npz_path,
        **results
    )

    with open(temp_summary_path, "w") as f:
        json.dump(summary, f, indent=4)

    os.replace(temp_npz_path, npz_path)
    os.replace(temp_summary_path, summary_path)

    return len(summary)


# ============================================================
# 6. CHECK WHETHER A SCAN IS ALREADY COMPLETED
# ============================================================

def scan_already_completed(scan_id):

    scan_output = os.path.join(OUTPUT_DIR, scan_id)

    npz_path = os.path.join(
        scan_output,
        "geodesic_distances.npz"
    )

    summary_path = os.path.join(
        scan_output,
        "geodesic_summary.json"
    )

    box_path = os.path.join(
        BOX_DIR, scan_id, "boundary_box.json"
    )

    if not all(os.path.exists(p) for p in [
        npz_path, summary_path, box_path
    ]):
        return False

    try:

        with open(box_path, "r") as f:
            box_data = json.load(f)

        expected_teeth = set(box_data["teeth"].keys())

        with open(summary_path, "r") as f:
            summary = json.load(f)

        if not isinstance(summary, dict):
            return False

        if set(summary.keys()) != expected_teeth:
            return False

        with np.load(npz_path) as data:

            for tooth_id in expected_teeth:

                distance_key = f"tooth_{tooth_id}_distances"
                face_key = f"tooth_{tooth_id}_face_indices"
                landmark_key = f"tooth_{tooth_id}_landmark_coordinates"

                if not all(
                    key in data.files
                    for key in [
                        distance_key,
                        face_key,
                        landmark_key
                    ]
                ):
                    return False

                distances = data[distance_key]
                face_indices = data[face_key]
                landmark_coordinates = data[landmark_key]

                if distances.ndim != 2 or distances.shape[1] != 5:
                    return False

                if len(face_indices) != distances.shape[0]:
                    return False

                if landmark_coordinates.shape != (5, 3):
                    return False

                if summary[tooth_id].get("distance_shape") != list(distances.shape):
                    return False

        return True

    except Exception:
        return False


# ============================================================
# 7. PROCESS ALL SCANS - RESUME MODE
# ============================================================

mesh_files = sorted([
    f for f in os.listdir(MESH_DIR)
    if f.lower().endswith(".vtp")
])

total = len(mesh_files)

successful = 0
failed = 0
skipped = 0
failed_scans = []

print("\n" + "=" * 65)
print("TOOTH-WISE GEODESIC DISTANCE GENERATION")
print("RESUME MODE ENABLED")
print("=" * 65)

print("Total scans:", total)

for index, filename in enumerate(mesh_files, start=1):

    scan_id = os.path.splitext(filename)[0]

    print(
        f"\n[{index}/{total}] Processing {scan_id}"
    )

    # Skip scans with complete existing outputs
    if scan_already_completed(scan_id):

        skipped += 1

        print("  SKIPPED: Already completed")

        continue

    try:

        tooth_count = process_scan(scan_id)

        successful += 1

        print(
            f"  SUCCESS: {tooth_count} teeth processed"
        )

    except Exception as error:

        failed += 1

        failed_scans.append({
            "scan_id": scan_id,
            "error": str(error)
        })

        print("  FAILED:", error)
        traceback.print_exc()


# ============================================================
# 8. FINAL REPORT
# ============================================================

report = {
    "total_scans": total,
    "successful_this_run": successful,
    "skipped_already_completed": skipped,
    "failed_this_run": failed,
    "failed_scans": failed_scans
}

report_path = os.path.join(
    OUTPUT_DIR,
    "batch_geodesic_report.json"
)

with open(report_path, "w") as f:
    json.dump(report, f, indent=4)

print("\n" + "=" * 65)
print("BATCH PROCESSING COMPLETED")
print("=" * 65)

print("Total scans:", total)
print("Newly successful:", successful)
print("Skipped:", skipped)
print("Failed:", failed)

print("Report saved:", report_path)

if failed_scans:

    print("\nFailed scans:")

    for item in failed_scans:

        print(
            item["scan_id"],
            "->",
            item["error"]
        )
