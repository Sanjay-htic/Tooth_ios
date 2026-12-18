
import os
import json
import glob
import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy, numpy_to_vtk

# Dataset root: <workspace>/dataset/dataset, the workspace being the folder
# that holds this repo (override with TOOTHLD_DATA_ROOT).
BASE = os.environ.get(
    "TOOTHLD_DATA_ROOT",
    os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "dataset", "dataset"
    ))
)

MESH_DIR = os.path.join(BASE, "meshes", "meshes")
BOX_DIR = os.path.join(BASE, "tooth_ROI_boxes")
MASK_DIR = os.path.join(BASE, "tooth_ROI_masks")
OUTPUT_DIR = os.path.join(BASE, "tooth_offset_vectors")

os.makedirs(OUTPUT_DIR, exist_ok=True)


def process_scan(mesh_path):

    scan_id = os.path.splitext(os.path.basename(mesh_path))[0]

    box_path = os.path.join(
        BOX_DIR, scan_id, "boundary_box.json"
    )

    mask_path = os.path.join(
        MASK_DIR, scan_id, "binary_masks.npz"
    )

    if not os.path.exists(box_path):
        raise FileNotFoundError("Bounding box JSON missing")

    if not os.path.exists(mask_path):
        raise FileNotFoundError("Binary masks missing")

    # Read mesh
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(mesh_path)
    reader.Update()
    mesh = reader.GetOutput()

    n_faces = mesh.GetNumberOfCells()

    if n_faces == 0:
        raise ValueError("Mesh has no faces")

    # Read face labels
    label_array = mesh.GetCellData().GetArray("Label")

    if label_array is None:
        raise ValueError("Label array missing")

    labels = vtk_to_numpy(label_array).astype(int)

    if len(labels) != n_faces:
        raise ValueError("Label count mismatch")

    # Calculate face centres
    center_filter = vtk.vtkCellCenters()
    center_filter.SetInputData(mesh)
    center_filter.Update()

    face_centers = vtk_to_numpy(
        center_filter.GetOutput().GetPoints().GetData()
    )

    # Read tooth information
    with open(box_path, "r") as f:
        box_data = json.load(f)

    offsets = np.zeros((n_faces, 3), dtype=np.float32)
    centroids = {}

    # Calculate offsets for each tooth
    for tooth_id, tooth_info in box_data["teeth"].items():

        tooth_label = int(tooth_info["label"])

        indices = np.where(labels == tooth_label)[0]

        if len(indices) == 0:
            continue

        centroid = face_centers[indices].mean(axis=0)

        offsets[indices] = (
            centroid - face_centers[indices]
        )

        centroids[tooth_id] = {
            "label": tooth_label,
            "number_of_faces": int(len(indices)),
            "centroid": centroid.tolist()
        }

    # Create output folder
    scan_output = os.path.join(OUTPUT_DIR, scan_id)
    os.makedirs(scan_output, exist_ok=True)

    # Save offset vectors
    np.savez_compressed(
        os.path.join(scan_output, "offset_vectors.npz"),
        offsets=offsets
    )

    # Save tooth centroids
    with open(
        os.path.join(scan_output, "tooth_centroids.json"), "w"
    ) as f:
        json.dump(centroids, f, indent=4)

    # Read and attach binary masks
    with np.load(mask_path) as mask_data:

        for name in mask_data.files:

            mask = mask_data[name]

            if len(mask) != n_faces:
                raise ValueError(f"Mask length mismatch: {name}")

            array = numpy_to_vtk(
                mask,
                deep=True,
                array_type=vtk.VTK_UNSIGNED_CHAR
            )

            array.SetName(name)
            mesh.GetCellData().AddArray(array)

    # Attach offset vectors to mesh
    offset_array = numpy_to_vtk(
        offsets,
        deep=True,
        array_type=vtk.VTK_FLOAT
    )

    offset_array.SetName("OffsetVectors")
    offset_array.SetNumberOfComponents(3)

    mesh.GetCellData().AddArray(offset_array)

    # Save annotated mesh
    writer = vtk.vtkXMLPolyDataWriter()

    writer.SetFileName(
        os.path.join(scan_output, "mesh_with_offsets.vtp")
    )

    writer.SetInputData(mesh)
    writer.SetDataModeToBinary()

    if writer.Write() != 1:
        raise RuntimeError("Could not save VTP")

    return len(centroids), n_faces


# Process all scans
mesh_files = sorted(
    glob.glob(os.path.join(MESH_DIR, "*.vtp"))
)

successful = 0
failed = 0
total_teeth = 0

print("=" * 55)
print("GENERATING OFFSET VECTORS FOR ALL SCANS")
print("=" * 55)

for i, mesh_path in enumerate(mesh_files, 1):

    scan_id = os.path.splitext(
        os.path.basename(mesh_path)
    )[0]

    try:
        tooth_count, face_count = process_scan(mesh_path)

        successful += 1
        total_teeth += tooth_count

    except Exception as e:
        failed += 1
        print(f"FAILED: {scan_id} | {e}")

    if i % 25 == 0 or i == len(mesh_files):
        print(
            f"Progress: {i}/{len(mesh_files)} | "
            f"Successful: {successful} | Failed: {failed}"
        )

print("\n" + "=" * 55)
print("OFFSET GENERATION COMPLETED")
print("=" * 55)
print("Total scans:", len(mesh_files))
print("Successful:", successful)
print("Failed:", failed)
print("Total teeth processed:", total_teeth)
print("Output:", OUTPUT_DIR)
