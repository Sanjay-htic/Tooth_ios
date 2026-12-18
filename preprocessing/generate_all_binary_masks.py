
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
OUTPUT_DIR = os.path.join(BASE, "tooth_ROI_masks")

os.makedirs(OUTPUT_DIR, exist_ok=True)


def process_scan(mesh_path):

    scan_id = os.path.splitext(os.path.basename(mesh_path))[0]

    box_path = os.path.join(
        BOX_DIR, scan_id, "boundary_box.json"
    )

    if not os.path.exists(box_path):
        raise FileNotFoundError("Bounding box JSON not found")

    # Read mesh
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(mesh_path)
    reader.Update()

    mesh = reader.GetOutput()

    if mesh.GetNumberOfCells() == 0:
        raise ValueError("Mesh has no faces")

    # Read boxes
    with open(box_path, "r") as f:
        box_data = json.load(f)

    # Calculate face centres
    center_filter = vtk.vtkCellCenters()
    center_filter.SetInputData(mesh)
    center_filter.Update()

    face_centers = vtk_to_numpy(
        center_filter.GetOutput().GetPoints().GetData()
    )

    masks = {}

    # Generate one mask per tooth
    for tooth_id, tooth in box_data["teeth"].items():

        minimum = np.asarray(tooth["min"], dtype=float)
        maximum = np.asarray(tooth["max"], dtype=float)

        inside = np.all(
            (face_centers >= minimum) &
            (face_centers <= maximum),
            axis=1
        )

        masks["Mask_" + tooth_id] = inside.astype(np.uint8)

    # Output folder
    output_scan_dir = os.path.join(OUTPUT_DIR, scan_id)
    os.makedirs(output_scan_dir, exist_ok=True)

    # Save NPZ masks
    np.savez_compressed(
        os.path.join(output_scan_dir, "binary_masks.npz"),
        **masks
    )

    # Add masks to mesh Cell Data
    for name, mask in masks.items():

        array = numpy_to_vtk(
            mask,
            deep=True,
            array_type=vtk.VTK_UNSIGNED_CHAR
        )

        array.SetName(name)
        mesh.GetCellData().AddArray(array)

    # Save mask-annotated mesh
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(
        os.path.join(
            output_scan_dir,
            "mesh_with_binary_masks.vtp"
        )
    )
    writer.SetInputData(mesh)
    writer.SetDataModeToBinary()

    if writer.Write() != 1:
        raise RuntimeError("VTP writing failed")

    return len(masks)


# Process all scans
mesh_files = sorted(glob.glob(os.path.join(MESH_DIR, "*.vtp")))

successful = 0
failed = 0
total_masks = 0

print("=" * 55)
print("GENERATING BINARY MASKS")
print("=" * 55)

for i, mesh_path in enumerate(mesh_files, 1):

    scan_id = os.path.splitext(os.path.basename(mesh_path))[0]

    try:
        count = process_scan(mesh_path)
        successful += 1
        total_masks += count

    except Exception as e:
        failed += 1
        print(f"FAILED: {scan_id} | {e}")

    if i % 25 == 0 or i == len(mesh_files):
        print(
            f"Progress: {i}/{len(mesh_files)} | "
            f"Successful: {successful} | Failed: {failed}"
        )

print("\n" + "=" * 55)
print("COMPLETED")
print("=" * 55)
print("Total scans:", len(mesh_files))
print("Successful:", successful)
print("Failed:", failed)
print("Total tooth masks:", total_masks)
print("Output:", OUTPUT_DIR)
