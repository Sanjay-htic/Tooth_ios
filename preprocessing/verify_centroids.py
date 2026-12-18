
import os
import json
import numpy as np
import vtk
import slicer
from vtk.util.numpy_support import vtk_to_numpy

# ==================================================
# PATHS
# ==================================================

# Dataset root: <workspace>/dataset/dataset (override with TOOTHLD_DATA_ROOT).
BASE = os.environ.get(
    "TOOTHLD_DATA_ROOT",
    os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "dataset", "dataset"
    ))
)
OFFSET_ROOT = os.path.join(BASE, "tooth_offset_vectors")

# Change this to the scan you want to inspect
SCAN_ID = "00_2019d698bfec_lower"

SCAN_DIR = os.path.join(OFFSET_ROOT, SCAN_ID)

VTP_PATH = os.path.join(SCAN_DIR, "mesh_with_offsets.vtp")
CENTROID_JSON = os.path.join(SCAN_DIR, "tooth_centroids.json")


# ==================================================
# CHECK FILES
# ==================================================

if not os.path.exists(VTP_PATH):
    raise FileNotFoundError(VTP_PATH)

if not os.path.exists(CENTROID_JSON):
    raise FileNotFoundError(CENTROID_JSON)


# ==================================================
# LOAD MESH
# ==================================================

model = slicer.util.loadModel(VTP_PATH)
model.SetName("Centroid_Verification_Mesh")

polydata = model.GetPolyData()

print("Mesh loaded")
print("Number of faces:", polydata.GetNumberOfCells())


# ==================================================
# READ LABELS
# ==================================================

label_array = polydata.GetCellData().GetArray("Label")

if label_array is None:
    raise ValueError("Label array not found!")

labels = vtk_to_numpy(label_array)


# ==================================================
# CALCULATE FACE CENTRES
# ==================================================

centres_filter = vtk.vtkCellCenters()
centres_filter.SetInputData(polydata)
centres_filter.Update()

face_centres = vtk_to_numpy(
    centres_filter.GetOutput().GetPoints().GetData()
)


# ==================================================
# LOAD SAVED CENTROIDS
# ==================================================

with open(CENTROID_JSON, "r") as f:
    centroid_data = json.load(f)


# ==================================================
# CREATE MARKUP NODES
# ==================================================

saved_node = slicer.mrmlScene.AddNewNodeByClass(
    "vtkMRMLMarkupsFiducialNode",
    "Saved_Tooth_Centroids"
)

calculated_node = slicer.mrmlScene.AddNewNodeByClass(
    "vtkMRMLMarkupsFiducialNode",
    "Recalculated_Tooth_Centroids"
)

saved_node.CreateDefaultDisplayNodes()
calculated_node.CreateDefaultDisplayNodes()

saved_node.GetDisplayNode().SetSelectedColor(0, 1, 0)
saved_node.GetDisplayNode().SetGlyphScale(2.5)

calculated_node.GetDisplayNode().SetSelectedColor(1, 0, 0)
calculated_node.GetDisplayNode().SetGlyphScale(2.5)


# ==================================================
# VERIFY CENTROIDS
# ==================================================

errors = []

print("\n========== CENTROID VERIFICATION ==========")

for tooth_id, info in centroid_data.items():

    label_value = int(info["label"])

    saved_centroid = np.asarray(
        info["centroid"], dtype=float
    )

    tooth_indices = np.where(labels == label_value)[0]

    if len(tooth_indices) == 0:
        print(f"Tooth {tooth_id}: NO MATCHING FACES")
        continue

    calculated_centroid = np.mean(
        face_centres[tooth_indices], axis=0
    )

    error = np.linalg.norm(
        saved_centroid - calculated_centroid
    )

    errors.append(error)

    saved_node.AddControlPoint(
        vtk.vtkVector3d(*saved_centroid.tolist()),
        f"Saved_{tooth_id}"
    )

    calculated_node.AddControlPoint(
        vtk.vtkVector3d(*calculated_centroid.tolist()),
        f"Calculated_{tooth_id}"
    )

    print(
        f"Tooth {tooth_id}: "
        f"Faces={len(tooth_indices)}, "
        f"Difference={error:.6f} mm"
    )


# ==================================================
# SUMMARY
# ==================================================

print("\n========== SUMMARY ==========")

if errors:
    print("Teeth verified:", len(errors))
    print("Mean difference:", np.mean(errors), "mm")
    print("Maximum difference:", np.max(errors), "mm")

saved_node.SetDisplayVisibility(True)
calculated_node.SetDisplayVisibility(True)

slicer.util.resetThreeDViews()

print("\nGREEN = Saved centroids")
print("RED = Recalculated centroids")
print("Verification completed.")
