
import os
import glob
import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy

# Dataset root: <workspace>/dataset/dataset, the workspace being the folder
# that holds this repo (override with TOOTHLD_DATA_ROOT).
BASE = os.environ.get(
    "TOOTHLD_DATA_ROOT",
    os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "dataset", "dataset"
    ))
)

MESH_DIR = os.path.join(BASE, "meshes", "meshes")
OFFSET_DIR = os.path.join(BASE, "tooth_offset_vectors")

def load_mesh(path):
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(path)
    reader.Update()
    return reader.GetOutput()

def get_face_centres(mesh):
    centre_filter = vtk.vtkCellCenters()
    centre_filter.SetInputData(mesh)
    centre_filter.Update()
    return vtk_to_numpy(
        centre_filter.GetOutput().GetPoints().GetData()
    ).astype(np.float32)

def main():
    files = sorted(glob.glob(
        os.path.join(OFFSET_DIR, "*", "offset_vectors.npz")
    ))

    print("Offset files:", len(files))
    checked = 0
    failed = 0

    for offset_file in files:
        scan_id = os.path.basename(os.path.dirname(offset_file))
        mesh_path = os.path.join(MESH_DIR, scan_id + ".vtp")

        if not os.path.exists(mesh_path):
            print("MISSING MESH:", scan_id)
            failed += 1
            continue

        try:
            mesh = load_mesh(mesh_path)
            centres = get_face_centres(mesh)

            labels_array = mesh.GetCellData().GetArray("Label")
            if labels_array is None:
                print("MISSING Label array:", scan_id)
                failed += 1
                continue

            labels = vtk_to_numpy(labels_array).astype(np.int32)

            with np.load(offset_file) as data:
                if "offsets" not in data:
                    print("MISSING offsets array:", scan_id)
                    failed += 1
                    continue

                offsets = data["offsets"]

            if offsets.shape != (mesh.GetNumberOfCells(), 3):
                print("FACE COUNT MISMATCH:", scan_id,
                      offsets.shape, mesh.GetNumberOfCells())
                failed += 1
                continue

            gingiva = labels == 0
            tooth = labels != 0

            gingiva_zero = np.all(
                np.isclose(offsets[gingiva], 0, atol=1e-6), axis=1
            )

            # Reconstruct expected offsets from the original mesh labels.
            max_error = 0.0
            for label in np.unique(labels):
                if label == 0:
                    continue

                mask = labels == label
                tooth_centroid = centres[mask].mean(axis=0)
                expected = tooth_centroid - centres[mask]
                error = np.max(np.abs(offsets[mask] - expected))

                max_error = max(max_error, float(error))

            print("\nSCAN:", scan_id)
            print("Faces:", len(centres))
            print("Offset shape:", offsets.shape)
            print("Gingiva faces:", int(gingiva.sum()))
            print("Gingiva zero offsets:",
                  int(gingiva_zero.sum()), "/", int(gingiva.sum()))
            print("Maximum reconstruction error:", max_error)

            checked += 1

        except Exception as e:
            print("ERROR:", scan_id, str(e))
            failed += 1

    print("\n========== VALIDATION SUMMARY ==========")
    print("Successfully checked:", checked)
    print("Failed:", failed)
    print("========================================")

if __name__ == "__main__":
    main()
