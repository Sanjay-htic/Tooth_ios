
import vtk
import numpy as np
import os
import json
import glob

# ============================================================
# PATHS
# ============================================================

# Dataset root: <workspace>/dataset/dataset, the workspace being the folder
# that holds this repo (override with TOOTHLD_DATA_ROOT).
BASE = os.environ.get(
    "TOOTHLD_DATA_ROOT",
    os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "dataset", "dataset"
    ))
)

INPUT_DIR = os.path.join(BASE, "meshes", "meshes")

OUTPUT_DIR = os.path.join(BASE, "tooth_ROI_boxes")

MARGIN = 0.0

# ============================================================
# TOOTH LABEL MAPPINGS
# ============================================================

UPPER_MAPPING = {
    1: 18, 2: 17, 3: 16, 4: 15,
    5: 14, 6: 13, 7: 12, 8: 11,
    9: 21, 10: 22, 11: 23, 12: 24,
    13: 25, 14: 26, 15: 27, 16: 28
}

LOWER_MAPPING = {
    1: 38, 2: 37, 3: 36, 4: 35,
    5: 34, 6: 33, 7: 32, 8: 31,
    9: 41, 10: 42, 11: 43, 12: 44,
    13: 45, 14: 46, 15: 47, 16: 48
}

SCHEMA = (
    "https://raw.githubusercontent.com/Slicer/Slicer/main/"
    "Modules/Loadable/Markups/Resources/Schema/"
    "markups-schema-v1.0.3.json#"
)


# ============================================================
# EXTRACT BOUNDING BOXES
# ============================================================

def extract_bounding_boxes(polydata, scan_id):

    if scan_id.endswith("_upper"):
        mapping = UPPER_MAPPING
        jaw_type = "upper"

    elif scan_id.endswith("_lower"):
        mapping = LOWER_MAPPING
        jaw_type = "lower"

    else:
        raise ValueError("Cannot determine jaw type: " + scan_id)

    labels = polydata.GetCellData().GetArray("Label")

    if labels is None:
        raise ValueError("Label array not found")

    number_of_cells = polydata.GetNumberOfCells()

    if labels.GetNumberOfTuples() != number_of_cells:
        raise ValueError("Label array size mismatch")

    tooth_points = {label: set() for label in mapping}

    for cell_id in range(number_of_cells):

        label = int(labels.GetTuple1(cell_id))

        if label in tooth_points:

            cell = polydata.GetCell(cell_id)

            for j in range(cell.GetNumberOfPoints()):
                point_id = cell.GetPointId(j)
                tooth_points[label].add(point_id)

    boxes = {}

    for label, fdi in mapping.items():

        point_ids = tooth_points[label]

        if not point_ids:
            continue

        points = np.array([
            polydata.GetPoint(pid)
            for pid in point_ids
        ])

        min_coords = points.min(axis=0) - MARGIN
        max_coords = points.max(axis=0) + MARGIN

        center = (min_coords + max_coords) / 2.0
        size = max_coords - min_coords

        boxes[str(fdi)] = {
            "label": int(label),
            "fdi_number": int(fdi),
            "min": min_coords.tolist(),
            "max": max_coords.tolist(),
            "center": center.tolist(),
            "size": size.tolist()
        }

    return {
        "scan_id": scan_id,
        "jaw_type": jaw_type,
        "coordinate_units": "mm",
        "bbox_type": "axis_aligned",
        "margin_mm": MARGIN,
        "number_of_teeth": len(boxes),
        "teeth": boxes
    }


# ============================================================
# CREATE SLICER ROI MARKUPS JSON
# ============================================================

def create_slicer_roi_json(box_data):

    markups = []

    for fdi, box in box_data["teeth"].items():

        # Original mesh coordinates -> Slicer RAS coordinates
        cx, cy, cz = box["center"]
        sx, sy, sz = box["size"]

        ras_center = [-cx, -cy, cz]

        # 180-degree rotation about Z, preserving axis alignment
        orientation = [
            -1.0, 0.0, 0.0,
             0.0, -1.0, 0.0,
             0.0, 0.0, 1.0
        ]

        roi = {
            "type": "ROI",
            "coordinateSystem": "RAS",
            "coordinateUnits": "mm",
            "locked": False,
            "fixedNumberOfControlPoints": False,
            "labelFormat": "%N-%d",
            "lastUsedControlPointNumber": 1,

            "roiType": "Box",
            "center": ras_center,
            "orientation": orientation,
            "size": [sx, sy, sz],
            "insideOut": False,

            "controlPoints": [
                {
                    "id": "1",
                    "label": "Tooth_" + fdi,
                    "description": "",
                    "associatedNodeID": "",
                    "position": ras_center,
                    "orientation": orientation,
                    "selected": False,
                    "locked": False,
                    "visibility": True,
                    "positionStatus": "defined"
                }
            ],

            "measurements": [],

            "display": {
                "visibility": True,
                "opacity": 1.0,
                "color": [1.0, 0.0, 0.0],
                "selectedColor": [1.0, 0.5, 0.5],
                "activeColor": [1.0, 0.0, 0.0],
                "propertiesLabelVisibility": True,
                "pointLabelsVisibility": False,
                "textScale": 3.0,
                "glyphType": "Sphere3D",
                "glyphScale": 3.0,
                "glyphSize": 5.0,
                "useGlyphScale": True,
                "sliceProjection": False,
                "handlesInteractive": True,
                "translationHandleVisibility": True,
                "rotationHandleVisibility": False,
                "scaleHandleVisibility": True
            }
        }

        markups.append(roi)

    return {
        "@schema": SCHEMA,
        "markups": markups
    }


# ============================================================
# PROCESS ALL MESHES
# ============================================================

def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    mesh_files = sorted(
        glob.glob(os.path.join(INPUT_DIR, "*.vtp"))
    )

    if not mesh_files:
        print("ERROR: No VTP files found.")
        return

    successful = 0
    failed = 0

    print("=" * 60)
    print("TOOTH BOUNDING BOX GENERATION")
    print("=" * 60)

    for index, mesh_path in enumerate(mesh_files, start=1):

        scan_id = os.path.splitext(
            os.path.basename(mesh_path)
        )[0]

        print(
            f"\n[{index}/{len(mesh_files)}] {scan_id}"
        )

        try:

            reader = vtk.vtkXMLPolyDataReader()
            reader.SetFileName(mesh_path)
            reader.Update()

            polydata = reader.GetOutput()

            if polydata.GetNumberOfCells() == 0:
                raise ValueError("Empty mesh")

            # Extract boxes
            box_data = extract_bounding_boxes(
                polydata, scan_id
            )

            scan_dir = os.path.join(
                OUTPUT_DIR, scan_id
            )

            os.makedirs(scan_dir, exist_ok=True)

            # Save original bounding-box JSON
            box_path = os.path.join(
                scan_dir, "boundary_box.json"
            )

            with open(box_path, "w") as f:
                json.dump(box_data, f, indent=4)

            # Generate Slicer ROI markup JSON
            roi_data = create_slicer_roi_json(box_data)

            roi_path = os.path.join(
                scan_dir, "tooth_ROIs.mrk.json"
            )

            with open(roi_path, "w") as f:
                json.dump(roi_data, f, indent=4)

            print("  Teeth detected:", box_data["number_of_teeth"])
            print("  Bounding boxes saved")
            print("  Slicer ROI file saved")

            successful += 1

        except Exception as e:

            print("  ERROR:", str(e))
            failed += 1

    print("\n" + "=" * 60)
    print("PROCESSING FINISHED")
    print("=" * 60)

    print("Total scans:", len(mesh_files))
    print("Successful:", successful)
    print("Failed:", failed)
    print("Output:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
