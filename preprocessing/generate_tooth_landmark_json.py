"""Stage 2 preprocessing (2/3): per-tooth landmark JSON files.

Splits each scan's annotation (annotations/annotations/json/<scan>.json,
label_id like "47_m") into one file per tooth with its five landmarks in
the order Mesial, Distal, Cusp, Facial, Lingual.

Output:
    <BASE>/tooth_landmark_json/<scan>/<FDI>.json
        [{"class": "Mesial", "coord": [x, y, z], "label_id": "47_m", "uuid": 8}, ...]
    <BASE>/tooth_landmark_json/landmark_report.json

Teeth without all five landmarks are skipped and listed in the report, as are
teeth that have landmarks but no crop (no faces with that label in the mesh).
Usage:  python generate_tooth_landmark_json.py
"""
import os
import glob
import json

# Dataset root: <workspace>/dataset/dataset, the workspace being the folder
# that holds this repo (override with TOOTHLD_DATA_ROOT).
BASE = os.environ.get(
    "TOOTHLD_DATA_ROOT",
    os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "dataset", "dataset"
    ))
)
JSON_DIR = os.path.join(BASE, "annotations", "annotations", "json")
CROP_DIR = os.path.join(BASE, "tooth_crops_paper")
OUTPUT_DIR = os.path.join(BASE, "tooth_landmark_json")

LANDMARK_ORDER = ["Mesial", "Distal", "Cusp", "Facial", "Lingual"]
SUFFIX_TO_CLASS = {"m": "Mesial", "d": "Distal", "c": "Cusp", "f": "Facial", "l": "Lingual"}


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    files = sorted(glob.glob(os.path.join(JSON_DIR, "*.json")))
    written = 0
    incomplete = []
    no_crop = []
    print("=" * 60)
    print("STAGE 2 - PER-TOOTH LANDMARK JSON | scans:", len(files))
    print("=" * 60)
    for i, path in enumerate(files, 1):
        with open(path) as f:
            data = json.load(f)
        scan_id = data["key"]
        teeth = {}
        for item in data["landmarks"]:
            tooth, suffix = item["label_id"].split("_")
            cls = SUFFIX_TO_CLASS[suffix]
            if cls != item["class"]:
                raise ValueError(f"{scan_id}: label_id {item['label_id']} vs class {item['class']}")
            teeth.setdefault(tooth, {})[cls] = item
        out_dir = os.path.join(OUTPUT_DIR, scan_id)
        os.makedirs(out_dir, exist_ok=True)
        for tooth, lms in sorted(teeth.items()):
            if set(lms) != set(LANDMARK_ORDER):
                incomplete.append({"scan_id": scan_id, "tooth": tooth, "classes": sorted(lms)})
                continue
            if not os.path.exists(os.path.join(CROP_DIR, scan_id, f"tooth_{tooth}.vtp")):
                no_crop.append({"scan_id": scan_id, "tooth": tooth})
            records = [{"class": c, "coord": lms[c]["coord"],
                        "label_id": lms[c]["label_id"], "uuid": lms[c]["uuid"]}
                       for c in LANDMARK_ORDER]
            with open(os.path.join(out_dir, f"{tooth}.json"), "w") as f:
                json.dump(records, f, indent=2)
            written += 1
        if i % 200 == 0 or i == len(files):
            print(f"Progress {i}/{len(files)} | tooth files written: {written}", flush=True)
    report = {"tooth_files_written": written,
              "teeth_incomplete_skipped": incomplete,
              "teeth_with_landmarks_but_no_crop": no_crop}
    with open(os.path.join(OUTPUT_DIR, "landmark_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("LANDMARK JSON COMPLETED | written:", written,
          "| incomplete skipped:", len(incomplete), "| no crop:", len(no_crop))


if __name__ == "__main__":
    main()
