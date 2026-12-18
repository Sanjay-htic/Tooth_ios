
import os
import numpy as np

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

GEO_DIR = os.path.join(
    BASE,
    "tooth_geodesic_distances_paper"
)

OUTPUT_DIR = os.path.join(
    BASE,
    "tooth_geodesic_heatmaps_paper"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# PAPER PARAMETERS
# ============================================================

SIGMA = 0.75

LANDMARK_ORDER = ["m", "d", "c", "f", "l"]


# ============================================================
# GENERATE GAUSSIAN HEATMAPS
# ============================================================

def generate_heatmaps(distance_file, output_file):

    data = np.load(distance_file)

    required_keys = [
        "distances",
        "face_indices",
        "face_centres",
        "landmark_names",
        "landmark_coordinates"
    ]

    for key in required_keys:
        if key not in data.files:
            raise ValueError(
                f"Missing field '{key}' in {distance_file}"
            )

    distances = data["distances"].astype(np.float64)

    face_indices = data["face_indices"]
    face_centres = data["face_centres"]
    landmark_names = data["landmark_names"]
    landmark_coordinates = data["landmark_coordinates"]

    if distances.ndim != 2 or distances.shape[1] != 5:
        raise ValueError(
            f"Expected distance shape (N,5), got {distances.shape}"
        )

    if len(face_indices) != distances.shape[0]:
        raise ValueError("Face-index count does not match distances")

    if len(face_centres) != distances.shape[0]:
        raise ValueError("Face-centre count does not match distances")

    # Paper Gaussian formula:
    # H = exp(-d_g^2 / (2 * sigma^2))

    # Infinite distances are assigned zero heatmap response.
    heatmaps = np.zeros_like(distances, dtype=np.float32)

    finite = np.isfinite(distances)

    heatmaps[finite] = np.exp(
        -(distances[finite] ** 2) /
        (2.0 * SIGMA ** 2)
    ).astype(np.float32)

    # Save without changing face ordering or normalization.
    np.savez_compressed(
        output_file,
        heatmaps=heatmaps,
        face_indices=face_indices,
        face_centres=face_centres,
        landmark_names=landmark_names,
        landmark_coordinates=landmark_coordinates,
        sigma=np.float32(SIGMA),
        formula="exp(-d_g^2 / (2*sigma^2))"
    )

    return distances.shape[0], int(np.sum(~finite))


# ============================================================
# PROCESS ALL SCANS AND TEETH
# ============================================================

total_files = 0
successful = 0
already_completed = 0
failed = 0
infinite_values = 0

print("=" * 70)
print("TOOTHLDNET GAUSSIAN HEATMAP GENERATION")
print("Sigma:", SIGMA)
print("=" * 70)

for scan_id in sorted(os.listdir(GEO_DIR)):

    scan_folder = os.path.join(GEO_DIR, scan_id)

    if not os.path.isdir(scan_folder):
        continue

    output_scan_folder = os.path.join(
        OUTPUT_DIR,
        scan_id
    )

    os.makedirs(output_scan_folder, exist_ok=True)

    for filename in sorted(os.listdir(scan_folder)):

        if not filename.endswith("_geodesic.npz"):
            continue

        total_files += 1

        distance_file = os.path.join(
            scan_folder,
            filename
        )

        output_filename = filename.replace(
            "_geodesic.npz",
            "_heatmaps.npz"
        )

        output_file = os.path.join(
            output_scan_folder,
            output_filename
        )

        # Skip already-generated heatmaps.
        if os.path.isfile(output_file):

            try:
                existing = np.load(output_file)

                if (
                    "heatmaps" in existing.files
                    and existing["heatmaps"].ndim == 2
                    and existing["heatmaps"].shape[1] == 5
                    and np.isclose(
                        float(existing["sigma"]),
                        SIGMA
                    )
                ):
                    already_completed += 1
                    print("Already completed:", scan_id, filename)
                    continue

            except Exception:
                pass

        try:

            face_count, inf_count = generate_heatmaps(
                distance_file,
                output_file
            )

            successful += 1
            infinite_values += inf_count

            print(
                f"[SUCCESS] {scan_id} | {filename} | "
                f"Faces: {face_count} | "
                f"Infinite distances: {inf_count}"
            )

        except Exception as error:

            failed += 1

            print(
                f"[FAILED] {scan_id} | {filename} | {error}"
            )


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("HEATMAP GENERATION COMPLETED")
print("=" * 70)

print("Total geodesic files found:", total_files)
print("New heatmaps generated:", successful)
print("Already completed:", already_completed)
print("Failed files:", failed)
print("Infinite distance values handled:", infinite_values)

print("\nOutput folder:")
print(OUTPUT_DIR)

print("=" * 70)
