
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import trimesh
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors


PROJECT_ROOT = Path(__file__).resolve().parents[2]   # workspace (holds ToothLDNet/, checkpoints/)
# Folder searched for the official Tooth_location__train / TeethLand_train code.
DOWNLOADS_DIR = PROJECT_ROOT / "ToothLDNet"

STAGE1_CKPT = PROJECT_ROOT / "checkpoints" / "best_teethgnn_localization.pth"

STAGE2_CKPT = PROJECT_ROOT / "checkpoints" / "best_stage2.pth"

NAVDHA_DIR = Path(r"C:\Users\keert\Downloads\NAVDHA")
OUTPUT_DIR = NAVDHA_DIR / "predicted_landmarks"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


loc_matches = list(
    DOWNLOADS_DIR.rglob("Tooth_location__train/models/teethgnn.py")
)
land_matches = list(
    DOWNLOADS_DIR.rglob("TeethLand_train/models/teethdetr.py")
)

if not loc_matches or not land_matches:
    raise FileNotFoundError(
        f"Could not find Tooth_location__train or TeethLand_train inside {DOWNLOADS_DIR}."
    )

STAGE1_DIR = loc_matches.pop(0).parents.__getitem__(1)
STAGE2_DIR = land_matches.pop(0).parents.__getitem__(1)


def import_from_dir(folder: Path, module_rel_path: str, attr_name: str):
    sys.path.insert(0, str(folder))

    top_pkg = module_rel_path.split(".").pop(0)

    for mod_name in list(sys.modules.keys()):
        if mod_name == top_pkg or mod_name.startswith(top_pkg + "."):
            del sys.modules[mod_name]

    mod = __import__(module_rel_path, fromlist=[attr_name])
    sys.path.pop(0)

    return getattr(mod, attr_name)


TeethGNN = import_from_dir(
    STAGE1_DIR, "models.teethgnn", "TeethGNN"
)

TeethDETR = import_from_dir(
    STAGE2_DIR, "models.teethdetr", "TeethDETR"
)

official_calc_features = import_from_dir(
    STAGE2_DIR, "data.common", "calc_features"
)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LANDMARK_ORDER = [
    "Mesial",
    "Distal",
    "Cusp",
    "Facial",
    "Lingual",
]

LANDMARK_COLORS = {
    "Mesial": tuple((255, 0, 0, 255)),
    "Distal": tuple((0, 120, 255, 255)),
    "Cusp": tuple((0, 220, 0, 255)),
    "Facial": tuple((255, 220, 0, 255)),
    "Lingual": tuple((255, 0, 255, 255)),
}

TOOTH_PALETTE = [
    (230, 25, 75, 255),
    (60, 180, 75, 255),
    (255, 225, 25, 255),
    (0, 130, 200, 255),
    (245, 130, 48, 255),
    (145, 30, 180, 255),
    (70, 240, 240, 255),
    (240, 50, 230, 255),
    (210, 245, 60, 255),
    (250, 190, 212, 255),
    (0, 128, 128, 255),
    (220, 190, 255, 255),
    (170, 110, 40, 255),
    (128, 0, 0, 255),
    (128, 128, 0, 255),
    (0, 0, 128, 255),
]


def find_target_ply_files(root_dir: Path):
    matches = sorted(root_dir.rglob("*_3.ply"))

    matches = [
        p
        for p in matches
        if "with_landmarks" not in p.stem.lower()
        and "stage1" not in p.stem.lower()
    ]

    if not matches:
        raise FileNotFoundError(
            f"Could not find any '*_3.ply' aligned files inside {root_dir}."
        )

    print(f"Found {len(matches)} aligned PLY file(s):")

    for p in matches:
        print("  -", p)

    return matches


def read_ply(path: Path):
    mesh = trimesh.load(str(path), process=False)

    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(mesh.geometry.values()))

    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"Empty mesh: {path}")

    return mesh, path.stem


def simplify_to_target_faces(
    mesh: trimesh.Trimesh,
    target_faces: int = 10000
) -> trimesh.Trimesh:

    if len(mesh.faces) == target_faces:
        return mesh.copy()

    sim = None

    try:
        import open3d as o3d

        o3d_mesh = o3d.geometry.TriangleMesh()

        o3d_mesh.vertices = o3d.utility.Vector3dVector(
            np.asarray(mesh.vertices, dtype=np.float64)
        )

        o3d_mesh.triangles = o3d.utility.Vector3iVector(
            np.asarray(mesh.faces, dtype=np.int32)
        )

        o3d_sim = o3d_mesh.simplify_quadric_decimation(
            target_number_of_triangles=target_faces
        )

        sim = trimesh.Trimesh(
            vertices=np.asarray(o3d_sim.vertices, dtype=np.float32),
            faces=np.asarray(o3d_sim.triangles, dtype=np.int64),
            process=False,
        )

    except Exception:
        try:
            sim = mesh.simplify_quadric_decimation(
                face_count=target_faces
            )
        except Exception:
            sim = mesh.copy()

    vs = np.asarray(sim.vertices, dtype=np.float32)
    fs = np.asarray(sim.faces, dtype=np.int64)

    if len(fs) >= target_faces:
        fs = fs[:target_faces]

    else:
        rng = np.random.default_rng(42)

        extra = rng.choice(
            len(fs),
            size=target_faces - len(fs),
            replace=True
        )

        fs = np.concatenate([fs, fs[extra]], axis=0)

    return trimesh.Trimesh(
        vertices=vs,
        faces=fs,
        process=False
    )


def calculate_stage1_features(
    vertices: np.ndarray,
    faces: np.ndarray
) -> np.ndarray:

    triangles = vertices[faces]
    centers = triangles.mean(axis=1)

    edge1 = triangles[:, 1] - triangles[:, 0]
    edge2 = triangles[:, 2] - triangles[:, 0]

    normals = np.cross(edge1, edge2)

    normal_length = np.linalg.norm(
        normals,
        axis=1,
        keepdims=True
    )

    normals = normals / np.maximum(normal_length, 1e-9)

    relative_vertices = (
        triangles - centers[:, None, :]
    ).reshape(len(faces), 9)

    features = np.concatenate(
        [centers, normals, relative_vertices],
        axis=1
    )

    return features.T.astype(np.float32)


def load_models():

    ckpt1 = torch.load(
        STAGE1_CKPT,
        map_location=DEVICE,
        weights_only=False
    )

    sd1 = ckpt1["model_state_dict"]

    out_ch1 = (
        sd1["prob_out.2.weight"].shape[0]
        if "prob_out.2.weight" in sd1
        else 2
    )

    s1_args = SimpleNamespace(
        k=16,
        input_channels=15,
        output_channels=out_ch1,
        query_num=30,
        num_points=9998,
        n_edgeconvs_backbone=5,
        edgeconv_channels=list((64, 64, 128, 256)),
        emb_dims=1024,
        global_pool_backbone="avg",
        norm="instance",
        use_stn=False,
        dynamic=False,
        dropout=0.0,
    )

    stage1 = TeethGNN(s1_args).to(DEVICE)
    stage1.load_state_dict(sd1)
    stage1.eval()

    s2_args = SimpleNamespace(
        k=20,
        k_gnn=16,
        input_channels=15,
        query_num=50,
        num_clu=18,
        n_edgeconvs_backbone=5,
        emb_dims=1024,
        global_pool_backbone="avg",
        norm="instance",
        dynamic=False,
        dropout=0.0,
        num_points=10000,
    )

    stage2 = TeethDETR(s2_args)

    stage2.prob_out[-1] = nn.Conv1d(
        64,
        6,
        kernel_size=1
    )

    stage2 = stage2.to(DEVICE)

    ckpt2 = torch.load(
        STAGE2_CKPT,
        map_location=DEVICE,
        weights_only=False
    )

    stage2.load_state_dict(ckpt2["model_state_dict"])
    stage2.eval()

    return stage1, stage2


def split_merged_mask_by_learned_offsets(
    mask_1d: np.ndarray,
    face_centers: np.ndarray,
    shifted_centers: np.ndarray,
    span_thresh: float = 13.5,
):
    """
    Uses Stage 1's own learned centroid-offset vectors (p + offsets)
    to separate a mask into 2 individual teeth when it spans
    > 13.5mm across two touching teeth.
    """

    fg_idx = np.flatnonzero(mask_1d)

    if len(fg_idx) < 120:
        return [mask_1d]

    pts = face_centers[fg_idx]

    # Robust span (5th to 95th percentile so 1-2 stray points
    # don't trigger false split)
    p5 = np.percentile(pts, 5, axis=0)
    p95 = np.percentile(pts, 95, axis=0)

    span = float(np.linalg.norm(p95 - p5))

    if span <= span_thresh or len(fg_idx) < 220:
        return [mask_1d]

    # Cluster using Stage 1's predicted tooth-center positions (p + offsets)
    learned_centers = shifted_centers[fg_idx]

    km = KMeans(
        n_clusters=2,
        n_init=10,
        random_state=42
    )

    cluster_ids = km.fit_predict(learned_centers)

    c_dist = float(
        np.linalg.norm(
            km.cluster_centers_[0] - km.cluster_centers_[1]
        )
    )

    # Only accept the split if the two learned centers are at least
    # 4.5mm apart and both have >= 80 faces
    if c_dist < 4.5:
        return [mask_1d]

    sub_masks = []

    for cid in (0, 1):
        sub_idx = fg_idx[cluster_ids == cid]

        if len(sub_idx) >= 80:
            m = np.zeros_like(mask_1d)
            m[sub_idx] = 1
            sub_masks.append(m)

    return sub_masks if len(sub_masks) == 2 else [mask_1d]


def compute_overlap_with_self(
    label1: np.ndarray,
    label2: np.ndarray
):
    intersection = np.sum(
        np.logical_and(label1, label2)
    )

    overlap1 = (
        intersection / np.sum(label1)
        if np.sum(label1) > 0
        else 0.0
    )

    overlap2 = (
        intersection / np.sum(label2)
        if np.sum(label2) > 0
        else 0.0
    )

    return overlap1, overlap2


def resolve_duplicates(
    labels: np.ndarray,
    threshold: float = 0.25
):
    K, N = labels.shape
    labels_copy = labels.copy()

    for i in range(K):
        for j in range(i + 1, K):

            overlap_i, overlap_j = compute_overlap_with_self(
                labels[i],
                labels[j]
            )

            if overlap_i > threshold or overlap_j > threshold:

                common_points = np.logical_and(
                    labels[i],
                    labels[j]
                )

                if np.sum(labels[i]) < np.sum(labels[j]):
                    labels_copy[i][common_points] = 0

                else:
                    labels_copy[j][common_points] = 0

    return labels_copy


def knn_map(
    sim_mesh: trimesh.Trimesh,
    ori_mesh: trimesh.Trimesh,
    sim_pred: np.ndarray
) -> np.ndarray:

    sam_c = np.asarray(sim_mesh.triangles_center)
    ori_c = np.asarray(ori_mesh.vertices)

    nbrs = NearestNeighbors(
        n_neighbors=1,
        algorithm="ball_tree"
    ).fit(sam_c)

    _, indices = nbrs.kneighbors(ori_c)

    indices = indices.astype(int).flatten()

    return sim_pred[indices]


def segment_patch_box(
    mesh: trimesh.Trimesh,
    labels: np.ndarray
) -> trimesh.Trimesh:

    vs = np.asarray(mesh.vertices)
    fs = np.asarray(mesh.faces)

    fv_labels = labels[fs]

    v_idx = np.flatnonzero(labels == 1)

    if len(v_idx) < 10:
        return trimesh.Trimesh()

    vl = vs[v_idx]

    f_idx = np.flatnonzero(
        np.all(fv_labels == 1, axis=1)
    )

    if len(f_idx) < 20:
        return trimesh.Trimesh()

    fl = fs[f_idx]

    index_mapping = {
        int(old_idx): new_idx
        for new_idx, old_idx in enumerate(v_idx)
    }

    new_faces = np.array(
        [
            [index_mapping[int(v)] for v in face]
            for face in fl
        ],
        dtype=np.int64
    )

    patch_mesh = trimesh.Trimesh(
        vertices=vl,
        faces=new_faces,
        process=False
    )

    comps = patch_mesh.split(only_watertight=False)

    if comps:
        patch_mesh = max(
            comps,
            key=lambda m: len(m.faces)
        )

    return patch_mesh


def save_slicer_mrk(
    control_points: list,
    out_mrk: Path
):

    slicer_markup = {
        "@schema": "githubusercontent.com",
        "markups": [
            {
                "type": "Fiducial",
                "coordinateSystem": "LPS",
                "locked": False,
                "labelFormat": "%N-%d",
                "controlPoints": control_points,
            }
        ],
    }

    with open(out_mrk, "w", encoding="utf-8") as f:
        json.dump(
            slicer_markup,
            f,
            indent=2
        )


def save_visualization_ply(
    base_mesh: trimesh.Trimesh,
    scan_predictions: list,
    out_ply: Path
):

    jaw_copy = base_mesh.copy()

    jaw_copy.visual.vertex_colors = tuple(
        (210, 210, 210, 255)
    )

    geometries = [jaw_copy]

    for tooth in scan_predictions:

        for lm_name, lm_info in tooth["landmarks"].items():

            sphere = trimesh.creation.icosphere(
                subdivisions=2,
                radius=0.75
            )

            sphere.apply_translation(lm_info["coord"])

            sphere.visual.vertex_colors = LANDMARK_COLORS[lm_name]

            geometries.append(sphere)

    combined = trimesh.util.concatenate(geometries)
    combined.export(str(out_ply))


@torch.no_grad()
def predict_jaw_official(
    ply_path: Path,
    stage1: nn.Module,
    stage2: nn.Module
):

    mesh, scan_name = read_ply(ply_path)

    print(
        f"\nProcessing {scan_name}: "
        f"{len(mesh.vertices)} vertices, {len(mesh.faces)} faces"
    )

    per_tooth_dir = OUTPUT_DIR / f"{scan_name}per_tooth"
    per_tooth_dir.mkdir(parents=True, exist_ok=True)

    # Remove stale tooth files from earlier runs
    for old_f in per_tooth_dir.glob("Tooth*"):
        old_f.unlink()

    mesh_sim_s1 = simplify_to_target_faces(
        mesh,
        target_faces=9998
    )

    mesh_sim_s2 = simplify_to_target_faces(
        mesh,
        target_faces=10000
    )

    vs_s1 = np.asarray(
        mesh_sim_s1.vertices,
        dtype=np.float32
    )

    fs_s1 = np.asarray(
        mesh_sim_s1.faces,
        dtype=np.int64
    )

    face_centers_s1 = vs_s1[fs_s1].mean(axis=1)

    s1_features_np = calculate_stage1_features(
        vs_s1,
        fs_s1
    )

    s1_features = (
        torch.from_numpy(s1_features_np)
        .unsqueeze(0)
        .to(DEVICE)
    )

    pred_masks, pred_probs, pred_offsets = stage1(s1_features)

    if pred_masks.ndim == 3:
        pred_masks = pred_masks.view(
            1,
            30,
            2,
            9998
        )

    offsets_np = (
        pred_offsets.squeeze(0)
        .T
        .cpu()
        .numpy()
    )  # (9998, 3)

    shifted_centers_s1 = face_centers_s1 + offsets_np

    probs_softmax = torch.softmax(
        pred_probs.squeeze(0),
        dim=-1
    )

    if probs_softmax.shape[1] == 2:

        tooth_fg_prob = (
            probs_softmax[:, 1]
            .cpu()
            .numpy()
        )

        class_ids = np.arange(30)

    else:

        bg_idx = probs_softmax.shape[1] - 1

        tooth_fg_prob = (
            1.0 - probs_softmax[:, bg_idx]
        ).cpu().numpy()

        class_ids = (
            probs_softmax[:, :bg_idx]
            .argmax(dim=-1)
            .cpu()
            .numpy()
        )

    masks_logits = (
        pred_masks.squeeze(0)
        .cpu()
        .numpy()
    )

    raw_p_labels = (
        masks_logits[:, 1, :] > masks_logits[:, 0, :]
    ).astype(np.int64)

    # Expand any two-tooth merged mask using Stage 1's own
    # learned offset vectors (p + offsets)
    expanded_masks = []
    expanded_scores = []
    expanded_slots = []

    for i in range(30):

        if (
            tooth_fg_prob[i] > 0.30
            and 80 <= raw_p_labels[i].sum() <= 2400
        ):

            splits = split_merged_mask_by_learned_offsets(
                raw_p_labels[i],
                face_centers_s1,
                shifted_centers_s1,
                span_thresh=13.5
            )

            for sm in splits:
                expanded_masks.append(sm)
                expanded_scores.append(
                    float(tooth_fg_prob[i])
                )
                expanded_slots.append(
                    int(class_ids[i])
                )

    p_labels = np.array(
        expanded_masks,
        dtype=np.int64
    )

    p_labels = resolve_duplicates(
        p_labels,
        threshold=0.25
    )

    all_labels = []
    all_scores = []
    all_slots = []

    for i in range(len(p_labels)):

        labels_sim = np.squeeze(p_labels[i])

        if np.sum(labels_sim) >= 90:
            all_labels.append(labels_sim)
            all_scores.append(expanded_scores[i])
            all_slots.append(expanded_slots[i])

    print(
        f"Stage 1 (with learned offset splitting) "
        f"isolated {len(all_labels)} individual teeth."
    )

    patches = []

    for labels_sim, score, slot in zip(
        all_labels,
        all_scores,
        all_slots
    ):

        pred = knn_map(
            mesh_sim_s1,
            mesh,
            labels_sim
        )

        patch = segment_patch_box(
            mesh,
            pred
        )

        if not patch.is_empty and len(patch.faces) >= 50:

            center = np.asarray(
                patch.vertices
            ).mean(axis=0)

            patches.append(
                (center, score, slot, patch)
            )

    if len(patches) > 1:

        arch_center_xy = np.mean(
            [c[:2] for c, _, _, _ in patches],
            axis=0
        )

        angles = []

        for center, _, _, _ in patches:

            dx = (
                float(center.item(0))
                - float(arch_center_xy.item(0))
            )

            dy = (
                float(center.item(1))
                - float(arch_center_xy.item(1))
            )

            ang = (
                np.arctan2(dy, dx) - np.pi * 0.65
            ) % (2.0 * np.pi)

            angles.append(ang)

        patches = [
            patches[int(i)]
            for i in np.argsort(angles)
        ]

    vs_sim = torch.tensor(
        np.asarray(mesh_sim_s2.vertices),
        dtype=torch.float32
    )

    fs_sim = torch.tensor(
        np.asarray(mesh_sim_s2.faces),
        dtype=torch.long
    )

    features2 = (
        official_calc_features(vs_sim, fs_sim)
        .unsqueeze(0)
        .to(DEVICE)
    )

    rng = np.random.default_rng(42)

    scan_predictions = []
    all_control_points = []
    colored_stage1_meshes = []

    for tooth_num, (_, tooth_conf, tooth_slot, patch) in enumerate(
        patches,
        start=1
    ):

        tooth_label = f"Tooth{tooth_num:02d}"

        patch.export(
            str(per_tooth_dir / f"{tooth_label}.ply")
        )

        colored_patch = patch.copy()

        colored_patch.visual.vertex_colors = TOOTH_PALETTE[
            (tooth_num - 1) % len(TOOTH_PALETTE)
        ]

        colored_stage1_meshes.append(colored_patch)

        vs = np.asarray(
            patch.vertices,
            dtype=np.float32
        )

        fs = np.asarray(
            patch.faces,
            dtype=np.int64
        )

        vs_offset = vs.mean(axis=0)
        vs_centered = vs - vs_offset

        fids = rng.choice(
            len(fs),
            size=10000,
            replace=len(fs) < 10000
        )

        sampled_fs = fs[fids]

        vs_t = torch.tensor(
            vs_centered,
            dtype=torch.float32
        )

        fs_t = torch.tensor(
            sampled_fs,
            dtype=torch.long
        )

        features1 = (
            official_calc_features(vs_t, fs_t)
            .unsqueeze(0)
            .to(DEVICE)
        )

        vs_offset_t = (
            torch.tensor(
                vs_offset,
                dtype=torch.float32
            )
            .unsqueeze(0)
            .to(DEVICE)
        )

        lm_probs, pred_heat, _ = stage2(
            features1,
            features2,
            vs_offset_t
        )

        lm_softmax = torch.softmax(
            lm_probs.squeeze(0),
            dim=-1
        )

        sampled_centers = (
            vs_centered[sampled_fs].mean(axis=1)
        )

        tooth_landmarks = {}
        tooth_control_points = []

        for cls_idx, lm_name in enumerate(
            LANDMARK_ORDER,
            start=1
        ):

            class_scores = lm_softmax[:, cls_idx]

            best_q = int(
                torch.argmax(class_scores).item()
            )

            lm_conf = float(
                class_scores[best_q].item()
            )

            heatmap = (
                pred_heat.squeeze(0)[best_q]
                .cpu()
                .numpy()
            )

            peak_face_idx = int(
                np.argmax(heatmap)
            )

            coord = (
                sampled_centers[peak_face_idx]
                + vs_offset
            )

            coord_list = [
                round(float(coord.item(0)), 4),
                round(float(coord.item(1)), 4),
                round(float(coord.item(2)), 4),
            ]

            tooth_landmarks[lm_name] = {
                "coord": coord_list,
                "confidence": round(lm_conf, 4),
            }

            cp = {
                "id": f"{tooth_label}{lm_name}",
                "label": f"{tooth_label}{lm_name}",
                "description": f"conf={round(lm_conf, 4)}",
                "position": coord_list,
                "orientation": [
                    -1.0, -0.0, -0.0,
                    -0.0, -1.0, -0.0,
                    0.0, 0.0, 1.0
                ],
                "selected": True,
                "locked": False,
                "visibility": True,
                "positionStatus": "defined",
            }

            tooth_control_points.append(cp)
            all_control_points.append(cp)

        save_slicer_mrk(
            tooth_control_points,
            per_tooth_dir / f"{tooth_label}.mrk.json"
        )

        print(
            f"[{tooth_label}] conf={tooth_conf:.3f} | "
            f"Cusp={tooth_landmarks['Cusp']['coord']} | "
            f"Mesial={tooth_landmarks['Mesial']['coord']} | "
            f"Distal={tooth_landmarks['Distal']['coord']}"
        )

        scan_predictions.append(
            {
                "tooth_id": tooth_label,
                "tooth_slot_index": tooth_slot,
                "tooth_confidence": round(tooth_conf, 4),
                "landmarks": tooth_landmarks,
            }
        )

    if colored_stage1_meshes:

        out_s1_ply = (
            OUTPUT_DIR / f"{scan_name}_stage1_colored.ply"
        )

        trimesh.util.concatenate(
            colored_stage1_meshes
        ).export(str(out_s1_ply))

        print(
            f"Saved Color-Coded Stage 1 Segmentation -> {out_s1_ply}"
        )

    out_json = (
        OUTPUT_DIR / f"{scan_name}_tooth_by_tooth.json"
    )

    with open(out_json, "w", encoding="utf-8") as f:

        json.dump(
            {
                "scan": scan_name,
                "num_detected_teeth": len(scan_predictions),
                "teeth": scan_predictions,
            },
            f,
            indent=2,
        )

    out_ply = (
        OUTPUT_DIR / f"{scan_name}_with_landmarks.ply"
    )

    save_visualization_ply(
        mesh,
        scan_predictions,
        out_ply
    )

    out_mrk = (
        OUTPUT_DIR / f"{scan_name}_all_teeth.mrk.json"
    )

    save_slicer_mrk(
        all_control_points,
        out_mrk
    )

    print(f"Saved Tooth-by-Tooth JSON -> {out_json}")
    print(f"Saved Full Jaw Visual PLY -> {out_ply}")


def main():

    print("Running on device:", DEVICE)

    ply_files = find_target_ply_files(NAVDHA_DIR)

    stage1, stage2 = load_models()

    for ply_path in ply_files:
        predict_jaw_official(
            ply_path,
            stage1,
            stage2
        )


if __name__ == "__main__":
    main()
