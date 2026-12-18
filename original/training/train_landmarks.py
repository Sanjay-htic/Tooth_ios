
import os
import sys
import json
import random
from pathlib import Path
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.spatial import cKDTree
from vtk import vtkXMLPolyDataReader
from vtk.util.numpy_support import vtk_to_numpy

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(
    r"C:\Users\IIT-MADRAS\Downloads\IOSLandmarks-1k"
)

REPO = Path(
    r"C:\Users\IIT-MADRAS\Downloads\ToothLDNet-main\ToothLDNet-main"
)

sys.path.insert(0, str(REPO / "TeethLand_train"))

from models.teethdetr import TeethDETR
from data.common import calc_features
from utils.matcher import HungarianMatcher

CROP_DIR = ROOT / "tooth_crops_paper"
GEO_DIR = ROOT / "tooth_geodesic_distances_paper"
HEAT_DIR = ROOT / "tooth_geodesic_heatmaps_paper"
ANNOT_DIR = ROOT / "tooth_landmark_json"
MESH_DIR = ROOT / "meshes" / "meshes"
OFFSET_DIR = ROOT / "tooth_offset_vectors"

OUTPUT_DIR = ROOT / "stage2_results"
OUTPUT_DIR.mkdir(exist_ok=True)

# --------------------------------------------------
# PAPER CONFIGURATION
# --------------------------------------------------

NUM_POINTS = 10000
NUM_POINTS_SEG = 9998
QUERY_NUM = 50
NUM_CLU = 18

EPOCHS = 50
BATCH_SIZE = 4
LR = 0.0001
WEIGHT_DECAY = 0.0001

LANDMARK_ORDER = [
    "Mesial",
    "Distal",
    "Cusp",
    "Facial",
    "Lingual"
]

# Heatmap files use abbreviated names.
LANDMARK_NAME_MAP = {
    "m": "Mesial",
    "d": "Distal",
    "c": "Cusp",
    "f": "Facial",
    "l": "Lingual",
    "mesial": "Mesial",
    "distal": "Distal",
    "cusp": "Cusp",
    "facial": "Facial",
    "lingual": "Lingual"
}

CLASS_IDS = {
    name: i + 1
    for i, name in enumerate(LANDMARK_ORDER)
}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(0)

print("Device:", DEVICE)

# --------------------------------------------------
# VTP READER
# --------------------------------------------------

@lru_cache(maxsize=4)
def read_vtp(path):

    reader = vtkXMLPolyDataReader()
    reader.SetFileName(str(path))
    reader.Update()

    poly = reader.GetOutput()

    if poly.GetPoints() is None:
        raise ValueError(f"No points found in VTP: {path}")

    vertices = vtk_to_numpy(
        poly.GetPoints().GetData()
    ).astype(np.float32)

    polys = poly.GetPolys()

    try:
        connectivity = vtk_to_numpy(
            polys.GetConnectivityArray()
        )

        offsets = vtk_to_numpy(
            polys.GetOffsetsArray()
        )

        lengths = np.diff(offsets)

        if not np.all(lengths == 3):
            raise ValueError("Non-triangular VTP encountered.")

        faces = connectivity.reshape(-1, 3).astype(np.int64)

    except Exception:

        packed = vtk_to_numpy(
            polys.GetData()
        )

        if len(packed) % 4 != 0:
            raise ValueError(
                f"Unexpected VTP polygon format: {path}"
            )

        packed = packed.reshape(-1, 4)

        if not np.all(packed[:, 0] == 3):
            raise ValueError(
                f"Non-triangular mesh: {path}"
            )

        faces = packed[:, 1:].astype(np.int64)

    return vertices, faces


def face_centres(vertices, faces):
    return vertices[faces].mean(axis=1)


# --------------------------------------------------
# DATASET
# --------------------------------------------------

class ToothStage2Dataset(Dataset):

    def __init__(self, scans, training):

        self.training = training
        self.records = []

        for scan in scans:

            crop_folder = CROP_DIR / scan
            geo_folder = GEO_DIR / scan
            heat_folder = HEAT_DIR / scan
            ann_folder = ANNOT_DIR / scan

            full_mesh = MESH_DIR / f"{scan}.vtp"

            offset_file = (
                OFFSET_DIR / scan / "offset_vectors.npz"
            )

            if not full_mesh.exists() or not offset_file.exists():
                continue

            if not crop_folder.exists():
                continue

            if not geo_folder.exists():
                continue

            if not heat_folder.exists():
                continue

            if not ann_folder.exists():
                continue

            for crop in crop_folder.glob("tooth_*.vtp"):

                tooth = crop.stem.replace("tooth_", "")

                geo = (
                    geo_folder /
                    f"tooth_{tooth}_geodesic.npz"
                )

                heat = (
                    heat_folder /
                    f"tooth_{tooth}_heatmaps.npz"
                )

                ann = ann_folder / f"{tooth}.json"

                if all(p.exists() for p in [geo, heat, ann]):

                    self.records.append({
                        "scan": scan,
                        "tooth": tooth,
                        "crop": crop,
                        "geo": geo,
                        "heat": heat,
                        "ann": ann,
                        "full_mesh": full_mesh,
                        "offset": offset_file
                    })

        print(
            "Training mode:", training,
            "| tooth samples:", len(self.records)
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):

        record = self.records[idx]

        # ------------------------------------------
        # TOOTH PATCH
        # ------------------------------------------

        vertices, faces = read_vtp(
            str(record["crop"])
        )

        vs_mean = vertices.mean(axis=0)

        vertices = vertices - vs_mean

        # ------------------------------------------
        # EXISTING HEATMAPS
        # ------------------------------------------

        with np.load(
            record["heat"],
            allow_pickle=True
        ) as heat_data:

            heatmaps = heat_data["heatmaps"].astype(
                np.float32
            )

            raw_names = [
                str(x).strip().lower()
                for x in heat_data["landmark_names"]
            ]

            geo_centres = heat_data[
                "face_centres"
            ].astype(np.float32)

        # Convert m,d,c,f,l to full landmark names.
        names = []

        for name in raw_names:

            if name not in LANDMARK_NAME_MAP:
                raise ValueError(
                    f"Unknown landmark name '{name}' "
                    f"in {record['heat']}"
                )

            names.append(
                LANDMARK_NAME_MAP[name]
            )

        # Check all five landmarks are present exactly once.
        if (
            len(names) != 5
            or len(set(names)) != 5
            or set(names) != set(LANDMARK_ORDER)
        ):
            raise ValueError(
                f"Unexpected landmark order in "
                f"{record['heat']}: {names}"
            )

        # ------------------------------------------
        # VALIDATE ANNOTATIONS
        # ------------------------------------------

        with open(record["ann"], "r") as f:
            annotations = json.load(f)

        annotation_classes = {
            item["class"] for item in annotations
        }

        if annotation_classes != set(LANDMARK_ORDER):
            raise ValueError(
                f"Invalid annotations in {record['ann']}: "
                f"{annotation_classes}"
            )

        # ------------------------------------------
        # MATCH HEATMAP FACE ORDER TO CROP VTP
        # ------------------------------------------

        centres = face_centres(
            vertices + vs_mean,
            faces
        )

        if len(centres) != len(geo_centres):
            raise ValueError(
                f"Face count mismatch: {record['crop']}"
            )

        distances, indices = cKDTree(centres).query(
            geo_centres,
            k=1
        )

        if distances.max() > 1e-3:
            raise ValueError(
                f"Face-centre mismatch in {record['crop']}: "
                f"{distances.max():.6f} mm"
            )

        if len(np.unique(indices)) != len(indices):
            raise ValueError(
                f"Duplicate face mapping: {record['crop']}"
            )

        ordered_heatmaps = np.zeros_like(heatmaps)

        ordered_heatmaps[indices] = heatmaps

        # Reorder heatmap columns to:
        # Mesial, Distal, Cusp, Facial, Lingual

        column_order = [
            names.index(name)
            for name in LANDMARK_ORDER
        ]

        ordered_heatmaps = ordered_heatmaps[
            :, column_order
        ]

        # ------------------------------------------
        # LOCAL FACE SAMPLING
        # ------------------------------------------

        n_faces = len(faces)

        if n_faces == 0:
            raise ValueError(
                f"No faces in crop: {record['crop']}"
            )

        rng = np.random.default_rng(
            idx if not self.training else None
        )

        ids = rng.choice(
            n_faces,
            NUM_POINTS,
            replace=n_faces < NUM_POINTS
        )

        sampled_faces = faces[ids]
        sampled_heatmaps = ordered_heatmaps[ids]

        vs_tensor = torch.tensor(
            vertices,
            dtype=torch.float32
        )

        fs_tensor = torch.tensor(
            sampled_faces,
            dtype=torch.long
        )

        features1 = calc_features(
            vs_tensor,
            fs_tensor
        )

        # ------------------------------------------
        # FULL JAW GLOBAL FEATURES
        # ------------------------------------------

        global_vertices, global_faces = read_vtp(
            str(record["full_mesh"])
        )

        with np.load(
            record["offset"],
            allow_pickle=True
        ) as offsets_data:

            offsets_all = offsets_data[
                "offsets"
            ].astype(np.float32)

        if len(global_faces) != len(offsets_all):
            raise ValueError(
                f"Global mesh/offset mismatch: "
                f"{record['scan']}"
            )

        if len(global_faces) < NUM_POINTS_SEG:
            raise ValueError(
                f"Not enough global faces in {record['scan']}: "
                f"{len(global_faces)}"
            )

        global_ids = rng.choice(
            len(global_faces),
            NUM_POINTS_SEG,
            replace=False
        )

        sampled_global_faces = global_faces[
            global_ids
        ]

        sampled_offsets = offsets_all[
            global_ids
        ]

        global_vs_tensor = torch.tensor(
            global_vertices,
            dtype=torch.float32
        )

        global_fs_tensor = torch.tensor(
            sampled_global_faces,
            dtype=torch.long
        )

        features2 = calc_features(
            global_vs_tensor,
            global_fs_tensor
        )

        # ------------------------------------------
        # FIVE LANDMARK CLASS LABELS
        # ------------------------------------------

        labels = torch.tensor(
            [CLASS_IDS[x] for x in LANDMARK_ORDER],
            dtype=torch.long
        )

        return (
            features1,
            features2,
            torch.tensor(
                sampled_heatmaps.T,
                dtype=torch.float32
            ),
            labels,
            torch.arange(NUM_POINTS),
            torch.tensor(
                sampled_offsets.T,
                dtype=torch.float32
            ),
            torch.tensor(
                vs_mean,
                dtype=torch.float32
            )
        )


# --------------------------------------------------
# OFFICIAL MODEL CONFIGURATION
# --------------------------------------------------

args = SimpleNamespace(
    k=20,
    k_gnn=16,
    input_channels=15,
    query_num=QUERY_NUM,
    num_clu=NUM_CLU,
    n_edgeconvs_backbone=5,
    emb_dims=1024,
    global_pool_backbone="avg",
    norm="instance",
    dynamic=False,
    dropout=0.0,
    num_points=NUM_POINTS
)

model = TeethDETR(args)

# Five landmarks + background = six classes.
model.prob_out[-1] = nn.Conv1d(
    64,
    6,
    kernel_size=1
)

model = model.to(DEVICE)


# --------------------------------------------------
# HUNGARIAN MATCHING + FOCAL LOSS
# --------------------------------------------------

class FocalLoss(nn.Module):

    def __init__(self, num_classes=6, gamma=2):

        super().__init__()

        self.num_classes = num_classes
        self.gamma = gamma

    def forward(self, prediction, target):

        probability = torch.softmax(
            prediction,
            dim=1
        )

        one_hot = F.one_hot(
            target,
            num_classes=self.num_classes
        ).float()

        pt = (probability * one_hot).sum(1)

        loss = -(
            (1 - pt) ** self.gamma
        ) * torch.log(
            pt.clamp(min=1e-8)
        )

        return loss.mean()


class Stage2Criterion(nn.Module):

    def __init__(self):

        super().__init__()

        self.matcher = HungarianMatcher(
            cost_prob=100,
            cost_heat=1
        )

        self.heat_loss = nn.MSELoss()

        self.class_loss = FocalLoss(
            num_classes=6
        )

    def forward(self, probs, labels, heats, gt_heats):

        indices = self.matcher(
            probs,
            labels,
            heats,
            gt_heats
        )

        total_loss = probs.new_tensor(0.0)

        for batch_idx, (src, tgt) in enumerate(indices):

            src = src.to(probs.device)
            tgt = tgt.to(probs.device)

            predicted_heat = heats[
                batch_idx, src
            ]

            target_heat = gt_heats[
                batch_idx, tgt
            ]

            heat_loss = self.heat_loss(
                predicted_heat,
                target_heat
            )

            target_classes = torch.zeros(
                probs.shape[1],
                dtype=torch.long,
                device=probs.device
            )

            target_classes[src] = labels[
                batch_idx, tgt
            ]

            class_loss = self.class_loss(
                probs[batch_idx],
                target_classes
            )

            total_loss += (
                30.0 * heat_loss + class_loss
            )

        return total_loss


criterion = Stage2Criterion().to(DEVICE)


# --------------------------------------------------
# SCAN-LEVEL TRAIN / VALIDATION SPLIT
# --------------------------------------------------

scans = sorted([
    p.name
    for p in CROP_DIR.iterdir()
    if p.is_dir()
    and (MESH_DIR / f"{p.name}.vtp").exists()
    and (
        OFFSET_DIR / p.name / "offset_vectors.npz"
    ).exists()
])

random.Random(0).shuffle(scans)

split = int(0.9 * len(scans))

train_scans = scans[:split]
val_scans = scans[split:]

with open(
    OUTPUT_DIR / "train_scans.txt",
    "w"
) as f:
    f.write("\n".join(train_scans))

with open(
    OUTPUT_DIR / "val_scans.txt",
    "w"
) as f:
    f.write("\n".join(val_scans))

print("Total scans:", len(scans))
print("Training scans:", len(train_scans))
print("Validation scans:", len(val_scans))

train_dataset = ToothStage2Dataset(
    train_scans,
    True
)

val_dataset = ToothStage2Dataset(
    val_scans,
    False
)

if len(train_dataset) == 0 or len(val_dataset) == 0:
    raise RuntimeError(
        "Training or validation dataset is empty."
    )

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=1,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)


# --------------------------------------------------
# OPTIMIZER AND SCHEDULER
# --------------------------------------------------

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=LR,
    epochs=EPOCHS,
    steps_per_epoch=len(train_loader),
    pct_start=0.1,
    div_factor=25,
    final_div_factor=10000
)


# --------------------------------------------------
# TRAINING
# --------------------------------------------------

best_val_loss = float("inf")

for epoch in range(EPOCHS):

    model.train()

    train_loss_total = 0.0

    for step, batch in enumerate(train_loader):

        (
            features1,
            features2,
            gt_heat,
            labels,
            mapping,
            gt_offsets,
            vs_mean
        ) = batch

        features1 = features1.to(DEVICE)
        features2 = features2.to(DEVICE)
        gt_heat = gt_heat.to(DEVICE)
        labels = labels.to(DEVICE)
        gt_offsets = gt_offsets.to(DEVICE)
        vs_mean = vs_mean.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        probs, predicted_heat, predicted_offsets = model(
            features1,
            features2,
            vs_mean
        )

        loss_detr = criterion(
            probs,
            labels,
            predicted_heat,
            gt_heat
        )

        loss_offset = torch.norm(
            predicted_offsets - gt_offsets,
            dim=1
        ).mean()

        loss = loss_detr + 0.1 * loss_offset

        loss.backward()

        optimizer.step()
        scheduler.step()

        train_loss_total += loss.item()

        if (step + 1) % 25 == 0:
            print(
                f"Epoch {epoch+1}/{EPOCHS} "
                f"Step {step+1}/{len(train_loader)} "
                f"Loss {loss.item():.5f}"
            )

    train_loss = train_loss_total / max(
        len(train_loader),
        1
    )

    # ------------------------------------------
    # VALIDATION
    # ------------------------------------------

    model.eval()

    val_loss_total = 0.0

    with torch.no_grad():

        for batch in val_loader:

            (
                features1,
                features2,
                gt_heat,
                labels,
                mapping,
                gt_offsets,
                vs_mean
            ) = batch

            features1 = features1.to(DEVICE)
            features2 = features2.to(DEVICE)
            gt_heat = gt_heat.to(DEVICE)
            labels = labels.to(DEVICE)
            gt_offsets = gt_offsets.to(DEVICE)
            vs_mean = vs_mean.to(DEVICE)

            probs, predicted_heat, predicted_offsets = model(
                features1,
                features2,
                vs_mean
            )

            loss_detr = criterion(
                probs,
                labels,
                predicted_heat,
                gt_heat
            )

            loss_offset = torch.norm(
                predicted_offsets - gt_offsets,
                dim=1
            ).mean()

            loss = loss_detr + 0.1 * loss_offset

            val_loss_total += loss.item()

    val_loss = val_loss_total / max(
        len(val_loader),
        1
    )

    print("\n" + "=" * 55)
    print(f"Epoch: {epoch+1}/{EPOCHS}")
    print(f"Train loss: {train_loss:.6f}")
    print(f"Validation loss: {val_loss:.6f}")
    print("=" * 55)

    checkpoint = {
        "epoch": epoch + 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_loss": val_loss,
        "landmark_order": LANDMARK_ORDER
    }

    torch.save(
        checkpoint,
        OUTPUT_DIR / "last_stage2.pth"
    )

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            checkpoint,
            OUTPUT_DIR / "best_stage2.pth"
        )

        print("Best model saved.")

print("\nSTAGE 2 TRAINING COMPLETE")
print("Best validation loss:", best_val_loss)
print("Best checkpoint:", OUTPUT_DIR / "best_stage2.pth")
