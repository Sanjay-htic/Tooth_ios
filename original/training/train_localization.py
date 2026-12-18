import os

import sys

import json

import random

from pathlib import Path

from types import SimpleNamespace

import numpy as np

import vtk

from vtk.util.numpy_support import vtk_to_numpy

import torch

from torch.utils.data import Dataset, DataLoader

# ============================================================

# 1. PATHS

# ============================================================

DATA_ROOT = Path(

    r"C:\Users\IIT-MADRAS\Downloads\IOSLandmarks-1k"

)

MESH_DIR = DATA_ROOT / "meshes" / "meshes"

MASK_DIR = DATA_ROOT / "tooth_ROI_masks"

OFFSET_DIR = DATA_ROOT / "tooth_offset_vectors"

OUTPUT_DIR = DATA_ROOT / "ToothLDNet_training_data"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Download the official repository and point this to its

# Tooth_location__train folder.

TOOTHLDNET_ROOT = Path(

    r"C:\Users\IIT-MADRAS\Downloads\ToothLDNet-main\ToothLDNet-main\Tooth_location__train"

)

sys.path.insert(0, str(TOOTHLDNET_ROOT))

from models.teethgnn import TeethGNN

from utils.DETR.loss import Criterion

# ============================================================

# 2. PAPER / OFFICIAL REPOSITORY CONFIGURATION

# ============================================================

SEED = 42

NUM_POINTS = 9998

QUERY_NUM = 30

K_NEIGHBORS = 16

NUM_EDGE_CONVS = 5

EMB_DIMS = 1024

EPOCHS = 50

BATCH_SIZE = 1

LR_MAX = 0.001

WEIGHT_DECAY = 0.0001

DELTA_OFFSET = 0.5

VALIDATION_RATIO = 0.10

# Mixed precision helps reduce GPU memory usage.

USE_AMP = True

DEVICE = torch.device(

    "cuda" if torch.cuda.is_available() else "cpu"

)

BEST_MODEL = OUTPUT_DIR / "best_teethgnn_localization.pth"

LAST_MODEL = OUTPUT_DIR / "last_teethgnn_localization.pth"

HISTORY_FILE = OUTPUT_DIR / "training_history.json"

# ============================================================

# 3. REPRODUCIBILITY

# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)

# ============================================================

# 4. READ VTP MESH

# ============================================================

def read_vtp(path):

    reader = vtk.vtkXMLPolyDataReader()

    reader.SetFileName(str(path))

    reader.Update()

    mesh = reader.GetOutput()

    if mesh.GetNumberOfPoints() == 0:

        raise ValueError(f"Empty mesh: {path}")

    vertices = vtk_to_numpy(

        mesh.GetPoints().GetData()

    ).astype(np.float32)

    polys = mesh.GetPolys()

    connectivity = vtk_to_numpy(

        polys.GetConnectivityArray()

    ).astype(np.int64)

    offsets = vtk_to_numpy(

        polys.GetOffsetsArray()

    ).astype(np.int64)

    counts = np.diff(offsets)

    if not np.all(counts == 3):

        raise ValueError(

            f"Mesh contains non-triangular faces: {path}"

        )

    faces = connectivity.reshape(-1, 3)

    return vertices, faces

# ============================================================

# 5. PAPER'S 15-D FACE FEATURES

# ============================================================

def calculate_features(vertices, faces):

    triangles = vertices[faces]

    centers = triangles.mean(axis=1)

    edge1 = triangles[:, 1] - triangles[:, 0]

    edge2 = triangles[:, 2] - triangles[:, 0]

    normals = np.cross(edge1, edge2)

    normal_length = np.linalg.norm(

        normals, axis=1, keepdims=True

    )

    normals = normals / np.maximum(

        normal_length, 1e-9

    )

    relative_vertices = (

        triangles - centers[:, None, :]

    ).reshape(len(faces), 9)

    features = np.concatenate(

        [

            centers,

            normals,

            relative_vertices

        ],

        axis=1

    )

    return features.T.astype(np.float32)

# ============================================================

# 6. READ ALL TOOTH MASKS

# ============================================================

def read_masks(mask_path, number_of_faces):

    with np.load(mask_path) as data:

        keys = [

            key for key in data.files

            if key.startswith("Mask_")

        ]

        keys.sort(

            key=lambda x: int(x.split("_")[1])

        )

        if len(keys) == 0:

            raise ValueError(

                f"No Mask_<FDI> arrays found: {mask_path}"

            )

        masks = []

        for key in keys:

            mask = np.asarray(

                data[key]

            ).reshape(-1)

            if len(mask) != number_of_faces:

                raise ValueError(

                    f"{key}: {len(mask)} values, "

                    f"expected {number_of_faces}"

                )

            mask = (mask > 0).astype(np.float32)

            if mask.sum() > 0:

                masks.append(mask)

    if len(masks) == 0:

        raise ValueError(

            f"No non-empty tooth masks: {mask_path}"

        )

    return np.stack(masks, axis=0)

# ============================================================

# 7. READ OFFSET VECTORS

# ============================================================

def read_offsets(offset_path, number_of_faces):

    with np.load(offset_path) as data:

        if "offsets" not in data.files:

            raise ValueError(

                f"'offsets' array missing: {offset_path}"

            )

        offsets = np.asarray(

            data["offsets"],

            dtype=np.float32

        )

    if offsets.shape != (number_of_faces, 3):

        raise ValueError(

            f"Invalid offsets shape {offsets.shape}; "

            f"expected ({number_of_faces}, 3)"

        )

    return offsets

# ============================================================

# 8. DATASET

# ============================================================

class IOSDataset(Dataset):

    def __init__(self, scan_ids):

        self.scan_ids = scan_ids

    def __len__(self):

        return len(self.scan_ids)

    def __getitem__(self, index):

        scan_id = self.scan_ids[index]

        mesh_path = MESH_DIR / f"{scan_id}.vtp"

        mask_path = (

            MASK_DIR / scan_id / "binary_masks.npz"

        )

        offset_path = (

            OFFSET_DIR / scan_id / "offset_vectors.npz"

        )

        vertices, faces = read_vtp(mesh_path)

        number_of_faces = len(faces)

        masks = read_masks(

            mask_path,

            number_of_faces

        )

        offsets = read_offsets(

            offset_path,

            number_of_faces

        )

        # Sample 9998 faces, using identical indices

        # for features, masks and offsets.

        rng = np.random.default_rng(

            SEED + index

        )

        replace = number_of_faces < NUM_POINTS

        sample_indices = rng.choice(

            number_of_faces,

            size=NUM_POINTS,

            replace=replace

        )

        sampled_faces = faces[sample_indices]

        sampled_masks = masks[:, sample_indices]

        sampled_offsets = offsets[sample_indices]

        features = calculate_features(

            vertices,

            sampled_faces

        )

        # Ground truth mask shape:

        # (number_of_teeth, 2, number_of_points)

        #

        # Channel 0 = background

        # Channel 1 = tooth

        number_of_teeth = sampled_masks.shape[0]

        labels = np.zeros(

            (number_of_teeth, 2, NUM_POINTS),

            dtype=np.float32

        )

        labels[:, 1, :] = sampled_masks

        labels[:, 0, :] = 1.0 - sampled_masks

        return (

            torch.from_numpy(features),

            torch.from_numpy(labels.reshape(

                number_of_teeth, -1

            )),

            torch.from_numpy(

                sampled_offsets.T.copy()

            ),

            scan_id

        )

def collate_single(batch):

    x, labels, offsets, scan_id = batch[0]

    return (

        x.unsqueeze(0),

        labels.unsqueeze(0),

        offsets.unsqueeze(0),

        scan_id

    )

# ============================================================

# 9. OFFICIAL TEETHGNN MODEL ARGUMENTS

# ============================================================

def build_model_args():

    return SimpleNamespace(

        k=K_NEIGHBORS,

        input_channels=15,

        output_channels=17,

        query_num=QUERY_NUM,

        num_points=NUM_POINTS,

        n_edgeconvs_backbone=NUM_EDGE_CONVS,

        edgeconv_channels=[64, 64, 128, 256],

        emb_dims=EMB_DIMS,

        global_pool_backbone="avg",

        norm="instance",

        use_stn=False,

        dynamic=False,

        dropout=0.0,

        delta=DELTA_OFFSET,

        lr_max=LR_MAX,

        weight_decay=WEIGHT_DECAY,

        max_epochs=EPOCHS,

        pct_start=0.1,

        div_factor=25,

        final_div_factor=1e4

    )

# ============================================================

# 10. TRAIN / VALIDATION EPOCH

# ============================================================

def run_epoch(

    model,

    criterion,

    loader,

    optimizer=None,

    scheduler=None,

    scaler=None

):

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0

    total_offset_loss = 0.0

    for step, batch in enumerate(loader, 1):

        x, labels, gt_offsets, scan_id = batch

        x = x.to(DEVICE, non_blocking=True)

        labels = labels.to(

            DEVICE,

            non_blocking=True

        )

        gt_offsets = gt_offsets.to(

            DEVICE,

            non_blocking=True

        )

        if training:

            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            with torch.autocast(

                device_type=DEVICE.type,

                dtype=torch.float16,

                enabled=(

                    USE_AMP and DEVICE.type == "cuda"

                )

            ):

                pred_masks, pred_probs, pred_offsets = model(x)

                # Official ToothLDNet Hungarian matching loss.

                localization_loss = criterion(

                    labels,

                    pred_probs,

                    pred_masks

                )

                # Offset regression loss.

                offset_loss = torch.norm(

                    pred_offsets - gt_offsets,

                    dim=1

                ).mean()

                loss = (

                    localization_loss

                    + DELTA_OFFSET * offset_loss

                )

            if training:

                if scaler is not None and USE_AMP and DEVICE.type == "cuda":

                    scaler.scale(loss).backward()

                    scaler.unscale_(optimizer)

                    torch.nn.utils.clip_grad_norm_(

                        model.parameters(),

                        5.0

                    )

                    scaler.step(optimizer)

                    scaler.update()

                else:

                    loss.backward()

                    torch.nn.utils.clip_grad_norm_(

                        model.parameters(),

                        5.0

                    )

                    optimizer.step()

                if scheduler is not None:

                    scheduler.step()

        total_loss += loss.detach().item()

        total_offset_loss += offset_loss.detach().item()

        if step % 20 == 0 or step == len(loader):

            print(

                f"{step}/{len(loader)} "

                f"| Scan: {scan_id} "

                f"| Loss: {loss.item():.5f} "

                f"| Offset: {offset_loss.item():.5f}"

            )

        del (

            x,

            labels,

            gt_offsets,

            pred_masks,

            pred_probs,

            pred_offsets,

            loss

        )

    average_loss = total_loss / len(loader)

    average_offset_loss = (

        total_offset_loss / len(loader)

    )

    return average_loss, average_offset_loss

# ============================================================

# 11. MAIN TRAINING

# ============================================================

def main():

    set_seed(SEED)

    print("=" * 60)

    print("ToothLDNet Stage-1 Training")

    print("=" * 60)

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":

        print(

            "GPU:",

            torch.cuda.get_device_name(0)

        )

    if not TOOTHLDNET_ROOT.exists():

        raise FileNotFoundError(

            f"Official ToothLDNet folder not found:\n"

            f"{TOOTHLDNET_ROOT}\n"

            "Download the official repository and correct "

            "TOOTHLDNET_ROOT."

        )

    # Find scans with all required files.

    scan_ids = []

    for mesh_path in sorted(MESH_DIR.glob("*.vtp")):

        scan_id = mesh_path.stem

        mask_path = (

            MASK_DIR / scan_id / "binary_masks.npz"

        )

        offset_path = (

            OFFSET_DIR / scan_id / "offset_vectors.npz"

        )

        if mask_path.exists() and offset_path.exists():

            scan_ids.append(scan_id)

    if len(scan_ids) < 2:

        raise RuntimeError(

            f"Only {len(scan_ids)} usable scans found."

        )

    random.Random(SEED).shuffle(scan_ids)

    number_of_val = max(

        1,

        int(len(scan_ids) * VALIDATION_RATIO)

    )

    val_ids = scan_ids[:number_of_val]

    train_ids = scan_ids[number_of_val:]

    print("Total scans:", len(scan_ids))

    print("Training scans:", len(train_ids))

    print("Validation scans:", len(val_ids))

    with open(

        OUTPUT_DIR / "dataset_split.json",

        "w"

    ) as f:

        json.dump(

            {

                "train": train_ids,

                "validation": val_ids

            },

            f,

            indent=2

        )

    train_dataset = IOSDataset(train_ids)

    val_dataset = IOSDataset(val_ids)

    train_loader = DataLoader(

        train_dataset,

        batch_size=BATCH_SIZE,

        shuffle=True,

        num_workers=0,

        pin_memory=(DEVICE.type == "cuda"),

        collate_fn=collate_single

    )

    val_loader = DataLoader(

        val_dataset,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=0,

        pin_memory=(DEVICE.type == "cuda"),

        collate_fn=collate_single

    )

    args = build_model_args()

    model = TeethGNN(args).to(DEVICE)

    criterion = Criterion(args).to(DEVICE)

    optimizer = torch.optim.Adam(

        model.parameters(),

        lr=LR_MAX,

        weight_decay=WEIGHT_DECAY

    )

    scheduler = torch.optim.lr_scheduler.OneCycleLR(

        optimizer,

        max_lr=LR_MAX,

        epochs=EPOCHS,

        steps_per_epoch=len(train_loader),

        pct_start=0.1,

        div_factor=25,

        final_div_factor=1e4

    )

    scaler = torch.cuda.amp.GradScaler(

        enabled=(

            USE_AMP and DEVICE.type == "cuda"

        )

    )

    best_val_loss = float("inf")

    history = []

    # --------------------------------------------------------

    # EPOCH LOOP

    # --------------------------------------------------------

    for epoch in range(1, EPOCHS + 1):

        print("\n" + "=" * 60)

        print(f"EPOCH {epoch}/{EPOCHS}")

        print("=" * 60)

        train_loss, train_offset = run_epoch(

            model,

            criterion,

            train_loader,

            optimizer,

            scheduler,

            scaler

        )

        val_loss, val_offset = run_epoch(

            model,

            criterion,

            val_loader

        )

        current_lr = optimizer.param_groups[0]["lr"]

        print("\nEpoch results:")

        print(f"Train loss: {train_loss:.6f}")

        print(f"Validation loss: {val_loss:.6f}")

        print(f"Train offset loss: {train_offset:.6f}")

        print(f"Validation offset loss: {val_offset:.6f}")

        print(f"Learning rate: {current_lr:.8f}")

        record = {

            "epoch": epoch,

            "train_loss": train_loss,

            "validation_loss": val_loss,

            "train_offset_loss": train_offset,

            "validation_offset_loss": val_offset,

            "learning_rate": current_lr

        }

        history.append(record)

        checkpoint = {

            "epoch": epoch,

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict": optimizer.state_dict(),

            "validation_loss": val_loss,

            "config": vars(args),

            "train_ids": train_ids,

            "val_ids": val_ids

        }

        torch.save(

            checkpoint,

            LAST_MODEL

        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(

                checkpoint,

                BEST_MODEL

            )

            print("\nBest model saved.")

        with open(

            HISTORY_FILE,

            "w"

        ) as f:

            json.dump(

                history,

                f,

                indent=2

            )

    print("\nTraining completed.")

    print("Best validation loss:", best_val_loss)

    print("Best model:", BEST_MODEL)

    print("Last model:", LAST_MODEL)

if __name__ == "__main__":

    main()
