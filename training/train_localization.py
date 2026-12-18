import os

import sys

import json

import random

from pathlib import Path

from types import SimpleNamespace

import argparse

import time

import numpy as np

import vtk

from vtk.util.numpy_support import vtk_to_numpy

import torch

from torch.utils.data import Dataset, DataLoader

from torch.utils.tensorboard import SummaryWriter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# ============================================================

# 1. PATHS

# ============================================================

# Workspace = folder holding this repo, dataset/ and the official ToothLDNet/ clone;

# override with TOOTHLD_DATA_ROOT / TOOTHLDNET_ROOT.

PROJECT_ROOT = Path(__file__).resolve().parents[2]   # workspace

DATA_ROOT = Path(os.environ.get(

    "TOOTHLD_DATA_ROOT", PROJECT_ROOT / "dataset" / "dataset"

))

MESH_DIR = DATA_ROOT / "meshes" / "meshes"

MASK_DIR = DATA_ROOT / "tooth_ROI_masks"

OFFSET_DIR = DATA_ROOT / "tooth_offset_vectors"

OUTPUT_DIR = DATA_ROOT / "ToothLDNet_training_data"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Official IOSLandmarks-1k split files (train.txt / val.txt / test.txt).

SPLIT_DIR = DATA_ROOT / "splits" / "splits"

# One sub-folder per run: TensorBoard events + checkpoints + history.

RUNS_DIR = OUTPUT_DIR / "runs"

# Download the official repository and point this to its

# Tooth_location__train folder.

TOOTHLDNET_ROOT = Path(os.environ.get("TOOTHLDNET_ROOT", PROJECT_ROOT / "ToothLDNet")) / "Tooth_location__train"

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

# Checkpoints, history and TensorBoard events are written to

# RUNS_DIR / <run name> (see main()).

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

# 8b. METRICS AND TENSORBOARD VISUALS

# ============================================================

TAB20 = plt.get_cmap("tab20")

@torch.no_grad()

def batch_metrics(criterion, labels, pred_probs, pred_masks):

    """Matched-tooth IoU and tooth-count error for one scan (batch size 1)."""

    labels = labels.float()

    pred_probs = pred_probs.float()

    pred_masks = pred_masks.float()

    q_idx, t_idx = criterion.matcher(pred_probs, pred_masks, labels)[0]

    number_of_teeth = labels.shape[1]

    gt_fg = labels[0].view(number_of_teeth, 2, -1)[:, 1] > 0.5

    pred_fg = pred_masks[0].view(pred_masks.shape[1], 2, -1).argmax(dim=1) == 1

    ious = []

    for q, t in zip(q_idx.tolist(), t_idx.tolist()):

        inter = (pred_fg[q] & gt_fg[t]).sum().item()

        union = (pred_fg[q] | gt_fg[t]).sum().item()

        ious.append(inter / union if union else 0.0)

    probs = torch.softmax(pred_probs[0], dim=-1)[:, 1]

    n_pred = int((probs > 0.5).sum().item())

    metrics = {

        "matched_iou": float(np.mean(ious)) if ious else 0.0,

        "count_abs_err": float(abs(n_pred - number_of_teeth)),

        "count_exact": float(n_pred == number_of_teeth),

    }

    return metrics, (q_idx.cpu(), t_idx.cpu())

def _colours(ids):

    """id >= 0 -> tooth colour, -1 -> gum (light grey), -2 -> unmatched query (black)."""

    out = np.empty((len(ids), 4))

    out[:] = (0.85, 0.85, 0.85, 1.0)

    tooth = ids >= 0

    out[tooth] = TAB20(ids[tooth] % 20)

    out[ids == -2] = (0.0, 0.0, 0.0, 1.0)

    return out

def draw_prediction(x, labels, pred_masks, pred_probs, pred_offsets,

                    match, scan_id, metrics):

    centres = x[0, :3].float().cpu().numpy().T

    number_of_teeth = labels.shape[1]

    gt = labels[0].float().view(number_of_teeth, 2, -1)[:, 1].cpu().numpy()

    gt_id = np.where(gt.sum(0) > 0, gt.argmax(0), -1)

    # Predicted instance per face: best kept query (prob > 0.5) whose

    # foreground probability is > 0.5; colour = matched GT tooth.

    q_num = pred_masks.shape[1]

    probs = torch.softmax(pred_probs[0].float(), dim=-1)[:, 1]

    keep = torch.nonzero(probs > 0.5).flatten()

    fg = torch.softmax(pred_masks[0].float().view(q_num, 2, -1), dim=1)[:, 1]

    face_q = torch.full((fg.shape[1],), -1, dtype=torch.long, device=fg.device)

    if len(keep):

        best_val, best_q = fg[keep].max(dim=0)

        on = best_val > 0.5

        face_q[on] = keep[best_q[on]]

    face_q = face_q.cpu().numpy()

    q_to_t = np.full(q_num, -2)

    q_to_t[match[0].numpy()] = match[1].numpy()

    pred_id = np.where(face_q >= 0, q_to_t[np.maximum(face_q, 0)], -1)

    shifted = centres + pred_offsets[0].float().cpu().numpy().T

    # Project on the two main axes of the arch (occlusal view).

    mean = centres.mean(0)

    _, _, vt = np.linalg.svd(centres - mean, full_matrices=False)

    p2 = lambda pts: (pts - mean) @ vt[:2].T

    c2, s2 = p2(centres), p2(shifted)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))

    panels = [

        (c2, gt_id, f"Ground truth ({number_of_teeth} teeth, box masks)"),

        (c2, pred_id, f"Prediction ({len(keep)} queries with p > 0.5; black = unmatched)"),

        (s2, gt_id, "Face centre + predicted offset (GT colours)"),

    ]

    for ax, (pts, ids, title) in zip(axes, panels):

        order = np.argsort(ids >= 0)          # draw gum first

        ax.scatter(pts[order, 0], pts[order, 1], c=_colours(ids[order]), s=1.5, linewidths=0)

        ax.set_title(title, fontsize=10)

        ax.set_aspect("equal")

        ax.axis("off")

    fig.suptitle(

        f"{scan_id} | matched IoU {metrics['matched_iou']:.3f} | "

        f"count error {metrics['count_abs_err']:.0f}",

        fontsize=11,

    )

    fig.tight_layout()

    return fig

@torch.no_grad()

def log_visuals(model, criterion, dataset, indices, writer, epoch, tag):

    model.eval()

    for i in indices:

        x, labels, gt_offsets, scan_id = collate_single([dataset[i]])

        x = x.to(DEVICE)

        labels = labels.to(DEVICE)

        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16,

                            enabled=(USE_AMP and DEVICE.type == "cuda")):

            pred_masks, pred_probs, pred_offsets = model(x)

        metrics, match = batch_metrics(criterion, labels, pred_probs, pred_masks)

        fig = draw_prediction(x, labels, pred_masks, pred_probs, pred_offsets,

                              match, scan_id, metrics)

        writer.add_figure(f"pred_{tag}/{scan_id}", fig, epoch)

        plt.close(fig)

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

    scaler=None,

    writer=None,

    epoch=1

):

    training = optimizer is not None

    model.train(training)

    sums = {"loss": 0.0, "localization_loss": 0.0, "offset_loss": 0.0,

            "matched_iou": 0.0, "count_abs_err": 0.0, "count_exact": 0.0}

    steps = len(loader)

    start = time.time()

    for step, batch in enumerate(loader, 1):

        x, labels, gt_offsets, scan_id = batch

        x = x.to(DEVICE, non_blocking=True)

        labels = labels.to(DEVICE, non_blocking=True)

        gt_offsets = gt_offsets.to(DEVICE, non_blocking=True)

        if training:

            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            with torch.autocast(

                device_type=DEVICE.type,

                dtype=torch.float16,

                enabled=(USE_AMP and DEVICE.type == "cuda")

            ):

                pred_masks, pred_probs, pred_offsets = model(x)

                # Official ToothLDNet Hungarian matching loss.

                localization_loss = criterion(labels, pred_probs, pred_masks)

                # Offset regression loss.

                offset_loss = torch.norm(pred_offsets - gt_offsets, dim=1).mean()

                loss = localization_loss + DELTA_OFFSET * offset_loss

            if training:

                if scaler is not None and USE_AMP and DEVICE.type == "cuda":

                    scaler.scale(loss).backward()

                    scaler.unscale_(optimizer)

                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)

                    scaler.step(optimizer)

                    scaler.update()

                else:

                    loss.backward()

                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)

                    optimizer.step()

                if scheduler is not None:

                    scheduler.step()

        metrics, _ = batch_metrics(criterion, labels, pred_probs, pred_masks)

        values = {

            "loss": loss.detach().item(),

            "localization_loss": localization_loss.detach().item(),

            "offset_loss": offset_loss.detach().item(),

            **metrics,

        }

        for key, value in values.items():

            sums[key] += value

        if training and writer is not None:

            global_step = (epoch - 1) * steps + step

            writer.add_scalar("step/train_loss", values["loss"], global_step)

            writer.add_scalar("step/train_localization_loss", values["localization_loss"], global_step)

            writer.add_scalar("step/train_offset_loss", values["offset_loss"], global_step)

            writer.add_scalar("step/lr", optimizer.param_groups[0]["lr"], global_step)

        if step % 20 == 0 or step == steps:

            print(

                f"{'train' if training else 'val'} {step}/{steps} "

                f"| Scan: {scan_id} "

                f"| Loss: {values['loss']:.5f} "

                f"| Offset: {values['offset_loss']:.5f} "

                f"| IoU: {values['matched_iou']:.3f} "

                f"| {time.time() - start:.0f}s"

            )

        del x, labels, gt_offsets, pred_masks, pred_probs, pred_offsets, loss

    averages = {key: value / steps for key, value in sums.items()}

    averages["epoch_time_s"] = time.time() - start

    return averages

# ============================================================

# 11. MAIN TRAINING

# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(description="ToothLDNet Stage-1 (TeethGNN) localization training")

    parser.add_argument("--epochs", type=int, default=EPOCHS)

    parser.add_argument("--split", choices=["official", "random"], default="official",

                        help="official = splits/train.txt + val.txt; random = old 90/10 shuffle")

    parser.add_argument("--max-train", type=int, default=0, help="use only the first N training scans (0 = all)")

    parser.add_argument("--max-val", type=int, default=0, help="use only the first N validation scans (0 = all)")

    parser.add_argument("--workers", type=int, default=2, help="DataLoader worker processes")

    parser.add_argument("--vis-every", type=int, default=1, help="log prediction images every N epochs")

    parser.add_argument("--num-vis", type=int, default=3, help="number of fixed validation scans to visualise")

    parser.add_argument("--run-name", default=None, help="sub-folder of ToothLDNet_training_data/runs")

    parser.add_argument("--no-amp", action="store_true", help="disable mixed precision")

    return parser.parse_args()

def read_split(name):

    with open(SPLIT_DIR / f"{name}.txt") as f:

        return [line.strip() for line in f if line.strip()]

def is_usable(scan_id):

    return (

        (MESH_DIR / f"{scan_id}.vtp").exists()

        and (MASK_DIR / scan_id / "binary_masks.npz").exists()

        and (OFFSET_DIR / scan_id / "offset_vectors.npz").exists()

    )

def main():

    global EPOCHS, USE_AMP

    cli = parse_args()

    EPOCHS = cli.epochs

    USE_AMP = USE_AMP and not cli.no_amp

    set_seed(SEED)

    print("=" * 60)

    print("ToothLDNet Stage-1 Training")

    print("=" * 60)

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":

        print("GPU:", torch.cuda.get_device_name(0))

    if not TOOTHLDNET_ROOT.exists():

        raise FileNotFoundError(

            f"Official ToothLDNet folder not found:\n{TOOTHLDNET_ROOT}"

        )

    run_name = cli.run_name or time.strftime("stage1_%Y%m%d_%H%M%S")

    run_dir = RUNS_DIR / run_name

    run_dir.mkdir(parents=True, exist_ok=True)

    best_model = run_dir / "best_teethgnn_localization.pth"

    last_model = run_dir / "last_teethgnn_localization.pth"

    history_file = run_dir / "training_history.json"

    # ---- scan lists ----

    if cli.split == "official":

        train_ids = read_split("train")

        val_ids = read_split("val")

        missing = [s for s in train_ids + val_ids if not is_usable(s)]

        if missing:

            print(f"WARNING: {len(missing)} split scans lack mesh/mask/offset files and are skipped, e.g. {missing[:3]}")

        train_ids = [s for s in train_ids if is_usable(s)]

        val_ids = [s for s in val_ids if is_usable(s)]

    else:

        scan_ids = [p.stem for p in sorted(MESH_DIR.glob("*.vtp")) if is_usable(p.stem)]

        random.Random(SEED).shuffle(scan_ids)

        number_of_val = max(1, int(len(scan_ids) * VALIDATION_RATIO))

        val_ids = scan_ids[:number_of_val]

        train_ids = scan_ids[number_of_val:]

    if cli.max_train:

        train_ids = train_ids[:cli.max_train]

    if cli.max_val:

        val_ids = val_ids[:cli.max_val]

    if len(train_ids) < 1 or len(val_ids) < 1:

        raise RuntimeError("No usable scans found. Run the preprocessing scripts first.")

    print("Split:", cli.split)

    print("Training scans:", len(train_ids))

    print("Validation scans:", len(val_ids))

    print("Run folder:", run_dir)

    with open(run_dir / "dataset_split.json", "w") as f:

        json.dump({"split": cli.split, "train": train_ids, "validation": val_ids}, f, indent=2)

    train_dataset = IOSDataset(train_ids)

    val_dataset = IOSDataset(val_ids)

    loader_kwargs = dict(

        batch_size=BATCH_SIZE,

        num_workers=cli.workers,

        persistent_workers=cli.workers > 0,

        pin_memory=(DEVICE.type == "cuda"),

        collate_fn=collate_single,

    )

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)

    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)

    args = build_model_args()

    model = TeethGNN(args).to(DEVICE)

    criterion = Criterion(args).to(DEVICE)

    # Official FocalLoss keeps alpha as a plain CPU tensor (not a buffer), so

    # .to(DEVICE) does not move it; newer PyTorch then fails on CUDA indexing.

    criterion.loss_c.alpha = criterion.loss_c.alpha.to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR_MAX, weight_decay=WEIGHT_DECAY)

    scheduler = torch.optim.lr_scheduler.OneCycleLR(

        optimizer,

        max_lr=LR_MAX,

        epochs=EPOCHS,

        steps_per_epoch=len(train_loader),

        pct_start=0.1,

        div_factor=25,

        final_div_factor=1e4

    )

    scaler = torch.amp.GradScaler("cuda", enabled=(USE_AMP and DEVICE.type == "cuda"))

    # ---- TensorBoard ----

    writer = SummaryWriter(log_dir=str(run_dir))

    config_text = json.dumps({**vars(args), "split": cli.split, "train_scans": len(train_ids),

                              "val_scans": len(val_ids), "batch_size": BATCH_SIZE,

                              "amp": USE_AMP, "seed": SEED}, indent=2)

    writer.add_text("config", "```\n" + config_text + "\n```", 0)

    vis_val = sorted(set(np.linspace(0, len(val_ids) - 1, max(1, cli.num_vis)).astype(int).tolist()))

    vis_train = [0]

    best_val_loss = float("inf")

    history = []

    # --------------------------------------------------------

    # EPOCH LOOP

    # --------------------------------------------------------

    for epoch in range(1, EPOCHS + 1):

        print("\n" + "=" * 60)

        print(f"EPOCH {epoch}/{EPOCHS}")

        print("=" * 60)

        train_stats = run_epoch(model, criterion, train_loader, optimizer, scheduler, scaler, writer, epoch)

        val_stats = run_epoch(model, criterion, val_loader)

        current_lr = optimizer.param_groups[0]["lr"]

        for key in train_stats:

            writer.add_scalar(f"{key}/train", train_stats[key], epoch)

            writer.add_scalar(f"{key}/val", val_stats[key], epoch)

        writer.add_scalar("lr/epoch_end", current_lr, epoch)

        if epoch == 1 or epoch % cli.vis_every == 0 or epoch == EPOCHS:

            log_visuals(model, criterion, val_dataset, vis_val, writer, epoch, "val")

            log_visuals(model, criterion, train_dataset, vis_train, writer, epoch, "train")

        print("\nEpoch results:")

        for key in train_stats:

            print(f"  {key:20s} train {train_stats[key]:.5f} | val {val_stats[key]:.5f}")

        print(f"  learning rate        {current_lr:.8f}")

        record = {"epoch": epoch, "learning_rate": current_lr,

                  **{f"train_{k}": v for k, v in train_stats.items()},

                  **{f"validation_{k}": v for k, v in val_stats.items()}}

        history.append(record)

        checkpoint = {

            "epoch": epoch,

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict": optimizer.state_dict(),

            "validation_loss": val_stats["loss"],

            "validation_metrics": val_stats,

            "config": vars(args),

            "split": cli.split,

            "train_ids": train_ids,

            "val_ids": val_ids

        }

        torch.save(checkpoint, last_model)

        if val_stats["loss"] < best_val_loss:

            best_val_loss = val_stats["loss"]

            torch.save(checkpoint, best_model)

            print("\nBest model saved.")

        writer.add_scalar("loss/best_val", best_val_loss, epoch)

        writer.flush()

        with open(history_file, "w") as f:

            json.dump(history, f, indent=2)

    writer.close()

    print("\nTraining completed.")

    print("Best validation loss:", best_val_loss)

    print("Best model:", best_model)

    print("Last model:", last_model)

if __name__ == "__main__":

    main()

