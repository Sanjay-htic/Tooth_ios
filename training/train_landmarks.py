"""ToothLDNet Stage 2: per-tooth landmark detection (TeethDETR).

Inputs per tooth (built by the preprocessing scripts):
    tooth_crops_paper/<scan>/tooth_<FDI>.vtp                 crop, ~10,000 faces
    tooth_geodesic_heatmaps_paper/<scan>/tooth_<FDI>_heatmaps.npz
    tooth_landmark_json/<scan>/<FDI>.json                    5 landmarks
    meshes/meshes/<scan>.vtp + tooth_offset_vectors/<scan>   full jaw (global branch)
Samples listed in configs/stage2_exclusions.json are skipped.

Heat-map loss: --heat-loss mse (paper, x30) or awing (Adaptive Wing), with an
optional weighted loss map (--weight-map). Everything else (matcher, focal
class loss, 0.1 x offset loss, model, optimiser, schedule) is unchanged.

Run folder: <data>/stage2_results/runs/<run-name>/ (TensorBoard events,
best/last checkpoints, history, split).  Original script: original/training/train_landmarks.py
"""
import os
import sys
import json
import time
import random
import argparse
from pathlib import Path
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from scipy.spatial import cKDTree
from vtk import vtkXMLPolyDataReader
from vtk.util.numpy_support import vtk_to_numpy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --------------------------------------------------
# PATHS
# --------------------------------------------------
# Repo (Tooth_ios) and workspace (the folder holding the repo, dataset/ and
# the official ToothLDNet/ clone). Override with TOOTHLD_DATA_ROOT / TOOTHLDNET_ROOT.
REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = REPO_ROOT.parent
ROOT = Path(os.environ.get(
    "TOOTHLD_DATA_ROOT", WORKSPACE / "dataset" / "dataset"
))
REPO = Path(os.environ.get("TOOTHLDNET_ROOT", WORKSPACE / "ToothLDNet"))
sys.path.insert(0, str(REPO / "TeethLand_train"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.teethdetr import TeethDETR
from data.common import calc_features
from utils.matcher import HungarianMatcher
from awing_loss import AdaptiveWingLoss, heatmap_weight_map

CROP_DIR = ROOT / "tooth_crops_paper"
HEAT_DIR = ROOT / "tooth_geodesic_heatmaps_paper"
ANNOT_DIR = ROOT / "tooth_landmark_json"
MESH_DIR = ROOT / "meshes" / "meshes"
OFFSET_DIR = ROOT / "tooth_offset_vectors"
SPLIT_DIR = ROOT / "splits" / "splits"
EXCLUSIONS_FILE = REPO_ROOT / "configs" / "stage2_exclusions.json"
OUTPUT_DIR = ROOT / "stage2_results"
RUNS_DIR = OUTPUT_DIR / "runs"

# --------------------------------------------------
# PAPER CONFIGURATION
# --------------------------------------------------
SEED = 0
NUM_POINTS = 10000
NUM_POINTS_SEG = 9998
QUERY_NUM = 50
NUM_CLU = 18
EPOCHS = 50
LR = 0.0001
WEIGHT_DECAY = 0.0001
OFFSET_WEIGHT = 0.1

LANDMARK_ORDER = ["Mesial", "Distal", "Cusp", "Facial", "Lingual"]
# Heat-map files use abbreviated names.
LANDMARK_NAME_MAP = {
    "m": "Mesial", "d": "Distal", "c": "Cusp", "f": "Facial", "l": "Lingual",
    "mesial": "Mesial", "distal": "Distal", "cusp": "Cusp",
    "facial": "Facial", "lingual": "Lingual",
}
CLASS_IDS = {name: i + 1 for i, name in enumerate(LANDMARK_ORDER)}   # 0 = background
LM_COLOURS = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    vertices = vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float32)
    polys = poly.GetPolys()
    offsets = vtk_to_numpy(polys.GetOffsetsArray())
    if not np.all(np.diff(offsets) == 3):
        raise ValueError(f"Non-triangular mesh: {path}")
    faces = vtk_to_numpy(polys.GetConnectivityArray()).reshape(-1, 3).astype(np.int64)
    return vertices, faces


def face_centres(vertices, faces):
    return vertices[faces].mean(axis=1)


def augment(vs, fs, rng):
    """Official TeethLand augmentation (utils/data_utils.py: augment)."""
    vs = vs.copy()
    if rng.random() > 0.5:      # jitter
        vs += np.clip(0.01 * rng.standard_normal(vs.shape), -0.05, 0.05).astype(np.float32)
    if rng.random() > 0.5:      # scale + translate
        vs = vs * rng.uniform(0.9, 1.1, 3).astype(np.float32) + rng.uniform(-0.2, 0.2, 3).astype(np.float32)
    fs = np.roll(fs, rng.integers(0, 3), axis=1)   # vertex order inside faces
    return vs.astype(np.float32), fs


# --------------------------------------------------
# DATASET
# --------------------------------------------------
class ToothStage2Dataset(Dataset):
    def __init__(self, scans, training, excluded_teeth=frozenset(), augmentation=False):
        self.training = training
        self.augmentation = augmentation and training
        self.records = []
        skipped = 0
        for scan in scans:
            full_mesh = MESH_DIR / f"{scan}.vtp"
            offset_file = OFFSET_DIR / scan / "offset_vectors.npz"
            if not full_mesh.exists() or not offset_file.exists():
                continue
            for crop in sorted((CROP_DIR / scan).glob("tooth_*.vtp")):
                tooth = crop.stem.replace("tooth_", "")
                if (scan, tooth) in excluded_teeth:
                    skipped += 1
                    continue
                heat = HEAT_DIR / scan / f"tooth_{tooth}_heatmaps.npz"
                ann = ANNOT_DIR / scan / f"{tooth}.json"
                if heat.exists() and ann.exists():
                    self.records.append({
                        "scan": scan, "tooth": tooth, "crop": crop, "heat": heat,
                        "ann": ann, "full_mesh": full_mesh, "offset": offset_file,
                    })
        print(f"Training mode: {training} | tooth samples: {len(self.records)} "
              f"| excluded teeth skipped: {skipped}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        rng = np.random.default_rng(None if self.training else idx)

        # ---------------- tooth patch ----------------
        vertices, faces = read_vtp(str(record["crop"]))
        vs_mean = vertices.mean(axis=0)
        vertices = vertices - vs_mean

        # ---------------- heat-maps ----------------
        with np.load(record["heat"], allow_pickle=True) as heat_data:
            heatmaps = heat_data["heatmaps"].astype(np.float32)
            raw_names = [str(x).strip().lower() for x in heat_data["landmark_names"]]
            geo_centres = heat_data["face_centres"].astype(np.float32)
        names = [LANDMARK_NAME_MAP[n] for n in raw_names]
        if sorted(names) != sorted(LANDMARK_ORDER):
            raise ValueError(f"Unexpected landmark names in {record['heat']}: {names}")

        # ---------------- landmarks ----------------
        with open(record["ann"]) as f:
            annotations = {item["class"]: item["coord"] for item in json.load(f)}
        if set(annotations) != set(LANDMARK_ORDER):
            raise ValueError(f"Invalid annotations in {record['ann']}")
        landmarks = np.array([annotations[n] for n in LANDMARK_ORDER], dtype=np.float32) - vs_mean

        # ------- match heat-map face order to crop faces -------
        centres = face_centres(vertices + vs_mean, faces)
        if len(centres) != len(geo_centres):
            raise ValueError(f"Face count mismatch: {record['crop']}")
        distances, indices = cKDTree(centres).query(geo_centres, k=1)
        if distances.max() > 1e-3:
            raise ValueError(f"Face-centre mismatch in {record['crop']}: {distances.max():.6f} mm")
        if len(np.unique(indices)) != len(indices):
            raise ValueError(f"Duplicate face mapping: {record['crop']}")
        ordered = np.zeros_like(heatmaps)
        ordered[indices] = heatmaps
        ordered = ordered[:, [names.index(n) for n in LANDMARK_ORDER]]

        # ---------------- local face sampling ----------------
        # Every face once (random order); crops have 9,993-10,000 faces, so
        # the few missing slots are filled with randomly repeated faces.
        n_faces = len(faces)
        ids = rng.permutation(n_faces)
        if n_faces >= NUM_POINTS:
            ids = ids[:NUM_POINTS]
        else:
            ids = np.concatenate([ids, rng.choice(n_faces, NUM_POINTS - n_faces)])
        if self.augmentation:
            vertices, faces = augment(vertices, faces, rng)
        sampled_faces = faces[ids]
        sampled_heatmaps = ordered[ids]
        features1 = calc_features(torch.from_numpy(vertices), torch.from_numpy(sampled_faces))

        # ---------------- full jaw (global branch) ----------------
        global_vertices, global_faces = read_vtp(str(record["full_mesh"]))
        with np.load(record["offset"], allow_pickle=True) as offsets_data:
            offsets_all = offsets_data["offsets"].astype(np.float32)
        if len(global_faces) != len(offsets_all):
            raise ValueError(f"Global mesh/offset mismatch: {record['scan']}")
        global_ids = rng.choice(len(global_faces), NUM_POINTS_SEG, replace=False)
        features2 = calc_features(torch.from_numpy(global_vertices),
                                  torch.from_numpy(global_faces[global_ids]))
        sampled_offsets = offsets_all[global_ids]

        labels = torch.tensor([CLASS_IDS[x] for x in LANDMARK_ORDER], dtype=torch.long)
        return (
            features1,                                                  # (15, 10000)
            features2,                                                  # (15, 9998)
            torch.tensor(sampled_heatmaps.T, dtype=torch.float32),      # (5, 10000)
            labels,                                                     # (5,)
            torch.tensor(sampled_offsets.T, dtype=torch.float32),       # (3, 9998)
            torch.tensor(vs_mean, dtype=torch.float32),                 # (3,)
            torch.tensor(landmarks, dtype=torch.float32),               # (5, 3), crop-centred
        )


# --------------------------------------------------
# LOSS: HUNGARIAN MATCHING + HEAT-MAP LOSS + FOCAL
# --------------------------------------------------
class FocalLoss(nn.Module):
    def __init__(self, num_classes=6, gamma=2):
        super().__init__()
        self.num_classes = num_classes
        self.gamma = gamma

    def forward(self, prediction, target):
        probability = torch.softmax(prediction, dim=1)
        one_hot = F.one_hot(target, num_classes=self.num_classes).float()
        pt = (probability * one_hot).sum(1)
        loss = -((1 - pt) ** self.gamma) * torch.log(pt.clamp(min=1e-8))
        return loss.mean()


class Stage2Criterion(nn.Module):
    def __init__(self, heat_loss="mse", heat_weight=30.0, awing=None,
                 weight_map=False, wm_weight=10.0, wm_threshold=0.1):
        super().__init__()
        self.matcher = HungarianMatcher(cost_prob=100, cost_heat=1)
        self.heat_loss_name = heat_loss
        self.heat_weight = heat_weight
        self.awing = AdaptiveWingLoss(**(awing or {})) if heat_loss == "awing" else None
        self.weight_map = weight_map
        self.wm_weight = wm_weight
        self.wm_threshold = wm_threshold
        self.class_loss = FocalLoss(num_classes=6)

    def heat_term(self, predicted, target):
        if self.heat_loss_name == "awing":
            loss = self.awing(predicted, target)
        else:
            loss = (predicted.float() - target.float()) ** 2
        if self.weight_map:
            loss = loss * heatmap_weight_map(target, self.wm_weight, self.wm_threshold)
        return loss.mean()

    def forward(self, probs, labels, heats, gt_heats):
        indices = self.matcher(probs, labels, heats, gt_heats)
        heat_total = probs.new_tensor(0.0)
        class_total = probs.new_tensor(0.0)
        for b, (src, tgt) in enumerate(indices):
            src, tgt = src.to(probs.device), tgt.to(probs.device)
            heat_total = heat_total + self.heat_term(heats[b, src], gt_heats[b, tgt])
            target_classes = torch.zeros(probs.shape[1], dtype=torch.long, device=probs.device)
            target_classes[src] = labels[b, tgt]
            class_total = class_total + self.class_loss(probs[b], target_classes)
        total = self.heat_weight * heat_total + class_total
        return total, heat_total, class_total, indices


# --------------------------------------------------
# METRICS (landmark error in mm, peak height)
# --------------------------------------------------
@torch.no_grad()
def landmark_metrics(probs, heats, gt_heats, features1, landmarks, indices):
    """Decoding: for each landmark class pick the query with the highest
    class probability, then the face with the highest heat value.
    Returns per-landmark (5,) arrays: error mm, peak of the matched query,
    and the 'oracle' error (argmax of the target heat-map on the sampled faces)."""
    p = torch.softmax(probs[0].float(), dim=-1)                 # (Q, 6)
    centres = features1[0, :3].float()                           # (3, N), crop-centred
    gt = landmarks[0].float()                                    # (5, 3)
    err = np.zeros(5)
    queries = []
    for c in range(5):
        q = int(p[:, c + 1].argmax())
        face = int(heats[0, q].argmax())
        err[c] = float(torch.linalg.norm(centres[:, face] - gt[c]))
        queries.append(q)
    src, tgt = indices[0]
    peak = np.zeros(5)
    peak[tgt.numpy()] = heats[0, src.to(heats.device)].float().max(dim=1).values.cpu().numpy()
    oracle_faces = gt_heats[0].argmax(dim=1)
    oracle = torch.linalg.norm(centres[:, oracle_faces].T - gt, dim=1).cpu().numpy()
    return err, peak, oracle, queries


def summarise(errors):
    errors = np.asarray(errors)          # (samples, 5)
    out = {"err_mm/mean": float(errors.mean()), "err_mm/median": float(np.median(errors)),
           "pck/1mm": float((errors <= 1.0).mean()), "pck/2mm": float((errors <= 2.0).mean())}
    for c, name in enumerate(LANDMARK_ORDER):
        out[f"err_mm/{name}"] = float(errors[:, c].mean())
    return out


# --------------------------------------------------
# TENSORBOARD VISUALS
# --------------------------------------------------
def draw_heatmaps(features1, gt_heat, heats, queries, landmarks, title):
    c = features1[0, :3].float().cpu().numpy().T                 # (N, 3)
    gt = gt_heat[0].float().cpu().numpy()                        # (5, N)
    pr = heats[0, queries].float().cpu().numpy()                 # (5, N)
    lm = landmarks[0].cpu().numpy()
    _, _, vt = np.linalg.svd(c - c.mean(0), full_matrices=False)
    views = [(vt[0], vt[1], "view A"), (vt[0], vt[2], "view B")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for col, (u, v, vname) in enumerate(views):
        x, y = c @ u, c @ v
        for row, (h, label) in enumerate(((gt, "target"), (pr, "prediction"))):
            ax = axes[row, col]
            peak = np.clip(h.max(0), 0, 1)
            colours = np.array([matplotlib.colors.to_rgb(k) for k in LM_COLOURS])[h.argmax(0)]
            rgb = 0.88 * (1 - peak[:, None]) + colours * peak[:, None]
            order = np.argsort(peak)
            ax.scatter(x[order], y[order], c=rgb[order], s=2, linewidths=0)
            for k in range(5):
                ax.scatter(lm[k] @ u, lm[k] @ v, marker="x", s=60, c=LM_COLOURS[k], linewidths=2)
                if label == "prediction":
                    f = h[k].argmax()
                    ax.scatter(x[f], y[f], marker="o", s=45, facecolors="none", edgecolors=LM_COLOURS[k], linewidths=1.8)
            ax.set_title(f"{label} ({vname})  peaks: " + " ".join(f"{m:.2f}" for m in h.max(1)), fontsize=8)
            ax.set_aspect("equal")
            ax.axis("off")
    handles = [plt.Line2D([], [], marker="s", ls="", color=LM_COLOURS[k], label=n) for k, n in enumerate(LANDMARK_ORDER)]
    handles += [plt.Line2D([], [], marker="x", ls="", color="k", label="true landmark"),
                plt.Line2D([], [], marker="o", ls="", markerfacecolor="none", color="k", label="predicted")]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    return fig


@torch.no_grad()
def log_visuals(model, criterion, dataset, sample_ids, writer, epoch, tag):
    model.eval()
    for i in sample_ids:
        batch = [t.unsqueeze(0) for t in dataset[i]]
        features1, features2, gt_heat, labels, gt_offsets, vs_mean, landmarks = [t.to(DEVICE) for t in batch]
        probs, heats, _ = model(features1, features2, vs_mean)
        _, _, _, indices = criterion(probs, labels, heats, gt_heat)
        err, peak, _, queries = landmark_metrics(probs, heats, gt_heat, features1, landmarks, indices)
        record = dataset.records[i]
        title = (f"{record['scan']} tooth {record['tooth']} | error mm: "
                 + ", ".join(f"{n[0]} {e:.2f}" for n, e in zip(LANDMARK_ORDER, err)))
        fig = draw_heatmaps(features1, gt_heat, heats, queries, landmarks, title)
        writer.add_figure(f"heatmaps_{tag}/{record['scan']}_t{record['tooth']}", fig, epoch)
        plt.close(fig)


# --------------------------------------------------
# TRAIN / VALIDATION EPOCH
# --------------------------------------------------
def run_epoch(model, criterion, loader, optimizer=None, scheduler=None, writer=None, epoch=1,
              log_every=50, amp=False, scaler=None):
    training = optimizer is not None
    model.train(training)
    sums = {"loss": 0.0, "heat_loss": 0.0, "class_loss": 0.0, "offset_loss": 0.0}
    errors, peaks, oracles = [], [], []
    steps = len(loader)
    start = time.time()
    for step, batch in enumerate(loader, 1):
        features1, features2, gt_heat, labels, gt_offsets, vs_mean, landmarks = [t.to(DEVICE, non_blocking=True) for t in batch]
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            # Mixed precision only for the network; all losses in float32.
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=amp and DEVICE.type == "cuda"):
                probs, heats, offsets = model(features1, features2, vs_mean)
            probs, heats, offsets = probs.float(), heats.float(), offsets.float()
            loss_detr, heat_loss, class_loss, indices = criterion(probs, labels, heats, gt_heat)
            loss_offset = torch.norm(offsets - gt_offsets, dim=1).mean()
            loss = loss_detr + OFFSET_WEIGHT * loss_offset
            if training:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                scheduler.step()
        err, peak, oracle, _ = landmark_metrics(probs, heats, gt_heat, features1, landmarks, indices)
        errors.append(err); peaks.append(peak); oracles.append(oracle)
        values = {"loss": loss.item(), "heat_loss": heat_loss.item(),
                  "class_loss": class_loss.item(), "offset_loss": loss_offset.item()}
        for k, v in values.items():
            sums[k] += v
        if training and writer is not None:
            g = (epoch - 1) * steps + step
            writer.add_scalar("step/train_loss", values["loss"], g)
            writer.add_scalar("step/train_heat_loss", values["heat_loss"], g)
            writer.add_scalar("step/lr", optimizer.param_groups[0]["lr"], g)
        if step % log_every == 0 or step == steps:
            recent = np.mean(errors[-log_every:])
            print(f"{'train' if training else 'val'} {step}/{steps} | loss {values['loss']:.4f} "
                  f"| heat {values['heat_loss']:.5f} | err(last {min(log_every, step)}) {recent:.2f} mm "
                  f"| {time.time() - start:.0f}s", flush=True)
    stats = {k: v / steps for k, v in sums.items()}
    stats.update(summarise(errors))
    peaks = np.asarray(peaks)
    stats["peak/mean"] = float(peaks.mean())
    for c, name in enumerate(LANDMARK_ORDER):
        stats[f"peak/{name}"] = float(peaks[:, c].mean())
    stats["oracle_err_mm/mean"] = float(np.mean(oracles))
    stats["epoch_time_s"] = time.time() - start
    return stats


# --------------------------------------------------
# MAIN
# --------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="ToothLDNet Stage-2 landmark training (TeethDETR)")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--batch-size", type=int, default=1,
                   help="official = 1; the model's DBSCAN cluster step only supports batch size 1")
    p.add_argument("--split", choices=["official", "random"], default="official")
    p.add_argument("--max-train-scans", type=int, default=0, help="limit training scans (0 = all), for quick tests")
    p.add_argument("--max-val-scans", type=int, default=0, help="limit validation scans (0 = all)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--augment", action="store_true", help="official jitter/scale/translate augmentation on the crop")
    p.add_argument("--amp", action="store_true", help="mixed precision for the network (~25%% faster); losses stay float32")
    p.add_argument("--val-every", type=int, default=1, help="run validation every N epochs (and on the last)")
    # heat-map loss
    p.add_argument("--heat-loss", choices=["mse", "awing"], default="mse")
    p.add_argument("--heat-loss-weight", type=float, default=None,
                   help="weight of the heat-map term (default 30 for mse, 1 for awing)")
    p.add_argument("--awing-alpha", type=float, default=2.1)
    p.add_argument("--awing-omega", type=float, default=14.0)
    p.add_argument("--awing-epsilon", type=float, default=1.0)
    p.add_argument("--awing-theta", type=float, default=0.5)
    p.add_argument("--weight-map", action="store_true", help="weighted loss map W*M+1 on faces near landmarks")
    p.add_argument("--wm-weight", type=float, default=10.0, help="W in W*M+1")
    p.add_argument("--wm-threshold", type=float, default=0.1, help="M = target heat >= threshold (0.1 ~ 1.6 mm)")
    # logging
    p.add_argument("--num-vis", type=int, default=4, help="fixed validation teeth shown as heat-map images")
    p.add_argument("--vis-every", type=int, default=1)
    p.add_argument("--run-name", default=None)
    p.add_argument("--no-exclusions", action="store_true", help="ignore stage2_exclusions.json")
    return p.parse_args()


def read_split(name):
    with open(SPLIT_DIR / f"{name}.txt") as f:
        return [line.strip() for line in f if line.strip()]


def main():
    cli = parse_args()
    set_seed(SEED)
    heat_weight = cli.heat_loss_weight if cli.heat_loss_weight is not None else (30.0 if cli.heat_loss == "mse" else 1.0)
    run_name = cli.run_name or time.strftime(f"stage2_{cli.heat_loss}{'_wm' if cli.weight_map else ''}_%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print("ToothLDNet Stage-2 Training | device:", DEVICE,
          "| GPU:", torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "-")
    print(f"Heat-map loss: {cli.heat_loss} x {heat_weight}" + (f" + weight map (W={cli.wm_weight}, H>={cli.wm_threshold})" if cli.weight_map else ""))
    print("Run folder:", run_dir)
    print("=" * 60)

    # ---------------- exclusions + split ----------------
    excluded_scans, excluded_teeth = set(), set()
    if not cli.no_exclusions and EXCLUSIONS_FILE.exists():
        ex = json.load(open(EXCLUSIONS_FILE))
        excluded_scans = set(ex["excluded_scans"])
        excluded_teeth = {(t["scan_id"], t["tooth"]) for t in ex["excluded_teeth"]}
        print(f"Exclusions: {len(excluded_scans)} scans, {len(excluded_teeth)} single teeth")
    available = {p.name for p in CROP_DIR.iterdir() if p.is_dir()}
    if cli.split == "official":
        train_scans, val_scans = read_split("train"), read_split("val")
    else:
        scans = sorted(available)
        random.Random(SEED).shuffle(scans)
        cut = int(0.9 * len(scans))
        train_scans, val_scans = scans[:cut], scans[cut:]
    train_scans = [s for s in train_scans if s in available and s not in excluded_scans]
    val_scans = [s for s in val_scans if s in available and s not in excluded_scans]
    if cli.max_train_scans:
        train_scans = train_scans[:cli.max_train_scans]
    if cli.max_val_scans:
        val_scans = val_scans[:cli.max_val_scans]
    print("Training scans:", len(train_scans), "| validation scans:", len(val_scans))
    json.dump({"split": cli.split, "train": train_scans, "validation": val_scans},
              open(run_dir / "dataset_split.json", "w"), indent=2)

    train_dataset = ToothStage2Dataset(train_scans, True, excluded_teeth, cli.augment)
    val_dataset = ToothStage2Dataset(val_scans, False, excluded_teeth)
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise RuntimeError("Training or validation dataset is empty. Run the Stage 2 preprocessing first.")
    loader_kwargs = dict(num_workers=cli.workers, persistent_workers=cli.workers > 0,
                         pin_memory=DEVICE.type == "cuda")
    train_loader = DataLoader(train_dataset, batch_size=cli.batch_size, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, **loader_kwargs)

    # ---------------- model ----------------
    args = SimpleNamespace(
        k=20, k_gnn=16, input_channels=15, query_num=QUERY_NUM, num_clu=NUM_CLU,
        n_edgeconvs_backbone=5, emb_dims=1024, global_pool_backbone="avg",
        norm="instance", dynamic=False, dropout=0.0, num_points=NUM_POINTS,
    )
    model = TeethDETR(args)
    model.prob_out[-1] = nn.Conv1d(64, 6, kernel_size=1)     # 5 landmarks + background
    model = model.to(DEVICE)

    criterion = Stage2Criterion(
        heat_loss=cli.heat_loss, heat_weight=heat_weight,
        awing=dict(alpha=cli.awing_alpha, omega=cli.awing_omega, epsilon=cli.awing_epsilon, theta=cli.awing_theta),
        weight_map=cli.weight_map, wm_weight=cli.wm_weight, wm_threshold=cli.wm_threshold,
    ).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=cli.lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cli.lr, epochs=cli.epochs, steps_per_epoch=len(train_loader),
        pct_start=0.1, div_factor=25, final_div_factor=10000,
    )

    # ---------------- TensorBoard ----------------
    writer = SummaryWriter(log_dir=str(run_dir))
    config = {**vars(cli), "heat_loss_weight_used": heat_weight, "model": vars(args),
              "train_teeth": len(train_dataset), "val_teeth": len(val_dataset)}
    writer.add_text("config", "```\n" + json.dumps(config, indent=2) + "\n```", 0)
    vis_ids = sorted(set(np.linspace(0, len(val_dataset) - 1, max(1, cli.num_vis)).astype(int).tolist()))

    scaler = torch.amp.GradScaler("cuda", enabled=cli.amp and DEVICE.type == "cuda")
    best_err = float("inf")
    history = []
    for epoch in range(1, cli.epochs + 1):
        print(f"\n{'=' * 60}\nEPOCH {epoch}/{cli.epochs}\n{'=' * 60}")
        train_stats = run_epoch(model, criterion, train_loader, optimizer, scheduler, writer, epoch,
                                amp=cli.amp, scaler=scaler)
        for key in train_stats:
            writer.add_scalar(f"{key}/train", train_stats[key], epoch)
        writer.add_scalar("lr/epoch_end", optimizer.param_groups[0]["lr"], epoch)
        if epoch % cli.val_every != 0 and epoch != cli.epochs:
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "landmark_order": LANDMARK_ORDER, "config": config}, run_dir / "last_stage2.pth")
            history.append({"epoch": epoch, **{f"train_{k}": v for k, v in train_stats.items()}})
            json.dump(history, open(run_dir / "training_history.json", "w"), indent=2)
            writer.flush()
            continue
        with torch.no_grad():
            val_stats = run_epoch(model, criterion, val_loader, amp=cli.amp)
        for key in val_stats:
            writer.add_scalar(f"{key}/val", val_stats[key], epoch)
        if epoch == 1 or epoch % cli.vis_every == 0 or epoch == cli.epochs:
            log_visuals(model, criterion, val_dataset, vis_ids, writer, epoch, "val")

        print("\nEpoch results (train | val):")
        for key in ["loss", "heat_loss", "class_loss", "offset_loss", "err_mm/mean", "err_mm/median",
                    "pck/1mm", "pck/2mm", "peak/mean", "oracle_err_mm/mean", "epoch_time_s"]:
            print(f"  {key:20s} {train_stats[key]:10.4f} | {val_stats[key]:10.4f}")
        print("  val error per landmark (mm): " + ", ".join(f"{n} {val_stats['err_mm/' + n]:.2f}" for n in LANDMARK_ORDER))

        history.append({"epoch": epoch, **{f"train_{k}": v for k, v in train_stats.items()},
                        **{f"val_{k}": v for k, v in val_stats.items()}})
        checkpoint = {
            "epoch": epoch, "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_stats["loss"], "val_metrics": val_stats,
            "landmark_order": LANDMARK_ORDER, "config": config,
        }
        torch.save(checkpoint, run_dir / "last_stage2.pth")
        # Best = lowest mean landmark error (mm): comparable across heat-map losses.
        if val_stats["err_mm/mean"] < best_err:
            best_err = val_stats["err_mm/mean"]
            torch.save(checkpoint, run_dir / "best_stage2.pth")
            print(f"Best model saved (val mean error {best_err:.3f} mm).")
        writer.add_scalar("err_mm/best_val", best_err, epoch)
        writer.flush()
        json.dump(history, open(run_dir / "training_history.json", "w"), indent=2)

    writer.close()
    print("\nSTAGE 2 TRAINING COMPLETE")
    print(f"Best validation mean landmark error: {best_err:.3f} mm")
    print("Best checkpoint:", run_dir / "best_stage2.pth")


if __name__ == "__main__":
    main()
