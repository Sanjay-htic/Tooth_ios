"""Proposed Stage 2 training: learned tooth context instead of DBSCAN.

Experiments (each adds to the previous one; same data protocol as the baseline):
  E1  tooth queries + soft masks + soft pick replace DBSCAN + nearest cluster
      (official 50 query heads + Hungarian matching kept)
  E2  + arch direction (jaw centre -> tooth centre) in the context
  E3  + 5 fixed heat-maps (no matching) + integral read-out + loss in mm
  E4  + left-right mirroring + mild rotation / scale / shift augmentation

One training step = one jaw + up to --teeth-per-jaw of its teeth: the jaw is
encoded once and shared. Every tooth is still seen once per epoch.

Losses: heat-map (MSE x30; matched with Hungarian + focal class loss for E1/E2)
        + 0.1 x jaw offset + tooth-mask BCE + Dice + presence BCE
        + pick cross-entropy (+ mm loss for E3/E4 after --mm-loss-start epochs)

Example (300-scan protocol, as the baseline s2_mse_300):
  python train_context.py --exp E1 --amp --max-train-scans 300 --epochs 25 --val-every 2 --run-name ctx_E1_300
"""
import json
import math
import time
import random
import argparse
from functools import lru_cache
from types import SimpleNamespace
import open3d 
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.utils.tensorboard import SummaryWriter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from vtk import vtkXMLPolyDataReader
from vtk.util.numpy_support import vtk_to_numpy
import matplotlib.pyplot as plt

import train_landmarks as tl
from train_landmarks import calc_features
from context_model import TeethDETRContext, integral_decode, argmax_decode, N_POSITIONS
from tooth_query_decoder import tooth_mask_loss

LM = tl.LANDMARK_ORDER
DEVICE = tl.DEVICE
UPPER_FDI = [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28]
LOWER_FDI = [38, 37, 36, 35, 34, 33, 32, 31, 41, 42, 43, 44, 45, 46, 47, 48]
# jaw mesh Label value = position + 1 (0 = gum); mirroring maps position k -> 15 - k
EXPERIMENTS = {
    "E1": dict(arch_dir=False, fixed_heads=False, mirror=False, geo_aug=False),
    "E2": dict(arch_dir=True, fixed_heads=False, mirror=False, geo_aug=False),
    "E3": dict(arch_dir=True, fixed_heads=True, mirror=False, geo_aug=False),
    "E4": dict(arch_dir=True, fixed_heads=True, mirror=True, geo_aug=True),
}


def tooth_position(scan, fdi):
    return (UPPER_FDI if scan.endswith("_upper") else LOWER_FDI).index(int(fdi))


@lru_cache(maxsize=4)
def read_labels(path):
    r = vtkXMLPolyDataReader()
    r.SetFileName(str(path))
    r.Update()
    return vtk_to_numpy(r.GetOutput().GetCellData().GetArray("Label")).astype(np.int64)


# --------------------------------------------------
# DATA: one jaw + a group of its teeth per item
# --------------------------------------------------
class JawTeethDataset(Dataset):
    """Indexed by (scan, record ids, seed). Builds the jaw once and the crops of
    the listed teeth, all with the same random transform (E4)."""

    def __init__(self, scans, excluded_teeth, training, mirror=False, geo_aug=False):
        base = tl.ToothStage2Dataset(scans, training, excluded_teeth, False)
        self.records = base.records
        self.training = training
        self.mirror = mirror and training
        self.geo_aug = geo_aug and training
        self.by_scan = {}
        for i, r in enumerate(self.records):
            self.by_scan.setdefault(r["scan"], []).append(i)
        self.scans = sorted(self.by_scan)

    def __len__(self):
        return len(self.records)

    def load_crop(self, record):
        """Crop vertices/faces in the jaw frame, heat-maps in crop face order, landmarks (jaw frame)."""
        vertices, faces = tl.read_vtp(str(record["crop"]))
        with np.load(record["heat"], allow_pickle=True) as h:
            heatmaps = h["heatmaps"].astype(np.float32)
            names = [tl.LANDMARK_NAME_MAP[str(x).strip().lower()] for x in h["landmark_names"]]
            geo_centres = h["face_centres"].astype(np.float32)
        with open(record["ann"]) as f:
            ann = {it["class"]: it["coord"] for it in json.load(f)}
        landmarks = np.array([ann[n] for n in LM], dtype=np.float32)
        d, idx = cKDTree(tl.face_centres(vertices, faces)).query(geo_centres, k=1)
        if d.max() > 1e-3 or len(np.unique(idx)) != len(idx):
            raise ValueError(f"Heat-map / crop face mismatch: {record['crop']}")
        ordered = np.zeros_like(heatmaps)
        ordered[idx] = heatmaps
        return vertices, faces, ordered[:, [names.index(n) for n in LM]], landmarks

    def __getitem__(self, key):
        scan, rec_ids, seed = key
        rng = np.random.default_rng(seed)
        first = self.records[rec_ids[0]]
        gv, gf = tl.read_vtp(str(first["full_mesh"]))
        labels = read_labels(str(first["full_mesh"]))
        with np.load(first["offset"], allow_pickle=True) as o:
            offsets = o["offsets"].astype(np.float32)
        if not (len(gf) == len(labels) == len(offsets)):
            raise ValueError(f"Jaw mesh / labels / offsets mismatch: {scan}")

        # one transform for jaw + crops: x' = A (x - c) + c + t
        centre = gv.mean(0)
        A = np.eye(3, dtype=np.float32)
        t = np.zeros(3, dtype=np.float32)
        mirrored = self.mirror and rng.random() < 0.5
        if mirrored:
            A = np.diag([-1.0, 1.0, 1.0]).astype(np.float32)
        if self.geo_aug:
            axis = rng.normal(size=3)
            angle = np.deg2rad(rng.uniform(-6, 6))
            R = Rotation.from_rotvec(axis / np.linalg.norm(axis) * angle).as_matrix().astype(np.float32)
            A = rng.uniform(0.95, 1.05) * R @ A
            t = rng.uniform(-3, 3, 3).astype(np.float32)
        flip = np.linalg.det(A) < 0

        def tf(x):
            return ((x - centre) @ A.T + centre + t).astype(np.float32)

        def winding(fs):
            return fs[:, ::-1].copy() if flip else fs

        # ---------------- jaw ----------------
        gids = rng.choice(len(gf), tl.NUM_POINTS_SEG, replace=False)
        gvt = tf(gv)
        features2 = calc_features(torch.from_numpy(gvt), torch.from_numpy(winding(gf[gids])))
        pos = labels[gids] - 1                                  # -1 = gum
        if mirrored:
            pos = np.where(pos >= 0, N_POSITIONS - 1 - pos, -1)
        jaw_offsets = offsets[gids] @ A.T

        # ---------------- teeth ----------------
        f1, heats, centres, lms, tpos, ids = [], [], [], [], [], []
        for ri in rec_ids:
            rec = self.records[ri]
            v, fs, heat, lm = self.load_crop(rec)
            v, lm = tf(v), tf(lm)
            vs_mean = v.mean(0)
            v = v - vs_mean
            n = len(fs)
            sel = rng.permutation(n)
            sel = sel[:tl.NUM_POINTS] if n >= tl.NUM_POINTS else np.concatenate([sel, rng.choice(n, tl.NUM_POINTS - n)])
            f1.append(calc_features(torch.from_numpy(v), torch.from_numpy(winding(fs[sel]))))
            heats.append(torch.from_numpy(heat[sel].T.copy()))
            centres.append(vs_mean)
            lms.append(lm - vs_mean)
            p = tooth_position(rec["scan"], rec["tooth"])
            tpos.append(N_POSITIONS - 1 - p if mirrored else p)
            ids.append(ri)
        return {
            "features2": features2,                                          # 15,N2
            "jaw_pos": torch.from_numpy(pos),                                # N2
            "jaw_offsets": torch.from_numpy(np.ascontiguousarray(jaw_offsets.T)),   # 3,N2
            "jaw_type": torch.tensor(0 if scan.endswith("_upper") else 1),
            "features1": torch.stack(f1),                                    # T,15,N
            "gt_heat": torch.stack(heats),                                   # T,5,N
            "centres": torch.from_numpy(np.stack(centres)),                  # T,3
            "landmarks": torch.from_numpy(np.stack(lms)),                    # T,5,3 crop-centred
            "tooth_pos": torch.tensor(tpos),                                 # T
            "rec_ids": torch.tensor(ids),
            "mirrored": torch.tensor(mirrored),
        }


class JawGroupSampler(Sampler):
    """Yields (scan, record ids, seed): every tooth once per epoch, grouped by jaw."""

    def __init__(self, ds, teeth_per_jaw, shuffle, seed=0):
        self.ds, self.k, self.shuffle, self.seed, self.epoch = ds, teeth_per_jaw, shuffle, seed, 0

    def groups(self):
        rng = random.Random(self.seed + 1000 * self.epoch if self.shuffle else self.seed)
        out = []
        for si, scan in enumerate(self.ds.scans):
            ids = list(self.ds.by_scan[scan])
            if self.shuffle:
                rng.shuffle(ids)
            for j in range(0, len(ids), self.k):
                seed = rng.randrange(2 ** 31) if self.shuffle else si * 1000 + j
                out.append((scan, tuple(ids[j:j + self.k]), seed))
        if self.shuffle:
            rng.shuffle(out)
        return out

    def __iter__(self):
        g = self.groups()
        self.epoch += 1
        return iter(g)

    def __len__(self):
        return sum(math.ceil(len(v) / self.k) for v in self.ds.by_scan.values())


# --------------------------------------------------
# LOSSES
# --------------------------------------------------
def mask_losses(jaw, jaw_pos, cfg):
    """Tooth-query masks against the jaw labels (jaw_pos (N2,) position or -1), with the
    Mask2Former loss and weights and deep supervision (tooth_query_decoder.tooth_mask_loss).
    Returns the weighted total, the final-layer BCE / Dice / presence, mask IoU, presence accuracy."""
    total, (bce, dice, presence) = tooth_mask_loss(jaw, jaw_pos, N_POSITIONS, cfg["mask_bce_weight"],
                                                   cfg["mask_dice_weight"], cfg["presence_weight"])
    with torch.no_grad():
        target = jaw_pos[None] == torch.arange(N_POSITIONS, device=jaw_pos.device)[:, None]
        present = target.any(-1)
        p = torch.sigmoid(jaw["mask_logits"][0].float()) > 0.5
        iou = ((p & target).sum(-1).float() / (p | target).sum(-1).clamp_min(1).float())[present].mean()
        pres_acc = ((jaw["presence_logits"][0] > 0) == present).float().mean()
    return total, bce, dice, presence, iou, pres_acc


def select_heats(out, fixed_heads):
    """(T,5,N) heat-maps used for each landmark: fixed outputs, or for the query
    heads the query with the highest class probability per landmark."""
    if fixed_heads:
        return out["heats"]
    p = torch.softmax(out["probs"].float(), -1)                             # T,M,6
    q = p[:, :, 1:].argmax(1)                                               # T,5
    return torch.gather(out["heats"], 1, q[..., None].expand(-1, -1, out["heats"].shape[-1])), q


# --------------------------------------------------
# EPOCH
# --------------------------------------------------
def run_epoch(model, cfg, criterion, loader, epoch, optimizer=None, scheduler=None, writer=None,
              scaler=None, amp=False, log_every=50):
    training = optimizer is not None
    model.train(training)
    keys = ["loss", "heat_loss", "class_loss", "offset_loss", "mask_bce", "mask_dice", "presence_loss",
            "pick_loss", "mm_loss", "mask_iou", "presence_acc", "pick_acc", "pick_weight_true"]
    sums = {k: 0.0 for k in keys}
    err_arg, err_int, oracles = [], [], []
    steps = len(loader)
    use_mm = cfg["fixed_heads"] and cfg["mm_loss_weight"] > 0 and epoch > cfg["mm_loss_start"]
    start = time.time()
    for step, b in enumerate(loader, 1):
        b = {k: v.to(DEVICE, non_blocking=True) for k, v in b.items()}
        T = b["features1"].shape[0]
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=amp and DEVICE.type == "cuda"):
                jaw = model.encode_jaw(b["features2"][None], b["jaw_type"][None])
                out = model(b["features1"], b["centres"], jaw, torch.zeros(T, dtype=torch.long, device=DEVICE))
            heats = out["heats"].float()
            gt = b["gt_heat"]
            if cfg["fixed_heads"]:
                heat_loss = ((heats - gt) ** 2).mean()
                class_loss = heats.new_tensor(0.0)
                loss_heat = 30.0 * heat_loss
            else:
                probs = out["probs"].float()
                total, heat_loss, class_loss, _ = criterion(probs, b_labels(T), heats, gt)
                loss_heat, heat_loss, class_loss = total / T, heat_loss / T, class_loss / T
            offset_loss = torch.norm(jaw["offsets"][0].float() - b["jaw_offsets"], dim=0).mean()
            mask_total, bce, dice, presence, iou, pres_acc = mask_losses(jaw, b["jaw_pos"], cfg)
            pick_loss = F.cross_entropy(out["pick_logits"], b["tooth_pos"])
            xyz = b["features1"][:, :3]
            sel = select_heats(out, cfg["fixed_heads"])
            sel_heats = sel if cfg["fixed_heads"] else sel[0]
            pred_int = integral_decode(sel_heats.float(), xyz)
            mm_loss = (pred_int - b["landmarks"]).norm(dim=-1).mean()
            loss = (loss_heat + tl.OFFSET_WEIGHT * offset_loss + cfg["mask_weight"] * mask_total
                    + cfg["pick_weight"] * pick_loss)
            if use_mm:
                loss = loss + cfg["mm_loss_weight"] * mm_loss
            if training:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                scheduler.step()
        with torch.no_grad():
            pred_arg = argmax_decode(sel_heats.float(), xyz)
            err_arg.append((pred_arg - b["landmarks"]).norm(dim=-1).cpu().numpy())
            err_int.append((pred_int.detach() - b["landmarks"]).norm(dim=-1).cpu().numpy())
            oracles.append((argmax_decode(gt, xyz) - b["landmarks"]).norm(dim=-1).cpu().numpy())
            a = torch.softmax(out["pick_logits"].float(), -1)
            pick_acc = (a.argmax(-1) == b["tooth_pos"]).float().mean()
            pick_w = a.gather(1, b["tooth_pos"][:, None]).mean()
        vals = {"loss": loss.item(), "heat_loss": heat_loss.item(), "class_loss": class_loss.item(),
                "offset_loss": offset_loss.item(), "mask_bce": bce.item(), "mask_dice": dice.item(),
                "presence_loss": presence.item(), "pick_loss": pick_loss.item(), "mm_loss": mm_loss.item(),
                "mask_iou": iou.item(), "presence_acc": pres_acc.item(), "pick_acc": pick_acc.item(),
                "pick_weight_true": pick_w.item()}
        for k, v in vals.items():
            sums[k] += v
        if training and writer is not None and (step % 10 == 0 or step == steps):
            g = (epoch - 1) * steps + step
            writer.add_scalar("step/lr", optimizer.param_groups[0]["lr"], g)
            for k in ("loss", "heat_loss", "class_loss", "offset_loss", "mask_bce", "mask_dice", "presence_loss",
                      "pick_loss", "mm_loss", "mask_iou", "pick_acc"):
                writer.add_scalar(f"step/{k}", vals[k], g)
            writer.add_scalar("step/err_mm_argmax", float(err_arg[-1].mean()), g)
        if step % log_every == 0 or step == steps:
            recent = np.concatenate(err_arg[-log_every:]).mean()
            print(f"{'train' if training else 'val'} {step}/{steps} | loss {vals['loss']:.4f} | heat {vals['heat_loss']:.5f} "
                  f"| mask IoU {vals['mask_iou']:.3f} | pick {vals['pick_acc']:.2f} | err {recent:.2f} mm "
                  f"| {time.time() - start:.0f}s", flush=True)
    stats = {k: v / steps for k, v in sums.items()}
    ea, ei = np.concatenate(err_arg), np.concatenate(err_int)
    stats.update(tl.summarise(ea))
    stats.update({f"integral_{k}": v for k, v in tl.summarise(ei).items()})
    stats["oracle_err_mm/mean"] = float(np.concatenate(oracles).mean())
    stats["fail_gt2mm"] = float((ea > 2.0).mean())
    stats["epoch_time_s"] = time.time() - start
    return stats


def log_epoch(writer, stats, split, epoch):
    """Epoch scalars, per-landmark error and loss parts on one chart each."""
    for k, v in stats.items():
        writer.add_scalar(f"{k}/{split}", v, epoch)
    writer.add_scalars(f"err_by_landmark/{split}", {n: stats[f"err_mm/{n}"] for n in LM}, epoch)
    writer.add_scalars(f"losses/{split}", {k: stats[k] for k in ("heat_loss", "class_loss", "offset_loss", "mask_bce",
                                                                "mask_dice", "presence_loss", "pick_loss")}, epoch)


_LABELS = {}


def b_labels(T):
    if T not in _LABELS:
        _LABELS[T] = torch.tensor([[tl.CLASS_IDS[x] for x in LM]] * T, dtype=torch.long, device=DEVICE)
    return _LABELS[T]


def draw_jaw_context(b, jaw, pick_logits, scan, tooth):
    """Tooth masks, ground truth vs prediction, on the sampled jaw faces (top view):
      row 1: true labels | predicted labels | error map with IoU per tooth | soft pick
      row 2: IoU per tooth (bars) with the presence score of every query.
    Predicted label of a face = query with the highest mask value, if that value > 0.5."""
    xy = b["features2"][:2].float().cpu().numpy().T                       # N2,2
    pos = b["jaw_pos"].cpu().numpy()
    fdi = UPPER_FDI if scan.endswith("_upper") else LOWER_FDI          # numbers as they appear in this (possibly mirrored) jaw
    mirrored = bool(b["mirrored"])
    m = torch.sigmoid(jaw["mask_logits"][0].float()).cpu().numpy()       # Q,N2
    pres = torch.sigmoid(jaw["presence_logits"][0].float()).cpu().numpy()
    a = torch.softmax(pick_logits[0].float(), -1).cpu().numpy()
    c = b["centres"][0].float().cpu().numpy()[:2]
    tp = int(b["tooth_pos"][0])
    pred = np.where(m.max(0) > 0.5, m.argmax(0), -1)
    present = [k for k in range(N_POSITIONS) if (pos == k).any()]
    iou = {k: ((m[k] > 0.5) & (pos == k)).sum() / max(((m[k] > 0.5) | (pos == k)).sum(), 1) for k in present}
    face_acc = (pred == pos).mean()

    cmap = plt.get_cmap("tab20")
    grey = np.array([0.85, 0.85, 0.85])
    colour = lambda lab: np.where(lab[:, None] >= 0, cmap(np.clip(lab, 0, None) % 20)[:, :3], grey)
    fig = plt.figure(figsize=(21, 9.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[2.2, 1])
    ax = [fig.add_subplot(gs[0, i]) for i in range(4)]
    ax[0].scatter(xy[:, 0], xy[:, 1], c=colour(pos), s=1.5, linewidths=0)
    ax[0].set_title("ground truth (grey = gum)", fontsize=10)
    ax[1].scatter(xy[:, 0], xy[:, 1], c=colour(pred), s=1.5, linewidths=0)
    ax[1].set_title(f"prediction (grey = no mask > 0.5) | faces labelled right {100 * face_acc:.1f}%", fontsize=10)
    # error map
    err = np.zeros((len(pos), 3)) + grey
    tooth = pos >= 0
    err[tooth & (pred == pos)] = (0.20, 0.65, 0.25)                      # right tooth
    err[tooth & (pred >= 0) & (pred != pos)] = (1.00, 0.55, 0.00)         # wrong tooth
    err[tooth & (pred < 0)] = (0.15, 0.35, 0.90)                          # tooth missed (predicted gum)
    err[~tooth & (pred >= 0)] = (0.85, 0.10, 0.10)                        # gum predicted as tooth
    ax[2].scatter(xy[:, 0], xy[:, 1], c=err, s=1.5, linewidths=0)
    for k in present:
        cx, cy = xy[pos == k].mean(0)
        ax[2].text(cx, cy, f"{fdi[k]}\n{iou[k]:.2f}", fontsize=7, ha="center", va="center",
                   bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="0.5", lw=0.6, alpha=0.85))
    handles = [plt.Line2D([], [], marker="s", ls="", color=col, label=lab) for col, lab in
               (((0.20, 0.65, 0.25), "right tooth"), ((1.00, 0.55, 0.00), "wrong tooth"),
                ((0.15, 0.35, 0.90), "tooth missed"), ((0.85, 0.10, 0.10), "gum as tooth"))]
    ax[2].legend(handles=handles, loc="lower center", fontsize=7, ncol=2, frameon=False)
    ax[2].set_title(f"errors + IoU per tooth | mean IoU {np.mean(list(iou.values())):.3f}", fontsize=10)
    # soft pick
    picked = (a[:, None] * m).sum(0)
    sc = ax[3].scatter(xy[:, 0], xy[:, 1], c=picked, cmap="viridis", s=1.5, linewidths=0, vmin=0, vmax=max(picked.max(), 1e-3))
    ax[3].scatter(*c, marker="*", s=220, c="red", edgecolors="white", label="crop centre")
    top = np.argsort(-a)[:3]
    ax[3].set_title(f"soft pick for tooth {fdi[tp]}: " + ", ".join(f"{fdi[k]} {a[k]:.2f}" for k in top), fontsize=10)
    ax[3].legend(loc="lower right", fontsize=7)
    fig.colorbar(sc, ax=ax[3], fraction=0.04)
    for x in ax:
        x.set_aspect("equal")
        x.axis("off")
    # IoU bars + presence
    bx = fig.add_subplot(gs[1, :])
    xs = np.arange(N_POSITIONS)
    vals = [iou.get(k, 0.0) for k in xs]
    bars = bx.bar(xs, vals, color=[cmap(k % 20) for k in xs], edgecolor="0.3", linewidth=0.5)
    for k in xs:
        if k not in iou:
            bars[k].set_alpha(0.15)
    bx.plot(xs, pres, "kD", ms=5, label="presence score")
    bx.scatter([k for k in xs if k not in iou], [0.02] * (N_POSITIONS - len(iou)), marker="x", c="k", s=40,
               label="tooth not in this jaw")
    if iou:
        bx.axhline(np.mean(list(iou.values())), color="0.4", ls="--", lw=1, label="mean IoU")
    bx.set_xticks(xs, [str(fdi[k]) + ("*" if k == tp else "") for k in xs])
    bx.set_ylim(0, 1.05)
    bx.set_ylabel("IoU / presence")
    bx.set_xlabel("tooth (* = current tooth)")
    bx.grid(alpha=0.3, axis="y")
    bx.legend(fontsize=8, loc="lower right", ncol=3)
    fig.suptitle(f"{scan}{' (mirrored)' if mirrored else ''} | tooth masks: ground truth vs prediction", fontsize=11)
    fig.tight_layout()
    return fig, float(np.mean(list(iou.values()))) if iou else float("nan")


@torch.no_grad()
def log_visuals(model, cfg, ds, keys, writer, epoch, amp, tag="val"):
    model.eval()
    for key in keys:
        b = {k: v.to(DEVICE) for k, v in ds[key].items()}
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=amp):
            jaw = model.encode_jaw(b["features2"][None], b["jaw_type"][None])
            out = model(b["features1"][:1], b["centres"][:1], jaw, torch.zeros(1, dtype=torch.long, device=DEVICE))
        rec0 = ds.records[key[1][0]]
        fig, sample_iou = draw_jaw_context(b, jaw, out["pick_logits"], rec0["scan"], rec0["tooth"])
        writer.add_figure(f"masks_{tag}/{rec0['scan']}", fig, epoch)
        writer.add_scalar(f"masks_{tag}_iou/{rec0['scan']}", sample_iou, epoch)
        plt.close(fig)
        if cfg["fixed_heads"]:
            heats, queries = out["heats"].float(), list(range(5))
        else:
            sel, q = select_heats(out, False)
            heats, queries = out["heats"].float(), q[0].tolist()
        xyz = b["features1"][:1, :3]
        err = (argmax_decode(heats[:, queries], xyz) - b["landmarks"][:1]).norm(dim=-1)[0].cpu().numpy()
        rec = ds.records[key[1][0]]
        title = f"{rec['scan']} tooth {rec['tooth']} | error mm: " + ", ".join(f"{n[0]} {e:.2f}" for n, e in zip(LM, err))
        fig = tl.draw_heatmaps(b["features1"][:1], b["gt_heat"][:1], heats, queries, b["landmarks"][:1], title)
        writer.add_figure(f"heatmaps_{tag}/{rec['scan']}_t{rec['tooth']}", fig, epoch)
        plt.close(fig)


# --------------------------------------------------
# MAIN
# --------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Stage 2 with learned tooth context (E1-E4)")
    p.add_argument("--exp", choices=list(EXPERIMENTS), required=True)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--lr", type=float, default=tl.LR)
    p.add_argument("--teeth-per-jaw", type=int, default=2, help="teeth sharing one jaw pass per step")
    p.add_argument("--max-train-scans", type=int, default=0)
    p.add_argument("--max-val-scans", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--val-every", type=int, default=1)
    p.add_argument("--tau", type=float, default=8.0, help="soft-pick temperature (mm^2)")
    p.add_argument("--mask-weight", type=float, default=1.0, help="overall factor on the tooth-mask loss")
    p.add_argument("--mask-bce-weight", type=float, default=5.0, help="Mask2Former MASK_WEIGHT")
    p.add_argument("--mask-dice-weight", type=float, default=5.0, help="Mask2Former DICE_WEIGHT")
    p.add_argument("--presence-weight", type=float, default=2.0, help="Mask2Former CLASS_WEIGHT (presence)")
    p.add_argument("--pick-weight", type=float, default=0.5)
    p.add_argument("--mm-loss-weight", type=float, default=0.05, help="E3/E4 only")
    p.add_argument("--mm-loss-start", type=int, default=2, help="mm loss from this epoch on (after warm-up)")
    p.add_argument("--max-steps", type=int, default=0, help="stop each epoch after N steps (smoke tests)")
    p.add_argument("--num-vis", type=int, default=4)
    p.add_argument("--run-name", default=None)
    return p.parse_args()


def main():
    cli = parse_args()
    tl.set_seed(tl.SEED)
    cfg = dict(EXPERIMENTS[cli.exp], tau=cli.tau, mask_weight=cli.mask_weight, mask_bce_weight=cli.mask_bce_weight,
               mask_dice_weight=cli.mask_dice_weight, presence_weight=cli.presence_weight,
               pick_weight=cli.pick_weight, mm_loss_weight=cli.mm_loss_weight, mm_loss_start=cli.mm_loss_start)
    run_name = cli.run_name or time.strftime(f"ctx_{cli.exp}_%Y%m%d_%H%M%S")
    run_dir = tl.RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print(f"Stage 2 learned tooth context | experiment {cli.exp}: {cfg}")
    print("Run folder:", run_dir)
    print("=" * 60)

    ex = json.load(open(tl.EXCLUSIONS_FILE))
    excluded_scans = set(ex["excluded_scans"])
    excluded_teeth = {(t["scan_id"], t["tooth"]) for t in ex["excluded_teeth"]}
    available = {p.name for p in tl.CROP_DIR.iterdir() if p.is_dir()}
    train_scans = [s for s in tl.read_split("train") if s in available and s not in excluded_scans]
    val_scans = [s for s in tl.read_split("val") if s in available and s not in excluded_scans]
    if cli.max_train_scans:
        train_scans = train_scans[:cli.max_train_scans]
    if cli.max_val_scans:
        val_scans = val_scans[:cli.max_val_scans]
    print("Training scans:", len(train_scans), "| validation scans:", len(val_scans))
    json.dump({"split": "official", "train": train_scans, "validation": val_scans},
              open(run_dir / "dataset_split.json", "w"), indent=2)

    train_ds = JawTeethDataset(train_scans, excluded_teeth, True, cfg["mirror"], cfg["geo_aug"])
    val_ds = JawTeethDataset(val_scans, excluded_teeth, False)
    train_sampler = JawGroupSampler(train_ds, cli.teeth_per_jaw, shuffle=True, seed=tl.SEED)
    val_sampler = JawGroupSampler(val_ds, cli.teeth_per_jaw, shuffle=False, seed=tl.SEED)
    kw = dict(batch_size=None, num_workers=cli.workers, persistent_workers=cli.workers > 0,
              pin_memory=DEVICE.type == "cuda")
    train_loader = DataLoader(train_ds, sampler=train_sampler, **kw)
    val_loader = DataLoader(val_ds, sampler=val_sampler, **kw)
    if cli.max_steps:
        train_loader = [x for _, x in zip(range(cli.max_steps), train_loader)]
        val_loader = [x for _, x in zip(range(cli.max_steps), val_loader)]
    print(f"Teeth: train {len(train_ds)}, val {len(val_ds)} | steps per epoch: {len(train_loader)} "
          f"({cli.teeth_per_jaw} teeth per jaw pass)")

    args = SimpleNamespace(k=20, k_gnn=16, input_channels=15, query_num=tl.QUERY_NUM, num_clu=tl.NUM_CLU,
                           n_edgeconvs_backbone=5, emb_dims=1024, global_pool_backbone="avg",
                           norm="instance", dynamic=False, dropout=0.0, num_points=tl.NUM_POINTS)
    model = TeethDETRContext(args, arch_dir=cfg["arch_dir"], fixed_heads=cfg["fixed_heads"], tau=cfg["tau"]).to(DEVICE)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
    criterion = tl.Stage2Criterion("mse").to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=cli.lr, weight_decay=tl.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cli.lr, epochs=cli.epochs,
                                                    steps_per_epoch=len(train_loader), pct_start=0.1,
                                                    div_factor=25, final_div_factor=10000)
    writer = SummaryWriter(log_dir=str(run_dir))
    config = {**vars(cli), "cfg": cfg, "model": vars(args), "train_teeth": len(train_ds), "val_teeth": len(val_ds)}
    writer.add_text("config", "```\n" + json.dumps(config, indent=2) + "\n```", 0)
    groups = val_sampler.groups()
    vis_keys = [groups[i] for i in sorted(set(np.linspace(0, len(groups) - 1, max(1, cli.num_vis)).astype(int).tolist()))]
    tg = train_sampler.groups()[0]
    train_vis_key = (tg[0], tg[1], 12345)          # fixed training sample (shows mirroring/augmentation in E4)
    train_sampler.epoch = 0

    scaler = torch.amp.GradScaler("cuda", enabled=cli.amp and DEVICE.type == "cuda")
    best, history = float("inf"), []
    report = ["loss", "heat_loss", "class_loss", "offset_loss", "mask_bce", "mask_dice", "mask_iou", "presence_acc",
              "pick_acc", "pick_weight_true", "mm_loss", "err_mm/mean", "integral_err_mm/mean", "err_mm/median",
              "pck/1mm", "pck/2mm", "epoch_time_s"]
    for epoch in range(1, cli.epochs + 1):
        print(f"\n{'=' * 60}\nEPOCH {epoch}/{cli.epochs}\n{'=' * 60}")
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        tr = run_epoch(model, cfg, criterion, train_loader, epoch, optimizer, scheduler, writer, scaler, cli.amp)
        if DEVICE.type == "cuda":
            tr["gpu_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
            print(f"GPU peak memory: {tr['gpu_peak_gb']:.2f} GB")
        log_epoch(writer, tr, "train", epoch)
        ckpt = {"epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "landmark_order": LM, "config": config}
        if epoch % cli.val_every != 0 and epoch != cli.epochs:
            torch.save(ckpt, run_dir / "last_stage2.pth")
            history.append({"epoch": epoch, **{f"train_{k}": v for k, v in tr.items()}})
            json.dump(history, open(run_dir / "training_history.json", "w"), indent=2)
            continue
        with torch.no_grad():
            va = run_epoch(model, cfg, criterion, val_loader, epoch, amp=cli.amp)
        log_epoch(writer, va, "val", epoch)
        writer.add_scalars("compare/err_mm_mean", {"train": tr["err_mm/mean"], "val": va["err_mm/mean"],
                                                    "val_integral": va["integral_err_mm/mean"],
                                                    "baseline_mse_300": 0.579}, epoch)
        writer.add_scalars("compare/mask_iou", {"train": tr["mask_iou"], "val": va["mask_iou"]}, epoch)
        writer.add_scalars("compare/pick_acc", {"train": tr["pick_acc"], "val": va["pick_acc"]}, epoch)
        log_visuals(model, cfg, val_ds, vis_keys, writer, epoch, cli.amp)
        log_visuals(model, cfg, train_ds, [train_vis_key], writer, epoch, cli.amp, tag="train")
        print("\nEpoch results (train | val):")
        for k in report:
            print(f"  {k:22s} {tr[k]:10.4f} | {va[k]:10.4f}")
        print("  val error per landmark (mm): " + ", ".join(f"{n} {va['err_mm/' + n]:.2f}" for n in LM))
        history.append({"epoch": epoch, **{f"train_{k}": v for k, v in tr.items()}, **{f"val_{k}": v for k, v in va.items()}})
        ckpt.update(val_metrics=va)
        torch.save(ckpt, run_dir / "last_stage2.pth")
        score = va["integral_err_mm/mean"] if cfg["fixed_heads"] else va["err_mm/mean"]
        if score < best:
            best = score
            torch.save(ckpt, run_dir / "best_stage2.pth")
            print(f"Best model saved (val mean error {best:.3f} mm).")
        writer.add_scalar("err_mm/best_val", best, epoch)
        writer.flush()
        json.dump(history, open(run_dir / "training_history.json", "w"), indent=2)
    writer.close()
    print(f"\nDONE. Best validation mean error: {best:.3f} mm | {run_dir}")


if __name__ == "__main__":
    main()
