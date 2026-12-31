"""Proposed Stage 2: TeethDETR with a learned tooth context (no DBSCAN).

Same local (crop) and global (jaw) branches as the official TeethDETR, but the
jaw context is built by layers that learn:

  ToothQueryContext   16 tooth-position queries attend to the jaw features and
                      paint soft masks (supervised with the jaw's tooth labels),
                      plus a presence score; tooth token = mask-weighted feature
                      average; a small transformer relates the 16 tokens.
  soft pick           tokens are blended with softmax(-|centroid_k - c|^2 / tau
                      + log presence_k), c = crop centre (needs no tooth number).
  arch direction      (E2) direction jaw centre -> crop centre added to the context.
  heads               query heads + Hungarian matching (official, E1/E2) or
                      5 fixed heat-maps, one per landmark (E3/E4).

One jaw is encoded once and shared by all crops of that jaw in the batch.
"""
import math
import sys
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("TOOTHLDNET_ROOT", REPO_ROOT.parent / "ToothLDNet"))
sys.path.insert(0, str(REPO / "TeethLand_train"))

from models.dgcnn_point import Backbone_point, SharedMLP1d, SemanticBranch_point   # noqa: E402
from models.dgcnn_global import Backbone_global, SemanticBranch_global              # noqa: E402
from models.teethdetr import OffsetBranch, MLPFusion                               # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tooth_query_decoder import ToothMaskDecoder                                   # noqa: E402

N_POSITIONS = 16          # tooth positions per jaw (Label 1..16 on the jaw mesh)
COORD_SCALE = 30.0        # mm -> roughly unit range for coordinate inputs


class ToothQueryContext(nn.Module):
    """16 tooth-position queries -> soft masks, presence, tooth tokens, centroids.
    The mask decoder is the Mask2Former / Mask3D design (tooth_query_decoder.py)."""

    def __init__(self, d=128, n_queries=N_POSITIONS, n_layers=6, n_relation_layers=2, nhead=8):
        super().__init__()
        self.decoder = ToothMaskDecoder(in_dim=d, hidden_dim=d, n_queries=n_queries, nheads=nhead,
                                        dim_feedforward=1024, n_layers=n_layers)
        self.token_mlp = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, d))
        self.relation = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, nhead, dim_feedforward=256, dropout=0.0,
                                       batch_first=True, norm_first=True),
            num_layers=n_relation_layers, enable_nested_tensor=False)
        self.d = d

    def forward(self, feat2, xyz, jaw_type):
        """feat2 (B,d,N), xyz (B,3,N) jaw face centres, jaw_type (B,) long."""
        dec = self.decoder(feat2, xyz, jaw_type)
        mask_logits, presence_logits, q = dec["mask_logits"], dec["presence_logits"], dec["query_out"]
        m = torch.sigmoid(mask_logits.float())
        w = m / (m.sum(-1, keepdim=True) + 1e-6)
        pooled = torch.einsum("bqn,bdn->bqd", w, feat2.float())
        centroids = torch.einsum("bqn,bcn->bqc", w, xyz.float())           # B,Q,3 (jaw frame, mm)
        tokens = self.token_mlp(torch.cat([q.float(), pooled], -1).to(q.dtype))
        tokens = self.relation(tokens)                                     # B,Q,d
        return {"mask_logits": mask_logits, "presence_logits": presence_logits, "aux": dec["aux"],
                "tokens": tokens, "centroids": centroids}


class TeethDETRContext(nn.Module):
    def __init__(self, args, arch_dir=False, fixed_heads=False, tau=8.0):
        super().__init__()
        self.arch_dir = arch_dir
        self.fixed_heads = fixed_heads
        self.tau = tau
        self.dynamic = args.dynamic
        # branches as in the official TeethDETR
        self.backbone_point = Backbone_point(args)
        self.semantic_branch_point = SemanticBranch_point(args)
        self.backbone_global = Backbone_global(args)
        self.semantic_branch_global = SemanticBranch_global(args)
        self.offset_branch = OffsetBranch(args)
        self.context = ToothQueryContext(d=128)
        if arch_dir:
            self.dir_mlp = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 128))
        self.merge = MLPFusion(input_dim=128, cluster_dim=128, hidden_dim=256)
        if fixed_heads:
            self.heat_head = nn.Sequential(SharedMLP1d([128, 64], args.norm),
                                           nn.Dropout1d(args.dropout),
                                           nn.Conv1d(64, 5, kernel_size=1))
        else:   # official query heads (prob_out with 6 classes: 5 landmarks + background)
            self.heat_decoder = nn.Sequential(SharedMLP1d([128, 64], args.norm),
                                              nn.Dropout1d(args.dropout),
                                              nn.Conv1d(64, args.query_num, kernel_size=1))
            self.decoder_1 = SharedMLP1d([args.num_points, 1024], args.norm)
            self.decoder_2 = nn.Sequential(SharedMLP1d([1024, 256], args.norm),
                                           SharedMLP1d([256, 128], args.norm))
            self.prob_out = nn.Sequential(SharedMLP1d([128, 64], args.norm),
                                          nn.Dropout(args.dropout),
                                          nn.Conv1d(64, 6, kernel_size=1))
            self.heat_out = nn.Sequential(SharedMLP1d([args.query_num, args.query_num], args.norm),
                                          nn.Dropout(args.dropout),
                                          nn.Conv1d(args.query_num, args.query_num, kernel_size=1))

    # ---------------- jaw (once per jaw) ----------------
    def encode_jaw(self, features2, jaw_type):
        xyz = features2[:, :3, :].contiguous()
        f = self.backbone_global(features2)
        offsets = self.offset_branch(f)
        feat2 = self.semantic_branch_global(f, xyz + offsets.detach())       # B,128,N2
        jaw = self.context(feat2, xyz, jaw_type)
        jaw["offsets"] = offsets
        jaw["jaw_centre"] = xyz.float().mean(-1)                               # B,3
        return jaw

    # ---------------- soft pick ----------------
    def pick(self, jaw, centres, jaw_index):
        """centres (T,3) crop centres in the jaw frame; jaw_index (T,) which jaw of the batch."""
        cent = jaw["centroids"][jaw_index]                                     # T,Q,3
        d2 = ((cent - centres[:, None].float()) ** 2).sum(-1)                  # T,Q
        logits = -d2 / self.tau + F.logsigmoid(jaw["presence_logits"][jaw_index].float())
        a = torch.softmax(logits, -1)
        ctx = torch.einsum("tq,tqd->td", a, jaw["tokens"][jaw_index].float())
        return ctx, logits

    # ---------------- teeth ----------------
    def forward(self, features1, centres, jaw, jaw_index):
        """features1 (T,15,N) centred crops; returns a dict of outputs for the T crops."""
        xyz = features1[:, :3, :].contiguous()
        feat1, _ = self.backbone_point(features1)
        feat1 = self.semantic_branch_point(feat1, feat1 if self.dynamic else xyz)   # T,128,N
        ctx, pick_logits = self.pick(jaw, centres, jaw_index)
        if self.arch_dir:
            v = centres.float() - jaw["jaw_centre"][jaw_index]
            dist = v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            ctx = ctx + self.dir_mlp(torch.cat([v / dist, dist / COORD_SCALE], -1))
        feat = self.merge(feat1, ctx.to(feat1.dtype))
        out = {"pick_logits": pick_logits}
        if self.fixed_heads:
            out["heats"] = self.heat_head(feat)                                       # T,5,N
        else:
            heat_feat = self.heat_decoder(feat)                                       # T,M,N
            query_feat = self.decoder_2(self.decoder_1(heat_feat.permute(0, 2, 1)))   # T,128,M
            out["heats"] = self.heat_out(heat_feat)                                   # T,M,N
            out["probs"] = self.prob_out(query_feat).permute(0, 2, 1)                 # T,M,6
        return out


# --------------------------------------------------
# DECODING (differentiable read-out around the peak)
# --------------------------------------------------
def integral_decode(heats, xyz, radius=2.0, threshold=0.5):
    """heats (T,K,N), xyz (T,3,N) -> (T,K,3).
    Heat-weighted average of the faces within `radius` mm of the hottest face
    whose heat is above threshold * peak. Differentiable in the heat values."""
    heats = heats.float()
    pts = xyz.float().transpose(1, 2)                                          # T,N,3
    f = heats.argmax(-1)                                                       # T,K
    peak = heats.gather(-1, f[..., None])                                      # T,K,1
    p_star = torch.gather(pts, 1, f[..., None].expand(-1, -1, 3))              # T,K,3
    d2 = ((pts[:, None] - p_star[:, :, None]) ** 2).sum(-1)                    # T,K,N
    w = F.relu(heats - threshold * peak) * (d2 <= radius ** 2)
    s = w.sum(-1, keepdim=True)
    pred = torch.einsum("tkn,tnc->tkc", w, pts) / s.clamp_min(1e-8)
    return torch.where(s > 1e-8, pred, p_star)


def argmax_decode(heats, xyz):
    f = heats.argmax(-1)
    return torch.gather(xyz.float().transpose(1, 2), 1, f[..., None].expand(-1, -1, 3))
