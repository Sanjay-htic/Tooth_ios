"""Tooth-query mask decoder, adapted from Mask2Former and Mask3D (both MIT licence).

Ported pieces (behaviour kept, only shapes adapted from images / sparse voxels to
the jaw's mesh faces):
  SelfAttentionLayer, CrossAttentionLayer, FFNLayer, MLP
      Mask2Former  mask2former/modeling/transformer_decoder/mask2former_transformer_decoder.py
      (post-norm, dropout 0, xavier init)
  forward loop: prediction from the learnable queries, then per layer
      masked cross-attention -> self-attention -> FFN -> prediction heads;
      attention mask = previous mask sigmoid < 0.5, detached, rows with no
      foreground un-masked; deep supervision on every prediction
      Mask2Former  MultiScaleMaskedTransformerDecoder.forward / forward_prediction_heads
  mask = mask_embed(query) . mask_features(face);  mask_features = 1x1 projection
      Mask3D       models/mask3d.py (mask_features_head, mask_module)
  Fourier position encoding of the coordinates, normalised to the jaw's bounding
  box, added to the keys only
      Mask3D       models/position_embedding.py (PositionEmbeddingCoordsSine, fourier,
                   normalize_pos_enc=true, gauss_scale=1.0, d_pos=mask_dim)
  sigmoid_ce_loss, dice_loss (sum over masks / number of masks)
      Mask2Former  mask2former/modeling/criterion.py
  loss weights: mask 5, dice 5, class 2
      Mask2Former  configs/coco/instance-segmentation/maskformer2_R50_bs16_50ep.yaml

Deliberate differences, because teeth have a fixed anatomical order:
  * one query per tooth position (16), matched to its position by the FDI label
    instead of Hungarian matching (no unordered instances to assign)
  * "class" head = one presence logit per query (tooth present / missing), BCE
  * one feature level (the jaw branch output), so no level embedding / round robin
  * a jaw-type embedding (upper / lower) is added to the query content
  * the loss uses all ~10,000 jaw faces (Mask3D: num_points -1), no point sampling
"""
import math
from typing import Optional

import numpy as np
import torch
from torch import nn, Tensor
from torch.nn import functional as F


# ----------------------------------------------------------------------
# Mask2Former layers (unchanged apart from removing the pre-norm branch,
# which Mask2Former and Mask3D both disable: PRE_NORM False / pre_norm false)
# ----------------------------------------------------------------------
class SelfAttentionLayer(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.0):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, tgt, query_pos: Optional[Tensor] = None):
        q = k = tgt if query_pos is None else tgt + query_pos
        tgt2 = self.self_attn(q, k, value=tgt)[0]
        return self.norm(tgt + self.dropout(tgt2))


class CrossAttentionLayer(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.0):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, tgt, memory, memory_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None, query_pos: Optional[Tensor] = None):
        tgt2 = self.multihead_attn(query=tgt if query_pos is None else tgt + query_pos,
                                   key=memory if pos is None else memory + pos,
                                   value=memory, attn_mask=memory_mask)[0]
        return self.norm(tgt + self.dropout(tgt2))


class FFNLayer(nn.Module):
    def __init__(self, d_model, dim_feedforward=1024, dropout=0.0):
        super().__init__()
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm = nn.LayerNorm(d_model)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, tgt):
        tgt2 = self.linear2(self.dropout(F.relu(self.linear1(tgt))))
        return self.norm(tgt + self.dropout(tgt2))


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


# ----------------------------------------------------------------------
# Mask3D Fourier position encoding (fourier branch, normalize=True)
# ----------------------------------------------------------------------
class FourierPositionEncoding(nn.Module):
    def __init__(self, d_pos=128, d_in=3, gauss_scale=1.0):
        super().__init__()
        assert d_pos % 2 == 0
        B = torch.empty((d_in, d_pos // 2)).normal_() * gauss_scale
        self.register_buffer("gauss_B", B)

    def forward(self, xyz):
        """xyz (B,N,3) -> (B,N,d_pos). Coordinates scaled to [0,1] by each jaw's
        min/max (Mask3D get_pos_encs: input_range = scene min / max)."""
        xyz = xyz.float()
        lo = xyz.min(dim=1, keepdim=True)[0]
        hi = xyz.max(dim=1, keepdim=True)[0]
        xyz = (xyz - lo) / (hi - lo).clamp_min(1e-6)
        proj = (xyz * 2 * np.pi) @ self.gauss_B
        return torch.cat([proj.sin(), proj.cos()], dim=-1)


# ----------------------------------------------------------------------
# Decoder
# ----------------------------------------------------------------------
class ToothMaskDecoder(nn.Module):
    """16 tooth-position queries -> per-layer soft masks over the jaw faces + presence."""

    def __init__(self, in_dim=128, hidden_dim=128, n_queries=16, nheads=8, dim_feedforward=1024,
                 n_layers=6, gauss_scale=1.0):
        super().__init__()
        self.num_heads = nheads
        self.num_layers = n_layers
        self.pe_layer = FourierPositionEncoding(hidden_dim, 3, gauss_scale)
        self.input_proj = nn.Conv1d(in_dim, hidden_dim, 1) if in_dim != hidden_dim else nn.Identity()
        self.mask_features_head = nn.Conv1d(in_dim, hidden_dim, 1)
        self.cross = nn.ModuleList([CrossAttentionLayer(hidden_dim, nheads) for _ in range(n_layers)])
        self.self_ = nn.ModuleList([SelfAttentionLayer(hidden_dim, nheads) for _ in range(n_layers)])
        self.ffn = nn.ModuleList([FFNLayer(hidden_dim, dim_feedforward) for _ in range(n_layers)])
        self.decoder_norm = nn.LayerNorm(hidden_dim)
        self.query_feat = nn.Embedding(n_queries, hidden_dim)       # content
        self.query_embed = nn.Embedding(n_queries, hidden_dim)      # positional
        self.jaw_embed = nn.Embedding(2, hidden_dim)                # upper / lower (ours)
        self.presence_embed = nn.Linear(hidden_dim, 1)              # class head (ours: present / missing)
        self.mask_embed = MLP(hidden_dim, hidden_dim, hidden_dim, 3)

    def prediction_heads(self, output, mask_features):
        """output (Q,B,C). Returns presence (B,Q), mask logits (B,Q,N), attention mask, decoder output (B,Q,C)."""
        dec = self.decoder_norm(output).transpose(0, 1)                     # B,Q,C
        presence = self.presence_embed(dec).squeeze(-1)
        masks = torch.einsum("bqc,bcn->bqn", self.mask_embed(dec), mask_features)
        attn = (masks.detach().sigmoid() < 0.5)                              # True = not attended
        attn = attn.unsqueeze(1).repeat(1, self.num_heads, 1, 1).flatten(0, 1)
        return presence, masks, attn, dec

    def forward(self, feat, xyz, jaw_type):
        """feat (B,C,N) jaw face features, xyz (B,3,N), jaw_type (B,)."""
        bs = feat.shape[0]
        src = self.input_proj(feat).permute(2, 0, 1)                         # N,B,C
        pos = self.pe_layer(xyz.transpose(1, 2)).to(src.dtype).permute(1, 0, 2)   # N,B,C
        mask_features = self.mask_features_head(feat)                        # B,C,N
        query_pos = self.query_embed.weight.unsqueeze(1).repeat(1, bs, 1)
        output = (self.query_feat.weight.unsqueeze(1).repeat(1, bs, 1) + self.jaw_embed(jaw_type)[None])
        presences, masks = [], []
        presence, mask, attn, dec = self.prediction_heads(output, mask_features)
        presences.append(presence)
        masks.append(mask)
        for i in range(self.num_layers):
            attn[torch.where(attn.sum(-1) == attn.shape[-1])] = False      # no foreground -> attend everywhere
            output = self.cross[i](output, src, memory_mask=attn, pos=pos, query_pos=query_pos)
            output = self.self_[i](output, query_pos=query_pos)
            output = self.ffn[i](output)
            presence, mask, attn, dec = self.prediction_heads(output, mask_features)
            presences.append(presence)
            masks.append(mask)
        return {"presence_logits": presences[-1], "mask_logits": masks[-1], "query_out": dec,
                "aux": [{"presence_logits": p, "mask_logits": m} for p, m in zip(presences[:-1], masks[:-1])]}


# ----------------------------------------------------------------------
# Losses (Mask2Former criterion.py), fixed query <-> tooth-position matching
# ----------------------------------------------------------------------
def sigmoid_ce_loss(inputs, targets, num_masks):
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    return loss.mean(1).sum() / num_masks


def dice_loss(inputs, targets, num_masks):
    inputs = inputs.sigmoid().flatten(1)
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / num_masks


def tooth_mask_loss(outputs, jaw_pos, n_queries=16, w_mask=5.0, w_dice=5.0, w_presence=2.0):
    """outputs: decoder dict for ONE jaw (batch 1). jaw_pos (N,) tooth position per face or -1.
    Mask + dice on present teeth, presence BCE on all queries; summed over the final
    and every auxiliary prediction (deep supervision). Returns total and the final-layer parts."""
    target = (jaw_pos[None] == torch.arange(n_queries, device=jaw_pos.device)[:, None]).float()   # Q,N
    present = target.sum(-1) > 0
    num_masks = max(int(present.sum()), 1)
    total, parts = 0.0, None
    for out in [outputs] + outputs["aux"]:
        logits = out["mask_logits"][0].float()
        lm = sigmoid_ce_loss(logits[present], target[present], num_masks)
        ld = dice_loss(logits[present], target[present], num_masks)
        lp = F.binary_cross_entropy_with_logits(out["presence_logits"][0].float(), present.float())
        total = total + w_mask * lm + w_dice * ld + w_presence * lp
        if parts is None:
            parts = (lm, ld, lp)                                              # final layer
    return total, parts
