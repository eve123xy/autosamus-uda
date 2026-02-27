#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Part 1: Model Architecture and Utilities
保存为: dlast_models.py
"""

import os
import math
import json
import random
from typing import Dict, Tuple, List, Optional

import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

try:
    from torch.cuda.amp import autocast, GradScaler
except Exception:
    autocast = None
    GradScaler = None


# -------------------------
# Utility Functions
# -------------------------
def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def save_json(obj, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def sigmoid_rampup(current, rampup_length):
    if rampup_length <= 0:
        return 1.0
    current = float(np.clip(current, 0.0, rampup_length))
    phase = 1.0 - current / float(rampup_length)
    return float(math.exp(-5.0 * phase * phase))


def compute_sdf_numpy(mask: np.ndarray, normalize: bool = True) -> np.ndarray:
    pos_mask = (mask > 0).astype(np.uint8)
    neg_mask = 1 - pos_mask
    pos_dist = distance_transform_edt(pos_mask)
    neg_dist = distance_transform_edt(neg_mask)
    sdf = neg_dist.astype(np.float32) - pos_dist.astype(np.float32)
    if normalize:
        sdf = np.tanh(sdf / 10.0)
    return sdf


@torch.no_grad()
def compute_sdf_batch(masks: torch.Tensor, num_classes: int) -> torch.Tensor:
    B, H, W = masks.shape
    K = int(num_classes)
    device = masks.device
    masks_np = masks.detach().cpu().numpy()
    sdf_batch = np.zeros((B, K - 1, H, W), dtype=np.float32)

    for b in range(B):
        for c in range(1, K):
            binary_mask = (masks_np[b] == c)
            if binary_mask.sum() > 0:
                sdf_batch[b, c - 1] = compute_sdf_numpy(binary_mask, normalize=True)

    return torch.from_numpy(sdf_batch).to(device)


def dice_loss_soft(logits, target, eps=1e-5):
    prob = torch.softmax(logits, dim=1)[:, 1:]

    if target.dim() == 3:
        B, H, W = target.shape
        K = logits.shape[1]
        target_oh = torch.zeros(B, K - 1, H, W, device=target.device)
        for c in range(1, K):
            target_oh[:, c - 1] = (target == c).float()
        target = target_oh

    inter = (prob * target).sum(dim=(2, 3))
    union = prob.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    dice = (2.0 * inter + eps) / (union + eps)
    return 1.0 - dice.mean()


@torch.no_grad()
def dice_hard_2c(logits, target, eps=1e-5):
    prob = torch.softmax(logits, dim=1)[:, 1]
    pred = (prob > 0.5).float()
    target = target.float()
    inter = (pred * target).sum()
    union = pred.sum() + target.sum()
    return (2.0 * inter + eps) / (union + eps)


def bce_logits_loss(pred, is_real: bool):
    tgt = torch.ones_like(pred) if is_real else torch.zeros_like(pred)
    return F.binary_cross_entropy_with_logits(pred, tgt)


def l1_loss(a, b):
    return (a - b).abs().mean()


# -------------------------
# Frequency Processing
# -------------------------
def fft_amplitude_phase(x: torch.Tensor):
    orig_dtype = x.dtype
    with torch.cuda.amp.autocast(enabled=False):
        x_fp32 = x.float()
        fft = torch.fft.fft2(x_fp32, norm="ortho")
        amp = torch.abs(fft)
        phase = torch.angle(fft)
    amp = amp.to(orig_dtype)
    phase = phase.to(orig_dtype)
    return amp, phase


def build_freq_view_from_image(x: torch.Tensor, eps: float = 1e-6):
    amp, _ = fft_amplitude_phase(x)
    amp = torch.log(amp.clamp(min=eps) + eps)
    amp = amp.clamp(min=-10.0, max=10.0)
    mean = amp.mean(dim=(2, 3), keepdim=True)
    std = amp.std(dim=(2, 3), keepdim=True)
    x_freq = (amp - mean) / (std + eps)
    return x_freq


def cosine_ortho(a: torch.Tensor, b: torch.Tensor):
    a = F.normalize(a, dim=1)
    b = F.normalize(b, dim=1)
    return (a * b).sum(dim=1).abs().mean()


# -------------------------
# Gradient Reversal Layer
# -------------------------
class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_val):
        ctx.lambda_val = float(lambda_val)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_val * grad_output, None


def gradient_reversal(x, lambda_val: float):
    return GradientReversalFunction.apply(x, lambda_val)


# -------------------------
# Network Modules
# -------------------------
class ConvBnRelu(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, s, p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class StyleEncoder(nn.Module):
    def __init__(self, in_ch=1, base=32, style_dim=8):
        super().__init__()
        self.convs = nn.Sequential(
            ConvBnRelu(in_ch, base, 3, 2, 1),
            ConvBnRelu(base, base * 2, 3, 2, 1),
            ConvBnRelu(base * 2, base * 4, 3, 2, 1),
            ConvBnRelu(base * 4, base * 4, 3, 2, 1),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(base * 4, style_dim)

    def forward(self, x):
        feat = self.convs(x)
        feat = self.pool(feat).flatten(1)
        return self.fc(feat)


class Generator(nn.Module):
    def __init__(self, content_dim=256, style_dim=8, base=64, out_ch=1, img_size=224):
        super().__init__()
        self.img_size = int(img_size)
        self.content_dim = content_dim
        self.style_dim = style_dim
        self.init_size = 7
        
        self.fc = nn.Sequential(
            nn.Linear(content_dim + style_dim, base * 8 * self.init_size * self.init_size),
            nn.ReLU(inplace=True)
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(base * 8, base * 4, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base * 4, base * 2, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base * 2, base, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base, base // 2, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base // 2, out_ch, 4, 2, 1),
        )

    def forward(self, z_content, z_style):
        if z_content.dim() == 4:
            z_content = F.adaptive_avg_pool2d(z_content, 1).flatten(1)
        
        z = torch.cat([z_content, z_style], dim=1)
        feat = self.fc(z).view(z.size(0), -1, self.init_size, self.init_size)
        img = self.deconv(feat)
        if img.shape[-1] != self.img_size:
            img = F.interpolate(img, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        return img


class DualTaskModule(nn.Module):
    def __init__(self, in_channels, num_classes, img_size=224):
        super().__init__()
        self.num_classes = int(num_classes)
        self.img_size = int(img_size)

        self.seg_head = nn.Sequential(
            nn.Conv2d(in_channels, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, self.num_classes, 1)
        )

        self.sdf_head = nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, self.num_classes - 1, 1),
            nn.Tanh()
        )

    def forward(self, z_a):
        seg_logits = self.seg_head(z_a)
        seg_logits = F.interpolate(seg_logits, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        sdf_pred = self.sdf_head(z_a)
        sdf_pred = F.interpolate(sdf_pred, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        return seg_logits, sdf_pred


class PatchDiscriminator(nn.Module):
    def __init__(self, in_channels, base=64):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(in_channels, base, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base, base * 2, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base * 2, base * 4, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base * 4, base * 8, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base * 8, 1, 4, 1, 1)
        )

    def forward(self, x):
        return self.model(x)


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim: int = 768, num_heads: int = 8, mlp_ratio: float = 4.0, 
                 attn_drop: float = 0.0, proj_drop: float = 0.0, bidirectional: bool = True):
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.bidirectional = bidirectional

        self.norm_q = nn.LayerNorm(self.dim)
        self.norm_kv = nn.LayerNorm(self.dim)
        self.attn_forward = nn.MultiheadAttention(self.dim, self.num_heads, dropout=attn_drop, batch_first=True)
        
        if self.bidirectional:
            self.attn_backward = nn.MultiheadAttention(self.dim, self.num_heads, dropout=attn_drop, batch_first=True)
            self.norm_q_back = nn.LayerNorm(self.dim)
            self.norm_kv_back = nn.LayerNorm(self.dim)

        self.proj_drop = nn.Dropout(proj_drop)

        hidden = int(self.dim * mlp_ratio)
        self.norm2 = nn.LayerNorm(self.dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.dim, hidden),
            nn.GELU(),
            nn.Dropout(proj_drop),
            nn.Linear(hidden, self.dim),
            nn.Dropout(proj_drop)
        )

    def forward(self, q_tokens: torch.Tensor, kv_tokens: torch.Tensor):
        q = self.norm_q(q_tokens)
        kv = self.norm_kv(kv_tokens)
        attn_out, _ = self.attn_forward(q, kv, kv, need_weights=False)
        x = q_tokens + self.proj_drop(attn_out)
        
        if self.bidirectional:
            kv_b = self.norm_q_back(kv_tokens)
            q_b = self.norm_kv_back(q_tokens)
            attn_out_back, _ = self.attn_backward(kv_b, q_b, q_b, need_weights=False)
            x = x + self.proj_drop(attn_out_back)

        x2 = self.mlp(self.norm2(x))
        x = x + x2
        return x


# -------------------------
# TransUNet Builder
# -------------------------
def build_transunet(vit_name: str, img_size: int, num_classes: int):
    from networks.vit_seg_modeling import VisionTransformer as ViT_seg
    from networks.vit_seg_configs import get_r50_b16_config, get_b16_config

    if vit_name in ["R50-ViT-B_16", "R50ViTB16", "r50_b16"]:
        config = get_r50_b16_config()
    elif vit_name in ["ViT-B_16", "B_16", "vit_b16"]:
        config = get_b16_config()
    else:
        raise ValueError("Unknown vit_name: " + str(vit_name))

    config.n_classes = int(num_classes)
    config.n_skip = 3
    config.patches.grid = (img_size // 16, img_size // 16)
    model = ViT_seg(config, img_size=img_size, num_classes=int(num_classes))
    return model


def load_pretrained_weights(model, ckpt_path: str):
    if (not ckpt_path) or (not os.path.isfile(ckpt_path)):
        print("pretrained not found:", ckpt_path)
        return

    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print("loaded pretrained:", ckpt_path)
    print("missing:", len(missing), "unexpected:", len(unexpected))


# -------------------------
# Dataset
# -------------------------
class SegListDataset(Dataset):
    def __init__(self, root: str, split: str, img_size: int = 224, return_name: bool = True):
        super().__init__()
        self.root = root
        self.split = split
        self.img_size = int(img_size)
        self.return_name = bool(return_name)

        list_file = os.path.join(root, "lists", "%s.txt" % split)
        if not os.path.isfile(list_file):
            raise FileNotFoundError("list file not found: " + list_file)

        with open(list_file, "r") as f:
            names = [x.strip() for x in f.readlines()]
        names = [n for n in names if len(n) > 0]
        self.names = names

        self.img_dir = os.path.join(root, "images")
        self.lab_dir = os.path.join(root, "labels")

        if not os.path.isdir(self.img_dir):
            raise FileNotFoundError("images dir not found: " + self.img_dir)
        if not os.path.isdir(self.lab_dir):
            raise FileNotFoundError("labels dir not found: " + self.lab_dir)

    def __len__(self):
        return len(self.names)

    def _read_gray(self, path: str) -> np.ndarray:
        if not os.path.isfile(path):
            raise FileNotFoundError("image not found: " + path)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError("imread failed: " + path)
        return img

    def __getitem__(self, idx):
        name = self.names[idx]
        img_path = os.path.join(self.img_dir, name)
        lab_path = os.path.join(self.lab_dir, name)

        im = self._read_gray(img_path)
        lb = self._read_gray(lab_path)

        im = cv2.resize(im, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        lb = cv2.resize(lb, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        im = im.astype(np.float32) / 255.0
        lb = (lb > 0).astype(np.int64)

        x = torch.from_numpy(im).unsqueeze(0)
        y = torch.from_numpy(lb)

        if self.return_name:
            return x, y, name
        return x, y


# -------------------------
# Main DLaST Model
# -------------------------
class DLaST(nn.Module):
    def __init__(
        self,
        seg_backbone: nn.Module,
        num_classes: int,
        img_size: int = 224,
        content_dim: int = 256,
        style_dim: int = 8,
        in_channels: int = 1,
        xattn_heads: int = 8,
        xattn_bidirectional: bool = True
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.img_size = int(img_size)
        self.content_dim = int(content_dim)
        self.style_dim = int(style_dim)
        self.in_channels = int(in_channels)

        self.anatomy_encoder = seg_backbone
        self.vit_hidden_dim = 768
        self.grid_size = self.img_size // 16

        self.feat_proj = nn.Conv2d(self.vit_hidden_dim, self.content_dim, 1, bias=True)
        self.style_proj = nn.Linear(self.style_dim, self.content_dim, bias=False)

        self.dual_task = DualTaskModule(self.content_dim, self.num_classes, self.img_size)

        self.style_enc_source = StyleEncoder(in_ch=self.in_channels, base=32, style_dim=self.style_dim)
        self.style_enc_target = StyleEncoder(in_ch=self.in_channels, base=32, style_dim=self.style_dim)
        self.freq_style_enc_source = StyleEncoder(in_ch=self.in_channels, base=32, style_dim=self.style_dim)
        self.freq_style_enc_target = StyleEncoder(in_ch=self.in_channels, base=32, style_dim=self.style_dim)

        self.cross_attn = CrossAttentionBlock(
            dim=self.vit_hidden_dim, 
            num_heads=xattn_heads, 
            mlp_ratio=4.0,
            bidirectional=xattn_bidirectional
        )

        self.generator = Generator(self.content_dim, self.style_dim, base=64, out_ch=self.in_channels, img_size=self.img_size)

        self.disc_source = PatchDiscriminator(self.in_channels, base=64)
        self.disc_target = PatchDiscriminator(self.in_channels, base=64)
        self.disc_seg = PatchDiscriminator(self.num_classes, base=32)
        self.disc_sdf = PatchDiscriminator(self.num_classes - 1, base=32)

    def _to_3ch_if_needed(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) == 1:
            return x.repeat(1, 3, 1, 1)
        return x

    def _infer_grid(self, n_tokens: int) -> int:
        gs = self.grid_size
        if n_tokens != gs * gs:
            gs2 = int(math.sqrt(n_tokens))
            if gs2 * gs2 == n_tokens:
                return gs2
        return gs

    def _forward_transformer_tokens(self, x: torch.Tensor):
        x3 = self._to_3ch_if_needed(x)

        if hasattr(self.anatomy_encoder, "transformer") and \
           hasattr(self.anatomy_encoder, "decoder") and \
           hasattr(self.anatomy_encoder, "segmentation_head"):
            x_tokens, _, features = self.anatomy_encoder.transformer(x3)
            B, N, H = x_tokens.shape
            gs = self._infer_grid(N)
            return x_tokens, features, gs

        return None, None, None

    def _tokens_to_featmap(self, x_tokens: torch.Tensor, gs: int):
        B, N, H = x_tokens.shape
        assert gs * gs == N, f"Invalid grid size: {gs}x{gs} != {N}"
        
        feat = x_tokens.permute(0, 2, 1).contiguous().view(B, H, gs, gs)
        if feat.shape[1] != self.vit_hidden_dim:
            if feat.shape[1] > self.vit_hidden_dim:
                feat = feat[:, :self.vit_hidden_dim]
            else:
                rep = max(1, self.vit_hidden_dim // feat.shape[1])
                feat = feat.repeat(1, rep, 1, 1)[:, :self.vit_hidden_dim]
        return feat

    def extract_anatomy_feature_with_freq_xattn(self, x_spatial: torch.Tensor, x_freq: torch.Tensor):
        x_tokens_s, features_s, gs_s = self._forward_transformer_tokens(x_spatial)
        x_tokens_f, features_f, gs_f = self._forward_transformer_tokens(x_freq)

        if x_tokens_s is None:
            x3 = self._to_3ch_if_needed(x_spatial)
            seg_logits = self.anatomy_encoder(x3)
            feat = F.interpolate(seg_logits, size=(self.grid_size, self.grid_size), mode="bilinear", align_corners=False)
            rep = max(1, self.vit_hidden_dim // max(1, feat.shape[1]))
            feat = feat.repeat(1, rep, 1, 1)[:, :self.vit_hidden_dim]
            z_a = self.feat_proj(feat)
            return z_a, seg_logits, None, None, None

        if x_tokens_f is None:
            x_tokens_f = x_tokens_s

        Ns = x_tokens_s.shape[1]
        Nf = x_tokens_f.shape[1]
        if Nf != Ns:
            x_tokens_f = F.interpolate(
                x_tokens_f.permute(0, 2, 1),
                size=Ns,
                mode='linear',
                align_corners=False
            ).permute(0, 2, 1)

        gs = gs_s
        x_tokens_fused = self.cross_attn(x_tokens_s, x_tokens_f)
        x_dec = self.anatomy_encoder.decoder(x_tokens_fused, features_s)
        seg_logits = self.anatomy_encoder.segmentation_head(x_dec)

        featmap = self._tokens_to_featmap(x_tokens_fused, gs)
        z_a_fused = self.feat_proj(featmap)

        return z_a_fused, seg_logits, x_tokens_fused, x_tokens_s, x_tokens_f

    def forward(self, x_s, x_t, mode="train") -> Dict[str, torch.Tensor]:
        outputs: Dict[str, torch.Tensor] = {}

        x_s_f = build_freq_view_from_image(x_s)
        x_t_f = build_freq_view_from_image(x_t)
        outputs["x_s_f"] = x_s_f
        outputs["x_t_f"] = x_t_f

        z_a_s, seg_logits_s, tok_s_fused, tok_s, tok_s_freq = self.extract_anatomy_feature_with_freq_xattn(x_s, x_s_f)
        z_a_t, seg_logits_t, tok_t_fused, tok_t, tok_t_freq = self.extract_anatomy_feature_with_freq_xattn(x_t, x_t_f)

        outputs["z_a_s"] = z_a_s
        outputs["z_a_t"] = z_a_t
        outputs["seg_logits_s_backbone"] = seg_logits_s
        outputs["seg_logits_t_backbone"] = seg_logits_t

        if tok_s_fused is not None:
            outputs["tok_s_fused"] = tok_s_fused
            outputs["tok_s"] = tok_s
            outputs["tok_s_freq"] = tok_s_freq
        if tok_t_fused is not None:
            outputs["tok_t_fused"] = tok_t_fused
            outputs["tok_t"] = tok_t
            outputs["tok_t_freq"] = tok_t_freq

        z_m_s = self.style_enc_source(x_s)
        z_m_t = self.style_enc_target(x_t)
        outputs["z_m_s"] = z_m_s
        outputs["z_m_t"] = z_m_t

        z_m_s_f = self.freq_style_enc_source(x_s_f)
        z_m_t_f = self.freq_style_enc_target(x_t_f)
        outputs["z_m_s_f"] = z_m_s_f
        outputs["z_m_t_f"] = z_m_t_f

        seg_pred_s, sdf_pred_s = self.dual_task(z_a_s)
        seg_pred_t, sdf_pred_t = self.dual_task(z_a_t)
        outputs["seg_pred_s"] = seg_pred_s
        outputs["sdf_pred_s"] = sdf_pred_s
        outputs["seg_pred_t"] = seg_pred_t
        outputs["sdf_pred_t"] = sdf_pred_t

        if mode == "eval":
            return outputs

        x_rec_s = self.generator(z_a_s, z_m_s)
        x_rec_t = self.generator(z_a_t, z_m_t)
        outputs["x_rec_s"] = x_rec_s
        outputs["x_rec_t"] = x_rec_t

        x_s2t = self.generator(z_a_s, z_m_t)
        x_t2s = self.generator(z_a_t, z_m_s)
        outputs["x_s2t"] = x_s2t
        outputs["x_t2s"] = x_t2s

        x_s2t_f = build_freq_view_from_image(x_s2t)
        z_a_s2t, _, _, _, _ = self.extract_anatomy_feature_with_freq_xattn(x_s2t, x_s2t_f)
        seg_pred_s2t, sdf_pred_s2t = self.dual_task(z_a_s2t)
        outputs["seg_pred_s2t"] = seg_pred_s2t
        outputs["sdf_pred_s2t"] = sdf_pred_s2t

        return outputs
