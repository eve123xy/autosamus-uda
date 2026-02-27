#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DLAST + AutoSAMUS AutoPrompt pseudo labeling, single-file training script (A version, v2004).

v2004 改动说明（相比 v2003）:
- 将 fda_distanglement_final.py 的 DLaST 解耦逻辑完整并入:
  * StyleEncoder / Generator / DualTaskModule / CrossAttentionBlock / PatchDiscriminator
  * DLaST 模型类（anatomy encoder + freq disentangle + cross-attn + dual task SDF head）
  * SDF 辅助损失（compute_sdf_numpy / compute_sdf_batch / loss_sdf）
  * 频域解耦损失（loss_freq_align / loss_freq_dis / loss_tok_cons）
  * 升级版 fda_source_to_target（中心 fftshift 版本，更精确）
  * build_freq_view_from_image / cosine_ortho
  * DLaST forward 训练流程（x_rec / x_s2t / x_t2s / disc_seg / disc_sdf）
- v2003 所有逻辑保留不变：
  * AutoSAMUS APG 自动 prompt 伪标签生成（build_pseudo_from_autosamus）
  * EMA Teacher / 伪标签 refine / pseudo debug 可视化
  * TransUNet / TinyUNet seg_model 构建
  * ConvDiscriminator / MLPDiscriminator（用于 feat/output domain align）
  * GRL / EdgeAlignmentLoss / ConsistencyLoss / ReconHead
  * FrequencyNoiseAugment / 所有 CLI 参数

使用方式（示例）:
python dlast_autosamus_autoprompt_pseudo_full_A_v2004.py \
  --mode train \
  --source_root /data/BUS_2D \
  --target_root /data/BUSI_2D \
  --pretrained_path /checkpoints/BUS_best_model.pt \
  --output_dir /logs/DLAST_AUTOSAMUS_AUTOPROMPT_V2004 \
  --vit_name R50-ViT-B_16 \
  --img_size 256 \
  --num_classes 2 \
  --batch_size 4 \
  --num_epochs 30 \
  --lr 1.5e-4 \
  --ema_momentum 0.997 \
  --lambda_pseudo 0.35 \
  --lambda_sdf 0.2 \
  --lambda_freq_align 0.1 \
  --lambda_freq_dis 0.05 \
  --lambda_tok_cons 0.0 \
  --pseudo_autosamus_enable \
  --autosamus_ckpt /checkpoints/AutoSAMUS.pth \
  --autosamus_vit vit_b \
  --autosamus_encoder_input_size 256 \
  --pseudo_conf_thr 0.85 \
  --pseudo_min_fg_pixels 256 \
  --pseudo_min_mask_ratio 0.005 \
  --use_amp
"""

from __future__ import annotations

import os
import sys
import math
import time
import json
import copy
import random
import argparse
import traceback
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    from scipy.ndimage import distance_transform_edt as _scipy_edt
    _SCIPY_OK = True
except Exception:
    _SCIPY_OK = False

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

try:
    from PIL import Image
except Exception:
    Image = None

# =============================================================================
# 0) 基础工具
# =============================================================================

def log_print(msg: str, flush: bool = True) -> None:
    print(msg, flush=flush)

def ensure_dir(p: str) -> None:
    if p is None:
        return
    if len(str(p)) == 0:
        return
    os.makedirs(p, exist_ok=True)

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def human_time(seconds: float) -> str:
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.1f}s"
    m = int(seconds // 60)
    s = seconds - 60 * m
    if m < 60:
        return f"{m:d}m{s:.0f}s"
    h = int(m // 60)
    m2 = m - 60 * h
    return f"{h:d}h{m2:d}m"

def add_to_syspath(path: str) -> None:
    if path is None:
        return
    p = os.path.abspath(path)
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

def safe_torch_load(path: str, map_location: str = "cpu") -> Any:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return torch.load(path, map_location=map_location)

def strip_module_prefix(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if k.startswith("module."):
            out[k[7:]] = v
        else:
            out[k] = v
    return out

def unwrap_ckpt(ckpt_obj: Any) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt_obj, dict) and "model" in ckpt_obj and isinstance(ckpt_obj["model"], dict):
        return ckpt_obj["model"]
    if isinstance(ckpt_obj, dict) and "state_dict" in ckpt_obj and isinstance(ckpt_obj["state_dict"], dict):
        return ckpt_obj["state_dict"]
    if isinstance(ckpt_obj, dict):
        looks_like_state = True
        for k, v in ckpt_obj.items():
            if not isinstance(k, str):
                looks_like_state = False
                break
            if not torch.is_tensor(v):
                looks_like_state = False
                break
        if looks_like_state:
            return ckpt_obj
    raise RuntimeError("无法从 checkpoint 对象解析出 state_dict")

def sanity_print_versions() -> None:
    try:
        import torch as _t
        log_print("torch version: " + str(_t.__version__))
    except Exception:
        pass
    try:
        import torchvision as _tv
        log_print("torchvision version: " + str(_tv.__version__))
    except Exception:
        pass

# =============================================================================
# 1) 数据集
# =============================================================================

def read_list(list_path: str) -> List[str]:
    if not os.path.isfile(list_path):
        raise FileNotFoundError(list_path)
    items: List[str] = []
    with open(list_path, "r", encoding="utf-8") as f:
        for line in f:
            x = line.strip()
            if len(x) > 0:
                items.append(x)
    return items

def pil_open_rgb(path: str) -> np.ndarray:
    if Image is None:
        raise RuntimeError("PIL 不可用")
    img = Image.open(path).convert("RGB")
    return np.array(img)

def pil_open_mask(path: str) -> np.ndarray:
    if Image is None:
        raise RuntimeError("PIL 不可用")
    m = Image.open(path)
    if m.mode != "L":
        m = m.convert("L")
    return np.array(m)

def resize_np_img(img: np.ndarray, size: int) -> np.ndarray:
    if Image is None:
        raise RuntimeError("PIL 不可用")
    im = Image.fromarray(img)
    im = im.resize((size, size), resample=Image.BILINEAR)
    return np.array(im)

def resize_np_mask(mask: np.ndarray, size: int) -> np.ndarray:
    if Image is None:
        raise RuntimeError("PIL 不可用")
    im = Image.fromarray(mask)
    im = im.resize((size, size), resample=Image.NEAREST)
    return np.array(im)

def normalize_img01(img: np.ndarray) -> np.ndarray:
    return (img.astype(np.float32) / 255.0)

def to_tensor_img(img01: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(img01).permute(2, 0, 1).contiguous()

def to_tensor_mask(mask01: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(mask01.astype(np.int64)).contiguous()

def random_hflip(img: np.ndarray, mask: Optional[np.ndarray], p: float) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if random.random() < p:
        img2 = np.ascontiguousarray(img[:, ::-1, :])
        if mask is None:
            return img2, None
        mask2 = np.ascontiguousarray(mask[:, ::-1])
        return img2, mask2
    return img, mask

def random_rotate_90(img: np.ndarray, mask: Optional[np.ndarray], p: float) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if random.random() < p:
        k = random.randint(0, 3)
        img2 = np.ascontiguousarray(np.rot90(img, k, axes=(0, 1)))
        if mask is None:
            return img2, None
        mask2 = np.ascontiguousarray(np.rot90(mask, k, axes=(0, 1)))
        return img2, mask2
    return img, mask

@dataclass
class AugConfig:
    size: int
    hflip_p: float = 0.5
    rot90_p: float = 0.5

class SegListDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        split_list: str,
        img_size: int,
        with_mask: bool,
        aug: Optional[AugConfig],
        domain_name: str,
    ) -> None:
        super().__init__()
        self.data_root = data_root
        self.split_list = split_list
        self.img_size = int(img_size)
        self.with_mask = bool(with_mask)
        self.aug = aug
        self.domain_name = domain_name

        list_path = os.path.join(data_root, "lists", split_list)
        self.items = read_list(list_path)

        self.img_dir = os.path.join(data_root, "images")
        self.mask_dir = os.path.join(data_root, "masks")

        if not os.path.isdir(self.img_dir):
            raise FileNotFoundError(self.img_dir)
        if self.with_mask and (not os.path.isdir(self.mask_dir)):
            raise FileNotFoundError(self.mask_dir)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        name = self.items[idx]
        img_path = os.path.join(self.img_dir, name)
        img = pil_open_rgb(img_path)
        mask = None

        if self.with_mask:
            mask_path = os.path.join(self.mask_dir, name)
            if not os.path.isfile(mask_path):
                alt = os.path.splitext(name)[0] + ".png"
                mask_path2 = os.path.join(self.mask_dir, alt)
                if os.path.isfile(mask_path2):
                    mask_path = mask_path2
                else:
                    raise FileNotFoundError(mask_path)
            mask = pil_open_mask(mask_path)

        if self.aug is not None:
            img, mask = random_hflip(img, mask, self.aug.hflip_p)
            img, mask = random_rotate_90(img, mask, self.aug.rot90_p)

        img = resize_np_img(img, self.img_size)
        x = to_tensor_img(normalize_img01(img))

        out: Dict[str, Any] = {"name": name, "image": x, "domain": self.domain_name}

        if self.with_mask:
            assert mask is not None
            mask = resize_np_mask(mask, self.img_size)
            if mask.max() > 1:
                mask = (mask > 127).astype(np.uint8)
            out["mask"] = to_tensor_mask(mask)

        return out

def sanity_check_lists(data_root: str) -> None:
    lst_dir = os.path.join(data_root, "lists")
    img_dir = os.path.join(data_root, "images")
    if not os.path.isdir(lst_dir):
        raise FileNotFoundError(lst_dir)
    if not os.path.isdir(img_dir):
        raise FileNotFoundError(img_dir)
    for s in ["train.txt", "val.txt"]:
        p = os.path.join(lst_dir, s)
        if not os.path.isfile(p):
            raise FileNotFoundError(p)

# =============================================================================
# 2) GRL 与判别器
# =============================================================================

class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd: float):
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None

def grl(x: torch.Tensor, lambd: float) -> torch.Tensor:
    return GradReverse.apply(x, lambd)

class ConvDiscriminator(nn.Module):
    def __init__(self, in_ch: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        x = self.net(feat).flatten(1)
        return self.head(x)

class MLPDiscriminator(nn.Module):
    def __init__(self, in_ch: int, hidden: int = 256) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(in_ch, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pool(x).flatten(1)
        z = F.relu(self.fc1(z), inplace=True)
        return self.fc2(z)

# =============================================================================
# 3) segmentation model (TransUNet / TinyUNet fallback)
# =============================================================================

def try_import_transunet() -> Optional[Dict[str, Any]]:
    try:
        import importlib
        mod = importlib.import_module("networks.vit_seg_modeling")
        VisionTransformer = getattr(mod, "VisionTransformer")
        CONFIGS = getattr(mod, "CONFIGS", None)
        if CONFIGS is None:
            CONFIGS = getattr(mod, "CONFIGS_ViT_seg")
        return {"VisionTransformer": VisionTransformer, "CONFIGS": CONFIGS}
    except Exception:
        return None

class TinyUNet(nn.Module):
    def __init__(self, in_ch: int = 3, num_classes: int = 2, base: int = 32) -> None:
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_ch, base, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(base, base, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = nn.Sequential(
            nn.Conv2d(base, base * 2, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(base * 2, base * 2, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = nn.Sequential(
            nn.Conv2d(base * 2, base * 4, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(base * 4, base * 4, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.pool3 = nn.MaxPool2d(2)
        self.bot = nn.Sequential(
            nn.Conv2d(base * 4, base * 8, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(base * 8, base * 8, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = nn.Sequential(
            nn.Conv2d(base * 8, base * 4, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(base * 4, base * 4, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(base * 4, base * 2, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(base * 2, base * 2, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(base * 2, base, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(base, base, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(base, num_classes, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bot(self.pool3(e3))
        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        out = self.head(d1)
        return {"seg": out, "feat": d3}

def build_seg_model(args: argparse.Namespace, device: torch.device) -> nn.Module:
    tu = try_import_transunet()
    if tu is None:
        log_print("WARN: TransUNet import failed, using TinyUNet fallback")
        return TinyUNet(in_ch=3, num_classes=args.num_classes, base=32).to(device)

    VisionTransformer = tu["VisionTransformer"]
    CONFIGS = tu["CONFIGS"]

    if args.vit_name not in CONFIGS:
        raise ValueError("vit_name not in CONFIGS: " + str(args.vit_name))

    config = CONFIGS[args.vit_name]
    config.n_classes = args.num_classes

    if hasattr(config, "patches") and hasattr(config.patches, "grid"):
        g = config.patches.grid
        bad = (g is None)
        if isinstance(g, (list, tuple)) and len(g) == 2:
            try:
                bad = bad or (int(g[0]) <= 0) or (int(g[1]) <= 0)
            except Exception:
                bad = True
        if bad:
            gg = int(args.img_size // 16)
            if gg <= 0:
                gg = 14
            config.patches.grid = (gg, gg)

    model = VisionTransformer(config, img_size=args.img_size, num_classes=args.num_classes).to(device)
    return model

def forward_seg(model: nn.Module, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    out = model(x)
    if torch.is_tensor(out):
        logits = out
        feat = out
        return logits, feat
    if isinstance(out, dict):
        if "seg" in out and "feat" in out:
            return out["seg"], out["feat"]
        if "logits" in out and "features" in out:
            return out["logits"], out["features"]
        if "out" in out:
            logits = out["out"]
            return logits, logits
    if isinstance(out, (list, tuple)) and len(out) >= 2:
        return out[0], out[1]
    raise RuntimeError("无法解析 segmentation 模型输出")

def load_seg_pretrained(seg_model: nn.Module, path: str) -> None:
    if path is None or len(str(path)) == 0:
        log_print("WARN: pretrained_path empty, skip")
        return
    ckpt = safe_torch_load(path, map_location="cpu")
    if isinstance(ckpt, dict):
        if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            state = ckpt["state_dict"]
        elif "model" in ckpt and isinstance(ckpt["model"], dict):
            state = ckpt["model"]
        elif "net" in ckpt and isinstance(ckpt["net"], dict):
            state = ckpt["net"]
        else:
            state = ckpt
    else:
        raise RuntimeError("unsupported checkpoint format")

    state = strip_module_prefix(state)
    msd = seg_model.state_dict()

    filtered: Dict[str, torch.Tensor] = {}
    skipped: List[Tuple[str, Tuple[int, ...], Tuple[int, ...]]] = []

    for k, v in state.items():
        if k not in msd:
            continue
        try:
            if tuple(msd[k].shape) == tuple(v.shape):
                filtered[k] = v
            else:
                skipped.append((k, tuple(v.shape), tuple(msd[k].shape)))
        except Exception:
            continue

    msg = seg_model.load_state_dict(filtered, strict=False)
    log_print("loaded pretrained: " + str(path))
    log_print("missing: " + str(len(msg.missing_keys)) + " unexpected: " + str(len(msg.unexpected_keys)) + " matched: " + str(len(filtered)))
    if len(skipped) > 0:
        for (k, s0, s1) in skipped[:10]:
            log_print("skip mismatched key: " + str(k) + " ckpt=" + str(s0) + " model=" + str(s1))
        if len(skipped) > 10:
            log_print("skip mismatched key: ... (" + str(len(skipped) - 10) + " more)")

# =============================================================================
# 4) loss 与指标
# =============================================================================

def dice_loss_soft(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.softmax(logits, dim=1)
    fg = probs[:, 1, :, :]
    tgt = targets.float()
    inter = (fg * tgt).sum(dim=(1, 2))
    union = fg.sum(dim=(1, 2)) + tgt.sum(dim=(1, 2))
    dice = (2.0 * inter + eps) / (union + eps)
    return 1.0 - dice.mean()

def ce_loss_masked(logits: torch.Tensor, targets: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    loss = F.cross_entropy(logits, targets, reduction="none")
    if mask is None:
        return loss.mean()
    m = mask.float()
    loss = loss * m
    denom = m.sum().clamp_min(1.0)
    return loss.sum() / denom

@torch.no_grad()
def binary_metrics_from_logits(logits: torch.Tensor, y: torch.Tensor, threshold: float = 0.5) -> Dict[str, torch.Tensor]:
    prob = torch.softmax(logits, dim=1)[:, 1, :, :]
    pred = (prob >= float(threshold)).float()
    tgt = (y == 1).float()

    tp = (pred * tgt).sum(dim=(1, 2))
    fp = (pred * (1.0 - tgt)).sum(dim=(1, 2))
    fn = ((1.0 - pred) * tgt).sum(dim=(1, 2))

    dice = (2.0 * tp + 1e-6) / (2.0 * tp + fp + fn + 1e-6)
    iou = (tp + 1e-6) / (tp + fp + fn + 1e-6)
    prec = (tp + 1e-6) / (tp + fp + 1e-6)
    rec = (tp + 1e-6) / (tp + fn + 1e-6)

    return {"dice": dice, "iou": iou, "precision": prec, "recall": rec}

@torch.no_grad()
def evaluate_seg_full(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    dices: List[float] = []
    ious: List[float] = []
    precs: List[float] = []
    recs: List[float] = []

    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch.get("mask", None)
        if y is None:
            continue
        y = y.to(device, non_blocking=True).long()
        logits, _ = forward_seg(model, x)
        m = binary_metrics_from_logits(logits, y, threshold=0.5)
        dices.extend(m["dice"].detach().cpu().tolist())
        ious.extend(m["iou"].detach().cpu().tolist())
        precs.extend(m["precision"].detach().cpu().tolist())
        recs.extend(m["recall"].detach().cpu().tolist())

    if len(dices) == 0:
        return {"dice": 0.0, "iou": 0.0, "precision": 0.0, "recall": 0.0}

    return {
        "dice": float(np.mean(dices)),
        "iou": float(np.mean(ious)),
        "precision": float(np.mean(precs)),
        "recall": float(np.mean(recs)),
    }

# =============================================================================
# 5) EMA
# =============================================================================

def copy_model(model: nn.Module) -> nn.Module:
    return copy.deepcopy(model)

class EMATeacher:
    def __init__(self, model: nn.Module, momentum: float) -> None:
        self.momentum = float(momentum)
        self.ema = copy_model(model)
        for p in self.ema.parameters():
            p.requires_grad = False
        self.ema.eval()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        m = self.momentum
        sd = model.state_dict()
        ed = self.ema.state_dict()
        for k in ed.keys():
            if k not in sd:
                continue
            if ed[k].dtype.is_floating_point:
                ed[k].mul_(m).add_(sd[k].detach(), alpha=1.0 - m)
            else:
                ed[k].copy_(sd[k])

# =============================================================================
# 6) AutoSAMUS pseudo  (v2003 逻辑，保留不变)
# =============================================================================

def import_autosamus_registry() -> Any:
    from models.segment_anything_samus_autoprompt.build_samus import autosamus_model_registry
    return autosamus_model_registry

def build_autosamus_model_strict(args: argparse.Namespace, ckpt_path: str, device: torch.device) -> nn.Module:
    autosamus_model_registry = import_autosamus_registry()
    if args.autosamus_vit not in autosamus_model_registry:
        raise ValueError("autosamus_vit not in registry: " + str(args.autosamus_vit))

    class A:
        pass
    a = A()
    a.encoder_input_size = int(args.autosamus_encoder_input_size)

    model = autosamus_model_registry[args.autosamus_vit](a, checkpoint=None)

    ckpt = safe_torch_load(ckpt_path, map_location="cpu")
    state = strip_module_prefix(unwrap_ckpt(ckpt))
    model.load_state_dict(state, strict=True)

    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model

def logits_to_box_xyxy(logits: torch.Tensor, margin: int = 8, thr: float = 0.5) -> torch.Tensor:
    # 保留此函数，不再在 pseudo 生成中使用，但其他地方可能用到
    probs = torch.softmax(logits, dim=1)[:, 1, :, :]
    B, H, W = probs.shape
    boxes = torch.zeros((B, 4), device=logits.device, dtype=torch.float32)
    for i in range(B):
        m = probs[i] > thr
        if m.sum().item() <= 0:
            boxes[i] = torch.tensor([0, 0, W - 1, H - 1], device=logits.device, dtype=torch.float32)
            continue
        ys, xs = torch.where(m)
        x1 = int(xs.min().item())
        x2 = int(xs.max().item())
        y1 = int(ys.min().item())
        y2 = int(ys.max().item())
        x1 = max(0, x1 - margin)
        y1 = max(0, y1 - margin)
        x2 = min(W - 1, x2 + margin)
        y2 = min(H - 1, y2 + margin)
        boxes[i] = torch.tensor([x1, y1, x2, y2], device=logits.device, dtype=torch.float32)
    return boxes

@torch.no_grad()
def autosamus_forward_masks(
    autosamus: nn.Module,
    images: torch.Tensor,
    boxes_xyxy: Optional[torch.Tensor],
) -> torch.Tensor:
    """
    调用 AutoSAMUS 生成 mask。
    boxes_xyxy=None 时让 APG 自动生成 prompt，不依赖任何外部信息。
    """
    pred = None
    try:
        pred = autosamus(images, None, boxes_xyxy)
    except Exception:
        try:
            pred = autosamus(images, boxes_xyxy)
        except Exception:
            dummy_pt = (None, None)
            pred = autosamus(images, dummy_pt, boxes_xyxy)

    if isinstance(pred, dict):
        if "masks" in pred and torch.is_tensor(pred["masks"]):
            out = pred["masks"]
        elif "masks1" in pred and torch.is_tensor(pred["masks1"]):
            out = pred["masks1"]
        elif "low_res_logits" in pred and torch.is_tensor(pred["low_res_logits"]):
            out = pred["low_res_logits"]
        else:
            raise RuntimeError("AutoSAMUS 输出 dict 但没有 masks 或 low_res_logits")
    elif torch.is_tensor(pred):
        out = pred
    elif isinstance(pred, (list, tuple)) and len(pred) > 0 and torch.is_tensor(pred[0]):
        out = pred[0]
    else:
        raise RuntimeError("无法解析 AutoSAMUS 输出")

    if out.dim() == 3:
        out = out.unsqueeze(1)
    if out.dim() == 4 and out.shape[1] > 1:
        out = out[:, 0:1, :, :]
    return out

# =============================================================================
# ★ v2003 核心改动：build_pseudo_from_autosamus
#   APG 直接自动生成 prompt，不依赖 teacher logits 提取 bbox
# =============================================================================

@torch.no_grad()
def build_pseudo_from_autosamus(
    autosamus: nn.Module,
    x_t: torch.Tensor,
    teacher_logits: torch.Tensor,
    conf_thr: float,
    min_fg_pixels: int,
    min_mask_ratio: float,
    box_margin: int,  # 保留参数签名，此版本不使用
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """
    v2003: AutoSAMUS APG 直接生成伪标签，不依赖 Teacher 生成 prompt。
    teacher_logits 仅用于对齐输出的 H, W。
    """
    B, C, H, W = teacher_logits.shape

    # APG 自动生成 prompt 并分割，不传任何外部 bbox
    masks_logits = autosamus_forward_masks(autosamus, x_t, boxes_xyxy=None)
    mask_prob = torch.sigmoid(masks_logits[:, 0, :, :])

    # 对齐到 seg_t 的空间尺寸，保证 CE loss 不报 shape mismatch
    if mask_prob.shape[-2] != H or mask_prob.shape[-1] != W:
        mask_prob = F.interpolate(
            mask_prob.unsqueeze(1), size=(H, W),
            mode="bilinear", align_corners=False
        )[:, 0, :, :]

    pseudo = (mask_prob >= float(conf_thr)).long()

    fg_pixels = pseudo.sum(dim=(1, 2))
    mask_ratio = fg_pixels.float() / float(H * W)

    keep = (fg_pixels >= int(min_fg_pixels)) & (mask_ratio >= float(min_mask_ratio))
    keep_mask = keep.float().view(B, 1, 1).expand(B, H, W)

    dbg = {
        "keep": keep.float(),
        "fg_pixels": fg_pixels.float(),
        "mask_ratio": mask_ratio.float(),
        "prob_mean": mask_prob.mean(dim=(1, 2)),
        "prob_max": mask_prob.amax(dim=(1, 2)),
    }
    return pseudo, keep_mask, dbg

# =============================================================================
# 7) 频域工具 (升级版：来自 fda_distanglement_final.py，支持中心 fftshift)
# =============================================================================

def _fftshift2d(x: torch.Tensor) -> torch.Tensor:
    H = x.shape[-2]
    W = x.shape[-1]
    return torch.roll(torch.roll(x, shifts=(H // 2), dims=-2), shifts=(W // 2), dims=-1)

def _ifftshift2d(x: torch.Tensor) -> torch.Tensor:
    H = x.shape[-2]
    W = x.shape[-1]
    return torch.roll(torch.roll(x, shifts=(-(H // 2)), dims=-2), shifts=(-(W // 2)), dims=-1)

def _make_low_freq_mask(H: int, W: int, beta: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    cy = H // 2
    cx = W // 2
    yy = torch.arange(H, device=device, dtype=dtype).view(H, 1).expand(H, W)
    xx = torch.arange(W, device=device, dtype=dtype).view(1, W).expand(H, W)
    dist2 = (yy - float(cy)) ** 2 + (xx - float(cx)) ** 2
    r = float(beta) * float(min(H, W)) * 0.5
    mask = (dist2 <= (r * r)).to(dtype)
    return mask.view(1, 1, H, W)

@torch.no_grad()
def fda_source_to_target(
    x_s: torch.Tensor,
    x_t: torch.Tensor,
    low: float = 0.0,   # 兼容旧接口参数（不使用）
    high: float = 0.25, # 兼容旧接口参数（不使用）
    alpha: float = 1.0, # 兼容旧接口参数（不使用）
    beta: float = 0.1,  # 新版 low-freq 半径比例
) -> torch.Tensor:
    """
    升级版 FDA：使用 fftshift 精确中心低频掩码替换。
    x_s, x_t: (B,C,H,W) in [0,1]
    兼容旧调用签名 fda_source_to_target(x_s, x_t, low=..., high=..., alpha=...)。
    若 beta 未指定则取 high 作为 beta（向后兼容）。
    """
    if x_s.dim() != 4 or x_t.dim() != 4:
        raise ValueError("fda_source_to_target expects 4D tensors (B,C,H,W)")

    # 向后兼容：若调用旧接口使用 high 作为 beta
    effective_beta = beta if beta != 0.1 else high

    B, C, H, W = x_s.shape
    if x_t.shape[2] != H or x_t.shape[3] != W:
        x_t = F.interpolate(x_t, size=(H, W), mode="bilinear", align_corners=False)

    orig_dtype = x_s.dtype
    device = x_s.device

    with torch.cuda.amp.autocast(enabled=False):
        xs = x_s.float().clamp(0.0, 1.0)
        xt = x_t.float().clamp(0.0, 1.0)

        fft_s = torch.fft.fft2(xs, norm="ortho")
        fft_t = torch.fft.fft2(xt, norm="ortho")

        amp_s = torch.abs(fft_s)
        pha_s = torch.angle(fft_s)
        amp_t = torch.abs(fft_t)

        amp_s_shift = _fftshift2d(amp_s)
        amp_t_shift = _fftshift2d(amp_t)

        mask = _make_low_freq_mask(H, W, beta=float(effective_beta), device=device, dtype=amp_s_shift.dtype)
        if mask.shape[1] != C:
            mask = mask.repeat(1, C, 1, 1)

        amp_s_shift = amp_s_shift * (1.0 - mask) + amp_t_shift * mask
        amp_s_new = _ifftshift2d(amp_s_shift)

        real = amp_s_new * torch.cos(pha_s)
        imag = amp_s_new * torch.sin(pha_s)
        fft_new = torch.complex(real, imag)

        x_new = torch.fft.ifft2(fft_new, norm="ortho").real
        x_new = x_new.clamp(0.0, 1.0)

    return x_new.to(orig_dtype)

def fft_amplitude_phase(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """x: (B,C,H,W)。强制 FP32 避免 cuFFT half precision 问题。"""
    orig_dtype = x.dtype
    with torch.cuda.amp.autocast(enabled=False):
        x_fp32 = x.float()
        fft = torch.fft.fft2(x_fp32, norm="ortho")
        amp = torch.abs(fft)
        phase = torch.angle(fft)
    return amp.to(orig_dtype), phase.to(orig_dtype)

def build_freq_view_from_image(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """将图像变换为频域视图（log amplitude + per-sample normalize），保持空间尺寸。"""
    amp, _ = fft_amplitude_phase(x)
    amp = torch.log(amp + eps)
    mean = amp.mean(dim=(2, 3), keepdim=True)
    std = amp.std(dim=(2, 3), keepdim=True)
    return (amp - mean) / (std + eps)

def cosine_ortho(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """使两个向量尽量正交（余弦相似度绝对值最小化）。"""
    a = F.normalize(a, dim=1)
    b = F.normalize(b, dim=1)
    return (a * b).sum(dim=1).abs().mean()

# =============================================================================
# 8) FrequencyNoiseAugment（v2003 保留）
# =============================================================================

class FrequencyNoiseAugment(nn.Module):
    def __init__(
        self,
        mode: str = "mult",
        noise_std: float = 0.10,
        band_low: float = 0.2,
        band_high: float = 1.0,
        keep_dc: bool = True,
        clip_image: bool = True,
        per_channel: bool = True,
    ) -> None:
        super().__init__()
        self.mode = str(mode)
        self.noise_std = float(noise_std)
        self.band_low = float(band_low)
        self.band_high = float(band_high)
        self.keep_dc = bool(keep_dc)
        self.clip_image = bool(clip_image)
        self.per_channel = bool(per_channel)

    def _radial_mask(self, h: int, w: int, low: float, high: float, device: torch.device) -> torch.Tensor:
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, steps=h, device=device),
            torch.linspace(-1.0, 1.0, steps=w, device=device),
            indexing="ij",
        )
        rr = torch.sqrt(xx * xx + yy * yy)
        m = (rr >= float(low)) & (rr <= float(high))
        return m.float()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.noise_std <= 0:
            return x
        B, C, H, W = x.shape
        device = x.device

        with torch.cuda.amp.autocast(enabled=False):
            x_fp32 = x.float()
            X = torch.fft.fft2(x_fp32, dim=(-2, -1))
            A = torch.abs(X)
            P = torch.angle(X)

            m = self._radial_mask(H, W, self.band_low, self.band_high, device).view(1, 1, H, W)
            if self.keep_dc:
                m = m.clone()
                m[:, :, H // 2, W // 2] = 0.0

            if self.per_channel:
                noise = torch.randn((B, C, H, W), device=device) * self.noise_std
            else:
                noise = torch.randn((B, 1, H, W), device=device) * self.noise_std

            if self.mode == "mult":
                A2 = A * (1.0 + noise * m)
            elif self.mode == "add":
                A2 = A + noise * m
            else:
                A2 = A

            X2 = A2 * torch.exp(1j * P)
            x2 = torch.fft.ifft2(X2, dim=(-2, -1)).real
            if self.clip_image:
                x2 = x2.clamp(0.0, 1.0)

        return x2.to(x.dtype)

# =============================================================================
# 9) SDF 辅助损失（来自 fda_distanglement_final.py）
# =============================================================================

def compute_sdf_numpy(mask: np.ndarray, normalize: bool = True) -> np.ndarray:
    """单张 binary mask 的 SDF。需要 scipy。"""
    if not _SCIPY_OK:
        return np.zeros_like(mask, dtype=np.float32)
    pos_mask = (mask > 0).astype(np.uint8)
    neg_mask = 1 - pos_mask
    pos_dist = _scipy_edt(pos_mask).astype(np.float32)
    neg_dist = _scipy_edt(neg_mask).astype(np.float32)
    sdf = neg_dist - pos_dist
    if normalize:
        sdf = np.tanh(sdf / 10.0)
    return sdf

@torch.no_grad()
def compute_sdf_batch(masks: torch.Tensor, num_classes: int) -> torch.Tensor:
    """
    masks: (B,H,W) int64 with {0,...,K-1}
    returns: (B, K-1, H, W) SDF tensor
    """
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

# =============================================================================
# 10) DLaST 相关网络模块（来自 fda_distanglement_final.py）
# =============================================================================

class ConvBnRelu(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, s, p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

class StyleEncoder(nn.Module):
    """将单通道图像编码为低维 style vector。"""
    def __init__(self, in_ch: int = 1, base: int = 32, style_dim: int = 8) -> None:
        super().__init__()
        self.convs = nn.Sequential(
            ConvBnRelu(in_ch, base, 3, 2, 1),
            ConvBnRelu(base, base * 2, 3, 2, 1),
            ConvBnRelu(base * 2, base * 4, 3, 2, 1),
            ConvBnRelu(base * 4, base * 4, 3, 2, 1),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(base * 4, style_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.convs(x)
        feat = self.pool(feat).flatten(1)
        return self.fc(feat)

class Generator(nn.Module):
    """content + style -> 重建图像（单/多通道）。"""
    def __init__(self, content_dim: int = 256, style_dim: int = 8, base: int = 64, out_ch: int = 1, img_size: int = 224) -> None:
        super().__init__()
        self.img_size = int(img_size)
        self.fc = nn.Sequential(
            nn.Linear(content_dim + style_dim, base * 8 * 7 * 7),
            nn.ReLU(inplace=True),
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

    def forward(self, z_content: torch.Tensor, z_style: torch.Tensor) -> torch.Tensor:
        z = torch.cat([z_content, z_style], dim=1)
        feat = self.fc(z).view(z.size(0), -1, 7, 7)
        img = self.deconv(feat)
        if img.shape[-1] != self.img_size or img.shape[-2] != self.img_size:
            img = F.interpolate(img, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        return img

class DualTaskModule(nn.Module):
    """同时输出 seg logits 和 SDF prediction。"""
    def __init__(self, in_channels: int, num_classes: int, img_size: int = 224) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.img_size = int(img_size)

        self.seg_head = nn.Sequential(
            nn.Conv2d(in_channels, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, self.num_classes, 1),
        )
        self.sdf_head = nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, max(1, self.num_classes - 1), 1),
            nn.Tanh(),
        )

    def forward(self, z_a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        seg = self.seg_head(z_a)
        seg = F.interpolate(seg, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        sdf = self.sdf_head(z_a)
        sdf = F.interpolate(sdf, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        return seg, sdf

class PatchDiscriminator(nn.Module):
    def __init__(self, in_channels: int, base: int = 64) -> None:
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
            nn.Conv2d(base * 8, 1, 4, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

class CrossAttentionBlock(nn.Module):
    """Spatial → Freq cross attention（token 空间）。"""
    def __init__(self, dim: int = 768, num_heads: int = 8, mlp_ratio: float = 4.0,
                 attn_drop: float = 0.0, proj_drop: float = 0.0) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)

        self.norm_q = nn.LayerNorm(self.dim)
        self.norm_kv = nn.LayerNorm(self.dim)
        self.attn = nn.MultiheadAttention(self.dim, self.num_heads, dropout=attn_drop, batch_first=True)
        self.proj_drop = nn.Dropout(proj_drop)

        hidden = int(self.dim * mlp_ratio)
        self.norm2 = nn.LayerNorm(self.dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.dim, hidden),
            nn.GELU(),
            nn.Dropout(proj_drop),
            nn.Linear(hidden, self.dim),
            nn.Dropout(proj_drop),
        )

    def forward(self, q_tokens: torch.Tensor, kv_tokens: torch.Tensor) -> torch.Tensor:
        q = self.norm_q(q_tokens)
        kv = self.norm_kv(kv_tokens)
        attn_out, _ = self.attn(q, kv, kv, need_weights=False)
        x = q_tokens + self.proj_drop(attn_out)
        x = x + self.mlp(self.norm2(x))
        return x

# =============================================================================
# 11) DLaST 主模型（来自 fda_distanglement_final.py）
# =============================================================================

class DLaST(nn.Module):
    """
    Disentangled Learning with Anatomy + Style + Frequency。
    以 TransUNet backbone 为 anatomy encoder，
    额外引入 StyleEncoder、CrossAttention freq fusion、Generator、DualTask SDF head。
    """
    def __init__(
        self,
        seg_backbone: nn.Module,
        num_classes: int,
        img_size: int = 256,
        content_dim: int = 256,
        style_dim: int = 8,
        in_channels: int = 3,
        xattn_heads: int = 8,
    ) -> None:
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

        # style -> content 空间投影（用于 freq_dis loss）
        self.style_proj = nn.Linear(self.style_dim, self.content_dim, bias=False)
        self.style_proj_f = nn.Linear(self.style_dim, self.content_dim, bias=False)

        self.dual_task = DualTaskModule(self.content_dim, self.num_classes, self.img_size)

        self.style_enc_source = StyleEncoder(in_ch=self.in_channels, base=32, style_dim=self.style_dim)
        self.style_enc_target = StyleEncoder(in_ch=self.in_channels, base=32, style_dim=self.style_dim)

        self.freq_style_enc_source = StyleEncoder(in_ch=self.in_channels, base=32, style_dim=self.style_dim)
        self.freq_style_enc_target = StyleEncoder(in_ch=self.in_channels, base=32, style_dim=self.style_dim)

        self.cross_attn = CrossAttentionBlock(dim=self.vit_hidden_dim, num_heads=xattn_heads, mlp_ratio=4.0)

        self.generator = Generator(self.content_dim, self.style_dim, base=64, out_ch=self.in_channels, img_size=self.img_size)

        # patch discriminators for image translation
        self.disc_source = PatchDiscriminator(self.in_channels, base=64)
        self.disc_target = PatchDiscriminator(self.in_channels, base=64)

        # output-space discriminators
        self.disc_seg = PatchDiscriminator(self.num_classes, base=32)
        self.disc_sdf = PatchDiscriminator(max(1, self.num_classes - 1), base=32)

    # ------------------------------------------------------------------
    # 内部辅助
    # ------------------------------------------------------------------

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

    def _forward_transformer_tokens(
        self, x: torch.Tensor
    ) -> Tuple[Optional[torch.Tensor], Optional[Any], int]:
        """
        尝试提取 TransUNet 内部 ViT tokens。
        返回 (x_tokens [B,N,768], features, gs)，失败返回 (None, None, 0)。
        """
        x3 = self._to_3ch_if_needed(x)
        if (
            hasattr(self.anatomy_encoder, "transformer")
            and hasattr(self.anatomy_encoder, "decoder")
            and hasattr(self.anatomy_encoder, "segmentation_head")
        ):
            x_tokens, _, features = self.anatomy_encoder.transformer(x3)
            B, N, H = x_tokens.shape
            gs = self._infer_grid(N)
            return x_tokens, features, gs
        return None, None, 0

    def _tokens_to_featmap(self, x_tokens: torch.Tensor, gs: int) -> torch.Tensor:
        B, N, H = x_tokens.shape
        feat = x_tokens.permute(0, 2, 1).contiguous().view(B, H, gs, gs)
        if feat.shape[1] != self.vit_hidden_dim:
            if feat.shape[1] > self.vit_hidden_dim:
                feat = feat[:, :self.vit_hidden_dim]
            else:
                rep = max(1, self.vit_hidden_dim // feat.shape[1])
                feat = feat.repeat(1, rep, 1, 1)[:, :self.vit_hidden_dim]
        return feat

    def extract_anatomy_feature_with_freq_xattn(
        self, x_spatial: torch.Tensor, x_freq: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        返回 (z_a, seg_logits, tok_fused, tok_s, tok_f)
        """
        x_tokens_s, features_s, gs_s = self._forward_transformer_tokens(x_spatial)
        x_tokens_f, features_f, gs_f = self._forward_transformer_tokens(x_freq)

        # fallback：backbone 不支持 token 提取时直接用 forward 输出
        if x_tokens_s is None:
            x3 = self._to_3ch_if_needed(x_spatial)
            seg_logits = self.anatomy_encoder(x3)
            if isinstance(seg_logits, dict):
                seg_logits = seg_logits.get("seg", next(iter(seg_logits.values())))
            feat = F.interpolate(seg_logits, size=(self.grid_size, self.grid_size), mode="bilinear", align_corners=False)
            rep = max(1, self.vit_hidden_dim // max(1, feat.shape[1]))
            feat = feat.repeat(1, rep, 1, 1)[:, :self.vit_hidden_dim]
            z_a = self.feat_proj(feat)
            return z_a, seg_logits, None, None, None

        if x_tokens_f is None:
            x_tokens_f = x_tokens_s

        # 对齐 token 序列长度
        Ns = x_tokens_s.shape[1]
        Nf = x_tokens_f.shape[1]
        if Nf != Ns:
            if Nf > Ns:
                x_tokens_f = x_tokens_f[:, :Ns, :]
            else:
                rep = (Ns + Nf - 1) // Nf
                x_tokens_f = x_tokens_f.repeat(1, rep, 1)[:, :Ns, :]

        gs = gs_s

        x_tokens_fused = self.cross_attn(x_tokens_s, x_tokens_f)

        x_dec = self.anatomy_encoder.decoder(x_tokens_fused, features_s)
        seg_logits = self.anatomy_encoder.segmentation_head(x_dec)

        featmap = self._tokens_to_featmap(x_tokens_fused, gs)
        z_a_fused = self.feat_proj(featmap)

        return z_a_fused, seg_logits, x_tokens_fused, x_tokens_s, x_tokens_f

    def forward(self, x_s: torch.Tensor, x_t: torch.Tensor, mode: str = "train") -> Dict[str, torch.Tensor]:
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

        # ---- reconstruction & translation (train only) ----
        x_rec_s = self.generator(z_a_s.mean(dim=(2, 3)), z_m_s)
        x_rec_t = self.generator(z_a_t.mean(dim=(2, 3)), z_m_t)
        outputs["x_rec_s"] = x_rec_s
        outputs["x_rec_t"] = x_rec_t

        x_s2t = self.generator(z_a_s.mean(dim=(2, 3)), z_m_t)
        x_t2s = self.generator(z_a_t.mean(dim=(2, 3)), z_m_s)
        outputs["x_s2t"] = x_s2t
        outputs["x_t2s"] = x_t2s

        # translated seg/sdf
        x_s2t_f = build_freq_view_from_image(x_s2t)
        z_a_s2t, _seg_tmp, _tfused, _ts, _tf = self.extract_anatomy_feature_with_freq_xattn(x_s2t, x_s2t_f)
        seg_pred_s2t, sdf_pred_s2t = self.dual_task(z_a_s2t)
        outputs["seg_pred_s2t"] = seg_pred_s2t
        outputs["sdf_pred_s2t"] = sdf_pred_s2t

        return outputs

# =============================================================================
# 12) pseudo refine 可选（v2003 保留）
# =============================================================================

def erode_binary(mask: torch.Tensor, k: int = 3, iters: int = 1) -> torch.Tensor:
    if k <= 1 or iters <= 0:
        return mask
    x = mask.unsqueeze(1)
    pad = k // 2
    for _ in range(iters):
        x = -F.max_pool2d(-x, kernel_size=k, stride=1, padding=pad)
    return x[:, 0, :, :]

def dilate_binary(mask: torch.Tensor, k: int = 3, iters: int = 1) -> torch.Tensor:
    if k <= 1 or iters <= 0:
        return mask
    x = mask.unsqueeze(1)
    pad = k // 2
    for _ in range(iters):
        x = F.max_pool2d(x, kernel_size=k, stride=1, padding=pad)
    return x[:, 0, :, :]

def refine_pseudo_morph(pseudo: torch.Tensor, k: int, iters: int) -> torch.Tensor:
    if k <= 1 or iters <= 0:
        return pseudo
    x = pseudo.float()
    x = erode_binary(x, k=k, iters=iters)
    x = dilate_binary(x, k=k, iters=iters)
    x = dilate_binary(x, k=k, iters=iters)
    x = erode_binary(x, k=k, iters=iters)
    return (x >= 0.5).long()

# =============================================================================
# 13) 辅助损失（v2003 保留）
# =============================================================================

def sobel_edges(x: torch.Tensor) -> torch.Tensor:
    kx = torch.tensor([[-1, 0, 1],
                       [-2, 0, 2],
                       [-1, 0, 1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    ky = torch.tensor([[-1, -2, -1],
                       [0, 0, 0],
                       [1, 2, 1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
    return mag

class EdgeAlignmentLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, seg_logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        prob = torch.softmax(seg_logits, dim=1)[:, 1:2, :, :]
        tgt = y.float().unsqueeze(1)
        e1 = sobel_edges(prob)
        e2 = sobel_edges(tgt)
        return F.l1_loss(e1, e2)

class ReconHead(nn.Module):
    def __init__(self, in_ch: int, out_ch: int = 3, mid: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, mid, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, out_ch, 1),
        )

    def forward(self, feat: torch.Tensor, out_hw: Tuple[int, int]) -> torch.Tensor:
        x = self.net(feat)
        x = F.interpolate(x, size=out_hw, mode="bilinear", align_corners=False)
        return x

class ConsistencyLoss(nn.Module):
    def __init__(self, temperature: float = 1.0) -> None:
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        t = self.temperature
        ps = torch.softmax(student_logits / t, dim=1)
        pt = torch.softmax(teacher_logits / t, dim=1)
        kl = F.kl_div(torch.log(ps.clamp_min(1e-6)), pt, reduction="none").sum(dim=1)
        if mask is None:
            return kl.mean()
        m = mask.float()
        kl = kl * m
        denom = m.sum().clamp_min(1.0)
        return kl.sum() / denom

def bce_logits_loss(pred: torch.Tensor, is_real: bool) -> torch.Tensor:
    tgt = torch.ones_like(pred) if is_real else torch.zeros_like(pred)
    return F.binary_cross_entropy_with_logits(pred, tgt)

# =============================================================================
# 14) AMP
# =============================================================================

class AMPScaler:
    def __init__(self, enabled: bool) -> None:
        self.enabled = bool(enabled) and torch.cuda.is_available()
        if self.enabled:
            self.scaler = torch.cuda.amp.GradScaler()
        else:
            self.scaler = None

    def autocast(self):
        if self.enabled:
            return torch.cuda.amp.autocast()
        class _Dummy:
            def __enter__(self_inner): return None
            def __exit__(self_inner, exc_type, exc, tb): return False
        return _Dummy()

    def backward(self, loss: torch.Tensor) -> None:
        if self.enabled:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

    def step(self, opt: torch.optim.Optimizer) -> None:
        if self.enabled:
            self.scaler.step(opt)
            self.scaler.update()
        else:
            opt.step()

# =============================================================================
# 15) LR schedule & GRL lambda
# =============================================================================

def poly_lr(base_lr: float, step: int, total_steps: int, power: float = 0.9) -> float:
    if total_steps <= 0:
        return float(base_lr)
    s = min(max(step, 0), total_steps)
    return float(base_lr) * (1.0 - s / float(total_steps)) ** float(power)

def warmup_lr(base_lr: float, step: int, warmup_steps: int) -> float:
    if warmup_steps <= 0:
        return float(base_lr)
    s = min(max(step, 0), warmup_steps)
    return float(base_lr) * (s / float(warmup_steps))

def compute_grl_lambda(step: int, max_steps: int, gamma: float = 10.0) -> float:
    if max_steps <= 0:
        return 1.0
    p = float(step) / float(max_steps)
    return float(2.0 / (1.0 + math.exp(-gamma * p)) - 1.0)

# =============================================================================
# 16) 可视化与 debug（v2003 保留）
# =============================================================================

def write_debug_pseudo_grid(
    out_dir: str,
    step: int,
    names: List[str],
    x_t: torch.Tensor,
    pseudo: torch.Tensor,
    keep_mask: torch.Tensor,
) -> None:
    if Image is None:
        return
    ensure_dir(out_dir)
    B = x_t.shape[0]
    n_save = min(B, 4)
    for i in range(n_save):
        name = os.path.splitext(os.path.basename(names[i]))[0]
        img = x_t[i].detach().cpu().permute(1, 2, 0).numpy()
        img = (img * 255.0).clip(0, 255).astype(np.uint8)
        pm = pseudo[i].detach().cpu().numpy().astype(np.uint8) * 255
        km = keep_mask[i].detach().cpu().numpy().astype(np.uint8) * 255
        Image.fromarray(img).save(os.path.join(out_dir, f"step{step:06d}_{i}_{name}_img.png"))
        Image.fromarray(pm).save(os.path.join(out_dir, f"step{step:06d}_{i}_{name}_pseudo.png"))
        Image.fromarray(km).save(os.path.join(out_dir, f"step{step:06d}_{i}_{name}_keep.png"))

# =============================================================================
# 17) checkpoint
# =============================================================================

def save_checkpoint(
    out_dir: str,
    tag: str,
    seg_model: nn.Module,
    dlast_model: Optional[nn.Module],
    d_img: nn.Module,
    d_out: nn.Module,
    ema: Optional[EMATeacher],
    opt: torch.optim.Optimizer,
    step: int,
    extra: Dict[str, Any],
) -> str:
    ensure_dir(out_dir)
    path = os.path.join(out_dir, f"{tag}_step{step}.pt")
    payload = {
        "step": int(step),
        "seg_model": seg_model.state_dict(),
        "d_img": d_img.state_dict(),
        "d_out": d_out.state_dict(),
        "optimizer": opt.state_dict(),
        "extra": extra,
    }
    if dlast_model is not None:
        payload["dlast_model"] = dlast_model.state_dict()
    if ema is not None:
        payload["ema"] = ema.ema.state_dict()
    torch.save(payload, path)
    return path

def try_resume(
    resume_path: str,
    seg_model: nn.Module,
    dlast_model: Optional[nn.Module],
    d_img: nn.Module,
    d_out: nn.Module,
    ema: Optional[EMATeacher],
    opt: torch.optim.Optimizer,
) -> Tuple[int, Dict[str, Any]]:
    if resume_path is None or len(str(resume_path)) == 0:
        return 0, {}
    ckpt = safe_torch_load(resume_path, map_location="cpu")
    if "seg_model" in ckpt:
        seg_model.load_state_dict(ckpt["seg_model"], strict=False)
    if dlast_model is not None and "dlast_model" in ckpt:
        dlast_model.load_state_dict(ckpt["dlast_model"], strict=False)
    if "d_img" in ckpt:
        d_img.load_state_dict(ckpt["d_img"], strict=False)
    if "d_out" in ckpt:
        d_out.load_state_dict(ckpt["d_out"], strict=False)
    if "optimizer" in ckpt:
        opt.load_state_dict(ckpt["optimizer"])
    if ema is not None and "ema" in ckpt:
        ema.ema.load_state_dict(ckpt["ema"], strict=False)
    step = int(ckpt.get("step", 0))
    extra = ckpt.get("extra", {})
    return step, extra

# =============================================================================
# 18) 训练主逻辑
# =============================================================================

def build_optimizer(
    seg_model: nn.Module,
    dlast_model: Optional[nn.Module],
    d_img: nn.Module,
    d_out: nn.Module,
    lr: float,
    wd: float,
    recon_head: Optional[nn.Module],
) -> torch.optim.Optimizer:
    params: List[Any] = []
    params += list(seg_model.parameters())
    if dlast_model is not None:
        params += list(dlast_model.parameters())
    params += list(d_img.parameters())
    params += list(d_out.parameters())
    if recon_head is not None:
        params += list(recon_head.parameters())
    return torch.optim.AdamW(params, lr=float(lr), weight_decay=float(wd), betas=(0.9, 0.999))

def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and (not args.cpu) else "cpu")
    seed_everything(int(args.seed))
    ensure_dir(args.output_dir)

    log_print("device: " + str(device))
    log_print("output_dir: " + str(args.output_dir))

    aug = AugConfig(size=args.img_size, hflip_p=0.5, rot90_p=0.5)

    src_train = SegListDataset(args.source_root, "train.txt", args.img_size, True, aug, "src")
    src_val = SegListDataset(args.source_root, "val.txt", args.img_size, True, None, "src")
    tgt_train = SegListDataset(args.target_root, "train.txt", args.img_size, False, aug, "tgt")
    tgt_val = SegListDataset(args.target_root, "val.txt", args.img_size, True, None, "tgt")

    src_loader = DataLoader(src_train, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    tgt_loader = DataLoader(tgt_train, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    src_val_loader = DataLoader(src_val, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    tgt_val_loader = DataLoader(tgt_val, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    log_print("[SRC] train " + str(len(src_train)) + " val " + str(len(src_val)))
    log_print("[TGT] train " + str(len(tgt_train)) + " val " + str(len(tgt_val)))

    # ---- seg_model (TransUNet backbone) ----
    seg_model = build_seg_model(args, device)
    load_seg_pretrained(seg_model, args.pretrained_path)

    seg_model.eval()
    with torch.no_grad():
        dummy = torch.zeros((1, 3, args.img_size, args.img_size), device=device)
        logits0, feat0 = forward_seg(seg_model, dummy)
        feat_ch = int(feat0.shape[1]) if feat0.dim() == 4 else int(logits0.shape[1])
        out_ch = int(logits0.shape[1])
    seg_model.train()

    # ---- DLaST disentanglement model ----
    dlast_model: Optional[DLaST] = None
    if bool(args.enable_dlast):
        dlast_model = DLaST(
            seg_backbone=seg_model,
            num_classes=args.num_classes,
            img_size=args.img_size,
            content_dim=int(args.dlast_content_dim),
            style_dim=int(args.dlast_style_dim),
            in_channels=3,
            xattn_heads=int(args.dlast_xattn_heads),
        ).to(device)
        log_print("DLaST model built (content_dim=%d, style_dim=%d, xattn_heads=%d)" % (
            args.dlast_content_dim, args.dlast_style_dim, args.dlast_xattn_heads))

    # ---- feature/output discriminators（domain align） ----
    # 当 DLaST 启用时 feat_s = z_a_s，通道数 = content_dim（256）
    # 而非 dummy forward 得到的 feat_ch（= out_ch = 2），需要修正
    d_img_in_ch = int(args.dlast_content_dim) if bool(args.enable_dlast) else feat_ch
    d_img = ConvDiscriminator(in_ch=d_img_in_ch, hidden=args.disc_hidden).to(device)
    d_out = MLPDiscriminator(in_ch=out_ch, hidden=args.disc_hidden).to(device)

    edge_loss_fn = EdgeAlignmentLoss().to(device)
    consis_loss_fn = ConsistencyLoss(temperature=args.consis_temp).to(device)

    recon_head = None
    if float(args.lambda_rec) > 0 and dlast_model is None:
        # 仅在未启用 DLaST（DLaST 自带 generator）时使用独立 ReconHead
        recon_head = ReconHead(in_ch=feat_ch, out_ch=3, mid=args.recon_mid).to(device)

    freq_aug = None
    if bool(args.enable_freq_noise):
        freq_aug = FrequencyNoiseAugment(
            mode=args.freq_noise_mode,
            noise_std=args.freq_noise_std,
            band_low=args.freq_band_low,
            band_high=args.freq_band_high,
            keep_dc=bool(args.freq_keep_dc),
            clip_image=bool(args.freq_clip_image),
            per_channel=bool(args.freq_per_channel),
        )

    amp = AMPScaler(enabled=bool(args.use_amp))
    opt = build_optimizer(seg_model, dlast_model, d_img, d_out, args.lr, args.weight_decay, recon_head=recon_head)
    ema = EMATeacher(seg_model, momentum=args.ema_momentum)

    start_step, _extra = try_resume(args.resume, seg_model, dlast_model, d_img, d_out, ema, opt)
    if start_step > 0:
        log_print("resumed from " + str(args.resume) + " start_step=" + str(start_step))

    autosamus = None
    if bool(args.pseudo_autosamus_enable):
        autosamus = build_autosamus_model_strict(args, args.autosamus_ckpt, device)
        log_print("AutoSAMUS loaded strict OK: " + str(args.autosamus_ckpt))

    steps_per_epoch = min(len(src_loader), len(tgt_loader))
    total_steps = int(args.num_epochs) * int(steps_per_epoch)
    warmup_steps = int(args.warmup_epochs) * int(steps_per_epoch)
    align_steps = int(args.align_epochs) * int(steps_per_epoch)

    src_iter = iter(src_loader)
    tgt_iter = iter(tgt_loader)

    best_tgt_dice = -1.0
    t0 = time.time()
    log_path = os.path.join(args.output_dir, "train_log.txt")

    for epoch in range(int(args.num_epochs)):
        seg_model.train()
        if dlast_model is not None:
            dlast_model.train()
        d_img.train()
        d_out.train()

        for it in range(steps_per_epoch):
            global_step = int(start_step + epoch * steps_per_epoch + it)

            if global_step < warmup_steps:
                stage = "warmup"
            elif global_step < warmup_steps + align_steps:
                stage = "align"
            else:
                stage = "strong"

            if bool(args.use_warmup) and global_step < warmup_steps:
                lr_now = warmup_lr(args.lr, global_step, warmup_steps)
            else:
                lr_now = poly_lr(args.lr, global_step, total_steps, power=0.9)

            for pg in opt.param_groups:
                pg["lr"] = float(lr_now)

            try:
                b_s = next(src_iter)
            except StopIteration:
                src_iter = iter(src_loader)
                b_s = next(src_iter)

            try:
                b_t = next(tgt_iter)
            except StopIteration:
                tgt_iter = iter(tgt_loader)
                b_t = next(tgt_iter)

            x_s = b_s["image"].to(device, non_blocking=True)
            y_s = b_s["mask"].to(device, non_blocking=True).long()
            x_t = b_t["image"].to(device, non_blocking=True)

            if freq_aug is not None:
                x_s = freq_aug(x_s)
                x_t = freq_aug(x_t)

            # FDA augmentation（升级版）
            x_s_in = x_s
            if bool(args.enable_fda) and stage in ["align", "strong"]:
                p_fda = float(args.fda_prob)
                if p_fda >= 1.0 or (random.random() < p_fda):
                    try:
                        x_s_in = fda_source_to_target(
                            x_s, x_t,
                            high=float(args.fda_band_high),
                            beta=float(args.fda_beta),
                        )
                    except Exception:
                        x_s_in = x_s

            loss_adv_img = torch.tensor(0.0, device=device)
            loss_adv_out = torch.tensor(0.0, device=device)
            loss_pseudo = torch.tensor(0.0, device=device)
            pseudo_keep_ratio = torch.tensor(0.0, device=device)
            loss_sdf = torch.tensor(0.0, device=device)
            loss_freq_align = torch.tensor(0.0, device=device)
            loss_freq_dis = torch.tensor(0.0, device=device)
            loss_tok_cons = torch.tensor(0.0, device=device)

            with amp.autocast():
                # ============================================================
                # A) DLaST disentanglement forward（若启用）
                # ============================================================
                dlast_out: Optional[Dict[str, torch.Tensor]] = None
                if dlast_model is not None:
                    dlast_out = dlast_model(x_s_in, x_t, mode="train")
                    # seg_pred_s 来自 DualTaskModule，已 interpolate 到 img_size
                    seg_s = dlast_out["seg_pred_s"]
                    seg_t = dlast_out["seg_pred_t"]
                    # feat 取 anatomy content feature map（用于 domain disc）
                    feat_s = dlast_out["z_a_s"]
                    feat_t = dlast_out["z_a_t"]
                else:
                    # 原始 seg_model forward
                    seg_s, feat_s = forward_seg(seg_model, x_s_in)
                    seg_t, feat_t = forward_seg(seg_model, x_t)

                # ---- supervised seg loss ----
                loss_ce = F.cross_entropy(seg_s, y_s)
                loss_dice = dice_loss_soft(seg_s, y_s)
                loss_seg = loss_ce + loss_dice

                # ---- SDF loss（DLaST 启用时）----
                if dlast_model is not None and float(args.lambda_sdf) > 0:
                    sdf_gt = compute_sdf_batch(y_s, args.num_classes)
                    sdf_pred_s = dlast_out["sdf_pred_s"]
                    # 对齐尺寸
                    if sdf_pred_s.shape[-2:] != sdf_gt.shape[-2:]:
                        sdf_pred_s = F.interpolate(sdf_pred_s, size=sdf_gt.shape[-2:], mode="bilinear", align_corners=False)
                    loss_sdf = F.l1_loss(sdf_pred_s, sdf_gt)

                # ---- GRL lambda ----
                if stage in ["align", "strong"]:
                    grl_l = compute_grl_lambda(
                        step=max(0, global_step - warmup_steps),
                        max_steps=max(1, align_steps),
                        gamma=float(args.grl_gamma),
                    )
                else:
                    grl_l = 0.0

                # ---- domain adversarial losses ----
                if stage in ["align", "strong"]:
                    dom_s = torch.ones((x_s.size(0),), device=device, dtype=torch.float32)
                    dom_t = torch.zeros((x_t.size(0),), device=device, dtype=torch.float32)

                    if float(args.lambda_adv_img) > 0:
                        dom_pred_s = d_img(grl(feat_s, grl_l)).view(-1)
                        dom_pred_t = d_img(grl(feat_t, grl_l)).view(-1)
                        loss_adv_img = 0.5 * (
                            F.binary_cross_entropy_with_logits(dom_pred_s, dom_s) +
                            F.binary_cross_entropy_with_logits(dom_pred_t, dom_t)
                        )

                    if float(args.lambda_adv_out) > 0:
                        dom_out_s = d_out(grl(seg_s, grl_l)).view(-1)
                        dom_out_t = d_out(grl(seg_t, grl_l)).view(-1)
                        loss_adv_out = 0.5 * (
                            F.binary_cross_entropy_with_logits(dom_out_s, dom_s) +
                            F.binary_cross_entropy_with_logits(dom_out_t, dom_t)
                        )

                    # DLaST 特有：image translation 对抗 + output-space 对抗
                    if dlast_model is not None and stage in ["align", "strong"]:
                        # reconstruction l1
                        x_rec_s = dlast_out["x_rec_s"]
                        x_rec_t = dlast_out["x_rec_t"]
                        loss_rec_dlast = F.l1_loss(x_rec_s, x_s_in) + F.l1_loss(x_rec_t, x_t)

                        # image translation discriminators
                        d_s2t = dlast_model.disc_target(dlast_out["x_s2t"])
                        d_t2s = dlast_model.disc_source(dlast_out["x_t2s"])
                        loss_adv_img = loss_adv_img + float(args.lambda_rec) * loss_rec_dlast + \
                                       bce_logits_loss(d_s2t, True) + bce_logits_loss(d_t2s, True)

                        # output-space seg/sdf discriminators
                        seg_s_grl = grl(seg_s, grl_l)
                        seg_t_grl = grl(seg_t, grl_l)
                        ds_s = dlast_model.disc_seg(torch.softmax(seg_s_grl, dim=1))
                        ds_t = dlast_model.disc_seg(torch.softmax(seg_t_grl, dim=1))
                        sdf_s_grl = grl(dlast_out["sdf_pred_s"], grl_l)
                        sdf_t_grl = grl(dlast_out["sdf_pred_t"], grl_l)
                        dd_s = dlast_model.disc_sdf(sdf_s_grl)
                        dd_t = dlast_model.disc_sdf(sdf_t_grl)
                        loss_adv_out = loss_adv_out + \
                                       bce_logits_loss(ds_s, True) + bce_logits_loss(ds_t, False) + \
                                       bce_logits_loss(dd_s, True) + bce_logits_loss(dd_t, False)

                # ---- edge loss ----
                loss_edge = torch.tensor(0.0, device=device)
                if float(args.lambda_edge) > 0:
                    loss_edge = edge_loss_fn(seg_s, y_s)

                # ---- reconstruction loss（非 DLaST 路径）----
                loss_rec = torch.tensor(0.0, device=device)
                if recon_head is not None and float(args.lambda_rec) > 0:
                    rec = recon_head(feat_s, out_hw=(x_s_in.shape[2], x_s_in.shape[3]))
                    loss_rec = F.l1_loss(rec, x_s_in)

                # ---- consistency loss ----
                loss_consis = torch.tensor(0.0, device=device)
                if float(args.lambda_consis) > 0 and stage in ["align", "strong"]:
                    with torch.no_grad():
                        t_logits2, _ = forward_seg(ema.ema, x_t)
                    loss_consis = consis_loss_fn(seg_t, t_logits2, None)

                # ---- freq disentangle losses（DLaST 启用时）----
                if dlast_model is not None and float(args.lambda_freq_align) > 0:
                    z_a_s_vec = dlast_out["z_a_s"].mean(dim=(2, 3))
                    z_a_t_vec = dlast_out["z_a_t"].mean(dim=(2, 3))

                    if "tok_s_freq" in dlast_out and dlast_out["tok_s_freq"] is not None:
                        tok_s_freq = dlast_out["tok_s_freq"]
                        tok_t_freq = dlast_out["tok_t_freq"]

                        B_d, N_d, D_d = tok_s_freq.shape
                        gs_d = int(math.sqrt(N_d))
                        if gs_d * gs_d == N_d:
                            tok_s_f_map = tok_s_freq.permute(0, 2, 1).contiguous().view(B_d, D_d, gs_d, gs_d)
                            tok_t_f_map = tok_t_freq.permute(0, 2, 1).contiguous().view(B_d, D_d, gs_d, gs_d)
                            z_a_s_f_vec = dlast_model.feat_proj(tok_s_f_map).mean(dim=(2, 3))
                            z_a_t_f_vec = dlast_model.feat_proj(tok_t_f_map).mean(dim=(2, 3))
                        else:
                            z_a_s_f_vec = tok_s_freq.mean(dim=1)[:, :dlast_model.content_dim]
                            z_a_t_f_vec = tok_t_freq.mean(dim=1)[:, :dlast_model.content_dim]

                        loss_freq_align = F.l1_loss(z_a_s_vec, z_a_s_f_vec) + F.l1_loss(z_a_t_vec, z_a_t_f_vec)

                        if float(args.lambda_freq_dis) > 0:
                            z_m_s = dlast_out["z_m_s"]
                            z_m_t = dlast_out["z_m_t"]
                            z_m_s_f = dlast_out["z_m_s_f"]
                            z_m_t_f = dlast_out["z_m_t_f"]
                            z_m_s_c = dlast_model.style_proj(z_m_s)
                            z_m_t_c = dlast_model.style_proj(z_m_t)
                            z_m_s_f_c = dlast_model.style_proj_f(z_m_s_f)
                            z_m_t_f_c = dlast_model.style_proj_f(z_m_t_f)
                            loss_freq_dis = (
                                cosine_ortho(z_m_s_c, z_a_s_f_vec) +
                                cosine_ortho(z_m_s_f_c, z_a_s_vec) +
                                cosine_ortho(z_m_t_c, z_a_t_f_vec) +
                                cosine_ortho(z_m_t_f_c, z_a_t_vec)
                            )

                if dlast_model is not None and float(args.lambda_tok_cons) > 0:
                    if "tok_s_fused" in dlast_out and dlast_out["tok_s_fused"] is not None:
                        loss_tok_cons = (
                            F.mse_loss(dlast_out["tok_s_fused"], dlast_out["tok_s"]) +
                            F.mse_loss(dlast_out["tok_t_fused"], dlast_out["tok_t"])
                        )

                # ---- AutoSAMUS pseudo label loss ----
                if stage == "strong" and float(args.lambda_pseudo) > 0 and autosamus is not None:
                    with torch.no_grad():
                        t_logits, _ = forward_seg(ema.ema, x_t)

                    pseudo, pmask, dbg = build_pseudo_from_autosamus(
                        autosamus=autosamus,
                        x_t=x_t,
                        teacher_logits=t_logits,
                        conf_thr=float(args.pseudo_conf_thr),
                        min_fg_pixels=int(args.pseudo_min_fg_pixels),
                        min_mask_ratio=float(args.pseudo_min_mask_ratio),
                        box_margin=int(args.autosamus_box_margin),
                    )
                    pseudo_keep_ratio = dbg["keep"].mean()

                    if int(args.pseudo_refine_morph_k) > 1 and int(args.pseudo_refine_morph_iters) > 0:
                        pseudo = refine_pseudo_morph(pseudo, k=int(args.pseudo_refine_morph_k), iters=int(args.pseudo_refine_morph_iters))

                    if int(args.pseudo_debug_every) > 0 and (global_step % int(args.pseudo_debug_every) == 0):
                        try:
                            names = b_t.get("name", None)
                            if not isinstance(names, list):
                                names = [str(i) for i in range(x_t.shape[0])]
                            write_debug_pseudo_grid(
                                out_dir=os.path.join(args.output_dir, "pseudo_debug"),
                                step=global_step,
                                names=[names[i] for i in range(len(names))],
                                x_t=x_t,
                                pseudo=pseudo,
                                keep_mask=pmask,
                            )
                        except Exception:
                            pass

                    ce_t = ce_loss_masked(seg_t, pseudo, pmask)
                    dice_t = dice_loss_soft(seg_t, pseudo)
                    loss_pseudo = ce_t + dice_t

                # ---- total loss ----
                loss = (
                    loss_seg
                    + float(args.lambda_sdf) * loss_sdf
                    + float(args.lambda_edge) * loss_edge
                    + float(args.lambda_rec) * loss_rec
                    + float(args.lambda_consis) * loss_consis
                    + float(args.lambda_adv_img) * loss_adv_img
                    + float(args.lambda_adv_out) * loss_adv_out
                    + float(args.lambda_pseudo) * loss_pseudo
                    + float(args.lambda_freq_align) * loss_freq_align
                    + float(args.lambda_freq_dis) * loss_freq_dis
                    + float(args.lambda_tok_cons) * loss_tok_cons
                )

            opt.zero_grad(set_to_none=True)
            amp.backward(loss)
            if float(args.grad_clip) > 0:
                params_all = list(seg_model.parameters())
                if dlast_model is not None:
                    params_all += list(dlast_model.parameters())
                nn.utils.clip_grad_norm_(params_all, max_norm=float(args.grad_clip))
            amp.step(opt)

            ema.update(seg_model)

            if (global_step % int(args.log_every)) == 0:
                elapsed = time.time() - t0
                msg = (
                    f"[E {epoch:03d}] [it {it:04d}/{steps_per_epoch:04d}] "
                    f"stage {stage} grl {grl_l:.3f} lr {lr_now:.2e} "
                    f"loss {loss.item():.4f} seg {loss_seg.item():.4f} "
                    f"sdf {loss_sdf.item():.4f} "
                    f"adv_img {loss_adv_img.item():.4f} adv_out {loss_adv_out.item():.4f} "
                    f"pseudo {loss_pseudo.item():.4f} keep {pseudo_keep_ratio.item():.3f} "
                    f"freqA {loss_freq_align.item():.4f} freqD {loss_freq_dis.item():.4f} "
                    f"tokC {loss_tok_cons.item():.4f} "
                    f"elapsed {human_time(elapsed)}"
                )
                log_print(msg)
                try:
                    with open(log_path, "a", encoding="utf-8") as f:
                        f.write(msg + "\n")
                except Exception:
                    pass

            if (global_step % int(args.eval_every)) == 0 and global_step > 0:
                src_m = evaluate_seg_full(seg_model, src_val_loader, device)
                tgt_m = evaluate_seg_full(seg_model, tgt_val_loader, device)
                msg = (
                    f"[VAL step {global_step}] "
                    f"SRC dice {src_m['dice']:.4f} iou {src_m['iou']:.4f} prec {src_m['precision']:.4f} rec {src_m['recall']:.4f} "
                    f"| TGT dice {tgt_m['dice']:.4f} iou {tgt_m['iou']:.4f} prec {tgt_m['precision']:.4f} rec {tgt_m['recall']:.4f}"
                )
                log_print(msg)
                try:
                    with open(log_path, "a", encoding="utf-8") as f:
                        f.write(msg + "\n")
                except Exception:
                    pass

                if float(tgt_m["dice"]) > float(best_tgt_dice):
                    best_tgt_dice = float(tgt_m["dice"])
                    ckpt_path = save_checkpoint(
                        out_dir=args.output_dir,
                        tag="best",
                        seg_model=seg_model,
                        dlast_model=dlast_model,
                        d_img=d_img,
                        d_out=d_out,
                        ema=ema,
                        opt=opt,
                        step=global_step,
                        extra={"epoch": epoch, "best_tgt_dice": best_tgt_dice},
                    )
                    log_print("saved best checkpoint: " + str(ckpt_path) + " tgt dice " + str(best_tgt_dice))

        if (epoch % int(args.save_every_epoch)) == 0 or epoch == int(args.num_epochs) - 1:
            ckpt_path = save_checkpoint(
                out_dir=args.output_dir,
                tag="epoch" + f"{epoch:03d}",
                seg_model=seg_model,
                dlast_model=dlast_model,
                d_img=d_img,
                d_out=d_out,
                ema=ema,
                opt=opt,
                step=(epoch + 1) * steps_per_epoch,
                extra={"epoch": epoch, "best_tgt_dice": best_tgt_dice},
            )
            log_print("saved epoch checkpoint: " + str(ckpt_path))

    log_print("train finished")

# =============================================================================
# 19) CLI
# =============================================================================

def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()

    p.add_argument("--mode", type=str, default="train", choices=["train"])

    p.add_argument("--source_root", type=str, required=True)
    p.add_argument("--target_root", type=str, required=True)
    p.add_argument("--transunet_code_root", type=str, default="")
    p.add_argument("--samus_code_root", type=str, default="")

    p.add_argument("--vit_name", type=str, default="R50-ViT-B_16")
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--num_classes", type=int, default=2)
    p.add_argument("--pretrained_path", type=str, default="")

    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--num_epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--use_amp", action="store_true")

    p.add_argument("--warmup_epochs", type=int, default=0)
    p.add_argument("--align_epochs", type=int, default=0)
    p.add_argument("--use_warmup", action="store_true")
    p.add_argument("--ema_momentum", type=float, default=0.997)

    p.add_argument("--lambda_adv_img", type=float, default=0.0)
    p.add_argument("--lambda_adv_out", type=float, default=0.0)
    p.add_argument("--lambda_pseudo", type=float, default=0.35)
    p.add_argument("--lambda_edge", type=float, default=0.1)
    p.add_argument("--lambda_rec", type=float, default=0.1)
    p.add_argument("--lambda_consis", type=float, default=0.1)

    # ---- DLaST 相关损失权重 ----
    p.add_argument("--lambda_sdf", type=float, default=0.2,
                   help="SDF 辅助损失权重（DLaST 启用时生效）")
    p.add_argument("--lambda_freq_align", type=float, default=0.1,
                   help="频域 anatomy content 对齐损失权重")
    p.add_argument("--lambda_freq_dis", type=float, default=0.05,
                   help="频域 style/content 正交解耦损失权重")
    p.add_argument("--lambda_tok_cons", type=float, default=0.0,
                   help="token 一致性损失权重（空间 vs freq-fused token MSE）")

    p.add_argument("--disc_hidden", type=int, default=256)
    p.add_argument("--recon_mid", type=int, default=128)
    p.add_argument("--consis_temp", type=float, default=1.0)
    p.add_argument("--grl_gamma", type=float, default=10.0)

    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--eval_every", type=int, default=200)
    p.add_argument("--save_every_epoch", type=int, default=5)
    p.add_argument("--pseudo_debug_every", type=int, default=200)

    # ---- DLaST 模型开关 ----
    p.add_argument("--enable_dlast", action="store_true",
                   help="启用 DLaST 解耦模型（StyleEncoder + CrossAttn + Generator + DualTask SDF）")
    p.add_argument("--dlast_content_dim", type=int, default=256,
                   help="DLaST anatomy content 特征维度")
    p.add_argument("--dlast_style_dim", type=int, default=8,
                   help="DLaST style vector 维度")
    p.add_argument("--dlast_xattn_heads", type=int, default=8,
                   help="DLaST cross attention heads")

    # ---- 频域噪声增强 ----
    p.add_argument("--enable_freq_noise", action="store_true")
    p.add_argument("--freq_noise_mode", type=str, default="mult")
    p.add_argument("--freq_noise_std", type=float, default=0.10)
    p.add_argument("--freq_band_low", type=float, default=0.2)
    p.add_argument("--freq_band_high", type=float, default=1.0)
    p.add_argument("--freq_keep_dc", action="store_true")
    p.add_argument("--freq_clip_image", action="store_true")
    p.add_argument("--freq_per_channel", action="store_true")

    # ---- FDA 增强（升级版，支持 fda_beta 和旧接口兼容）----
    p.add_argument("--enable_fda", action="store_true")
    p.add_argument("--fda_band_low", type=float, default=0.0)
    p.add_argument("--fda_band_high", type=float, default=0.25)
    p.add_argument("--fda_alpha", type=float, default=1.0)
    p.add_argument("--fda_prob", type=float, default=0.5,
                   help="FDA 应用概率（每个 iteration 以该概率对 source 做 FDA）")
    p.add_argument("--fda_beta", type=float, default=0.1,
                   help="FDA 低频替换半径比例（升级版参数，覆盖 fda_band_high）")

    # ---- AutoSAMUS pseudo ----
    p.add_argument("--pseudo_autosamus_enable", action="store_true")
    p.add_argument("--autosamus_ckpt", type=str, default="")
    p.add_argument("--autosamus_vit", type=str, default="vit_b")
    p.add_argument("--autosamus_encoder_input_size", type=int, default=256)
    p.add_argument("--autosamus_box_margin", type=int, default=8)

    p.add_argument("--pseudo_conf_thr", type=float, default=0.85)
    p.add_argument("--pseudo_min_fg_pixels", type=int, default=256)
    p.add_argument("--pseudo_min_mask_ratio", type=float, default=0.005)
    p.add_argument("--pseudo_refine_morph_k", type=int, default=0)
    p.add_argument("--pseudo_refine_morph_iters", type=int, default=0)

    return p

def maybe_add_repo_paths(args: argparse.Namespace) -> None:
    if getattr(args, "transunet_code_root", ""):
        add_to_syspath(args.transunet_code_root)
    if getattr(args, "samus_code_root", ""):
        add_to_syspath(args.samus_code_root)

def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()

    maybe_add_repo_paths(args)
    sanity_print_versions()
    sanity_check_lists(args.source_root)
    sanity_check_lists(args.target_root)

    if args.mode == "train":
        if bool(args.pseudo_autosamus_enable):
            if args.autosamus_ckpt is None or len(str(args.autosamus_ckpt)) == 0:
                raise ValueError("--pseudo_autosamus_enable 需要 --autosamus_ckpt")
        train(args)
        return

    raise ValueError("unknown mode")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log_print("FATAL ERROR")
        log_print(str(e))
        log_print(traceback.format_exc())
        raise

