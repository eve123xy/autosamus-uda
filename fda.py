#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import math
import json
import time
import random
import argparse
from typing import Dict, List
from PIL import Image

import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

try:
    from torch.cuda.amp import autocast, GradScaler
except Exception:
    autocast = None
    GradScaler = None


# -------------------------
# Utils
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


def dice_loss_soft(logits, target, eps=1e-5):
    # logits: (B,2,H,W), target: (B,H,W) in {0,1}
    prob = torch.softmax(logits, dim=1)[:, 1]  # foreground prob
    target = target.float()
    inter = (prob * target).sum(dim=(1, 2))
    union = prob.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
    dice = (2.0 * inter + eps) / (union + eps)
    return 1.0 - dice.mean()


@torch.no_grad()
def compute_binary_metrics_2c(logits, target, eps=1e-6):
    prob = torch.softmax(logits, dim=1)[:, 1]
    pred = (prob > 0.5).float()
    target = target.float()

    tp = (pred * target).sum()
    fp = (pred * (1.0 - target)).sum()
    fn = ((1.0 - pred) * target).sum()

    dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)

    return {
        "dice": float(dice.item()),
        "iou": float(iou.item()),
        "precision": float(precision.item()),
        "recall": float(recall.item()),
    }


# -------------------------
# FDA helpers (image-level)
# -------------------------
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
def fda_source_to_target(x_s: torch.Tensor, x_t: torch.Tensor, beta: float = 0.1) -> torch.Tensor:
    """
    x_s, x_t: (B,1,H,W) in [0,1]
    amp_s(low) <- amp_t(low), keep phase_s
    """
    if (x_s.dim() != 4) or (x_t.dim() != 4):
        raise ValueError("fda_source_to_target expects 4D tensors (B,C,H,W)")

    B, C, H, W = x_s.shape
    if x_t.shape[2:] != (H, W):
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

        mask = _make_low_freq_mask(H, W, beta=float(beta), device=device, dtype=amp_s_shift.dtype)
        if mask.shape[1] != C:
            mask = mask.repeat(1, C, 1, 1)

        amp_s_shift = amp_s_shift * (1.0 - mask) + amp_t_shift * mask
        amp_s_new = _ifftshift2d(amp_s_shift)

        real = amp_s_new * torch.cos(pha_s)
        imag = amp_s_new * torch.sin(pha_s)
        fft_new = torch.complex(real, imag)

        x_new = torch.fft.ifft2(fft_new, norm="ortho").real.clamp(0.0, 1.0)

    return x_new.to(orig_dtype)


# -------------------------
# TransUNet builder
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


class SegListDataset(Dataset):
    def __init__(self, root: str, split: str, img_size: int = 224, return_name: bool = True):
        super().__init__()
        self.root = root
        self.split = split
        self.img_size = int(img_size)
        self.return_name = bool(return_name)

        list_file = os.path.join(root, "lists", f"{split}.txt")
        if not os.path.isfile(list_file):
            raise FileNotFoundError("list file not found: " + list_file)

        with open(list_file, "r", encoding="utf-8") as f:
            names = [x.strip() for x in f.readlines()]
        self.names = [n for n in names if len(n) > 0]

        self.img_dir = os.path.join(root, "images")
        self.lab_dir = os.path.join(root, "labels")
        if not os.path.isdir(self.img_dir):
            raise FileNotFoundError("images dir not found: " + self.img_dir)
        if not os.path.isdir(self.lab_dir):
            raise FileNotFoundError("labels dir not found: " + self.lab_dir)

    def __len__(self):
        return len(self.names)

    def _read_gray_pil(self, path: str) -> Image.Image:
        if not os.path.isfile(path):
            raise FileNotFoundError("file not found: " + path)
        try:
            img = Image.open(path).convert("L")  # force grayscale
        except Exception as e:
            raise RuntimeError(f"PIL failed to open {path}: {e}")
        return img

    def __getitem__(self, idx):
        name = self.names[idx]
        img_path = os.path.join(self.img_dir, name)
        lab_path = os.path.join(self.lab_dir, name)

        im = self._read_gray_pil(img_path)
        lb = self._read_gray_pil(lab_path)

        # image: bilinear, label: nearest
        im = im.resize((self.img_size, self.img_size), resample=Image.BILINEAR)
        lb = lb.resize((self.img_size, self.img_size), resample=Image.NEAREST)

        im = np.array(im, dtype=np.float32) / 255.0
        lb = np.array(lb, dtype=np.uint8)
        lb = (lb > 0).astype(np.int64)

        x = torch.from_numpy(im).unsqueeze(0)  # (1,H,W)
        y = torch.from_numpy(lb)               # (H,W)

        if self.return_name:
            return x, y, name
        return x, y



# -------------------------
# Eval
# -------------------------
@torch.no_grad()
def evaluate_metrics(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    meter = {"dice": [], "iou": [], "precision": [], "recall": []}
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        # TransUNet expects 3ch
        x3 = x.repeat(1, 3, 1, 1) if x.size(1) == 1 else x
        logits = model(x3)
        m = compute_binary_metrics_2c(logits, y)
        for k in meter:
            meter[k].append(m[k])

    model.train()
    if len(meter["dice"]) == 0:
        return {"dice": 0.0, "iou": 0.0, "precision": 0.0, "recall": 0.0}
    return {k: float(np.mean(v)) for k, v in meter.items()}


# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--source_root", type=str, required=True)
    parser.add_argument("--target_root", type=str, required=True)
    parser.add_argument("--pretrained_path", type=str, default="")
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--vit_name", type=str, default="R50-ViT-B_16")
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--img_size", type=int, default=224)

    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--num_epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=2.5e-4)

    # FDA options
    parser.add_argument("--fda_enable", action="store_true")
    parser.add_argument("--fda_prob", type=float, default=0.5)
    parser.add_argument("--fda_beta", type=float, default=0.1)

    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--use_amp", action="store_true")

    args = parser.parse_args()

    seed_all(args.seed)
    ensure_dir(args.output_dir)
    save_json(vars(args), os.path.join(args.output_dir, "args.json"))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=" * 80)
    print("Pure FDA baseline: TransUNet + FDA(source<-target) + supervised CE+Dice ONLY")
    print("output_dir:", args.output_dir)
    print("device:", device)
    print("use_amp:", bool(args.use_amp))
    print("fda_enable:", bool(args.fda_enable), "prob:", float(args.fda_prob), "beta:", float(args.fda_beta))
    print("=" * 80)

    src_tr_ds = SegListDataset(args.source_root, "train", args.img_size, True)
    src_va_ds = SegListDataset(args.source_root, "val", args.img_size, True)
    tgt_tr_ds = SegListDataset(args.target_root, "train", args.img_size, True)
    tgt_va_ds = SegListDataset(args.target_root, "val", args.img_size, True)

    src_tr = DataLoader(src_tr_ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, pin_memory=True, drop_last=True)
    tgt_tr = DataLoader(tgt_tr_ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, pin_memory=True, drop_last=True)
    src_va = DataLoader(src_va_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True, drop_last=False)
    tgt_va = DataLoader(tgt_va_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True, drop_last=False)

    model = build_transunet(args.vit_name, args.img_size, args.num_classes).to(device)
    load_pretrained_weights(model, args.pretrained_path)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    scaler = GradScaler(enabled=(args.use_amp and (autocast is not None)))

    best_tgt = -1.0
    tgt_iter = iter(tgt_tr)

    metrics_history = {"epoch": [], "src": [], "tgt": []}
    metrics_history_path = os.path.join(args.output_dir, "metrics_history.json")

    for epoch in range(1, args.num_epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        n_it = 0

        for it, (x_s, y_s, _) in enumerate(src_tr, start=1):
            try:
                x_t, _, _ = next(tgt_iter)
            except StopIteration:
                tgt_iter = iter(tgt_tr)
                x_t, _, _ = next(tgt_iter)

            x_s = x_s.to(device, non_blocking=True)
            y_s = y_s.to(device, non_blocking=True)
            x_t = x_t.to(device, non_blocking=True)

            # FDA only augmentation
            if args.fda_enable and (args.fda_prob >= 1.0 or random.random() < float(args.fda_prob)):
                x_in = fda_source_to_target(x_s, x_t, beta=float(args.fda_beta))
            else:
                x_in = x_s

            x3 = x_in.repeat(1, 3, 1, 1) if x_in.size(1) == 1 else x_in

            opt.zero_grad(set_to_none=True)
            with autocast(enabled=(args.use_amp and (autocast is not None))):
                logits = model(x3)
                loss = F.cross_entropy(logits, y_s) + dice_loss_soft(logits, y_s)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            running_loss += float(loss.item())
            n_it += 1

            if (it % 20) == 0:
                print("[E %d] [it %d / %d] loss %.4f elapsed_s %.1f" %
                      (epoch, it, len(src_tr), running_loss / max(1, n_it), time.time() - t0))

        src_metrics = evaluate_metrics(model, src_va, device)
        tgt_metrics = evaluate_metrics(model, tgt_va, device)
        metrics_history["epoch"].append(int(epoch))
        metrics_history["src"].append(src_metrics)
        metrics_history["tgt"].append(tgt_metrics)
        save_json(metrics_history, metrics_history_path)

        print("[VAL] SRC Dice %.4f | TGT Dice %.4f | TGT IoU %.4f | Prec %.4f | Rec %.4f" % (
            src_metrics["dice"], tgt_metrics["dice"], tgt_metrics["iou"], tgt_metrics["precision"], tgt_metrics["recall"]
        ))

        tgt_dice = float(tgt_metrics["dice"])
        ckpt = {"epoch": epoch, "model": model.state_dict(), "opt": opt.state_dict(), "best_tgt": best_tgt, "args": vars(args)}
        torch.save(ckpt, os.path.join(args.output_dir, "last.pt"))
        if tgt_dice > best_tgt:
            best_tgt = tgt_dice
            torch.save(ckpt, os.path.join(args.output_dir, "best.pt"))
            print("saved best target dice:", best_tgt)

if __name__ == "__main__":
    main()

