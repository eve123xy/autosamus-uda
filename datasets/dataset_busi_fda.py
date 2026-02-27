import os
import cv2
import numpy as np
import random
import torch
from torch.utils.data import Dataset
from glob import glob
from PIL import Image

def fda_transform(src, tgt, beta=0.01):
    h, w = src.shape
    if tgt.shape != src.shape:
        tgt = np.array(Image.fromarray(tgt).resize((w, h)))

    src_fft = np.fft.fft2(src)
    tgt_fft = np.fft.fft2(tgt)

    src_fft = np.fft.fftshift(src_fft)
    tgt_fft = np.fft.fftshift(tgt_fft)

    src_amp, src_phase = np.abs(src_fft), np.angle(src_fft)
    tgt_amp = np.abs(tgt_fft)

    b = int(min(h, w) * beta)
    c_h, c_w = h // 2, w // 2

    src_amp[c_h-b:c_h+b, c_w-b:c_w+b] = \
        tgt_amp[c_h-b:c_h+b, c_w-b:c_w+b]

    mixed = src_amp * np.exp(1j * src_phase)
    mixed = np.fft.ifftshift(mixed)
    img = np.fft.ifft2(mixed)
    img = np.real(img)
    return np.clip(img, 0, 255)

class BUSI_FDA_Dataset(Dataset):
    def __init__(self, src_root, tgt_root, split="train", img_size=224):
        self.img_size = img_size

        self.src_root = src_root
        self.tgt_root = tgt_root

        self.src_img_dir = os.path.join(src_root, "images")
        self.src_lab_dir = os.path.join(src_root, "labels")
        self.tgt_img_dir = os.path.join(tgt_root, "images")

        # 读取 BUSI 的 train/val 划分
        list_path = os.path.join(src_root, "lists", split + ".txt")
        with open(list_path, "r") as f:
            self.ids = [x.strip() for x in f.readlines()]

        self.tgt_imgs = sorted(glob(self.tgt_img_dir + "/*.png"))
        assert len(self.tgt_imgs) > 0

        print("[FDA BUSI] split =", split, "samples =", len(self.ids))

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        name = self.ids[i]

        src_img = cv2.imread(os.path.join(self.src_img_dir, name), 0)
        src_lab = cv2.imread(os.path.join(self.src_lab_dir, name), 0)

        tgt_path = random.choice(self.tgt_imgs)
        tgt_img = cv2.imread(tgt_path, 0)

        # FDA
        src_img = fda_transform(src_img, tgt_img, beta=0.01)

        src_img = cv2.resize(src_img, (self.img_size, self.img_size))
        src_lab = cv2.resize(src_lab, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        src_img = src_img / 255.0
        src_lab = (src_lab > 0).astype(np.float32)

        src_img = torch.from_numpy(src_img).unsqueeze(0).float()
        src_lab = torch.from_numpy(src_lab).long()

        return src_img, src_lab

