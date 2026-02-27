import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def _ensure_png(name):
    if name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
        return name
    return name + ".png"


def _infer_cls_from_name(name):
    n = name.lower()
    if "benign" in n:
        return 0
    if "malignant" in n:
        return 1
    if "normal" in n:
        return 2
    raise ValueError("cannot infer class from name: " + name)


class BUSI_3CLS_Dataset(Dataset):
    def __init__(self, root, split, img_size=224):
        self.root = root
        self.split = split
        self.img_size = img_size

        self.img_dir = os.path.join(root, "images")
        self.lab_dir = os.path.join(root, "labels")
        self.list_path = os.path.join(root, "lists", split + ".txt")

        self.samples = open(self.list_path).read().splitlines()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        name_raw = self.samples[idx].strip()
        name = _ensure_png(name_raw)

        img = cv2.imread(os.path.join(self.img_dir, name), cv2.IMREAD_GRAYSCALE)
        msk = cv2.imread(os.path.join(self.lab_dir, name), cv2.IMREAD_GRAYSCALE)

        img = cv2.resize(img, (self.img_size, self.img_size))
        msk = cv2.resize(msk, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        img = img.astype(np.float32) / 255.0
        msk = (msk > 127).astype(np.int64)

        cls = _infer_cls_from_name(name_raw)

        img = torch.from_numpy(img).unsqueeze(0)
        msk = torch.from_numpy(msk)
        cls = torch.tensor(cls, dtype=torch.long)

        return img, msk, cls

