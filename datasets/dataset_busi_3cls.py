import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

CLS_MAP = {
    "benign": 0,
    "malignant": 1,
    "normal": 2
}

class BUSI_3CLS_Dataset(Dataset):
    def __init__(self, root, split, img_size):
        self.root = root
        self.split = split
        self.img_size = img_size

        self.img_dir = os.path.join(root, "images")
        self.lab_dir = os.path.join(root, "labels")
        self.cls_dir = os.path.join(root, "classes")

        self.list_path = os.path.join(root, "lists", split + ".txt")
        self.names = open(self.list_path).read().splitlines()

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]

        img = cv2.imread(os.path.join(self.img_dir, name), 0)
        lab = cv2.imread(os.path.join(self.lab_dir, name), 0)
        cls = open(os.path.join(self.cls_dir, name.replace(".png", ".txt"))).read().strip()

        img = cv2.resize(img, (self.img_size, self.img_size))
        lab = cv2.resize(lab, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        img = img.astype(np.float32) / 255.0
        lab = (lab > 0).astype(np.int64)

        img = torch.from_numpy(img).unsqueeze(0)
        lab = torch.from_numpy(lab)
        cls = torch.tensor(CLS_MAP[cls])

        return img, lab, cls

