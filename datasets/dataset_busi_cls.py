import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

class BUSI_CLS_Dataset(Dataset):
    def __init__(self, root_dir, split, img_size):
        self.img_dir = os.path.join(root_dir, "images")
        self.lab_dir = os.path.join(root_dir, "labels")
        self.list_path = os.path.join(root_dir, "lists", split + ".txt")

        self.names = open(self.list_path).read().splitlines()
        self.img_size = img_size

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]

        img = cv2.imread(os.path.join(self.img_dir, name + ".png"))
        mask = cv2.imread(os.path.join(self.lab_dir, name + ".png"), 0)

        img = cv2.resize(img, (self.img_size, self.img_size))
        mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        img = img.astype(np.float32) / 255.0
        img = img.transpose(2,0,1)
        mask = (mask > 0).astype(np.int64)

        # infer class from filename
        if "benign" in name:
            cls = 0
        elif "malignant" in name:
            cls = 1
        else:
            cls = 2

        return {
            "image": torch.from_numpy(img),
            "mask": torch.from_numpy(mask),
            "cls": torch.tensor(cls)
        }

