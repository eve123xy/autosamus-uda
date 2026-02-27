import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


class BUSI_MA_Dataset(Dataset):
    """
    BUSI malignant-only dataset
    root/
      images/
      labels/
      train.txt
      val.txt
    """

    def __init__(self, root, split="train", img_size=224):
        self.root = root
        self.split = split
        self.img_size = img_size

        img_dir = os.path.join(root, "images")
        lab_dir = os.path.join(root, "labels")
        list_file = os.path.join(root, split + ".txt")

        assert os.path.isfile(list_file), "Missing " + list_file

        self.img_paths = []
        self.lab_paths = []

        with open(list_file, "r") as f:
            names = [l.strip() for l in f.readlines() if len(l.strip()) > 0]

        for n in names:
            self.img_paths.append(os.path.join(img_dir, n))
            self.lab_paths.append(os.path.join(lab_dir, n))

        assert len(self.img_paths) > 0, "No samples loaded"
        assert len(self.img_paths) == len(self.lab_paths)

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        mask = Image.open(self.lab_paths[idx]).convert("L")

        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)

        img = np.array(img).astype(np.float32) / 255.0
        mask = np.array(mask)

        # malignant: any non-zero is tumor
        mask = (mask > 0).astype(np.float32)

        img = torch.from_numpy(img).permute(2, 0, 1)   # [3,H,W]
        mask = torch.from_numpy(mask).unsqueeze(0)    # [1,H,W]

        return {
            "image": img,
            "label": mask
        }

