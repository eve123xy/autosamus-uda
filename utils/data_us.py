import os
import json
from random import randint
import numpy as np
import torch
import cv2
import pandas as pd
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as F
from torchvision.transforms import InterpolationMode
from collections import defaultdict


def to_long_tensor(pic):
    img = torch.from_numpy(np.array(pic, np.uint8))
    return img.long()


def correct_dims(*images):
    corr_images = []
    for img in images:
        if len(img.shape) == 2:
            corr_images.append(np.expand_dims(img, axis=2))
        else:
            corr_images.append(img)
    return corr_images if len(corr_images) > 1 else corr_images[0]


def random_click(mask):
    indices = np.argwhere(mask > 0)
    indices[:, [0, 1]] = indices[:, [1, 0]]
    if len(indices) == 0:
        indices = np.argwhere(mask == 0)
        indices[:, [0, 1]] = indices[:, [1, 0]]
        pt = indices[np.random.randint(len(indices))]
        return pt[np.newaxis, :], [0]
    pt = indices[np.random.randint(len(indices))]
    return pt[np.newaxis, :], [1]


def fixed_click(mask):
    indices = np.argwhere(mask > 0)
    indices[:, [0, 1]] = indices[:, [1, 0]]
    if len(indices) == 0:
        indices = np.argwhere(mask == 0)
        indices[:, [0, 1]] = indices[:, [1, 0]]
        pt = indices[len(indices)//2]
        return pt[np.newaxis, :], [0]
    pt = indices[len(indices)//2]
    return pt[np.newaxis, :], [1]


def random_bbox(mask, img_size=256):
    indices = np.argwhere(mask > 0)
    indices[:, [0, 1]] = indices[:, [1, 0]]
    if indices.shape[0] == 0:
        return np.array([-1, -1, img_size, img_size])
    minx = np.min(indices[:, 0])
    maxx = np.max(indices[:, 0])
    miny = np.min(indices[:, 1])
    maxy = np.max(indices[:, 1])
    return np.array([minx, miny, maxx, maxy])


def fixed_bbox(mask, img_size=256):
    indices = np.argwhere(mask > 0)
    indices[:, [0, 1]] = indices[:, [1, 0]]
    if indices.shape[0] == 0:
        return np.array([-1, -1, img_size, img_size])
    minx = np.min(indices[:, 0])
    maxx = np.max(indices[:, 0])
    miny = np.min(indices[:, 1])
    maxy = np.max(indices[:, 1])
    return np.array([minx, miny, maxx, maxy])


class JointTransform2D:
    def __init__(self,
                 img_size=256,
                 low_img_size=256,
                 ori_size=256,
                 crop=(32, 32),
                 p_flip=0.0,
                 p_rota=0.0,
                 p_scale=0.0,
                 p_gaussn=0.0,
                 p_contr=0.0,
                 p_gama=0.0,
                 p_distor=0.0,
                 color_jitter_params=(0.1, 0.1, 0.1, 0.1),
                 p_random_affine=0,
                 long_mask=False):

        self.crop = crop
        self.img_size = img_size
        self.low_img_size = low_img_size
        self.ori_size = ori_size
        self.long_mask = long_mask

    def __call__(self, image, mask):
        image, mask = F.to_pil_image(image), F.to_pil_image(mask)

        image = F.resize(image, (self.img_size, self.img_size), InterpolationMode.BILINEAR)
        mask_hi = F.resize(mask, (self.ori_size, self.ori_size), InterpolationMode.NEAREST)
        mask_lo = F.resize(mask, (self.low_img_size, self.low_img_size), InterpolationMode.NEAREST)

        image = F.to_tensor(image)

        if not self.long_mask:
            mask_hi = torch.from_numpy(np.array(mask_hi)).float()
            mask_lo = torch.from_numpy(np.array(mask_lo)).float()
        else:
            mask_hi = to_long_tensor(mask_hi)
            mask_lo = to_long_tensor(mask_lo)

        return image, mask_hi, mask_lo


class ImageToImage2D(Dataset):

    def __init__(self, dataset_path, split='train', joint_transform=None, img_size=256):
        self.dataset_path = dataset_path
        self.split = split
        self.img_size = img_size

        id_list_file = os.path.join(dataset_path, 'MainPatient', f'{split}.txt')
        self.ids = [id_.strip() for id_ in open(id_list_file)]

        if joint_transform:
            self.joint_transform = joint_transform
        else:
            self.joint_transform = JointTransform2D(img_size=img_size)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        id_ = self.ids[i]
        _, sub_path, filename = id_.split('/')

        img_path = os.path.join(self.dataset_path, sub_path, 'img', filename + '.png')
        lab_path = os.path.join(self.dataset_path, sub_path, 'label', filename + '.png')

        image = cv2.imread(img_path, 0)
        mask = cv2.imread(lab_path, 0)

        image, mask = correct_dims(image, mask)
        image = image[:, :, 0]
        mask = mask[:, :, 0]

        image, mask_hi, mask_lo = self.joint_transform(image, mask)

        # ===== 核心修复：正确二值化 =====
        mask_hi = (mask_hi > 0).float()
        mask_lo = (mask_lo > 0).float()

        if 'train' in self.split:
            pt, point_label = random_click(mask_hi.numpy())
            bbox = random_bbox(mask_hi.numpy(), self.img_size)
        else:
            pt, point_label = fixed_click(mask_hi.numpy())
            bbox = fixed_bbox(mask_hi.numpy(), self.img_size)

        mask_hi = mask_hi.unsqueeze(0)
        mask_lo = mask_lo.unsqueeze(0)

        return {
            'image': image,
            'label': mask_hi,
            'p_label': np.array(point_label),
            'pt': pt,
            'bbox': bbox,
            'low_mask': mask_lo,
            'image_name': filename + '.png',
            'class_id': 1
        }


class Logger:
    def __init__(self, verbose=False):
        self.logs = defaultdict(list)
        self.verbose = verbose

    def log(self, logs):
        for key, value in logs.items():
            self.logs[key].append(value)
        if self.verbose:
            print(logs)

    def get_logs(self):
        return self.logs

    def to_csv(self, path):
        pd.DataFrame(self.logs).to_csv(path, index=None)

