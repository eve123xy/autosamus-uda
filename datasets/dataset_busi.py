import os
import cv2
import numpy as np
import torch
import random
from torch.utils.data import Dataset
from scipy import ndimage
from scipy.ndimage import zoom


def random_rot_flip(image, label):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label


def random_rotate(image, label):
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=3, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label


class RandomGenerator(object):
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']

        if random.random() > 0.5:
            image, label = random_rot_flip(image, label)
        elif random.random() > 0.5:
            image, label = random_rotate(image, label)

        x, y = image.shape
        if x != self.output_size[0] or y != self.output_size[1]:
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=3)
            label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)

        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.float32)).long()
        return {'image': image, 'label': label}


class BUSI_Dataset(Dataset):
    def __init__(self, base_dir, split, img_size):
        self.base_dir = base_dir
        self.split = split
        self.img_size = img_size

        # 优先用 base_dir/train.txt 这种 WDFFU 风格
        list_path = os.path.join(base_dir, split + ".txt")
        if os.path.isfile(list_path) == False:
            # 兼容旧 BUSI_2D / BUSI_3CLS_2D
            list_path = os.path.join(base_dir, "lists", split + ".txt")

        self.sample_list = open(list_path).read().splitlines()

        self.img_dir = os.path.join(base_dir, "images")
        self.lab_dir = os.path.join(base_dir, "labels")

        self.transform = RandomGenerator((img_size, img_size)) if split == "train" else None

        print(f"[BUSI] {split} samples = {len(self.sample_list)}")

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        name = self.sample_list[idx]

        img = cv2.imread(os.path.join(self.img_dir, name), cv2.IMREAD_GRAYSCALE)
        lab = cv2.imread(os.path.join(self.lab_dir, name), cv2.IMREAD_GRAYSCALE)

        img = img.astype(np.float32) / 255.0
        lab = (lab > 0).astype(np.uint8)

        sample = {'image': img, 'label': lab}

        if self.transform:
            sample = self.transform(sample)
        else:
            x, y = img.shape
            if x != self.img_size or y != self.img_size:
                img = zoom(img, (self.img_size / x, self.img_size / y), order=3)
                lab = zoom(lab, (self.img_size / x, self.img_size / y), order=0)
            img = torch.from_numpy(img.astype(np.float32)).unsqueeze(0)
            lab = torch.from_numpy(lab.astype(np.float32)).long()
            sample = {'image': img, 'label': lab}

        return sample['image'], sample['label']
