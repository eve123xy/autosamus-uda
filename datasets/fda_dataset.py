import random
from datasets.dataset_busi import BUSI_Dataset
from scripts.fda import FDA_source_to_target

class BUSI_FDA_Dataset(BUSI_Dataset):
    def __init__(self, src_root, tgt_root, split, img_size):
        super().__init__(src_root, split, img_size)
        self.tgt_root = tgt_root
        self.tgt_list = open(f"{tgt_root}/lists/train.txt").read().splitlines()

    def __getitem__(self, idx):
        img, mask = super().__getitem__(idx)

        name = random.choice(self.tgt_list)
        tgt_path = f"{self.tgt_root}/images/{name}.png"
        tgt = self._read_image(tgt_path)

        img_fda = FDA_source_to_target(img, tgt, beta=0.01)
        return img_fda, mask

