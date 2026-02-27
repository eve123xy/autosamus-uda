import torch
import torch.nn as nn
import torch.nn.functional as F

class ViT_Seg_CLS(nn.Module):
    def __init__(self, vit_model, num_cls=3):
        super().__init__()
        self.vit = vit_model

        # 512 = decoder最后一层通道数（TransUNet 固定）
        self.cls_head = nn.Linear(512, num_cls)

    def forward(self, x):
        seg = self.vit(x)                     # (B,2,H,W)
        feat = self.vit.decoder.last_feature # (B,512,H,W)

        g = F.adaptive_avg_pool2d(feat, 1).flatten(1)
        cls = self.cls_head(g)

        return seg, cls

