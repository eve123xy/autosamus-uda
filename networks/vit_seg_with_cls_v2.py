import torch
import torch.nn as nn
from .vit_seg_modeling import VisionTransformer


class ViTSegWithClsV2(nn.Module):
    """
    原版 TransUNet backbone + 分类 head
    分类 head 从 transformer tokens mean-pool
    """
    def __init__(self, config, img_size=224, seg_num_classes=2, cls_num_classes=3):
        super().__init__()
        config.n_classes = seg_num_classes

        self.vit = VisionTransformer(
            config,
            img_size=img_size,
            num_classes=seg_num_classes,
            zero_head=False,
            vis=False
        )

        hidden = config.hidden_size
        self.cls_head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, cls_num_classes)
        )

    def forward(self, x):
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)

        tokens, _, features = self.vit.transformer(x)
        dec = self.vit.decoder(tokens, features)
        seg_logits = self.vit.segmentation_head(dec)

        pooled = tokens.mean(dim=1)
        cls_logits = self.cls_head(pooled)

        return seg_logits, cls_logits

    def load_seg_pretrained_from_pt(self, ckpt_path, strict=False):
        state = torch.load(ckpt_path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]

        missing, unexpected = self.vit.load_state_dict(state, strict=strict)
        print("load seg pretrained:", ckpt_path)
        print("missing keys:", len(missing), "unexpected keys:", len(unexpected))
        return missing, unexpected

