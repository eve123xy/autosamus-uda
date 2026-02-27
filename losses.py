import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, probs, targets):
        """
        probs:  [B,H,W] float in [0,1]
        targets:[B,H,W] float in {0,1}
        """
        probs = probs.contiguous().view(probs.size(0), -1)
        targets = targets.contiguous().view(targets.size(0), -1)

        inter = (probs * targets).sum(dim=1)
        denom = probs.sum(dim=1) + targets.sum(dim=1)

        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
        return 1.0 - dice.mean()


def dice_score_binary(pred01, gt01, eps=1e-6):
    """
    pred01, gt01: [B,H,W] in {0,1}
    """
    pred01 = pred01.float()
    gt01 = gt01.float()

    inter = (pred01 * gt01).sum(dim=(1, 2))
    denom = pred01.sum(dim=(1, 2)) + gt01.sum(dim=(1, 2))
    dice = (2 * inter + eps) / (denom + eps)
    return dice.mean().item()

