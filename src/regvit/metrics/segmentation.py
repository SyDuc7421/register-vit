from __future__ import annotations

import numpy as np
import torch


class ConfusionMatrix:
    def __init__(self, num_classes: int, ignore_index: int = 255):
        self.n, self.ignore = num_classes, ignore_index
        self.mat = torch.zeros(num_classes, num_classes, dtype=torch.long)

    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        pred, target = pred.flatten().cpu(), target.flatten().cpu()
        keep = target != self.ignore
        idx = target[keep] * self.n + pred[keep]
        self.mat += torch.bincount(idx, minlength=self.n ** 2).view(self.n, self.n)

    def compute(self) -> dict:
        m = self.mat.double()
        tp = m.diag()
        union = m.sum(0) + m.sum(1) - tp
        valid = m.sum(1) > 0  # classes present in GT
        iou = torch.where(union > 0, tp / union.clamp(min=1), torch.zeros_like(tp))
        return {
            "mIoU": float(iou[valid].mean()) if valid.any() else 0.0,
            "pixel_acc": float(tp.sum() / m.sum().clamp(min=1)),
            "per_class_IoU": iou.numpy().round(4).tolist(),
        }
