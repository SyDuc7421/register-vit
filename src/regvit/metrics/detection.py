from __future__ import annotations

import numpy as np


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a [N,4], b [M,4] in xyxy -> [N,M]."""
    a, b = np.asarray(a, dtype=np.float64).reshape(-1, 4), np.asarray(b, dtype=np.float64).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area = lambda x: np.clip(x[:, 2] - x[:, 0], 0, None) * np.clip(x[:, 3] - x[:, 1], 0, None)
    union = area(a)[:, None] + area(b)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def corloc_hit(pred_box, gt_boxes, thr: float = 0.5) -> bool:
    """CorLoc: correct if the single predicted box has IoU >= thr with ANY ground-truth box."""
    if len(gt_boxes) == 0:
        return False
    return bool(box_iou(np.asarray(pred_box)[None], gt_boxes).max() >= thr)
