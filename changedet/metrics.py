"""Change-class metrics, accumulated over all pixels of a split (the usual
LEVIR-CD convention), not averaged per image."""
import numpy as np
import torch


class ConfusionMeter:
    def __init__(self):
        self.tp = self.fp = self.fn = self.tn = 0

    def update(self, pred, target):
        """pred, target: binary arrays/tensors of the same shape (1 = change)."""
        if isinstance(pred, torch.Tensor):
            pred = pred.detach().cpu().numpy()
        if isinstance(target, torch.Tensor):
            target = target.detach().cpu().numpy()
        pred = pred.astype(bool)
        target = target.astype(bool)
        self.tp += int(np.sum(pred & target))
        self.fp += int(np.sum(pred & ~target))
        self.fn += int(np.sum(~pred & target))
        self.tn += int(np.sum(~pred & ~target))

    def compute(self):
        return compute_metrics(self.tp, self.fp, self.fn, self.tn)


def compute_metrics(tp, fp, fn, tn):
    eps = 1e-12
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    iou = tp / (tp + fp + fn + eps)
    oa = (tp + tn) / (tp + fp + fn + tn + eps)
    return {"precision": precision, "recall": recall, "f1": f1, "iou": iou, "oa": oa,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}
