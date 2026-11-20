import torch

import numpy as np
from typing import List, Dict


def match_cps(detected, annotated, tol: int):
    """Ghép tham lam hai dãy đã sắp xếp: một annotation khớp tối đa một cp trong ±tol mẫu.
    Trả về TP; theo Table 3: FP = số cp phát hiện - TP."""
    det, ann = np.sort(np.asarray(detected)), np.sort(np.asarray(annotated))
    i = j = tp = 0
    while i < len(det) and j < len(ann):
        d = det[i] - ann[j]
        if abs(d) <= tol:
            tp += 1
            i += 1
            j += 1
        elif d < 0:
            i += 1
        else:
            j += 1
    return tp


def score_record(detected, annotated, fs: int, tol_ms=(25, 50, 75)):
    out = {"annotated": len(annotated), "detected": len(detected)}
    for ms in tol_ms:
        tp = match_cps(detected, annotated, int(round(ms * fs / 1000)))
        fp = len(detected) - tp
        out[ms] = dict(
            TP=tp,
            FP=fp,
            ACC=100 * tp / max(len(annotated), 1),  # TP / annotated
            Pplus=100 * tp / max(len(detected), 1),  # TP / (TP+FP)
        )
    return out



@torch.no_grad()
def evaluate(model, loader, device):
    """Trả về confusion matrix + Se, P+, Sp, F1, Acc như Table 2 (VB = lớp dương)."""
    model.eval()
    tp = tn = fp = fn = 0
    for x, y in loader:
        if len(y) == 0:
            continue
        pred = model(x.to(device)).argmax(1).cpu()
        tp += int(((pred == 1) & (y == 1)).sum())
        tn += int(((pred == 0) & (y == 0)).sum())
        fp += int(((pred == 1) & (y == 0)).sum())
        fn += int(((pred == 0) & (y == 1)).sum())
    se = tp / max(tp + fn, 1)
    pr = tp / max(tp + fp, 1)
    sp = tn / max(tn + fp, 1)
    return dict(
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        Se=se,
        Pplus=pr,
        Sp=sp,
        F1=2 * pr * se / max(pr + se, 1e-12),
        Acc=(tp + tn) / max(tp + tn + fp + fn, 1),
    )
