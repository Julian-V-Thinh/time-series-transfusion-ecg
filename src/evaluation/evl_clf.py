import torch

import numpy as np
from typing import List, Dict


def match_cps(detected, annotated, tol: int):
    """Greedily match two sequences so each annotation has at most one detection.

    Both inputs are sorted internally. A match is valid when the sample
    indices differ by at most ``tol``. Callers derive false positives as
    ``len(detected) - TP`` (Table 3 of the reference paper).

    Args:
        detected: Sample indices of detected points.
        annotated: Sample indices of ground-truth annotated points.
        tol: Maximum index difference in samples for a valid match.

    Returns:
        Number of true-positive matches.

    Note (Vietnamese): Mỗi annotation khớp nhiều nhất một đỉnh phát hiện.
    """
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
    """Score detected points against annotations at several tolerance levels.

    Args:
        detected: Sample indices of detected points.
        annotated: Sample indices of ground-truth annotated points.
        fs: Sampling rate in Hz, used to convert millisecond tolerances to samples.
        tol_ms: Tolerance thresholds in milliseconds.

    Returns:
        Dictionary with ``annotated`` and ``detected`` counts plus one nested
        dictionary per tolerance. Each nested dictionary holds ``TP``, ``FP``,
        ``ACC`` (percentage of annotations recovered) and ``Pplus`` (precision
        in percent).
    """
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
    """Compute the confusion matrix and classification metrics for a model.

    Class 1 is the positive class (VB in the reference tables).

    Args:
        model: Neural network returning class logits for a batch of inputs.
        loader: Iterable of ``(x, y)`` batches; empty label batches are skipped.
        device: Device on which inference runs.

    Returns:
        Dictionary with integer counts ``tp``, ``tn``, ``fp``, ``fn`` and
        floating-point metrics ``Se``, ``Pplus``, ``Sp``, ``F1`` and ``Acc``.

    Note (Vietnamese): Lớp 1 là lớp dương (VB).
    """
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
