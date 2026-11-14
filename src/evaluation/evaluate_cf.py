import numpy as np


"""Đánh giá vị trí critical point so với annotation (Table 3/4 của bài báo)."""
def match_cps(detected, annotated, tol: int):
    """Ghép tham lam hai dãy đã sắp xếp: một annotation khớp tối đa một cp trong ±tol mẫu.
    Trả về TP; theo Table 3: FP = số cp phát hiện - TP."""
    det, ann = np.sort(np.asarray(detected)), np.sort(np.asarray(annotated))
    i = j = tp = 0
    while i < len(det) and j < len(ann):
        d = det[i] - ann[j]
        if abs(d) <= tol:
            tp += 1; i += 1; j += 1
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
        out[ms] = dict(TP=tp, FP=fp,
                       ACC=100 * tp / max(len(annotated), 1),       # TP / annotated
                       Pplus=100 * tp / max(len(detected), 1))      # TP / (TP+FP)
    return out


"""Đánh giá vị trí critical point so với annotation (Table 3/4 của bài báo)."""
import numpy as np


def match_cps(detected, annotated, tol: int):
    """Ghép tham lam hai dãy đã sắp xếp: một annotation khớp tối đa một cp trong ±tol mẫu.
    Trả về TP; theo Table 3: FP = số cp phát hiện - TP."""
    det, ann = np.sort(np.asarray(detected)), np.sort(np.asarray(annotated))
    i = j = tp = 0
    while i < len(det) and j < len(ann):
        d = det[i] - ann[j]
        if abs(d) <= tol:
            tp += 1; i += 1; j += 1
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
        out[ms] = dict(TP=tp, FP=fp,
                       ACC=100 * tp / max(len(annotated), 1),       # TP / annotated
                       Pplus=100 * tp / max(len(detected), 1))      # TP / (TP+FP)
    return out
