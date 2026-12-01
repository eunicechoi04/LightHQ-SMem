"""Per-frame, per-object segmentation metrics.

J (region IoU) and F (boundary F-measure) follow davis2017-evaluation
(davisvideochallenge/davis2017-evaluation, metrics.py): F uses a boundary
tolerance of 0.008 x image diagonal. F is computed on a crop around the union
of the two masks, which gives identical results to the full-frame computation
and is much faster.

VOTS-style measures (Q, Acc, Rob, NRE, DRE, ADQ) follow the definitions of the
VOTS2023/2024 challenges, computed locally per target over annotated frames:
  - target present in GT:  overlap = IoU(pred, gt)  (0 if pred is empty)
  - target absent in GT:   overlap = 1 if pred is empty else 0
  Q   = mean overlap over frames
  Acc = mean IoU over GT-present frames with IoU > 0
  Rob = fraction of GT-present frames with IoU > 0
  NRE = fraction of GT-present frames where pred is empty
  DRE = fraction of GT-present frames where pred is non-empty but IoU == 0
  ADQ = fraction of GT-absent frames where pred is empty
Ignore regions (VOTSt) are removed from both masks before any measure.
"""

import math

import cv2
import numpy as np

BOUND_TH = 0.008
_DISK_CACHE = {}


def _disk(radius):
    radius = int(radius)
    if radius not in _DISK_CACHE:
        # Same footprint as skimage.morphology.disk(radius).
        r = np.arange(-radius, radius + 1)
        xx, yy = np.meshgrid(r, r)
        _DISK_CACHE[radius] = ((xx ** 2 + yy ** 2) <= radius ** 2).astype(np.uint8)
    return _DISK_CACHE[radius]


def _seg2bmap(seg):
    seg = seg.astype(bool)
    e = np.zeros_like(seg)
    s = np.zeros_like(seg)
    se = np.zeros_like(seg)
    e[:, :-1] = seg[:, 1:]
    s[:-1, :] = seg[1:, :]
    se[:-1, :-1] = seg[1:, 1:]
    b = seg ^ e | seg ^ s | seg ^ se
    b[-1, :] = seg[-1, :] ^ e[-1, :]
    b[:, -1] = seg[:, -1] ^ s[:, -1]
    b[-1, -1] = 0
    return b


def j_measure(pred, gt):
    inter = np.count_nonzero(pred & gt)
    union = np.count_nonzero(pred | gt)
    return 1.0 if union == 0 else inter / union


def f_measure(pred, gt):
    h, w = gt.shape
    bound_pix = int(math.ceil(BOUND_TH * math.hypot(h, w)))
    union = pred | gt
    if not union.any():
        return 1.0
    ys, xs = np.nonzero(union)
    m = bound_pix + 2
    y0, y1 = max(ys.min() - m, 0), min(ys.max() + m + 1, h)
    x0, x1 = max(xs.min() - m, 0), min(xs.max() + m + 1, w)
    # Keep the image-border rows/cols semantics of _seg2bmap: only crop when the
    # crop does not touch the bottom/right border, else extend to the border.
    if y1 >= h - 1:
        y1 = h
    if x1 >= w - 1:
        x1 = w
    p = pred[y0:y1, x0:x1]
    g = gt[y0:y1, x0:x1]
    fg_b = _seg2bmap(p)
    gt_b = _seg2bmap(g)
    k = _disk(bound_pix)
    fg_dil = cv2.dilate(fg_b.astype(np.uint8), k)
    gt_dil = cv2.dilate(gt_b.astype(np.uint8), k)
    n_fg = int(fg_b.sum())
    n_gt = int(gt_b.sum())
    if n_fg == 0 and n_gt > 0:
        precision, recall = 1.0, 0.0
    elif n_fg > 0 and n_gt == 0:
        precision, recall = 0.0, 1.0
    elif n_fg == 0 and n_gt == 0:
        precision, recall = 1.0, 1.0
    else:
        precision = float(np.count_nonzero(fg_b & gt_dil.astype(bool))) / n_fg
        recall = float(np.count_nonzero(gt_b & fg_dil.astype(bool))) / n_gt
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def frame_scores(pred_labels, gt_labels, object_ids, ignore=None):
    """Return {obj_id: (J, F, gt_present, pred_present)} for one frame."""
    out = {}
    keep = None if ignore is None else ~ignore
    for oid in object_ids:
        p = pred_labels == oid
        g = gt_labels == oid
        if keep is not None:
            p = p & keep
            g = g & keep
        out[int(oid)] = (j_measure(p, g), f_measure(p, g), bool(g.any()), bool(p.any()))
    return out


def summarize_object(per_frame):
    """per_frame: list of (J, F, gt_present, pred_present). Returns dict of measures."""
    if not per_frame:
        return None
    arr = np.array([(j, f, gp, pp) for j, f, gp, pp in per_frame], dtype=np.float64)
    j, f, gp, pp = arr[:, 0], arr[:, 1], arr[:, 2] > 0.5, arr[:, 3] > 0.5
    present = gp
    absent = ~gp
    overlap = np.where(present, np.where(pp, j, 0.0), np.where(pp, 0.0, 1.0))
    iou_present = np.where(pp, j, 0.0)[present]
    res = {
        "frames": int(len(per_frame)),
        "J": float(j.mean()),
        "F": float(f.mean()),
        "Q": float(overlap.mean()),
        "present_frames": int(present.sum()),
        "absent_frames": int(absent.sum()),
    }
    res["JF"] = (res["J"] + res["F"]) / 2
    if present.any():
        ok = iou_present > 0
        res["Acc"] = float(iou_present[ok].mean()) if ok.any() else 0.0
        res["Rob"] = float(ok.mean())
        res["NRE"] = float((~pp[present]).mean())
        res["DRE"] = float((pp[present] & (j[present] == 0)).mean())
    if absent.any():
        res["ADQ"] = float((~pp[absent]).mean())
    return res
