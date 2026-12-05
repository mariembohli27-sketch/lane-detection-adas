"""Metric helpers for lane segmentation (NumPy / OpenCV only, no PyTorch needed).

Used by evaluate.py. Masks are boolean arrays of shape (H, W).
"""
import cv2
import numpy as np

ORIG_W, ORIG_H = 1280, 720


def pixel_counts(pred, gt):
    """Pixel-level confusion counts (tp, fp, fn, tn)."""
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    return tp, fp, fn, pred.size - tp - fp - fn


def tolerant_counts(pred, gt, k=2):
    """Counts for a tolerant metric: a pixel is correct if the other mask has a lane pixel within k pixels.

    Returns (predicted pixels near GT, predicted total, GT pixels near prediction, GT total).
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    gt_dilated = cv2.dilate(gt.astype(np.uint8), kernel) > 0
    pred_dilated = cv2.dilate(pred.astype(np.uint8), kernel) > 0
    return int((pred & gt_dilated).sum()), int(pred.sum()), int((gt & pred_dilated).sum()), int(gt.sum())


def gt_points(entry, w, h):
    """Annotated lane points of a TuSimple label, rescaled to a w x h mask: {row: [x, ...]}."""
    rows = {}
    for lane in entry["lanes"]:
        for x, y in zip(lane, entry["h_samples"]):
            if x >= 0:
                row = min(int(round(y * h / ORIG_H)), h - 1)
                rows.setdefault(row, []).append(x * w / ORIG_W)
    return rows


def point_counts(pred, entry, tol_orig=20):
    """TuSimple-style point matching (NOT the official evaluator).

    On every annotated row, a GT lane point counts as found if a predicted lane lies within
    tol_orig pixels (20 px at the original 1280 width, as in the benchmark). Each predicted lane
    (centre of a horizontal run of pixels) counts as correct if a GT point lies within the same tolerance.

    Returns (GT points found, GT points total, predicted points correct, predicted points total).
    """
    h, w = pred.shape
    tol = tol_orig * w / ORIG_W
    gt_hit = gt_total = pred_hit = pred_total = 0
    for row, xs in gt_points(entry, w, h).items():
        xs = np.array(xs)
        cols = np.flatnonzero(pred[row])
        gt_total += len(xs)
        if len(cols) == 0:
            continue
        runs = np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1)
        centers = np.array([r.mean() for r in runs])
        dist = np.abs(xs[:, None] - centers[None, :])
        gt_hit += int((dist.min(axis=1) <= tol).sum())
        pred_hit += int((dist.min(axis=0) <= tol).sum())
        pred_total += len(centers)
    return gt_hit, gt_total, pred_hit, pred_total


def curves_from_hist(pos_hist, neg_hist):
    """Threshold sweep from two histograms of predicted probability.

    pos_hist / neg_hist: counts of lane / background pixels per probability bin. The threshold k/n_bins
    keeps the pixels whose bin is >= k. Returns thresholds, precision, recall, f1, iou and average precision.
    """
    n = len(pos_hist)
    tp = np.cumsum(pos_hist[::-1])[::-1].astype(float)
    fp = np.cumsum(neg_hist[::-1])[::-1].astype(float)
    total_pos = float(pos_hist.sum())
    fn = total_pos - tp
    eps = 1e-9
    precision = tp / (tp + fp + eps)
    recall = tp / (total_pos + eps)
    f1 = 2 * tp / (2 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    r = np.append(recall, 0.0)
    ap = float(np.sum((r[:-1] - r[1:]) * precision))
    return np.arange(n) / n, precision, recall, f1, iou, ap
