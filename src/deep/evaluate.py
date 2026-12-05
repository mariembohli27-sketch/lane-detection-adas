"""Evaluate a trained UNet with a full set of metrics on the validation split.

The split is rebuilt exactly as in train.py (same seed, 80/20), so the images are the ones
the model never trained on.

Usage (Kaggle, after attaching the dataset and the weights):
    python -u src/deep/evaluate.py --data /kaggle/input --weights /kaggle/input/<...>/best.pth --out /kaggle/working/eval

Outputs (in --out): evaluation.png, cases.png, results.txt, results.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.deep.metrics import curves_from_hist, pixel_counts, point_counts, tolerant_counts  # noqa: E402
from src.deep.train import LaneDataset, build_samples  # noqa: E402
from src.deep.unet import UNet  # noqa: E402

N_BINS = 100


@torch.no_grad()
def probability_histograms(model, loader, device):
    """Histogram of predicted probabilities for lane pixels and for background pixels."""
    pos = torch.zeros(N_BINS, dtype=torch.float64, device=device)
    neg = torch.zeros(N_BINS, dtype=torch.float64, device=device)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        idx = (torch.sigmoid(model(x)) * N_BINS).long().clamp(max=N_BINS - 1)
        pos += torch.bincount(idx[y > 0.5], minlength=N_BINS).double()
        neg += torch.bincount(idx[y <= 0.5], minlength=N_BINS).double()
    return pos.cpu().numpy(), neg.cpu().numpy()


@torch.no_grad()
def detailed_metrics(model, loader, samples, device, thr, k):
    conf, tol, pts = np.zeros(4), np.zeros(4), np.zeros(4)
    per_image, i = [], 0
    for x, y in loader:
        probs = torch.sigmoid(model(x.to(device)))[:, 0].cpu().numpy()
        gts = y[:, 0].numpy() > 0.5
        for p, g in zip(probs, gts):
            pred = p > thr
            c = pixel_counts(pred, g)
            conf += c
            per_image.append(c[0] / (c[0] + c[1] + c[2]) if (c[0] + c[1] + c[2]) else np.nan)
            tol += tolerant_counts(pred, g, k)
            pts += point_counts(pred, samples[i][1])
            i += 1
    tp, fp, fn, tn = conf
    eps = 1e-9
    safe = lambda a, b: float(a / (b + eps))  # noqa: E731
    pix_prec, pix_rec = safe(tp, tp + fp), safe(tp, tp + fn)
    tol_prec, tol_rec = safe(tol[0], tol[1]), safe(tol[2], tol[3])
    pt_rec, pt_prec = safe(pts[0], pts[1]), safe(pts[2], pts[3])
    per_image = np.array(per_image)
    return {
        "threshold": float(thr),
        "pixel_accuracy": safe(tp + tn, conf.sum()),
        "baseline_accuracy_all_background": safe(tn + fp, conf.sum()),
        "iou": safe(tp, tp + fp + fn),
        "f1_dice": safe(2 * tp, 2 * tp + fp + fn),
        "precision": pix_prec, "recall": pix_rec, "specificity": safe(tn, tn + fp),
        f"tolerant_{k}px_precision": tol_prec, f"tolerant_{k}px_recall": tol_rec,
        f"tolerant_{k}px_f1": safe(2 * tol_prec * tol_rec, tol_prec + tol_rec),
        "point_precision_20px": pt_prec, "point_recall_20px": pt_rec,
        "point_f1_20px": safe(2 * pt_prec * pt_rec, pt_prec + pt_rec),
        "per_image_iou_mean": float(np.nanmean(per_image)),
        "per_image_iou_median": float(np.nanmedian(per_image)),
        "images_iou_above_0.3": float(np.nanmean(per_image > 0.3)),
        "images_iou_above_0.5": float(np.nanmean(per_image > 0.5)),
        "confusion_pixels": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)},
    }, per_image


def save_evaluation_figure(curves, metrics_best, metrics_05, per_image, out_dir):
    thr, prec, rec, f1, iou, ap = curves
    best = metrics_best["threshold"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    ax = axes[0, 0]
    ax.plot(rec, prec)
    ax.scatter([metrics_05["recall"]], [metrics_05["precision"]], color="tab:red", zorder=3, label="threshold 0.5")
    ax.scatter([metrics_best["recall"]], [metrics_best["precision"]], color="tab:green", zorder=3, label=f"best F1 ({best:.2f})")
    ax.set(title=f"Precision-Recall curve (AP = {ap:.3f})", xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1))
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[0, 1]
    for values, name in ((prec, "precision"), (rec, "recall"), (f1, "F1"), (iou, "IoU")):
        ax.plot(thr, values, label=name)
    ax.axvline(best, color="gray", linestyle="--")
    ax.set(title="Metrics vs decision threshold", xlabel="threshold", ylim=(0, 1))
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1, 0]
    ax.hist(per_image[~np.isnan(per_image)], bins=20, range=(0, 1), color="tab:blue", edgecolor="white")
    ax.set(title=f"Per-image IoU at threshold {best:.2f}", xlabel="IoU of one image", ylabel="number of images")

    ax = axes[1, 1]
    c = metrics_best["confusion_pixels"]
    cm = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]], dtype=float)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for r in range(2):
        for col in range(2):
            ax.text(col, r, f"{cm_norm[r, col]:.1%}\n({int(cm[r, col]):,})", ha="center", va="center",
                    color="white" if cm_norm[r, col] > 0.5 else "black")
    ax.set(title="Confusion matrix (rows normalised)", xticks=[0, 1], yticks=[0, 1],
           xticklabels=["pred background", "pred lane"], yticklabels=["true background", "true lane"])
    plt.tight_layout()
    fig.savefig(out_dir / "evaluation.png", dpi=130)
    plt.close(fig)


@torch.no_grad()
def save_cases(model, dataset, per_image, device, thr, out_dir, n=3):
    valid = np.where(~np.isnan(per_image))[0]
    order = valid[np.argsort(per_image[valid])]
    picks = [("worst", i) for i in order[:n]] + [("best", i) for i in order[::-1][:n]]
    fig, axes = plt.subplots(len(picks), 3, figsize=(13, 3.2 * len(picks)), squeeze=False)
    for row, (tag, i) in zip(axes, picks):
        x, y = dataset[int(i)]
        pred = torch.sigmoid(model(x[None].to(device)))[0, 0].cpu().numpy() > thr
        for ax, im, title in zip(row, (x.permute(1, 2, 0).numpy(), y[0].numpy(), pred),
                                 (f"{tag} case, IoU {per_image[i]:.2f}", "Ground truth", "Prediction")):
            ax.imshow(im, cmap=None if im.ndim == 3 else "gray")
            ax.set_title(title, fontsize=10)
            ax.axis("off")
    plt.tight_layout()
    fig.savefig(out_dir / "cases.png", dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/sample")
    parser.add_argument("--weights", default="checkpoints/best.pth")
    parser.add_argument("--out", default="eval")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--tol", type=int, default=2, help="tolerance in pixels for the tolerant metric")
    parser.add_argument("--workers", type=int, default=0 if os.name == "nt" else 2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = build_samples(args.data, args.limit, args.seed)
    val_samples = samples[: max(1, int(0.2 * len(samples)))]  # same split as train.py
    print(f"device: {device} | validation images: {len(val_samples)}")
    dataset = LaneDataset(val_samples, train=False)
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=False, num_workers=args.workers)

    model = UNet().to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()

    pos, neg = probability_histograms(model, loader, device)
    curves = curves_from_hist(pos, neg)
    best_thr = float(curves[0][int(np.argmax(curves[3]))])
    print(f"average precision {curves[5]:.4f} | best-F1 threshold {best_thr:.2f}")

    m05, _ = detailed_metrics(model, loader, val_samples, device, 0.5, args.tol)
    mbest, per_image = detailed_metrics(model, loader, val_samples, device, best_thr, args.tol)

    save_evaluation_figure(curves, mbest, m05, per_image, out_dir)
    save_cases(model, dataset, per_image, device, best_thr, out_dir)

    results = {"validation_images": len(val_samples), "average_precision": curves[5],
               "at_threshold_0.5": m05, "at_best_f1_threshold": mbest}
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))

    lines = [f"Validation images: {len(val_samples)} | average precision: {curves[5]:.4f}"]
    for title, m in (("threshold 0.5", m05), (f"best-F1 threshold {best_thr:.2f}", mbest)):
        lines.append(f"\n[{title}]")
        for key, value in m.items():
            if key != "confusion_pixels":
                lines.append(f"  {key:<34}{value:.4f}")
    text = "\n".join(lines)
    print("\n" + text)
    (out_dir / "results.txt").write_text(text)


if __name__ == "__main__":
    main()
