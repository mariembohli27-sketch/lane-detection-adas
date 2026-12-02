"""Train the UNet on TuSimple lane masks.

Quick local test on the CPU (17 labeled sample images):
    python src/deep/train.py --data data/sample --epochs 1 --batch 4

Full run on Kaggle (GPU), after attaching the TuSimple dataset to the notebook:
    python src/deep/train.py --data /kaggle/input --epochs 30 --out /kaggle/working/run1

Outputs (in --out): best.pth, history.csv, curves.png, predictions.png, summary.txt
"""
import argparse
import csv
import os
import random
import sys
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.deep.tusimple_masks import index_images, load_labels, make_mask, read_image  # noqa: E402
from src.deep.unet import UNet  # noqa: E402

W, H = 512, 256  # network input size (width, height)


# ------------------------------------------------------------------ data
def build_samples(data_dir, limit=None, seed=0):
    """Pair every label with its image on disk (labels without an image are skipped)."""
    entries = load_labels(data_dir)
    images = index_images(data_dir)
    samples = [(images[e["raw_file"]], e) for e in entries if e["raw_file"] in images]
    print(f"labels: {len(entries)} | images: {len(images)} | usable pairs: {len(samples)}")
    if not samples:
        raise RuntimeError("No image/label pair found. Check --data (it must contain label_data*.json and clips/).")
    random.Random(seed).shuffle(samples)
    return samples[:limit] if limit else samples


def augment(img, mask):
    """Random flip, brightness/contrast change and synthetic shadow (image and mask stay aligned)."""
    if random.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    img = img.astype(np.float32) * random.uniform(0.6, 1.4) + random.uniform(-30, 30)
    if random.random() < 0.5:
        top = sorted(random.sample(range(W), 2))
        bottom = sorted(random.sample(range(W), 2))
        poly = np.array([[top[0], 0], [top[1], 0], [bottom[1], H - 1], [bottom[0], H - 1]], np.int32)
        shade = np.ones((H, W), np.float32)
        cv2.fillPoly(shade, [poly], random.uniform(0.4, 0.7))
        img = img * shade[:, :, None]
    img = np.clip(img, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img), np.ascontiguousarray(mask)


class LaneDataset(Dataset):
    def __init__(self, samples, train):
        self.samples, self.train = samples, train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, entry = self.samples[i]
        img = read_image(path)
        if img is None:
            raise ValueError(f"Cannot read image: {path}")
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        mask = make_mask(entry["lanes"], entry["h_samples"], size=(W, H), thickness=8)
        if self.train:
            img, mask = augment(img, mask)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(img.transpose(2, 0, 1).copy()).float() / 255.0
        y = torch.from_numpy((mask > 0).astype(np.float32))[None]
        return x, y


# ------------------------------------------------------------------ loss and metrics
def dice_loss(logits, targets, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * targets).sum(dim=(1, 2, 3))
    total = p.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    return (1 - (2 * inter + eps) / (total + eps)).mean()


def combined_loss(logits, targets, bce):
    return bce(logits, targets) + dice_loss(logits, targets)


@torch.no_grad()
def evaluate(model, loader, device, bce):
    """Loss + pixel metrics, with true/false positives accumulated over the whole validation set."""
    model.eval()
    tp = fp = fn = 0.0
    loss_sum, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += combined_loss(logits, y, bce).item() * x.size(0)
        n += x.size(0)
        pred = (torch.sigmoid(logits) > 0.5).float()
        tp += (pred * y).sum().item()
        fp += (pred * (1 - y)).sum().item()
        fn += ((1 - pred) * y).sum().item()
    eps = 1e-9
    return {
        "loss": loss_sum / n,
        "iou": tp / (tp + fp + fn + eps),
        "f1": 2 * tp / (2 * tp + fp + fn + eps),
        "precision": tp / (tp + fp + eps),
        "recall": tp / (tp + fn + eps),
    }


# ------------------------------------------------------------------ reporting
def save_curves(history, out_dir):
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(ep, [h["train_loss"] for h in history], label="train")
    axes[0].plot(ep, [h["val_loss"] for h in history], label="validation")
    axes[0].set_title("Loss (BCE + Dice)")
    axes[1].plot(ep, [h["val_iou"] for h in history], color="tab:green")
    axes[1].set_title("Validation IoU")
    axes[2].plot(ep, [h["val_f1"] for h in history], color="tab:red")
    axes[2].set_title("Validation F1")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    axes[0].legend()
    plt.tight_layout()
    fig.savefig(out_dir / "curves.png", dpi=130)
    plt.close(fig)


@torch.no_grad()
def save_predictions(model, dataset, device, out_dir, n=4):
    model.eval()
    n = min(n, len(dataset))
    fig, axes = plt.subplots(n, 3, figsize=(13, 3.3 * n), squeeze=False)
    for row, i in zip(axes, range(n)):
        x, y = dataset[i]
        prob = torch.sigmoid(model(x[None].to(device)))[0, 0].cpu().numpy()
        for ax, im, title in zip(
            row,
            (x.permute(1, 2, 0).numpy(), y[0].numpy(), prob > 0.5),
            ("Image", "Ground truth", "UNet prediction"),
        ):
            ax.imshow(im, cmap=None if im.ndim == 3 else "gray")
            ax.set_title(title, fontsize=10)
            ax.axis("off")
    plt.tight_layout()
    fig.savefig(out_dir / "predictions.png", dpi=130)
    plt.close(fig)


@torch.no_grad()
def measure_fps(model, device, runs=100):
    model.eval()
    x = torch.randn(1, 3, H, W, device=device)
    for _ in range(10):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(runs):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency = (time.perf_counter() - start) / runs
    return 1.0 / latency, latency * 1000


# ------------------------------------------------------------------ main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/sample", help="folder containing label_data*.json and clips/")
    parser.add_argument("--out", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--limit", type=int, default=None, help="use only N samples (quick tests)")
    parser.add_argument("--workers", type=int, default=0 if os.name == "nt" else 2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = build_samples(args.data, args.limit, args.seed)
    n_val = max(1, int(0.2 * len(samples)))
    val_samples, train_samples = samples[:n_val], samples[n_val:]
    print(f"train: {len(train_samples)} | validation: {len(val_samples)}")

    train_ds, val_ds = LaneDataset(train_samples, True), LaneDataset(val_samples, False)
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=pin)

    model = UNet().to(device)
    bce = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history, best_iou = [], -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running, count = time.time(), 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = combined_loss(model(x), y, bce)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
            count += x.size(0)
        scheduler.step()

        m = evaluate(model, val_loader, device, bce)
        row = {"epoch": epoch, "train_loss": running / count, "val_loss": m["loss"],
               "val_iou": m["iou"], "val_f1": m["f1"], "val_precision": m["precision"], "val_recall": m["recall"]}
        history.append(row)
        flag = ""
        if m["iou"] > best_iou:
            best_iou = m["iou"]
            torch.save(model.state_dict(), out_dir / "best.pth")
            flag = "  <- best"
        print(f"epoch {epoch:3d}/{args.epochs} | train loss {row['train_loss']:.4f} | val loss {m['loss']:.4f} "
              f"| IoU {m['iou']:.3f} | F1 {m['f1']:.3f} | {time.time() - t0:.0f}s{flag}")

    with open(out_dir / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    save_curves(history, out_dir)

    model.load_state_dict(torch.load(out_dir / "best.pth", map_location=device))
    final = evaluate(model, val_loader, device, bce)
    save_predictions(model, val_ds, device, out_dir)
    fps, latency_ms = measure_fps(model, device)

    summary = (f"Best model on {len(val_samples)} validation images\n"
               f"IoU {final['iou']:.4f} | F1 {final['f1']:.4f} | precision {final['precision']:.4f} "
               f"| recall {final['recall']:.4f}\n"
               f"Inference ({device}): {fps:.1f} FPS, {latency_ms:.1f} ms per {W}x{H} image\n")
    print("\n" + summary)
    (out_dir / "summary.txt").write_text(summary)


if __name__ == "__main__":
    main()
