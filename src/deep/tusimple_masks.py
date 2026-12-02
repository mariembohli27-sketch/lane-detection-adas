"""TuSimple labels -> binary lane masks, with a visual check.

TuSimple stores each annotated frame as one JSON line:
    {"lanes": [[x1, x2, ...], ...], "h_samples": [160, 170, ...], "raw_file": "clips/.../20.jpg"}
For lane i, lanes[i][k] is the x position (pixels) at height h_samples[k]; -2 means "no lane here".
We draw those points as thick polylines to obtain the target mask the UNet must predict.

Usage (from the project root):
    python src/deep/tusimple_masks.py                       # checks data/sample
    python src/deep/tusimple_masks.py --data data/sample2 --n 4
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

ORIG_W, ORIG_H = 1280, 720


def load_labels(data_dir):
    """Read every label_data*.json found under data_dir -> list of dicts."""
    entries = []
    for js in sorted(Path(data_dir).rglob("label_data*.json")):
        with open(js, encoding="utf-8") as f:
            entries += [json.loads(line) for line in f if line.strip()]
    return entries


def make_mask(lanes, h_samples, size=(ORIG_W, ORIG_H), thickness=8):
    """Binary mask (0/255) with every lane drawn as a polyline.

    The mask is drawn at the original 1280x720 resolution, then resized with
    nearest-neighbour so it stays strictly binary and matches a resized image.
    """
    mask = np.zeros((ORIG_H, ORIG_W), dtype=np.uint8)
    for lane in lanes:
        pts = [(int(x), int(y)) for x, y in zip(lane, h_samples) if x >= 0]
        if len(pts) >= 2:
            cv2.polylines(mask, [np.array(pts, dtype=np.int32)], False, 255, thickness)
    if size != (ORIG_W, ORIG_H):
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    return mask


def index_images(data_dir):
    """Map 'clips/.../20.jpg' (the raw_file key) -> real file path on disk."""
    index = {}
    for p in Path(data_dir).rglob("20.jpg"):
        parts = p.parts
        if "clips" in parts:
            index["/".join(parts[parts.index("clips"):])] = p
    return index


def read_image(path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/sample")
    parser.add_argument("--n", type=int, default=3, help="number of examples to display")
    parser.add_argument("--out", default="reports/figures")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    entries = load_labels(args.data)
    images = index_images(args.data)
    matched = [e for e in entries if e["raw_file"] in images]
    print(f"Label entries found : {len(entries)}")
    print(f"Images found (20.jpg): {len(images)}")
    print(f"Labels with a matching image: {len(matched)}")

    if not matched:
        print("\nNo label matches any image. The label_data_*.json files describe the TRAIN set,")
        print("but your images probably come from the TEST set. Re-sample from train_set")
        print("(see the Colab snippet) so images and labels belong together.")
        return

    chosen = matched[: args.n]
    fig, axes = plt.subplots(len(chosen), 3, figsize=(15, 3.6 * len(chosen)), squeeze=False)
    for row, e in zip(axes, chosen):
        img = read_image(images[e["raw_file"]])
        img = cv2.resize(img, (ORIG_W, ORIG_H))
        mask = make_mask(e["lanes"], e["h_samples"])
        overlay = img.copy()
        overlay[mask > 0] = (0, 255, 0)
        overlay = cv2.addWeighted(img, 0.5, overlay, 0.5, 0)
        n_lanes = sum(1 for lane in e["lanes"] if sum(x >= 0 for x in lane) >= 2)
        for ax, im, title in zip(
            row,
            (cv2.cvtColor(img, cv2.COLOR_BGR2RGB), mask, cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)),
            (f"Image ({n_lanes} annotated lanes)", "Target mask", "Overlay"),
        ):
            ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
            ax.set_title(title, fontsize=10)
            ax.axis("off")
    plt.tight_layout()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "masks_check.png"
    fig.savefig(out_file, dpi=130)
    print(f"Saved: {out_file}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
