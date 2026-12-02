"""Classical pipeline, part 2: bird's-eye view, sliding windows, polynomial fit.

Steps: binary mask -> perspective warp (top view) -> sliding windows
       -> 2nd-order polynomial per lane -> offset/curvature -> overlay on the original.

Usage (from the project root, virtual environment active):
    python src/classical/lane_fit.py
    python src/classical/lane_fit.py "data\\sample\\...\\20.jpg"
    python src/classical/lane_fit.py "...\\20.jpg" --mask color    # use only the color mask
"""
import argparse
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.classical.thresholding import color_mask, gradient_mask, region_of_interest  # noqa: E402
from src.common.visualize import find_first_image, preprocess  # noqa: E402

# ---- Parameters to tune ----
# Trapezoid on the road (fractions of width/height): bottom-left, top-left, top-right, bottom-right.
# Adjust it until the two green lines in figure panel 1 follow the lane lines.
SRC_FRAC = [(0.02, 1.00), (0.41, 0.48), (0.59, 0.48), (0.86, 1.00)]
DST_FRAC = [(0.25, 1.00), (0.25, 0.00), (0.75, 0.00), (0.75, 1.00)]
N_WINDOWS, MARGIN, MIN_PIX = 9, 100, 50
LANE_WIDTH_M = 3.7          # standard lane width, used to convert pixels to meters
Y_METERS = 30.0             # APPROXIMATE road length visible in the warped image


def perspective_matrices(w, h):
    src = np.float32([(x * w, y * h) for x, y in SRC_FRAC])
    dst = np.float32([(x * w, y * h) for x, y in DST_FRAC])
    return cv2.getPerspectiveTransform(src, dst), cv2.getPerspectiveTransform(dst, src), src


def find_lane_pixels(binary):
    """Sliding windows: start at the histogram peaks, move up, re-center on found pixels."""
    h, w = binary.shape
    histogram = (binary[h // 2:, :] > 0).sum(axis=0)
    mid = w // 2
    x_left, x_right = int(np.argmax(histogram[:mid])), int(np.argmax(histogram[mid:]) + mid)

    nz_y, nz_x = binary.nonzero()
    win_h = h // N_WINDOWS
    left_idx, right_idx = [], []
    vis = np.dstack([binary] * 3)

    for i in range(N_WINDOWS):
        y_low, y_high = h - (i + 1) * win_h, h - i * win_h
        in_rows = (nz_y >= y_low) & (nz_y < y_high)
        for side, x_c in (("L", x_left), ("R", x_right)):
            good = np.where(in_rows & (nz_x >= x_c - MARGIN) & (nz_x < x_c + MARGIN))[0]
            cv2.rectangle(vis, (x_c - MARGIN, y_low), (x_c + MARGIN, y_high), (0, 255, 0), 3)
            (left_idx if side == "L" else right_idx).append(good)
            if len(good) > MIN_PIX:
                new_x = int(nz_x[good].mean())
                if side == "L":
                    x_left = new_x
                else:
                    x_right = new_x

    left_idx, right_idx = np.concatenate(left_idx), np.concatenate(right_idx)
    return (nz_x[left_idx], nz_y[left_idx]), (nz_x[right_idx], nz_y[right_idx]), vis


def fit_poly(points, min_points=200):
    xs, ys = points
    if len(xs) < min_points:
        return None
    return np.polyfit(ys, xs, 2)  # x = A*y^2 + B*y + C


def measure(left_fit, right_fit, w, h):
    """Vehicle offset from lane center and curvature radius (approximate meters)."""
    y = h - 1
    xl, xr = np.polyval(left_fit, y), np.polyval(right_fit, y)
    xm = LANE_WIDTH_M / max(xr - xl, 1)
    offset = ((xl + xr) / 2 - w / 2) * xm        # >0: car is left of the lane center
    ym = Y_METERS / h
    ys = np.linspace(0, h - 1, h)
    radii = []
    for fit in (left_fit, right_fit):
        f = np.polyfit(ys * ym, np.polyval(fit, ys) * xm, 2)
        radii.append((1 + (2 * f[0] * y * ym + f[1]) ** 2) ** 1.5 / max(abs(2 * f[0]), 1e-9))
    return offset, float(np.mean(radii))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", nargs="?")
    parser.add_argument("--mask", choices=["combined", "color"], default="combined")
    parser.add_argument("--out", default="reports/figures")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    path = Path(args.image) if args.image else find_first_image(Path("data/sample"))
    if not path.is_file():
        raise FileNotFoundError(f"Not an image file: {path} (the path must end with e.g. 20.jpg)")
    raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if raw is None:
        raise ValueError(f"File exists but is not a valid image: {path}")

    original = cv2.resize(raw, (1280, 720))
    h, w = original.shape[:2]
    image = preprocess(original)
    mask = color_mask(image) if args.mask == "color" else cv2.bitwise_or(color_mask(image), gradient_mask(image))
    mask, _ = region_of_interest(mask)

    M, Minv, src = perspective_matrices(w, h)
    warped = cv2.warpPerspective(mask, M, (w, h), flags=cv2.INTER_LINEAR)

    left_pts, right_pts, windows_vis = find_lane_pixels(warped)
    left_fit, right_fit = fit_poly(left_pts), fit_poly(right_pts)

    roi_view = original.copy()
    cv2.polylines(roi_view, [src.astype(np.int32)], True, (0, 255, 0), 3)
    result = original.copy()
    status = "Lane NOT found (too few pixels): adjust thresholds / SRC_FRAC"

    if left_fit is not None and right_fit is not None:
        ploty = np.linspace(0, h - 1, h)
        lx, rx = np.polyval(left_fit, ploty), np.polyval(right_fit, ploty)
        for xs, col in ((lx, (255, 0, 0)), (rx, (0, 0, 255))):  # drawn in RGB later -> shown as red / blue
            pts = np.int32(np.column_stack([xs, ploty]))
            cv2.polylines(windows_vis, [pts], False, (255, 255, 0), 6)
        area = np.int32(np.vstack([np.column_stack([lx, ploty]), np.column_stack([rx, ploty])[::-1]]))
        layer = np.zeros_like(original)
        cv2.fillPoly(layer, [area], (0, 255, 0))
        layer = cv2.warpPerspective(layer, Minv, (w, h))
        result = cv2.addWeighted(original, 1.0, layer, 0.4, 0)
        offset, radius = measure(left_fit, right_fit, w, h)
        side = "left" if offset > 0 else "right"
        status = f"Offset: {abs(offset):.2f} m {side} of center | Curvature radius: ~{radius:.0f} m (approx.)"
    print(status)

    panels = [
        (cv2.cvtColor(roi_view, cv2.COLOR_BGR2RGB), "1. Source trapezoid (should follow the lane)"),
        (warped, "2. Bird's-eye view of the mask"),
        (cv2.cvtColor(windows_vis, cv2.COLOR_BGR2RGB), "3. Sliding windows + polynomial fit"),
        (cv2.cvtColor(result, cv2.COLOR_BGR2RGB), "4. Result on the original image"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, (img, title) in zip(axes.ravel(), panels):
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle(status, fontsize=10)
    plt.tight_layout()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"lanefit_{path.parent.name}_{path.stem}.png"
    fig.savefig(out_file, dpi=150)
    print(f"Saved: {out_file}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
