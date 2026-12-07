# Lane Detection for ADAS: classical pipeline vs. UNet

Course project, *Computer Vision and Deep Learning*, Automotive Software Engineering, École Nationale d’Ingénieurs de Sousse (ENISo).
Author: Mariem BOHLI

Lane detection is the base of driver-assistance functions such as lane departure warning. This repository compares two ways of finding lane markings on the TuSimple highway dataset:

1. **Classical pipeline (OpenCV):** hand-written rules, no training. It is the baseline.
2. **UNet (PyTorch):** a neural network that labels every pixel as lane or background, trained from scratch.


## Results (UNet, 725 validation images)

| Metric | Value | Meaning |
|---|---|---|
| IoU | 0.488 | overlap between predicted and true lane pixels (strict) |
| F1-score | 0.656 | balance of precision (0.614) and recall (0.703) |
| F1, 2 px tolerance | 0.904 | a pixel is correct if the other mask has a lane within 2 px |
| Point F1, 20 px | 0.917 | simplified TuSimple-style criterion, **not** the official evaluator |
| Speed | 103 FPS | forward pass of one 512×256 image on a Tesla T4 GPU |

Lane masks are only about 3 px wide, so a 1 to 2 px offset lowers IoU a lot; this is why tolerant scores are reported next to it. The UNet has 1,942,577 parameters and was trained for 15 epochs on 2,901 images.

## Limitations

- The classical pipeline has **not yet been scored** with the same metrics, so the comparison with the UNet is qualitative so far.
- No separate test set: the 725 validation images were also used to pick the best epoch, so scores are slightly optimistic. The split is random.
- Only daytime highway images (TuSimple) were used.

## Repository structure

```
src/common/visualize.py        preprocessing preview (CLAHE + blur)
src/classical/thresholding.py  colour + gradient lane mask, region of interest
src/classical/lane_fit.py      bird's-eye view, sliding windows, polynomial fit
src/deep/unet.py               UNet architecture (python src/deep/unet.py prints every layer)
src/deep/tusimple_masks.py     TuSimple annotations -> binary masks
src/deep/train.py              training (BCE + Dice loss, Adam, augmentation)
src/deep/evaluate.py           full evaluation (IoU, F1, tolerant and point metrics)
src/deep/metrics.py            metric helpers
reports/                       figures and results
```

## Run it

```bash
pip install -r requirements.txt

# classical pipeline on one image
python src/classical/lane_fit.py path/to/20.jpg

# UNet layer summary (no data needed)
python src/deep/unet.py
```

**Training and evaluation** were run in a Kaggle notebook with a GPU, with the TuSimple dataset attached (`manideep1108/tusimple`):

```bash
git clone <this repository> && cd lane-detection-adas
python -u src/deep/train.py --data /kaggle/input --epochs 15 --workers 2 --out /kaggle/working/run1
python -u src/deep/evaluate.py --data /kaggle/input --weights /kaggle/working/run1/best.pth --out /kaggle/working/eval
```

The dataset and the trained weights are not included in this repository.

## Data and references

- TuSimple lane detection benchmark: https://github.com/TuSimple/tusimple-benchmark (Kaggle mirror: https://www.kaggle.com/datasets/manideep1108/tusimple). Check the dataset terms before reuse.
- O. Ronneberger, P. Fischer, T. Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.

The full write-up is in the project paper (IEEE format report).
