# Midland pilot — detection results

## Best run (Colab T4, n500 + negatives)

| Split | F1 | Precision | Recall | TP | FP | FN |
|-------|-----|-----------|--------|----|----|-----|
| Val (best checkpoint) | **0.67** | — | — | — | — | — |
| Test | **0.64** | 0.72 | 0.58 | 1092 | 430 | 779 |

**Setup:** Faster R-CNN ResNet50-FPN, small-object anchors, 416 px input, 80 m pad boxes, Sentinel-2 (~10 m), Midland County (FIPS 329).

**Training time:** ~2 min/epoch on Colab T4 (~25 min total for 10 epochs).

## Baseline (local MPS, n100)

| Split | F1 | Precision | Recall |
|-------|-----|-----------|--------|
| Test | 0.003 | 0.002 | 0.010 |

Same task, but fewer patches, MobileNet backbone, 256 px — pads are tiny at 10 m resolution, so small-object tuning and scale matter.

## Label previews

See [`assets/label_previews/`](assets/label_previews/) for COCO bounding boxes on Sentinel-2 patches (multi-pad per image).
