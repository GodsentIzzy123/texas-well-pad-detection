# Texas Well Pad Detection (Computer Vision)

**Cross-region transfer learning:** detect oil & gas **well pads** from satellite imagery in Midland County, Texas, using RRC public labels and Sentinel-2 patches.

> Portfolio highlight: built an end-to-end geospatial ML pipeline — pad clustering from 20k+ wellbores, COCO multi-object labels, Faster R-CNN training on **tiny targets** (~8–20 px at 10 m), and **F1 ≈ 0.64** on held-out test patches after small-object tuning.

## Results (best run)

| Metric | Val | Test |
|--------|-----|------|
| **F1** | 0.67 | **0.64** |
| Precision | — | 0.72 |
| Recall | — | 0.58 |

- **Model:** Faster R-CNN ResNet50-FPN (COCO pretrained), small-object anchors, binary `well_pad` class  
- **Data:** 500 train + 150 negative + 50 val + 200 test Sentinel-2 patches (~1050 m, ~10 m/px)  
- **Training:** Google Colab Tesla T4, ~2 min/epoch, 10 epochs total  
- **Labels:** Texas RRC shapefile → spatial pad clustering → multi-pad COCO boxes per patch  

Full metrics: [`docs/RESULTS.md`](docs/RESULTS.md)

## Sample labels (Sentinel-2 + COCO boxes)

Each patch can contain many pads (multi-object detection):

| | | |
|:---:|:---:|:---:|
| ![sample 1](docs/assets/label_previews/329_000000_labeled.png) | ![sample 2](docs/assets/label_previews/329_000015_labeled.png) | ![sample 3](docs/assets/label_previews/329_000037_labeled.png) |

More previews in [`docs/assets/label_previews/`](docs/assets/label_previews/).

## What I built

| Component | Description |
|-----------|-------------|
| **Pad clustering** | Cluster RRC well points → pad-level sites (~40 m radius) |
| **Spatial splits** | Train/val/test + n-shot budgets (50/100/500/1000) |
| **Sentinel-2 fetch** | Microsoft Planetary Computer STAC pipeline |
| **COCO labels** | Multi-pad boxes + hard negatives |
| **Detector** | PyTorch Faster R-CNN with small-object RPN/anchor tuning |
| **Colab workflow** | One-click T4 training notebook + Drive trainpack |

## Tech stack

Python · PyTorch · torchvision · GeoPandas · Rasterio · STAC/Planetary Computer · Faster R-CNN · COCO format

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,ml]"

awd-tx setup-dirs
awd-tx rrc-instructions --county midland
# Place well329.zip at data/raw/rrc/wells/well329.zip
awd-tx pilot --county midland
```

Fetch imagery, build labels, train:

```bash
awd-tx fetch-s2 --county midland --split train --budget n500
awd-tx build-labels --patch-dir data/processed/patches/sentinel2/fips_329/n500 --box-half-m 80
awd-tx train-detector --train-dir .../n500 --train-dir .../negatives --val-dir .../val --binary
```

**Colab (recommended for GPU):** see [`notebooks/colab_train_n500.ipynb`](notebooks/colab_train_n500.ipynb). Upload the trainpack zip to Drive and run all cells.

## Research direction

Transfer models trained on the [Alberta Wells Dataset (AWD)](https://arxiv.org/abs/2410.09032) to Texas and measure zero-shot vs n-shot adaptation. Interim imagery is Sentinel-2 (10 m); PlanetScope (~3 m) when E&R access is approved.

## Project layout

```
src/awd_texas/     CLI + pads, labels, Sentinel-2, Faster R-CNN train/eval
notebooks/         Colab training notebook
docs/assets/       Label preview images (portfolio)
docs/results/      Metrics JSON
configs/           Experiment YAMLs
tests/             Unit tests (no downloads)
```

Large raw/processed data and checkpoints stay local (see `.gitignore`).

## Citation (source dataset inspiration)

```bibtex
@misc{seth2024albertawellsdatasetpinpointing,
  title={Alberta Wells Dataset: Pinpointing Oil and Gas Wells from Satellite Imagery},
  author={Pratinav Seth and Michelle Lin and Brefo Dwamena Yaw and Jade Boutot and Mary Kang and David Rolnick},
  year={2024},
  eprint={2410.09032},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2410.09032},
}
```

## License

MIT (code). Texas RRC data and Sentinel-2 imagery subject to their respective terms.
