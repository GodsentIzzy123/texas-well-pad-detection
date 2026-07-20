"""Torch dataset for Texas well-pad detection patches (COCO labels)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
import torch
from PIL import Image
from torch.utils.data import Dataset

# Multi-class: COCO status category_ids → contiguous model labels (background=0).
CAT_TO_LABEL = {
    2: 1,  # active
    4: 2,  # abandoned
    3: 3,  # inactive
    5: 4,  # other
    1: 1,  # generic pad
}

LABEL_NAMES_MULTICLASS = {
    1: "active",
    2: "abandoned",
    3: "inactive",
    4: "other",
}

LABEL_NAMES_BINARY = {
    1: "well_pad",
}

# Back-compat default
LABEL_NAMES = LABEL_NAMES_MULTICLASS


class PadDetectionDataset(Dataset):
    def __init__(
        self,
        patch_dir: Path,
        coco_path: Path | None = None,
        transforms=None,
        image_size: int = 256,
        binary: bool = False,
    ):
        self.patch_dir = Path(patch_dir)
        self.coco_path = Path(coco_path) if coco_path else self.patch_dir / "labels_coco.json"
        self.transforms = transforms
        self.image_size = image_size
        self.binary = binary
        coco = json.loads(self.coco_path.read_text())
        self.images = coco["images"]
        self.anns_by_image: dict[int, list] = {}
        for ann in coco["annotations"]:
            self.anns_by_image.setdefault(ann["image_id"], []).append(ann)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        info = self.images[idx]
        path = self.patch_dir / info["file_name"]
        with rasterio.open(path) as src:
            arr = src.read([1, 2, 3]).astype(np.float32)
            orig_h, orig_w = src.height, src.width
        rgb = np.transpose(np.clip(arr, 0, 1), (1, 2, 0))
        out = np.zeros_like(rgb, dtype=np.uint8)
        for i in range(3):
            band = rgb[:, :, i]
            mask = band > 0
            if mask.any():
                lo, hi = np.percentile(band[mask], [2, 98])
            else:
                lo, hi = 0.0, 1.0
            if hi <= lo:
                hi = lo + 1e-6
            out[:, :, i] = (np.clip((band - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
        image = Image.fromarray(out, mode="RGB")
        sx = self.image_size / float(orig_w)
        sy = self.image_size / float(orig_h)
        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)

        boxes = []
        labels = []
        for ann in self.anns_by_image.get(info["id"], []):
            x, y, w, h = ann["bbox"]
            if w < 1 or h < 1:
                continue
            x0, y0, x1, y1 = x * sx, y * sy, (x + w) * sx, (y + h) * sy
            x0 = float(np.clip(x0, 0, self.image_size - 1))
            y0 = float(np.clip(y0, 0, self.image_size - 1))
            x1 = float(np.clip(x1, 0, self.image_size - 1))
            y1 = float(np.clip(y1, 0, self.image_size - 1))
            min_side = 16.0 if self.binary else 12.0
            if (x1 - x0) < min_side:
                cx = 0.5 * (x0 + x1)
                x0, x1 = cx - min_side / 2, cx + min_side / 2
            if (y1 - y0) < min_side:
                cy = 0.5 * (y0 + y1)
                y0, y1 = cy - min_side / 2, cy + min_side / 2
            x0 = float(np.clip(x0, 0, self.image_size - 1))
            y0 = float(np.clip(y0, 0, self.image_size - 1))
            x1 = float(np.clip(x1, 0, self.image_size - 1))
            y1 = float(np.clip(y1, 0, self.image_size - 1))
            if (x1 - x0) < 2 or (y1 - y0) < 2:
                continue
            boxes.append([x0, y0, x1, y1])
            if self.binary:
                labels.append(1)  # single class: well_pad
            else:
                cat = int(ann.get("category_id", 1))
                labels.append(CAT_TO_LABEL.get(cat, 4))

        if boxes:
            boxes_t = torch.as_tensor(boxes, dtype=torch.float32)
            labels_t = torch.as_tensor(labels, dtype=torch.int64)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([info["id"]]),
            "area": (boxes_t[:, 3] - boxes_t[:, 1]) * (boxes_t[:, 2] - boxes_t[:, 0])
            if len(boxes_t)
            else torch.zeros((0,), dtype=torch.float32),
            "iscrowd": torch.zeros((len(boxes_t),), dtype=torch.int64),
            "file_name": info["file_name"],
        }

        if self.transforms is not None:
            image, target = self.transforms(image, target)
        else:
            image = torch.from_numpy(np.array(image).transpose(2, 0, 1)).float() / 255.0

        return image, target


def collate_fn(batch):
    return tuple(zip(*batch))
