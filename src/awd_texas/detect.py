"""Train / evaluate a Faster R-CNN well-pad detector on Texas S2 patches."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
import torchvision
from torch.utils.data import DataLoader
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from tqdm import tqdm

from awd_texas.dataset import (
    LABEL_NAMES_BINARY,
    LABEL_NAMES_MULTICLASS,
    PadDetectionDataset,
    collate_fn,
)
from awd_texas.paths import OUTPUTS_DIR, ensure_data_dirs

logger = logging.getLogger(__name__)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_model(
    num_classes: int,
    backbone: str = "resnet50",
    small_objects: bool = True,
) -> torch.nn.Module:
    """Build detection model tuned for tiny Sentinel-2 well pads."""
    from torchvision.models.detection.anchor_utils import AnchorGenerator

    if backbone == "mobilenet":
        weights = torchvision.models.detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
        model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights=weights)
    else:
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    if small_objects:
        # Smaller anchors across FPN levels (default COCO anchors are too large for ~8–20 px pads).
        n_levels = 5
        sizes = ((8,), (16,), (32,), (64,), (128,))
        aspect = ((0.5, 1.0, 2.0),) * n_levels
        model.rpn.anchor_generator = AnchorGenerator(sizes=sizes, aspect_ratios=aspect)
        # Keep more proposals; upscale short side for tiny targets.
        model.rpn._pre_nms_top_n = {"training": 2000, "testing": 1000}
        model.rpn._post_nms_top_n = {"training": 1000, "testing": 300}
        model.roi_heads.detections_per_img = 150
        model.transform.min_size = (800,)
        model.transform.max_size = 1333
    return model


@torch.no_grad()
def evaluate_detection(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    score_thresh: float = 0.3,
    iou_thresh: float = 0.3,
    label_names: dict[int, str] | None = None,
) -> dict:
    """Simple per-image matching metrics (precision/recall/F1) at fixed thresholds."""
    label_names = label_names or LABEL_NAMES_MULTICLASS
    model.eval()
    tp = fp = fn = 0
    per_class = {k: {"tp": 0, "fp": 0, "fn": 0} for k in label_names}

    for images, targets in tqdm(loader, desc="eval", leave=False):
        images = [img.to(device) for img in images]
        outputs = model(images)
        for out, tgt in zip(outputs, targets):
            keep = out["scores"] >= score_thresh
            pred_boxes = out["boxes"][keep].detach().cpu()
            pred_labels = out["labels"][keep].detach().cpu()
            gt_boxes = tgt["boxes"]
            gt_labels = tgt["labels"]

            matched_gt = set()
            for pb, pl in zip(pred_boxes, pred_labels):
                pl = int(pl)
                best_iou, best_j = 0.0, None
                for j, (gb, gl) in enumerate(zip(gt_boxes, gt_labels)):
                    if j in matched_gt or int(gl) != pl:
                        continue
                    iou = _box_iou(pb, gb)
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                if best_j is not None and best_iou >= iou_thresh:
                    matched_gt.add(best_j)
                    tp += 1
                    if pl in per_class:
                        per_class[pl]["tp"] += 1
                else:
                    fp += 1
                    if pl in per_class:
                        per_class[pl]["fp"] += 1

            for j, gl in enumerate(gt_labels):
                if j not in matched_gt:
                    fn += 1
                    gl = int(gl)
                    if gl in per_class:
                        per_class[gl]["fn"] += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    class_metrics = {}
    for k, name in label_names.items():
        c = per_class[k]
        p = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) else 0.0
        r = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) else 0.0
        class_metrics[name] = {
            "precision": p,
            "recall": r,
            "f1": (2 * p * r / (p + r)) if (p + r) else 0.0,
            **c,
        }
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "score_thresh": score_thresh,
        "iou_thresh": iou_thresh,
        "per_class": class_metrics,
    }


def _box_iou(a: torch.Tensor, b: torch.Tensor) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def train_detector(
    train_dirs: list[Path] | Path,
    val_dir: Path | None = None,
    epochs: int = 10,
    batch_size: int = 4,
    lr: float = 1e-4,
    out_dir: Path | None = None,
    resume: Path | None = None,
    binary: bool = False,
    image_size: int = 416,
    score_thresh: float = 0.2,
    backbone: str = "resnet50",
    small_objects: bool = True,
) -> dict:
    from torch.utils.data import ConcatDataset

    ensure_data_dirs()
    device = get_device()
    out_dir = out_dir or (OUTPUTS_DIR / ("texas_binary_detector" if binary else "texas_scratch_detector"))
    out_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(train_dirs, (str, Path)):
        train_dirs = [Path(train_dirs)]
    else:
        train_dirs = [Path(d) for d in train_dirs]

    label_names = LABEL_NAMES_BINARY if binary else LABEL_NAMES_MULTICLASS
    num_classes = 1 + len(label_names)

    datasets = [
        PadDetectionDataset(d, binary=binary, image_size=image_size) for d in train_dirs
    ]
    train_ds = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0
    )
    val_loader = None
    if val_dir and (Path(val_dir) / "labels_coco.json").exists():
        val_ds = PadDetectionDataset(val_dir, binary=binary, image_size=image_size)
        val_loader = DataLoader(
            val_ds, batch_size=max(1, batch_size // 2), shuffle=False, collate_fn=collate_fn, num_workers=0
        )

    model = build_model(num_classes=num_classes, backbone=backbone, small_objects=small_objects)
    if resume and Path(resume).exists():
        state = torch.load(resume, map_location="cpu")
        try:
            model.load_state_dict(state)
            logger.info("Resumed from %s", resume)
        except RuntimeError as exc:
            logger.warning("Could not resume %s (%s); training from COCO init", resume, exc)
    model.to(device)
    logger.info(
        "Training on device=%s binary=%s backbone=%s image_size=%s small_objects=%s n_train=%s",
        device,
        binary,
        backbone,
        image_size,
        small_objects,
        len(train_ds),
    )

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    history = []
    best_f1 = -1.0
    best_path = out_dir / "best.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        n_batches = 0
        n_skipped = 0
        for images, targets in tqdm(train_loader, desc=f"epoch {epoch}/{epochs}"):
            images = [img.to(device) for img in images]
            targets = [
                {k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()} for t in targets
            ]
            loss_dict = model(images, targets)
            losses = [
                v for v in loss_dict.values() if torch.is_tensor(v) and torch.isfinite(v).all()
            ]
            if not losses:
                n_skipped += 1
                optimizer.zero_grad()
                continue
            loss = sum(losses)
            loss_val = float(loss.detach())
            if not torch.isfinite(loss).item() or loss_val > 50:
                n_skipped += 1
                optimizer.zero_grad()
                continue
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            loss_sum += loss_val
            n_batches += 1
        scheduler.step()
        avg_loss = loss_sum / max(n_batches, 1)
        record = {"epoch": epoch, "train_loss": avg_loss, "skipped_batches": n_skipped}

        if val_loader is not None:
            metrics = evaluate_detection(
                model,
                val_loader,
                device,
                score_thresh=score_thresh,
                label_names=label_names,
            )
            record["val"] = metrics
            logger.info(
                "Epoch %s loss=%.4f skipped=%s val_f1=%.3f P=%.3f R=%.3f (tp=%s fp=%s fn=%s)",
                epoch,
                avg_loss,
                n_skipped,
                metrics["f1"],
                metrics["precision"],
                metrics["recall"],
                metrics["tp"],
                metrics["fp"],
                metrics["fn"],
            )
            if metrics["f1"] >= best_f1:
                best_f1 = metrics["f1"]
                torch.save(model.state_dict(), best_path)
        else:
            logger.info("Epoch %s loss=%.4f skipped=%s", epoch, avg_loss, n_skipped)
            torch.save(model.state_dict(), best_path)

        history.append(record)
        torch.save(model.state_dict(), out_dir / "last.pt")

    summary = {
        "device": str(device),
        "binary": binary,
        "num_classes": num_classes,
        "image_size": image_size,
        "backbone": backbone,
        "small_objects": small_objects,
        "epochs": epochs,
        "lr": lr,
        "train_dirs": [str(d) for d in train_dirs],
        "val_dir": str(val_dir) if val_dir else None,
        "best_checkpoint": str(best_path),
        "best_val_f1": best_f1 if best_f1 >= 0 else None,
        "history": history,
        "label_names": label_names,
        "score_thresh": score_thresh,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def run_eval(
    checkpoint: Path,
    patch_dir: Path,
    out_json: Path | None = None,
    score_thresh: float = 0.2,
    binary: bool = False,
    image_size: int = 416,
    backbone: str = "resnet50",
    small_objects: bool = True,
) -> dict:
    device = get_device()
    label_names = LABEL_NAMES_BINARY if binary else LABEL_NAMES_MULTICLASS
    num_classes = 1 + len(label_names)
    model = build_model(num_classes=num_classes, backbone=backbone, small_objects=small_objects)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.to(device)
    ds = PadDetectionDataset(patch_dir, binary=binary, image_size=image_size)
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate_fn, num_workers=0)
    metrics = evaluate_detection(
        model, loader, device, score_thresh=score_thresh, label_names=label_names
    )
    metrics["checkpoint"] = str(checkpoint)
    metrics["patch_dir"] = str(patch_dir)
    metrics["binary"] = binary
    out_json = out_json or (Path(checkpoint).parent / "eval_metrics.json")
    out_json.write_text(json.dumps(metrics, indent=2))
    return metrics
