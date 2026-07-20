"""Multi-pad detection labels for imagery patches (COCO format)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import rowcol
from shapely.geometry import box
from tqdm import tqdm

from awd_texas.paths import DEFAULT_PATCH_SIZE_M, ensure_data_dirs

logger = logging.getLogger(__name__)

# Approximate visible pad footprint half-size (meters). Used to turn points → boxes.
DEFAULT_PAD_BOX_HALF_M = 80.0

# COCO categories for detection + status (AWD-aligned names in supercategory note).
STATUS_CATEGORIES = [
    {"id": 1, "name": "well_pad", "supercategory": "oilgas"},  # generic presence
    {"id": 2, "name": "active", "supercategory": "status"},
    {"id": 3, "name": "inactive", "supercategory": "status"},  # ≈ AWD suspended
    {"id": 4, "name": "abandoned", "supercategory": "status"},
    {"id": 5, "name": "other", "supercategory": "status"},
]

STATUS_TO_CAT = {
    "active": 2,
    "inactive": 3,
    "abandoned": 4,
    "other": 5,
    "unknown": 1,
}


def _status_category_id(row) -> int:
    if "status" not in row.index:
        return 1
    return STATUS_TO_CAT.get(str(row.get("status", "unknown")), 1)


def _utm_epsg_for_lon(lon: float) -> str:
    zone = int((lon + 180) // 6) + 1
    return f"EPSG:{32600 + zone}"


def pads_in_patch_bounds(
    pads_utm: gpd.GeoDataFrame,
    west: float,
    south: float,
    east: float,
    north: float,
) -> gpd.GeoDataFrame:
    """Return pads whose points fall inside the patch extent (UTM)."""
    window = box(west, south, east, north)
    return pads_utm[pads_utm.intersects(window)].copy()


def point_to_pixel_bbox(
    x: float,
    y: float,
    transform,
    half_m: float,
    width: int,
    height: int,
) -> list[float] | None:
    """Convert a UTM point + half-size (m) to COCO bbox [x, y, w, h] in pixels.

    Assumes the GeoTIFF is in a projected CRS with meter units (UTM).
    """
    # Pixel size from affine (usually ~10 for S2)
    px_size_x = abs(transform.a)
    px_size_y = abs(transform.e)
    half_px_x = half_m / px_size_x
    half_px_y = half_m / px_size_y

    row, col = rowcol(transform, x, y)
    x0 = float(col) - half_px_x
    y0 = float(row) - half_px_y
    w = 2.0 * half_px_x
    h = 2.0 * half_px_y

    # Clip to image
    x1 = min(width, max(0.0, x0 + w))
    y1 = min(height, max(0.0, y0 + h))
    x0 = min(width, max(0.0, x0))
    y0 = min(height, max(0.0, y0))
    w = x1 - x0
    h = y1 - y0
    if w < 1 or h < 1:
        return None
    return [x0, y0, w, h]


def build_coco_for_patch_dir(
    patch_dir: Path,
    pads_path: Path,
    out_json: Path | None = None,
    pad_box_half_m: float = DEFAULT_PAD_BOX_HALF_M,
    patch_size_m: float = DEFAULT_PATCH_SIZE_M,
) -> dict:
    """Build COCO detection labels: every pad inside each patch extent.

    ``patch_dir`` should contain ``*.tif`` named by seed ``pad_id`` (positives)
    or ``neg_*.tif`` (negatives → zero annotations).
    """
    ensure_data_dirs()
    pads = gpd.read_file(pads_path)
    if pads.crs is None:
        pads = pads.set_crs("EPSG:4326")
    else:
        pads = pads.to_crs("EPSG:4326")

    tifs = sorted(patch_dir.glob("*.tif"))
    if not tifs:
        raise FileNotFoundError(f"No GeoTIFFs in {patch_dir}")

    # Project pads once into the UTM zone of the first patch centroid
    lon0 = float(pads.geometry.x.mean())
    epsg = _utm_epsg_for_lon(lon0)
    pads_utm = pads.to_crs(epsg)

    images = []
    annotations = []
    ann_id = 1
    image_id = 1
    n_empty = 0
    pad_counts = []

    for tif in tqdm(tifs, desc="Label patches"):
        with rasterio.open(tif) as src:
            transform = src.transform
            width, height = src.width, src.height
            crs = src.crs
            bounds = src.bounds  # left, bottom, right, top in CRS units

        # Ensure pads are in same CRS as raster
        if crs is not None and str(crs) != epsg:
            local_pads = pads.to_crs(crs)
        else:
            local_pads = pads_utm

        west, south, east, north = bounds.left, bounds.bottom, bounds.right, bounds.top
        inside = pads_in_patch_bounds(local_pads, west, south, east, north)

        images.append(
            {
                "id": image_id,
                "file_name": tif.name,
                "width": width,
                "height": height,
                "seed_id": tif.stem,
            }
        )

        n_boxes = 0
        for _, row in inside.iterrows():
            geom = row.geometry
            bbox = point_to_pixel_bbox(
                float(geom.x),
                float(geom.y),
                transform,
                half_m=pad_box_half_m,
                width=width,
                height=height,
            )
            if bbox is None:
                continue
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": _status_category_id(row),
                    "bbox": bbox,
                    "area": float(bbox[2] * bbox[3]),
                    "iscrowd": 0,
                    "pad_id": str(row.get("pad_id", "")),
                    "n_wells": int(row.get("n_wells", 1)) if "n_wells" in row.index else 1,
                    "status": str(row.get("status", "unknown")) if "status" in row.index else "unknown",
                    "awd_status": str(row.get("awd_status", "unknown"))
                    if "awd_status" in row.index
                    else "unknown",
                }
            )
            ann_id += 1
            n_boxes += 1

        if n_boxes == 0:
            n_empty += 1
        pad_counts.append(n_boxes)
        image_id += 1

    coco = {
        "info": {
            "description": "Texas well-pad detection labels (multi-pad per patch)",
            "pad_box_half_m": pad_box_half_m,
            "patch_size_m": patch_size_m,
            "pads_source": str(pads_path),
            "patch_dir": str(patch_dir),
        },
        "licenses": [],
        "categories": STATUS_CATEGORIES,
        "images": images,
        "annotations": annotations,
    }

    summary = {
        "n_images": len(images),
        "n_annotations": len(annotations),
        "n_empty_images": n_empty,
        "mean_pads_per_image": float(np.mean(pad_counts)) if pad_counts else 0.0,
        "max_pads_per_image": int(np.max(pad_counts)) if pad_counts else 0,
        "pad_box_half_m": pad_box_half_m,
    }
    coco["info"]["summary"] = summary

    out_json = out_json or (patch_dir / "labels_coco.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(coco, indent=2))
    (patch_dir / "labels_summary.json").write_text(json.dumps(summary, indent=2))
    logger.info(
        "Labeled %s images → %s boxes (mean %.2f pads/image). Wrote %s",
        summary["n_images"],
        summary["n_annotations"],
        summary["mean_pads_per_image"],
        out_json,
    )
    return coco


def render_label_previews(
    patch_dir: Path,
    coco_path: Path | None = None,
    out_dir: Path | None = None,
    max_images: int | None = 30,
) -> Path:
    """Draw COCO boxes on RGB previews for visual QA."""
    from PIL import Image, ImageDraw

    coco_path = coco_path or (patch_dir / "labels_coco.json")
    coco = json.loads(coco_path.read_text())
    out_dir = out_dir or (patch_dir / "label_previews")
    out_dir.mkdir(parents=True, exist_ok=True)

    anns_by_image: dict[int, list] = {}
    for ann in coco["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    images = coco["images"]
    if max_images is not None:
        images = images[:max_images]

    for img in images:
        tif = patch_dir / img["file_name"]
        if not tif.exists():
            continue
        with rasterio.open(tif) as src:
            rgb = src.read([1, 2, 3]).astype(np.float32)
        out = np.zeros((rgb.shape[1], rgb.shape[2], 3), dtype=np.uint8)
        for i in range(3):
            band = rgb[i]
            mask = band > 0
            if mask.any():
                lo, hi = np.percentile(band[mask], [2, 98])
            else:
                lo, hi = 0.0, 1.0
            if hi <= lo:
                hi = lo + 1e-6
            out[:, :, i] = (np.clip((band - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)

        scale = 4
        pil = Image.fromarray(out, mode="RGB").resize(
            (out.shape[1] * scale, out.shape[0] * scale), Image.NEAREST
        )
        draw = ImageDraw.Draw(pil)
        for ann in anns_by_image.get(img["id"], []):
            x, y, w, h = ann["bbox"]
            box_xy = [x * scale, y * scale, (x + w) * scale, (y + h) * scale]
            color = {
                2: (0, 220, 80),  # active - green
                3: (255, 200, 0),  # inactive - yellow
                4: (255, 70, 70),  # abandoned - red
                5: (160, 160, 160),  # other - gray
            }.get(ann.get("category_id", 1), (0, 255, 80))
            draw.rectangle(box_xy, outline=color, width=2)
        dest = out_dir / f"{Path(img['file_name']).stem}_labeled.png"
        pil.save(dest)

    return out_dir
