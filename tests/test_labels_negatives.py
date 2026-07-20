"""Tests for multi-pad labels and negative sampling."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point

from awd_texas.labels import build_coco_for_patch_dir, point_to_pixel_bbox
from awd_texas.negatives import sample_negative_points


def test_point_to_pixel_bbox_center():
    transform = from_origin(500000, 3500000, 10, 10)
    bbox = point_to_pixel_bbox(500050, 3499950, transform, half_m=20, width=20, height=20)
    assert bbox is not None
    x, y, w, h = bbox
    assert w == 4.0 and h == 4.0
    assert 3 <= x <= 7 and 3 <= y <= 7


def test_build_coco_counts_neighbor_pads(tmp_path: Path):
    pads = gpd.GeoDataFrame(
        {
            "pad_id": ["329_000001", "329_000002", "329_000003"],
            "n_wells": [1, 2, 1],
            "geometry": [
                Point(-102.0, 32.0),
                Point(-102.002, 32.0),
                Point(-102.05, 32.0),
            ],
        },
        crs="EPSG:4326",
    )
    pads_path = tmp_path / "pads.geojson"
    pads.to_file(pads_path, driver="GeoJSON")

    center = pads.to_crs(32613).geometry.iloc[0]
    half = 500
    west, east = center.x - half, center.x + half
    south, north = center.y - half, center.y + half
    width = height = 100
    transform = rasterio.transform.from_bounds(west, south, east, north, width, height)
    patch_dir = tmp_path / "patches"
    patch_dir.mkdir()
    tif = patch_dir / "329_000001.tif"
    data = np.ones((4, height, width), dtype=np.float32) * 0.2
    with rasterio.open(
        tif,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=4,
        dtype="float32",
        crs="EPSG:32613",
        transform=transform,
    ) as dst:
        dst.write(data)

    coco = build_coco_for_patch_dir(patch_dir, pads_path, pad_box_half_m=40)
    assert coco["info"]["summary"]["n_annotations"] == 2
    assert coco["info"]["summary"]["n_images"] == 1


def test_negatives_far_from_pads():
    # Compact cluster plus two distant corners that enlarge the sampling bbox.
    geoms = [Point(-102.0 + 0.001 * (i % 3), 32.0 + 0.001 * (i // 3)) for i in range(9)]
    geoms += [Point(-102.08, 32.08), Point(-101.92, 31.92)]
    pads = gpd.GeoDataFrame(
        {"pad_id": [f"p{i}" for i in range(len(geoms))], "geometry": geoms},
        crs="EPSG:4326",
    )
    negs = sample_negative_points(pads, n_negatives=5, exclusion_radius_m=500, seed=0)
    assert len(negs) >= 3
    assert bool(negs["is_negative"].all())
