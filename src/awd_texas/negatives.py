"""Sample hard-negative locations (no well pads nearby) for detection training."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Point

from awd_texas.paths import DEFAULT_PATCH_SIZE_M, ensure_data_dirs

logger = logging.getLogger(__name__)


def _project_utm(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    lon = float(gdf.geometry.x.mean())
    lat = float(gdf.geometry.y.mean())
    zone = int((lon + 180) // 6) + 1
    epsg = 32600 + zone if lat >= 0 else 32700 + zone
    return gdf.to_crs(epsg=epsg)


def sample_negative_points(
    pads: gpd.GeoDataFrame,
    n_negatives: int = 100,
    exclusion_radius_m: float | None = None,
    seed: int = 42,
    max_tries: int = 50_000,
) -> gpd.GeoDataFrame:
    """Sample random points inside the pads bounding box, far from any pad.

    Default exclusion keeps the full patch clear of pads:
    ``patch_size/2 + margin``.
    """
    if pads.crs is None:
        pads = pads.set_crs("EPSG:4326")
    else:
        pads = pads.to_crs("EPSG:4326")

    exclusion_radius_m = exclusion_radius_m or (DEFAULT_PATCH_SIZE_M / 2.0 + 100.0)

    pads_utm = _project_utm(pads)
    coords = np.column_stack([pads_utm.geometry.x.values, pads_utm.geometry.y.values])
    tree = cKDTree(coords)

    minx, miny, maxx, maxy = pads_utm.total_bounds
    # Shrink bbox slightly so patches stay near the oilfield extent
    rng = np.random.default_rng(seed)
    chosen: list[Point] = []
    tries = 0

    while len(chosen) < n_negatives and tries < max_tries:
        tries += 1
        x = float(rng.uniform(minx, maxx))
        y = float(rng.uniform(miny, maxy))
        dist, _ = tree.query([x, y])
        if dist < exclusion_radius_m:
            continue
        # Also keep negatives apart from each other
        if chosen:
            prev = np.array([[p.x, p.y] for p in chosen])
            if np.min(np.linalg.norm(prev - np.array([x, y]), axis=1)) < exclusion_radius_m * 0.5:
                continue
        chosen.append(Point(x, y))

    if len(chosen) < n_negatives:
        logger.warning(
            "Only sampled %s/%s negatives after %s tries (exclusion=%.0fm)",
            len(chosen),
            n_negatives,
            tries,
            exclusion_radius_m,
        )

    gdf = gpd.GeoDataFrame(
        {
            "pad_id": [f"neg_{i:06d}" for i in range(len(chosen))],
            "n_wells": [0] * len(chosen),
            "is_negative": [True] * len(chosen),
            "geometry": chosen,
        },
        crs=pads_utm.crs,
    ).to_crs("EPSG:4326")
    return gdf


def write_negatives(
    pads_path: Path,
    out_path: Path,
    n_negatives: int = 100,
    exclusion_radius_m: float | None = None,
    seed: int = 42,
) -> Path:
    ensure_data_dirs()
    pads = gpd.read_file(pads_path)
    negs = sample_negative_points(
        pads,
        n_negatives=n_negatives,
        exclusion_radius_m=exclusion_radius_m,
        seed=seed,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    negs.to_file(out_path, driver="GeoJSON")
    summary = {
        "n_negatives": len(negs),
        "exclusion_radius_m": exclusion_radius_m or (DEFAULT_PATCH_SIZE_M / 2.0 + 100.0),
        "output": str(out_path),
    }
    out_path.with_name(out_path.stem + "_summary.json").write_text(json.dumps(summary, indent=2))
    return out_path
