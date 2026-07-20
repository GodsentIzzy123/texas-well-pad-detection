"""Download Sentinel-2 L2A pad patches via Microsoft Planetary Computer (free STAC/COG).

Interim imagery path while Planet Education & Research access is pending.
AWD uses ~3 m PlanetScope; Sentinel-2 is ~10 m — document this domain gap.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds as transform_from_bounds
from shapely.geometry import Point
from tqdm import tqdm

from awd_texas.paths import DEFAULT_PATCH_SIZE_M, PATCHES_DIR, ensure_data_dirs

logger = logging.getLogger(__name__)

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-2-l2a"

# 10 m bands: B02=Blue, B03=Green, B04=Red, B08=NIR
S2_BANDS = ("B04", "B03", "B02", "B08")  # RGB+NIR order to mirror AWD


@dataclass
class FetchConfig:
    patch_size_m: float = DEFAULT_PATCH_SIZE_M
    max_cloud: float = 20.0
    datetime: str = "2023-06-01/2024-09-30"
    max_items: int = 40
    overwrite: bool = False


def _open_catalog():
    import planetary_computer
    import pystac_client

    return pystac_client.Client.open(
        STAC_URL,
        modifier=planetary_computer.sign_inplace,
    )


def _pad_bbox_utm(lon: float, lat: float, patch_size_m: float) -> tuple[str, tuple[float, float, float, float]]:
    """Return (EPSG, west, south, east, north) in a local UTM CRS."""
    zone = int((lon + 180) // 6) + 1
    epsg = f"EPSG:{32600 + zone}"
    gdf = gpd.GeoDataFrame(geometry=[Point(lon, lat)], crs="EPSG:4326").to_crs(epsg)
    x, y = float(gdf.geometry.iloc[0].x), float(gdf.geometry.iloc[0].y)
    half = patch_size_m / 2.0
    return epsg, (x - half, y - half, x + half, y + half)


def search_items(
    pads: gpd.GeoDataFrame,
    cfg: FetchConfig,
):
    """Search low-cloud Sentinel-2 items covering the pad extent."""
    catalog = _open_catalog()
    minx, miny, maxx, maxy = pads.total_bounds
    # Small buffer in degrees (~1 km)
    bbox = [minx - 0.01, miny - 0.01, maxx + 0.01, maxy + 0.01]
    search = catalog.search(
        collections=[COLLECTION],
        bbox=bbox,
        datetime=cfg.datetime,
        query={"eo:cloud_cover": {"lt": cfg.max_cloud}},
        sortby=[{"field": "eo:cloud_cover", "direction": "asc"}],
        max_items=cfg.max_items,
    )
    items = list(search.items())
    if not items:
        raise RuntimeError(
            f"No Sentinel-2 items found for bbox={bbox}, datetime={cfg.datetime}, "
            f"max_cloud={cfg.max_cloud}"
        )
    logger.info("Found %s Sentinel-2 items (lowest cloud=%.1f%%)", len(items), items[0].properties.get("eo:cloud_cover"))
    return items


def _item_covers_point(item, lon: float, lat: float) -> bool:
    geom = item.geometry
    if geom is None:
        return False
    from shapely.geometry import shape

    return shape(geom).covers(Point(lon, lat))


def _pick_item(items, lon: float, lat: float):
    for item in items:
        if _item_covers_point(item, lon, lat):
            return item
    return None


def _read_patch_stack(item, epsg: str, bounds_utm: tuple[float, float, float, float]) -> tuple[np.ndarray, dict]:
    """Window-read RGB+NIR COGs into a (4, H, W) float32 array in reflectance [0, 1]."""
    from rasterio.warp import reproject

    west, south, east, north = bounds_utm
    width = max(1, int(round((east - west) / 10.0)))
    height = max(1, int(round((north - south) / 10.0)))
    dst_transform = transform_from_bounds(west, south, east, north, width, height)

    bands = []
    for band in S2_BANDS:
        asset = item.assets[band]
        dst = np.zeros((height, width), dtype=np.float32)
        with rasterio.open(asset.href) as src:
            reproject(
                source=rasterio.band(src, 1),
                destination=dst,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=epsg,
                resampling=Resampling.bilinear,
                dst_nodata=0,
            )
        bands.append(dst)

    stack = np.stack(bands, axis=0)
    # Sentinel-2 L2A often stored as uint16 reflectance * 10000
    if float(stack.max()) > 1.5:
        stack = stack / 10000.0
    stack = np.clip(stack, 0.0, 1.0)

    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "count": 4,
        "height": height,
        "width": width,
        "crs": epsg,
        "transform": dst_transform,
        "compress": "deflate",
    }
    return stack, profile


def write_patch_geotiff(path: Path, stack: np.ndarray, profile: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(stack)
        dst.update_tags(
            SENSOR="Sentinel-2-L2A",
            BANDS="B04,B03,B02,B08",
            NOTE="Interim imagery; PlanetScope preferred to match AWD",
        )


def fetch_patches_for_pads(
    pads: gpd.GeoDataFrame,
    out_dir: Path,
    cfg: FetchConfig | None = None,
    limit: int | None = None,
) -> dict:
    """Download one Sentinel-2 patch GeoTIFF per pad.

    Returns a summary dict with success/skip/fail counts and manifest path.
    """
    ensure_data_dirs()
    cfg = cfg or FetchConfig()
    out_dir.mkdir(parents=True, exist_ok=True)

    if pads.crs is None:
        pads = pads.set_crs("EPSG:4326")
    else:
        pads = pads.to_crs("EPSG:4326")

    if limit is not None:
        pads = pads.iloc[:limit].copy()

    items = search_items(pads, cfg)
    manifest = []
    n_ok = n_skip = n_fail = 0

    for _, row in tqdm(pads.iterrows(), total=len(pads), desc="S2 patches"):
        pad_id = str(row["pad_id"])
        out_path = out_dir / f"{pad_id}.tif"
        if out_path.exists() and not cfg.overwrite:
            n_skip += 1
            manifest.append({"pad_id": pad_id, "status": "skipped", "path": str(out_path)})
            continue

        lon, lat = float(row.geometry.x), float(row.geometry.y)
        item = _pick_item(items, lon, lat)
        if item is None:
            n_fail += 1
            manifest.append({"pad_id": pad_id, "status": "no_item", "lon": lon, "lat": lat})
            continue

        try:
            epsg, bounds = _pad_bbox_utm(lon, lat, cfg.patch_size_m)
            stack, profile = _read_patch_stack(item, epsg, bounds)
            write_patch_geotiff(out_path, stack, profile)
            n_ok += 1
            manifest.append(
                {
                    "pad_id": pad_id,
                    "status": "ok",
                    "path": str(out_path),
                    "item_id": item.id,
                    "cloud_cover": item.properties.get("eo:cloud_cover"),
                    "datetime": item.properties.get("datetime"),
                }
            )
        except Exception as exc:  # noqa: BLE001 — collect per-pad failures
            logger.warning("Failed pad %s: %s", pad_id, exc)
            n_fail += 1
            manifest.append({"pad_id": pad_id, "status": "error", "error": str(exc)})

    summary = {
        "n_requested": len(pads),
        "n_ok": n_ok,
        "n_skip": n_skip,
        "n_fail": n_fail,
        "out_dir": str(out_dir),
        "sensor": "sentinel2",
        "patch_size_m": cfg.patch_size_m,
        "datetime": cfg.datetime,
        "max_cloud": cfg.max_cloud,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps({"summary": summary, "patches": manifest}, indent=2))
    summary["manifest"] = str(manifest_path)
    return summary


def load_pad_subset(
    pads_path: Path,
    splits_path: Path | None = None,
    split: str = "test",
    budget: str | None = None,
    max_pads: int | None = None,
) -> gpd.GeoDataFrame:
    """Load pads filtered by split and/or fine-tune budget key (e.g. n50)."""
    pads = gpd.read_file(pads_path)
    if splits_path and splits_path.exists():
        splits = json.loads(splits_path.read_text())
        if budget:
            ids = set(splits["finetune_budgets"][budget])
        else:
            ids = set(splits[split])
        pads = pads[pads["pad_id"].astype(str).isin(ids)].copy()
    if max_pads is not None:
        pads = pads.head(max_pads).copy()
    return pads


def default_out_dir(county_fips: str, split_tag: str) -> Path:
    return PATCHES_DIR / "sentinel2" / f"fips_{county_fips}" / split_tag
