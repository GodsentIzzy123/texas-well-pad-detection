"""Ingest Railroad Commission well shapefiles and cluster to pad-level sites."""

from __future__ import annotations

import json
import logging
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely.geometry import Point

from awd_texas.counties import resolve_fips
from awd_texas.paths import (
    DEFAULT_PAD_RADIUS_M,
    PADS_DIR,
    RRC_WELLS_DIR,
    ensure_data_dirs,
)

logger = logging.getLogger(__name__)

# Surface well layer naming inside well{fips}.zip (RRC convention).
SURFACE_LAYER_CANDIDATES = (
    "well{fips}s",
    "well{fips}S",
    "w{fips}s",
)


def expected_zip_name(fips: str) -> str:
    return f"well{fips}.zip"


def find_county_archive(county_or_fips: str, search_dir: Path | None = None) -> Path:
    """Locate well{fips}.zip or an already-extracted folder for a county."""
    fips = resolve_fips(county_or_fips)
    root = search_dir or RRC_WELLS_DIR
    zip_path = root / expected_zip_name(fips)
    if zip_path.exists():
        return zip_path
    # Accept manually extracted directory
    for candidate in root.glob(f"*{fips}*"):
        if candidate.is_dir() or candidate.suffix.lower() == ".zip":
            return candidate
    raise FileNotFoundError(
        f"No RRC well archive for FIPS {fips} under {root}.\n"
        f"Download {expected_zip_name(fips)} from the RRC Well Layers portal "
        f"and place it at:\n  {zip_path}"
    )


def _extract_zip(zip_path: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest)
    return dest


def _find_surface_shapefile(extract_dir: Path, fips: str) -> Path:
    shp_files = list(extract_dir.rglob("*.shp"))
    if not shp_files:
        raise FileNotFoundError(f"No .shp files under {extract_dir}")

    # Prefer surface wells (suffix 's'); fall back to any well point layer.
    preferred = []
    for pattern in SURFACE_LAYER_CANDIDATES:
        name = pattern.format(fips=fips).lower()
        preferred.extend([p for p in shp_files if p.stem.lower() == name])

    if preferred:
        return preferred[0]

    # Heuristic: surface files often end with 's' before .shp
    surfaceish = [p for p in shp_files if p.stem.lower().endswith("s") and "bottom" not in p.stem.lower()]
    if surfaceish:
        logger.warning("Using heuristic surface layer: %s", surfaceish[0].name)
        return surfaceish[0]

    logger.warning("Could not identify surface layer; using %s", shp_files[0].name)
    return shp_files[0]


def load_surface_wells(county_or_fips: str, search_dir: Path | None = None) -> gpd.GeoDataFrame:
    """Load surface well points for a county as WGS84 GeoDataFrame."""
    ensure_data_dirs()
    fips = resolve_fips(county_or_fips)
    archive = find_county_archive(fips, search_dir)

    if archive.suffix.lower() == ".zip":
        extract_dir = archive.with_suffix("")
        if not extract_dir.exists() or not any(extract_dir.rglob("*.shp")):
            _extract_zip(archive, extract_dir)
    else:
        extract_dir = archive

    shp = _find_surface_shapefile(extract_dir, fips)
    gdf = gpd.read_file(shp)
    if gdf.crs is None:
        # RRC digital map data is NAD27 geographic (lat/lon).
        gdf = gdf.set_crs("EPSG:4267")
    gdf = gdf.to_crs("EPSG:4326")
    gdf["county_fips"] = fips
    gdf["source_shp"] = str(shp)
    return gdf


def _project_for_meters(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Project to a local UTM zone for meter-based clustering."""
    if gdf.empty:
        return gdf
    # Rough centroid for UTM zone selection
    lon = float(gdf.geometry.x.mean())
    lat = float(gdf.geometry.y.mean())
    zone = int((lon + 180) // 6) + 1
    epsg = 32600 + zone if lat >= 0 else 32700 + zone
    return gdf.to_crs(epsg=epsg)


def cluster_wells_to_pads(
    wells: gpd.GeoDataFrame,
    radius_m: float = DEFAULT_PAD_RADIUS_M,
) -> gpd.GeoDataFrame:
    """Cluster well points into pad-level sites via greedy radius clustering.

    Target definition for this project: one visible well pad / site, not
    individual licensed wellbores. Multiple API records within ``radius_m``
    become a single pad with ``n_wells`` and a list of member IDs.
    """
    if wells.empty:
        return gpd.GeoDataFrame(
            columns=["pad_id", "n_wells", "geometry", "member_indices"],
            geometry="geometry",
            crs="EPSG:4326",
        )

    projected = _project_for_meters(wells)
    coords = np.column_stack([projected.geometry.x.values, projected.geometry.y.values])
    tree = cKDTree(coords)

    assigned = np.full(len(projected), -1, dtype=int)
    pads: list[dict] = []
    pad_id = 0

    for i in range(len(projected)):
        if assigned[i] >= 0:
            continue
        neighbors = tree.query_ball_point(coords[i], r=radius_m)
        # Expand: include any unassigned neighbor of the seed cluster (one hop is enough
        # when radius is small; for denser clusters, union neighbors of neighbors).
        cluster = set(neighbors)
        changed = True
        while changed:
            changed = False
            for j in list(cluster):
                extra = tree.query_ball_point(coords[j], r=radius_m)
                for k in extra:
                    if k not in cluster:
                        cluster.add(k)
                        changed = True

        members = sorted(cluster)
        for j in members:
            assigned[j] = pad_id

        xs = coords[members, 0]
        ys = coords[members, 1]
        cx, cy = float(xs.mean()), float(ys.mean())

        member_rows = projected.iloc[members]
        api_col = _guess_api_column(member_rows)
        apis = (
            member_rows[api_col].astype(str).tolist()
            if api_col
            else [str(idx) for idx in member_rows.index.tolist()]
        )

        pads.append(
            {
                "pad_id": f"{wells['county_fips'].iloc[0]}_{pad_id:06d}",
                "n_wells": len(members),
                "api_numbers": ";".join(apis),
                "member_indices": members,
                "geometry": Point(cx, cy),
            }
        )
        pad_id += 1

    pads_gdf = gpd.GeoDataFrame(pads, geometry="geometry", crs=projected.crs)
    pads_gdf = pads_gdf.to_crs("EPSG:4326")
    pads_gdf["county_fips"] = wells["county_fips"].iloc[0]
    pads_gdf["cluster_radius_m"] = radius_m
    return pads_gdf.drop(columns=["member_indices"])


def _guess_api_column(df: pd.DataFrame) -> str | None:
    for col in df.columns:
        lower = col.lower()
        if lower in {"api", "api_num", "apinumber", "api_number", "symb"} or "api" in lower:
            return col
    return None


def build_pads_for_county(
    county_or_fips: str,
    radius_m: float = DEFAULT_PAD_RADIUS_M,
    search_dir: Path | None = None,
    output_dir: Path | None = None,
) -> Path:
    """End-to-end: load wells → cluster pads → write GeoJSON + summary."""
    ensure_data_dirs()
    fips = resolve_fips(county_or_fips)
    wells = load_surface_wells(fips, search_dir=search_dir)
    pads = cluster_wells_to_pads(wells, radius_m=radius_m)

    out_root = output_dir or PADS_DIR
    out_root.mkdir(parents=True, exist_ok=True)
    out_path = out_root / f"pads_{fips}.geojson"
    pads.to_file(out_path, driver="GeoJSON")

    summary = {
        "county_fips": fips,
        "n_wells": int(len(wells)),
        "n_pads": int(len(pads)),
        "cluster_radius_m": radius_m,
        "mean_wells_per_pad": float(pads["n_wells"].mean()) if len(pads) else 0.0,
        "max_wells_per_pad": int(pads["n_wells"].max()) if len(pads) else 0,
        "output": str(out_path),
    }
    summary_path = out_root / f"pads_{fips}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    logger.info(
        "County %s: %s wells → %s pads (radius=%sm). Wrote %s",
        fips,
        summary["n_wells"],
        summary["n_pads"],
        radius_m,
        out_path,
    )
    return out_path
