"""Unit tests that do not require RRC downloads."""

from __future__ import annotations

import geopandas as gpd
import pytest
from shapely.geometry import Point

from awd_texas.counties import resolve_fips
from awd_texas.rrc import cluster_wells_to_pads
from awd_texas.splits import make_splits, subsample_train_budgets


def test_resolve_fips_midland():
    assert resolve_fips("midland") == "329"
    assert resolve_fips("329") == "329"


def test_cluster_nearby_wells_into_one_pad():
    # Two wells ~10 m apart (approx at Midland lat), one far away
    wells = gpd.GeoDataFrame(
        {
            "county_fips": ["329", "329", "329"],
            "API": ["A", "B", "C"],
            "geometry": [
                Point(-102.0, 32.0),
                Point(-102.00005, 32.0),  # ~5 m east
                Point(-102.01, 32.0),  # ~1 km east
            ],
        },
        crs="EPSG:4326",
    )
    pads = cluster_wells_to_pads(wells, radius_m=40.0)
    assert len(pads) == 2
    assert sorted(pads["n_wells"].tolist()) == [1, 2]


def test_splits_and_budgets_nested():
    # Spread points so many spatial blocks exist (block_deg default 0.05°).
    pads = gpd.GeoDataFrame(
        {
            "pad_id": [f"329_{i:06d}" for i in range(40)],
            "geometry": [
                Point(-102.0 + 0.06 * (i % 10), 32.0 + 0.06 * (i // 10)) for i in range(40)
            ],
        },
        crs="EPSG:4326",
    )
    splits = make_splits(pads, test_frac=0.25, val_frac=0.1, seed=0)
    assert set(splits.keys()) >= {"train", "val", "test", "meta"}
    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == 40
    budgets = subsample_train_budgets(splits["train"], budgets=[5, 10], seed=0)
    assert set(budgets["n5"]).issubset(set(budgets["n10"]))
