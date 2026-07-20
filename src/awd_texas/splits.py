"""Spatial train/val/test splits for Texas pad sites (no tile leakage)."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
from sklearn.model_selection import train_test_split

from awd_texas.paths import SPLITS_DIR, ensure_data_dirs


def spatial_block_id(gdf: gpd.GeoDataFrame, block_deg: float = 0.05) -> np.ndarray:
    """Assign each point to a spatial block (~0.05° ≈ 5 km at Texas latitudes)."""
    xs = gdf.geometry.x.values
    ys = gdf.geometry.y.values
    bx = np.floor(xs / block_deg).astype(int)
    by = np.floor(ys / block_deg).astype(int)
    return bx * 100_000 + by


def make_splits(
    pads: gpd.GeoDataFrame,
    test_frac: float = 0.2,
    val_frac: float = 0.1,
    seed: int = 42,
    block_deg: float = 0.05,
) -> dict[str, list[str]]:
    """Split pad IDs by spatial block to reduce geographic leakage.

    Remaining after test: val_frac of *all* pads go to validation; rest train.
    Fine-tune budgets (50/100/500/1000) should be subsampled from train only.
    """
    if "pad_id" not in pads.columns:
        raise ValueError("pads GeoDataFrame must include pad_id")

    pads = pads.copy()
    pads["block_id"] = spatial_block_id(pads, block_deg=block_deg)
    blocks = pads["block_id"].unique()

    # First return value is the larger "remain" pool; second is test.
    remain_blocks, test_blocks = train_test_split(
        blocks, test_size=test_frac, random_state=seed
    )
    # val_frac of total ≈ val_frac / (1 - test_frac) of remaining
    val_of_remain = val_frac / max(1e-6, (1.0 - test_frac))
    if len(remain_blocks) < 2:
        train_blocks, val_blocks = remain_blocks, np.array([], dtype=remain_blocks.dtype)
    else:
        train_blocks, val_blocks = train_test_split(
            remain_blocks,
            test_size=min(max(val_of_remain, 1.0 / len(remain_blocks)), 0.5),
            random_state=seed,
        )

    def ids_for(block_set) -> list[str]:
        mask = pads["block_id"].isin(block_set)
        return pads.loc[mask, "pad_id"].astype(str).tolist()

    splits = {
        "train": ids_for(train_blocks),
        "val": ids_for(val_blocks),
        "test": ids_for(test_blocks),
        "meta": {
            "seed": seed,
            "test_frac": test_frac,
            "val_frac": val_frac,
            "block_deg": block_deg,
            "n_train": 0,
            "n_val": 0,
            "n_test": 0,
        },
    }
    splits["meta"]["n_train"] = len(splits["train"])
    splits["meta"]["n_val"] = len(splits["val"])
    splits["meta"]["n_test"] = len(splits["test"])
    return splits


def subsample_train_budgets(
    train_ids: list[str],
    budgets: list[int] | None = None,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Create nested fine-tune budgets from the train split (50 ⊂ 100 ⊂ …)."""
    budgets = budgets or [50, 100, 500, 1000]
    rng = np.random.default_rng(seed)
    order = rng.permutation(train_ids).tolist()
    out: dict[str, list[str]] = {}
    for b in budgets:
        out[f"n{b}"] = order[: min(b, len(order))]
    return out


def write_splits(
    pads_path: Path,
    county_fips: str,
    output_dir: Path | None = None,
    **split_kwargs,
) -> Path:
    ensure_data_dirs()
    pads = gpd.read_file(pads_path)
    splits = make_splits(pads, **split_kwargs)
    budgets = subsample_train_budgets(splits["train"], seed=split_kwargs.get("seed", 42))

    out_root = output_dir or SPLITS_DIR
    out_root.mkdir(parents=True, exist_ok=True)
    out_path = out_root / f"splits_{county_fips}.json"
    serializable = {
        "county_fips": county_fips,
        "train": splits["train"],
        "val": splits["val"],
        "test": splits["test"],
        "meta": splits["meta"],
        "finetune_budgets": budgets,
    }
    out_path.write_text(json.dumps(serializable, indent=2))
    return out_path
