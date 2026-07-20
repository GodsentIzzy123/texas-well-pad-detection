"""Paths and constants for the AWD→Texas project."""

from __future__ import annotations

from pathlib import Path

# Repo root: src/awd_texas/paths.py → parents[2]
REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
IMAGERY_DIR = DATA_DIR / "imagery"

RRC_RAW_DIR = RAW_DIR / "rrc"
RRC_WELLS_DIR = RRC_RAW_DIR / "wells"
RRC_API_DIR = RRC_RAW_DIR / "api"
PADS_DIR = PROCESSED_DIR / "pads"
SPLITS_DIR = PROCESSED_DIR / "splits"
PATCHES_DIR = PROCESSED_DIR / "patches"
STATUS_DIR = PROCESSED_DIR / "status"

CONFIGS_DIR = REPO_ROOT / "configs"
OUTPUTS_DIR = REPO_ROOT / "outputs"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"
THIRD_PARTY_DIR = REPO_ROOT / "third_party"
AWD_DIR = THIRD_PARTY_DIR / "Alberta_Wells_Dataset"

# Default pad clustering radius (meters). Multiple API wells within this
# distance are treated as one visible well site / pad.
DEFAULT_PAD_RADIUS_M = 40.0

# Patch size in meters (AWD patches cover ~1.1025 km² ≈ 1050 m side).
DEFAULT_PATCH_SIZE_M = 1050.0

RRC_DATA_PAGE = (
    "https://www.rrc.texas.gov/resource-center/research/data-sets-available-for-download/"
)
# Historical MFT link for Well Layers by County (may require browser login/session).
RRC_WELLS_MFT_LINK = "https://mft.rrc.texas.gov/link/4e9023eb-e4ee-45b8-81b7-aec1494c1e8e"


def ensure_data_dirs() -> None:
    for path in (
        RRC_WELLS_DIR,
        RRC_API_DIR,
        PADS_DIR,
        SPLITS_DIR,
        PATCHES_DIR,
        STATUS_DIR,
        IMAGERY_DIR,
        OUTPUTS_DIR,
        CHECKPOINTS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
