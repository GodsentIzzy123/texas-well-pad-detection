"""Texas county FIPS codes used by Railroad Commission GIS exports.

RRC uses the 3-digit county FIPS (without the Texas state prefix 48).
Filename pattern for well layers: well{fips}.zip  e.g. well329.zip (Midland).
"""

from __future__ import annotations

# Pilot basins for transfer evaluation
PILOT_COUNTIES: dict[str, dict[str, str]] = {
    "midland": {
        "name": "Midland",
        "fips": "329",
        "basin": "permian",
        "notes": "Dense Permian development; primary pilot county",
    },
    "reeves": {
        "name": "Reeves",
        "fips": "389",
        "basin": "permian",
        "notes": "Delaware Basin; high pad density",
    },
    "karnes": {
        "name": "Karnes",
        "fips": "255",
        "basin": "eagle_ford",
        "notes": "Eagle Ford shale pilot",
    },
    "nacogdoches": {
        "name": "Nacogdoches",
        "fips": "347",
        "basin": "east_texas",
        "notes": "East Texas; more forested landscape contrast",
    },
}

# Common Texas oil counties (subset). Extend as needed.
COUNTY_FIPS: dict[str, str] = {
    "andrews": "003",
    "borden": "033",
    "crane": "103",
    "ector": "135",
    "howard": "227",
    "karnes": "255",
    "loving": "301",
    "martin": "317",
    "midland": "329",
    "nacogdoches": "347",
    "pecos": "371",
    "reeves": "389",
    "upton": "461",
    "ward": "475",
    "winkler": "495",
}


def resolve_fips(county_or_fips: str) -> str:
    """Accept county name or 3-digit FIPS and return zero-padded FIPS."""
    key = county_or_fips.strip().lower()
    if key.isdigit():
        return key.zfill(3)
    if key in COUNTY_FIPS:
        return COUNTY_FIPS[key]
    raise KeyError(
        f"Unknown county/FIPS '{county_or_fips}'. "
        f"Known: {', '.join(sorted(COUNTY_FIPS))}"
    )
