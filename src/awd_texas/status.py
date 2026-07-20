"""Well status from RRC attributes, aligned with AWD active / suspended / abandoned.

Primary source (available now): ``SYMNUM`` on well shapefiles — RRC map symbology
codes (Digital Map Information User Guide, Appendix A).

Optional refinement: Statewide API Mapping Well Data (plug date + on/off schedule)
when the user drops county/statewide API files under ``data/raw/rrc/api/``.

Texas ↔ AWD vocabulary
----------------------
- active     ≈ AWD active
- inactive   ≈ AWD suspended (Texas: shut-in / inactive)
- abandoned  ≈ AWD abandoned (Texas: plugged)
- other      = injection, storage, water supply, permitted, canceled, etc.
- unknown    = missing / unmapped code
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import geopandas as gpd
import pandas as pd

from awd_texas.paths import PADS_DIR, PROCESSED_DIR, RRC_RAW_DIR, ensure_data_dirs

logger = logging.getLogger(__name__)

# RRC SYMNUM → coarse status (see RRC Digital Map Information User Guide).
SYMNUM_STATUS: dict[int, str] = {
    # Producing / capable oil & gas
    4: "active",  # Oil Well
    5: "active",  # Gas Well
    6: "active",  # Oil/Gas Well
    86: "active",  # Horizontal Well Surface Location
    87: "active",  # Directional/Sidetrack Well Surface Location
    # Shut-in (Texas inactive; closest to AWD suspended)
    19: "inactive",  # Shut-In Well (Oil)
    20: "inactive",  # Shut-In Well (Gas)
    # Plugged / abandoned
    3: "abandoned",  # Dry Hole
    7: "abandoned",  # Plugged Oil Well
    8: "abandoned",  # Plugged Gas Well
    10: "abandoned",  # Plugged Oil/Gas Well
    116: "abandoned",  # Plugged Storage
    117: "abandoned",
    118: "abandoned",
    119: "abandoned",
    # Explicit non-targets for oil-well transfer (kept as other)
    2: "other",  # Permitted Location
    9: "other",  # Canceled Location
    11: "other",  # Injection/Disposal Well
    12: "other",
    16: "other",
    17: "other",
    18: "other",
    21: "other",
    22: "other",
    23: "other",
    36: "other",
    73: "other",
    74: "other",
    75: "other",
    76: "other",
    77: "other",
    78: "other",
    79: "other",
    80: "other",
    81: "other",
    88: "other",
    89: "other",
    90: "other",
    91: "other",
    92: "other",
}

SYMNUM_LABEL: dict[int, str] = {
    2: "Permitted Location",
    3: "Dry Hole",
    4: "Oil Well",
    5: "Gas Well",
    6: "Oil/Gas Well",
    7: "Plugged Oil Well",
    8: "Plugged Gas Well",
    9: "Canceled Location",
    10: "Plugged Oil/Gas Well",
    11: "Injection/Disposal Well",
    19: "Shut-In Well (Oil)",
    20: "Shut-In Well (Gas)",
    86: "Horizontal Well Surface Location",
    87: "Directional/Sidetrack Well Surface Location",
}

STATUS_PRIORITY = ("active", "inactive", "abandoned", "other", "unknown")

AWD_STATUS_MAP = {
    "active": "active",
    "inactive": "suspended",  # AWD term
    "abandoned": "abandoned",
    "other": "other",
    "unknown": "unknown",
}

API_DIR = RRC_RAW_DIR / "api"


def status_from_symnum(symnum) -> str:
    try:
        code = int(symnum)
    except (TypeError, ValueError):
        return "unknown"
    return SYMNUM_STATUS.get(code, "other")


def symnum_label(symnum) -> str:
    try:
        code = int(symnum)
    except (TypeError, ValueError):
        return "unknown"
    return SYMNUM_LABEL.get(code, f"SYMNUM_{code}")


def aggregate_pad_status(statuses: list[str]) -> str:
    """Pad-level status: prefer any active, else inactive, else abandoned, else other."""
    sset = set(statuses)
    for s in STATUS_PRIORITY:
        if s in sset:
            return s
    return "unknown"


def enrich_wells_with_status(wells: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Add status columns from SYMNUM (and optional API plug/schedule fields)."""
    out = wells.copy()
    if "SYMNUM" not in out.columns:
        raise KeyError("Well layer missing SYMNUM — cannot derive status from symbology")
    out["symnum"] = pd.to_numeric(out["SYMNUM"], errors="coerce").astype("Int64")
    out["status"] = out["symnum"].map(lambda x: status_from_symnum(x) if pd.notna(x) else "unknown")
    out["status_label"] = out["symnum"].map(lambda x: symnum_label(x) if pd.notna(x) else "unknown")
    out["awd_status"] = out["status"].map(AWD_STATUS_MAP)
    return out


def join_api_attributes(wells: gpd.GeoDataFrame, api_table: pd.DataFrame) -> gpd.GeoDataFrame:
    """Left-join statewide/county API attributes on API number; refine status if plug date set."""
    out = wells.copy()
    api_col = _find_col(out, ["API", "api", "APINUM"])
    if api_col is None:
        raise KeyError("Wells missing API column")

    table = api_table.copy()
    table_api = _find_col(table, ["API", "APINUM", "api", "MAF016_API", "api_num"])
    if table_api is None:
        # try first column that looks like api
        for c in table.columns:
            if "api" in c.lower():
                table_api = c
                break
    if table_api is None:
        raise KeyError(f"API table has no API column. Columns={list(table.columns)}")

    out["_api_key"] = out[api_col].astype(str).str.replace(r"\D", "", regex=True).str.zfill(8)
    table["_api_key"] = table[table_api].astype(str).str.replace(r"\D", "", regex=True).str.zfill(8)

    plug_col = _find_col(table, ["PLUG_DATE", "PLUGDATE", "plug_date", "MAF016_PLUG_DATE", "PlugDate"])
    sched_col = _find_col(
        table, ["ON_OFF_SCHEDULE", "ONOFFSCHED", "on_off_schedule", "MAF016_ON_OFF_SCHEDULE"]
    )
    comp_col = _find_col(table, ["COMPLETION_DATE", "COMPDATE", "completion_date", "MAF016_COMPLETION_DATE"])

    keep = ["_api_key"]
    rename = {}
    if plug_col:
        keep.append(plug_col)
        rename[plug_col] = "plug_date"
    if sched_col:
        keep.append(sched_col)
        rename[sched_col] = "on_off_schedule"
    if comp_col:
        keep.append(comp_col)
        rename[comp_col] = "completion_date"

    slim = table[keep].drop_duplicates("_api_key").rename(columns=rename)
    out = out.merge(slim, on="_api_key", how="left")
    out = out.drop(columns=["_api_key"])

    # Refine: non-zero plug date → abandoned (overrides SYMNUM when present)
    if "plug_date" in out.columns:
        plugged = out["plug_date"].apply(_is_plugged_date)
        out.loc[plugged, "status"] = "abandoned"
        out.loc[plugged, "awd_status"] = "abandoned"
        out.loc[plugged, "status_source"] = "api_plug_date"
    if "status_source" not in out.columns:
        out["status_source"] = "symnum"
    else:
        out["status_source"] = out["status_source"].fillna("symnum")

    # On-schedule 'O' vs off-schedule can mark inactive vs active when not plugged
    if "on_off_schedule" in out.columns:
        mask = out["status"] != "abandoned"
        off = out["on_off_schedule"].astype(str).str.upper().isin(["F", "N", "OFF"])
        on = out["on_off_schedule"].astype(str).str.upper().isin(["O", "Y", "ON"])
        out.loc[mask & off, "status"] = "inactive"
        out.loc[mask & off, "awd_status"] = "suspended"
        out.loc[mask & on & out["status"].isin(["unknown", "other"]), "status"] = "active"
        out.loc[mask & on & out["awd_status"].isin(["unknown", "other"]), "awd_status"] = "active"

    return out


def _is_plugged_date(val) -> bool:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return False
    s = str(val).strip()
    if s in {"", "0", "00000000", "None", "nan", "NaT"}:
        return False
    digits = "".join(ch for ch in s if ch.isdigit())
    return len(digits) >= 6 and digits != "0" * len(digits)


def _find_col(df, candidates: list[str]) -> str | None:
    lower = {c.lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in lower:
            return lower[name.lower()]
    return None


def load_api_table(search_dir: Path | None = None) -> pd.DataFrame | None:
    """Load dropped RRC API dbf/csv/tsv if present."""
    root = search_dir or API_DIR
    if not root.exists():
        return None
    skip_names = {"readme.txt", "readme.md", ".gitkeep"}
    for pattern in ("*.dbf", "*.csv", "*.tsv"):
        files = sorted(root.rglob(pattern))
        files = [f for f in files if f.name.lower() not in skip_names]
        # Prefer Midland/county 329 if present
        preferred = [f for f in files if "329" in f.name]
        ordered = preferred + [f for f in files if f not in preferred]
        for path in ordered:
            try:
                if path.suffix.lower() == ".dbf":
                    table = gpd.read_file(path)
                    if isinstance(table, gpd.GeoDataFrame):
                        table = pd.DataFrame(table.drop(columns="geometry", errors="ignore"))
                elif path.suffix.lower() == ".tsv":
                    table = pd.read_csv(path, sep="\t")
                else:
                    table = pd.read_csv(path)
                if len(table) < 10:
                    logger.warning("Skipping tiny API file %s (%s rows)", path, len(table))
                    continue
                logger.info("Loaded API attributes from %s (%s rows)", path, len(table))
                return table
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed reading %s: %s", path, exc)
    return None


def enrich_pads_from_wells(pads: gpd.GeoDataFrame, wells: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Attach aggregated status to pads using spatial membership (UTM buffer match via pad_id members).

    Pads created by our pipeline store ``api_numbers`` as ``;``-joined APIs. We aggregate
    status from wells whose API appears in that list when possible; otherwise spatial join.
    """
    out = pads.copy()
    wells_st = wells if "status" in wells.columns else enrich_wells_with_status(wells)

    api_to_status = {}
    api_col = _find_col(wells_st, ["API", "api"])
    if api_col:
        for _, row in wells_st.iterrows():
            key = str(row[api_col]).replace(".0", "")
            api_to_status[key] = row["status"]

    statuses = []
    n_active = []
    n_inactive = []
    n_abandoned = []
    n_other = []

    for _, pad in out.iterrows():
        apis = str(pad.get("api_numbers", "")).split(";") if pad.get("api_numbers") is not None else []
        apis = [a.strip() for a in apis if a.strip()]
        st = [api_to_status[a] for a in apis if a in api_to_status]
        if not st:
            st = ["unknown"]
        statuses.append(aggregate_pad_status(st))
        n_active.append(st.count("active"))
        n_inactive.append(st.count("inactive"))
        n_abandoned.append(st.count("abandoned"))
        n_other.append(sum(1 for x in st if x in {"other", "unknown"}))

    out["status"] = statuses
    out["awd_status"] = [AWD_STATUS_MAP.get(s, "unknown") for s in statuses]
    out["n_active"] = n_active
    out["n_inactive"] = n_inactive
    out["n_abandoned"] = n_abandoned
    out["n_other_status"] = n_other
    return out


def build_status_products(
    county_or_fips: str = "midland",
    wells: gpd.GeoDataFrame | None = None,
    pads_path: Path | None = None,
) -> dict:
    """Write status-enriched wells + pads GeoJSON and a summary JSON."""
    from awd_texas.counties import resolve_fips
    from awd_texas.rrc import load_surface_wells

    ensure_data_dirs()
    fips = resolve_fips(county_or_fips)
    if wells is None:
        wells = load_surface_wells(fips)
    wells_st = enrich_wells_with_status(wells)

    api_table = load_api_table()
    api_joined = False
    if api_table is not None:
        wells_st = join_api_attributes(wells_st, api_table)
        api_joined = True

    pads_path = pads_path or (PADS_DIR / f"pads_{fips}.geojson")
    pads = gpd.read_file(pads_path)
    pads_st = enrich_pads_from_wells(pads, wells_st)

    out_dir = PROCESSED_DIR / "status"
    out_dir.mkdir(parents=True, exist_ok=True)
    wells_out = out_dir / f"wells_status_{fips}.geojson"
    pads_out = out_dir / f"pads_status_{fips}.geojson"
    wells_st.to_file(wells_out, driver="GeoJSON")
    pads_st.to_file(pads_out, driver="GeoJSON")

    well_counts = wells_st["status"].value_counts().to_dict()
    pad_counts = pads_st["status"].value_counts().to_dict()
    summary = {
        "county_fips": fips,
        "source": "symnum+api" if api_joined else "symnum",
        "api_attributes_joined": api_joined,
        "well_status_counts": {str(k): int(v) for k, v in well_counts.items()},
        "pad_status_counts": {str(k): int(v) for k, v in pad_counts.items()},
        "awd_mapping": AWD_STATUS_MAP,
        "wells_output": str(wells_out),
        "pads_output": str(pads_out),
        "note": (
            "inactive ≈ AWD suspended (Texas shut-in). "
            "abandoned ≈ AWD abandoned (Texas plugged). "
            "Drop Statewide API dbf/csv in data/raw/rrc/api/ to refine with plug dates."
        ),
    }
    summary_path = out_dir / f"status_summary_{fips}.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    logger.info("Status summary: %s", summary["pad_status_counts"])
    return summary
