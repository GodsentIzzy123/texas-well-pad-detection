"""CLI for AWD → Texas transfer learning workflows."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from awd_texas.paths import (
    RRC_DATA_PAGE,
    RRC_WELLS_DIR,
    RRC_WELLS_MFT_LINK,
    ensure_data_dirs,
)
from awd_texas.rrc import build_pads_for_county, expected_zip_name
from awd_texas.counties import resolve_fips, PILOT_COUNTIES
from awd_texas.splits import write_splits


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s %(message)s")


def cmd_setup_dirs(_: argparse.Namespace) -> int:
    ensure_data_dirs()
    print(f"Data directories ready under data/. Drop RRC zips in:\n  {RRC_WELLS_DIR}")
    return 0


def cmd_rrc_instructions(args: argparse.Namespace) -> int:
    fips = resolve_fips(args.county)
    zip_name = expected_zip_name(fips)
    dest = RRC_WELLS_DIR / zip_name
    print(
        f"""
Download RRC well layers for county FIPS {fips}
=============================================
1. Open: {RRC_DATA_PAGE}
2. Under "Well Layers by County", open the ArcView Shape File link
   (MFT portal): {RRC_WELLS_MFT_LINK}
3. Download: {zip_name}
4. Place the file at:
   {dest}

Then run:
  awd-tx build-pads --county {args.county}
"""
    )
    return 0


def cmd_build_pads(args: argparse.Namespace) -> int:
    out = build_pads_for_county(args.county, radius_m=args.radius_m)
    print(f"Wrote pads: {out}")
    return 0


def cmd_make_splits(args: argparse.Namespace) -> int:
    from awd_texas.paths import PADS_DIR

    fips = resolve_fips(args.county)
    pads_path = Path(args.pads) if args.pads else PADS_DIR / f"pads_{fips}.geojson"
    if not pads_path.exists():
        print(f"Missing {pads_path}. Run: awd-tx build-pads --county {args.county}", file=sys.stderr)
        return 1
    out = write_splits(
        pads_path,
        county_fips=fips,
        test_frac=args.test_frac,
        val_frac=args.val_frac,
        seed=args.seed,
    )
    print(f"Wrote splits: {out}")
    return 0


def cmd_pilot(args: argparse.Namespace) -> int:
    """Run Midland (or chosen) county pipeline once shapefile is present."""
    county = args.county
    fips = resolve_fips(county)
    zip_path = RRC_WELLS_DIR / expected_zip_name(fips)
    if not zip_path.exists() and not any(RRC_WELLS_DIR.glob(f"*{fips}*")):
        cmd_rrc_instructions(args)
        print(
            "Pilot blocked: shapefile not found. Download it, then re-run:\n"
            f"  awd-tx pilot --county {county}",
            file=sys.stderr,
        )
        return 2

    pads_path = build_pads_for_county(county, radius_m=args.radius_m)
    splits_path = write_splits(pads_path, county_fips=fips, seed=args.seed)
    meta = PILOT_COUNTIES.get(county.lower(), {})
    print(
        f"""
Pilot complete
--------------
County:  {county} (FIPS {fips})  basin={meta.get('basin', 'n/a')}
Pads:    {pads_path}
Splits:  {splits_path}

Next:
  1. Fetch Sentinel-2 patches (interim): awd-tx fetch-s2 --county midland --split test --max-pads 50
  2. Apply for Planet E&R (preferred, matches AWD)
  3. Clone AWD: bash scripts/setup_awd.sh
"""
    )
    return 0


def cmd_fetch_s2(args: argparse.Namespace) -> int:
    from awd_texas.paths import PADS_DIR, SPLITS_DIR
    from awd_texas.sentinel2 import (
        FetchConfig,
        default_out_dir,
        fetch_patches_for_pads,
        load_pad_subset,
    )

    fips = resolve_fips(args.county)
    pads_path = Path(args.pads) if args.pads else PADS_DIR / f"pads_{fips}.geojson"
    # Only apply train/val/test filtering for the default county pads file,
    # unless the user explicitly passes --splits.
    if args.splits:
        splits_path: Path | None = Path(args.splits)
    elif args.pads:
        splits_path = None
    else:
        candidate = SPLITS_DIR / f"splits_{fips}.json"
        splits_path = candidate if candidate.exists() else None
    if not pads_path.exists():
        print(f"Missing {pads_path}. Run: awd-tx pilot --county {args.county}", file=sys.stderr)
        return 1

    split_tag = args.budget or (args.split if splits_path else "all")
    pads = load_pad_subset(
        pads_path,
        splits_path=splits_path,
        split=args.split,
        budget=args.budget,
        max_pads=args.max_pads,
    )
    if pads.empty:
        print("No pads selected.", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir) if args.out_dir else default_out_dir(fips, split_tag)
    cfg = FetchConfig(
        patch_size_m=args.patch_size_m,
        max_cloud=args.max_cloud,
        datetime=args.datetime,
        overwrite=args.overwrite,
    )
    summary = fetch_patches_for_pads(pads, out_dir=out_dir, cfg=cfg)
    print(json.dumps(summary, indent=2))
    print(
        "\nNote: Sentinel-2 (~10 m) is an interim sensor while Planet (~3 m) access is pending."
    )
    return 0 if summary["n_fail"] == 0 or summary["n_ok"] > 0 else 1


def cmd_sample_negatives(args: argparse.Namespace) -> int:
    from awd_texas.negatives import write_negatives
    from awd_texas.paths import PADS_DIR, PROCESSED_DIR

    fips = resolve_fips(args.county)
    pads_path = Path(args.pads) if args.pads else PADS_DIR / f"pads_{fips}.geojson"
    out = Path(args.out) if args.out else PROCESSED_DIR / "negatives" / f"negatives_{fips}.geojson"
    if not pads_path.exists():
        print(f"Missing {pads_path}", file=sys.stderr)
        return 1
    path = write_negatives(
        pads_path,
        out,
        n_negatives=args.n,
        exclusion_radius_m=args.exclusion_m,
        seed=args.seed,
    )
    print(f"Wrote negatives: {path}")
    return 0


def cmd_build_labels(args: argparse.Namespace) -> int:
    from awd_texas.labels import build_coco_for_patch_dir, render_label_previews
    from awd_texas.paths import PADS_DIR, STATUS_DIR

    fips = resolve_fips(args.county)
    # Prefer status-enriched pads when available
    status_pads = STATUS_DIR / f"pads_status_{fips}.geojson"
    default_pads = PADS_DIR / f"pads_{fips}.geojson"
    if args.pads:
        pads_path = Path(args.pads)
    elif status_pads.exists():
        pads_path = status_pads
    else:
        pads_path = default_pads
    patch_dir = Path(args.patch_dir)
    if not patch_dir.exists():
        print(f"Missing patch dir: {patch_dir}", file=sys.stderr)
        return 1
    if not pads_path.exists():
        print(f"Missing pads: {pads_path}", file=sys.stderr)
        return 1
    coco = build_coco_for_patch_dir(
        patch_dir,
        pads_path,
        pad_box_half_m=args.box_half_m,
    )
    summary = coco["info"]["summary"]
    print(json.dumps(summary, indent=2))
    if args.preview:
        out = render_label_previews(patch_dir, max_images=args.preview_max)
        print(f"Label previews: {out}")
    return 0


def cmd_enrich_status(args: argparse.Namespace) -> int:
    from awd_texas.status import API_DIR, build_status_products

    summary = build_status_products(args.county)
    print(json.dumps(summary, indent=2))
    if not summary["api_attributes_joined"]:
        print(
            f"\nOptional: download Statewide API Data (dBase/ASCII) from RRC and place under:\n"
            f"  {API_DIR}\n"
            f"ASCII: https://mft.rrc.texas.gov/link/701db9a3-32b5-488d-812b-cd6ff7d0fe85\n"
            f"dBase: https://mft.rrc.texas.gov/link/1eb94d66-461d-4114-93f7-b4bc04a70674\n"
            f"Then re-run: awd-tx enrich-status --county {args.county}"
        )
    return 0


def cmd_train_detector(args: argparse.Namespace) -> int:
    from awd_texas.detect import train_detector

    train_dirs = [Path(p) for p in args.train_dir]
    summary = train_detector(
        train_dirs=train_dirs,
        val_dir=Path(args.val_dir) if args.val_dir else None,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        out_dir=Path(args.out_dir) if args.out_dir else None,
        resume=Path(args.resume) if args.resume else None,
        binary=args.binary,
        image_size=args.image_size,
        score_thresh=args.score_thresh,
        backbone=args.backbone,
        small_objects=not args.no_small_objects,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
    return 0


def cmd_eval_detector(args: argparse.Namespace) -> int:
    from awd_texas.detect import run_eval

    metrics = run_eval(
        checkpoint=Path(args.checkpoint),
        patch_dir=Path(args.patch_dir),
        score_thresh=args.score_thresh,
        binary=args.binary,
        image_size=args.image_size,
        backbone=args.backbone,
        small_objects=not args.no_small_objects,
    )
    print(json.dumps(metrics, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="awd-tx",
        description="AWD → Texas well-pad transfer learning toolkit",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("setup-dirs", help="Create data/output directories")
    s.set_defaults(func=cmd_setup_dirs)

    s = sub.add_parser("rrc-instructions", help="Print RRC download instructions")
    s.add_argument("--county", default="midland")
    s.set_defaults(func=cmd_rrc_instructions)

    s = sub.add_parser("build-pads", help="Cluster RRC wells into pad-level sites")
    s.add_argument("--county", default="midland")
    s.add_argument("--radius-m", type=float, default=40.0)
    s.set_defaults(func=cmd_build_pads)

    s = sub.add_parser("make-splits", help="Create spatial train/val/test splits")
    s.add_argument("--county", default="midland")
    s.add_argument("--pads", default=None, help="Path to pads GeoJSON")
    s.add_argument("--test-frac", type=float, default=0.2)
    s.add_argument("--val-frac", type=float, default=0.1)
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=cmd_make_splits)

    s = sub.add_parser("pilot", help="Run end-to-end pad+split pipeline for one county")
    s.add_argument("--county", default="midland")
    s.add_argument("--radius-m", type=float, default=40.0)
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=cmd_pilot)

    s = sub.add_parser(
        "fetch-s2",
        help="Download Sentinel-2 pad patches (free; interim while Planet pending)",
    )
    s.add_argument("--county", default="midland")
    s.add_argument("--pads", default=None)
    s.add_argument("--splits", default=None)
    s.add_argument("--split", default="test", choices=["train", "val", "test"])
    s.add_argument("--budget", default=None, help="Fine-tune budget key, e.g. n50 / n100")
    s.add_argument("--max-pads", type=int, default=None, help="Cap pads for smoke tests")
    s.add_argument("--out-dir", default=None)
    s.add_argument("--patch-size-m", type=float, default=1050.0)
    s.add_argument("--max-cloud", type=float, default=20.0)
    s.add_argument("--datetime", default="2023-06-01/2024-09-30")
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(func=cmd_fetch_s2)

    s = sub.add_parser("sample-negatives", help="Sample locations with no nearby pads")
    s.add_argument("--county", default="midland")
    s.add_argument("--pads", default=None)
    s.add_argument("--out", default=None)
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--exclusion-m", type=float, default=None)
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=cmd_sample_negatives)

    s = sub.add_parser(
        "build-labels",
        help="Build multi-pad COCO labels for a patch directory",
    )
    s.add_argument("--county", default="midland")
    s.add_argument("--pads", default=None)
    s.add_argument("--patch-dir", required=True)
    s.add_argument(
        "--box-half-m",
        type=float,
        default=80.0,
        help="Half-width of pad box in meters (larger helps tiny S2 pads)",
    )
    s.add_argument("--preview", action="store_true", help="Write PNG overlays with boxes")
    s.add_argument("--preview-max", type=int, default=30)
    s.set_defaults(func=cmd_build_labels)

    s = sub.add_parser(
        "enrich-status",
        help="Add active/inactive/abandoned status from RRC SYMNUM (+ optional API file)",
    )
    s.add_argument("--county", default="midland")
    s.set_defaults(func=cmd_enrich_status)

    s = sub.add_parser("train-detector", help="Train Texas-only Faster R-CNN pad detector")
    s.add_argument(
        "--train-dir",
        action="append",
        required=True,
        help="Patch dir with labels_coco.json (repeatable)",
    )
    s.add_argument("--val-dir", default=None)
    s.add_argument("--epochs", type=int, default=10)
    s.add_argument("--batch-size", type=int, default=2)
    s.add_argument("--lr", type=float, default=1e-4)
    s.add_argument("--out-dir", default=None)
    s.add_argument("--resume", default=None, help="Checkpoint to resume from")
    s.add_argument("--binary", action="store_true", help="Single class: well_pad (ignore status)")
    s.add_argument("--image-size", type=int, default=416)
    s.add_argument("--score-thresh", type=float, default=0.2)
    s.add_argument("--backbone", default="resnet50", choices=["mobilenet", "resnet50"])
    s.add_argument(
        "--no-small-objects",
        action="store_true",
        help="Disable small-object anchors / min_size=800 transform",
    )
    s.set_defaults(func=cmd_train_detector)

    s = sub.add_parser("eval-detector", help="Evaluate a detector checkpoint on a patch dir")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--patch-dir", required=True)
    s.add_argument("--score-thresh", type=float, default=0.2)
    s.add_argument("--binary", action="store_true")
    s.add_argument("--image-size", type=int, default=416)
    s.add_argument("--backbone", default="resnet50", choices=["mobilenet", "resnet50"])
    s.add_argument("--no-small-objects", action="store_true")
    s.set_defaults(func=cmd_eval_detector)

    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
