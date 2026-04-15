#!/usr/bin/env python3
"""
scripts/download_data.py — One-command data download and pipeline entry point.

Examples:
    # Download SCDB only (fastest, no API key needed):
    python scripts/download_data.py --source scdb

    # Download everything:
    python scripts/download_data.py --source all

    # Test run with 100 cases per source:
    python scripts/download_data.py --source scdb courtlistener --max 100
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ai_courtroom.config import DEFAULT_CONFIG, DB_PATH, RAW_DATA_DIR
from ai_courtroom.data.pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(
        description="Download and ingest legal case data for AI Courtroom training."
    )
    parser.add_argument(
        "--source", "--sources",
        nargs="+",
        default=["scdb"],
        choices=["scdb", "courtlistener", "cap", "oyez", "all"],
        metavar="SOURCE",
        help=(
            "Data sources to download and ingest. Options:\n"
            "  scdb          — SCOTUS Database (free, ~9k cases, excellent ground truth)\n"
            "  courtlistener — Federal circuit/district courts (needs API key or bulk files)\n"
            "  cap           — Harvard Caselaw Access Project (needs API key or bulk files)\n"
            "  oyez          — SCOTUS oral argument transcripts (free API)\n"
            "  all           — All of the above\n"
            "Default: scdb"
        ),
    )
    parser.add_argument(
        "--output", type=Path, default=DB_PATH,
        help=f"Output SQLite database path (default: {DB_PATH})"
    )
    parser.add_argument(
        "--raw-dir", type=Path, default=RAW_DATA_DIR,
        help=f"Directory for raw files (default: {RAW_DATA_DIR})"
    )
    parser.add_argument(
        "--max", type=int, default=None, dest="max_per_source",
        help="Cap cases per source (useful for testing, e.g. --max 100)"
    )
    parser.add_argument(
        "--eval-fraction", type=float, default=0.1,
        help="Fraction of cases to hold out for evaluation (default: 0.1)"
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )

    sources = (
        ["scdb", "courtlistener", "cap", "oyez"]
        if "all" in args.source else args.source
    )

    print(f"\n🏛  AI Courtroom — Data Download")
    print(f"   Sources:    {', '.join(sources)}")
    print(f"   Output DB:  {args.output}")
    print(f"   Raw files:  {args.raw_dir}")
    if args.max_per_source:
        print(f"   Max/source: {args.max_per_source}")
    print()

    run_pipeline(
        sources=sources,
        raw_dir=args.raw_dir,
        db_path=args.output,
        config=DEFAULT_CONFIG,
        max_per_source=args.max_per_source,
        eval_fraction=args.eval_fraction,
    )


if __name__ == "__main__":
    main()
