"""
data/pipeline.py — Unified ingestion pipeline.

Orchestrates downloading and normalizing data from all sources
into the CaseDatabase. Run this once before training.

Usage:
    python -m ai_courtroom.data.pipeline --help
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from ai_courtroom.config import Config, DEFAULT_CONFIG, RAW_DATA_DIR, DB_PATH
from ai_courtroom.data.case_db import CaseDatabase
from ai_courtroom.data.sources.scdb import download_scdb, load_scdb
from ai_courtroom.data.sources.courtlistener import (
    load_courtlistener_bulk, stream_courtlistener_api,
)
from ai_courtroom.data.sources.cap import load_cap_bulk, stream_cap_api
from ai_courtroom.data.sources.oyez import stream_oyez

logger = logging.getLogger(__name__)
console = Console()


def run_pipeline(
    sources: list[str],
    raw_dir: Path = RAW_DATA_DIR,
    db_path: Path = DB_PATH,
    config: Config = DEFAULT_CONFIG,
    max_per_source: int | None = None,
    eval_fraction: float = 0.1,
    eval_seed: int = 42,
) -> CaseDatabase:
    """
    Run the full ingestion pipeline for the specified sources.

    Args:
        sources: List of source names: "scdb", "courtlistener", "cap", "oyez"
        raw_dir: Directory for downloaded raw files
        db_path: Output SQLite database path
        config: Config object
        max_per_source: Optional cap per source (useful for testing)
        eval_fraction: Fraction of cases to hold out for evaluation
        eval_seed: Random seed for eval split

    Returns:
        Populated CaseDatabase.
    """
    db = CaseDatabase(db_path)
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    # ── SCDB ──────────────────────────────────────────────────────────────────
    if "scdb" in sources:
        console.print("[bold cyan]▶ Loading SCDB (Supreme Court Database)…[/]")
        csv_path = raw_dir / "SCDB_cases.csv"
        if not csv_path.exists():
            console.print("  Downloading SCDB…")
            try:
                csv_path = download_scdb(raw_dir)
            except Exception as e:
                console.print(f"  [red]SCDB download failed: {e}[/]")
                console.print("  [yellow]Tip: Download manually from http://scdb.wustl.edu/data.php[/]")
                csv_path = None

        if csv_path and csv_path.exists():
            records = load_scdb(csv_path, max_cases=max_per_source)
            inserted, skipped = db.bulk_insert(records)
            console.print(f"  [green]SCDB: {inserted} inserted, {skipped} skipped[/]")
        else:
            console.print("  [yellow]Skipping SCDB (no CSV available)[/]")

    # ── CourtListener ─────────────────────────────────────────────────────────
    if "courtlistener" in sources:
        console.print("[bold cyan]▶ Loading CourtListener…[/]")
        api_key = config.data.courtlistener_api_key
        bulk_dir = raw_dir / "courtlistener"

        # Check for pre-downloaded bulk JSONL files first
        bulk_files = list(bulk_dir.glob("*.jsonl")) + list(bulk_dir.glob("*.json"))

        if bulk_files:
            console.print(f"  Found {len(bulk_files)} bulk file(s) in {bulk_dir}")
            for bf in bulk_files:
                console.print(f"  Loading {bf.name}…")
                try:
                    records = load_courtlistener_bulk(
                        bf, court_slug=bf.stem, max_cases=max_per_source
                    )
                    ins, skip = db.bulk_insert(records)
                    console.print(f"  [green]{bf.name}: {ins} inserted, {skip} skipped[/]")
                except Exception as e:
                    console.print(f"  [red]Error loading {bf.name}: {e}[/]")
        elif api_key:
            console.print("  No bulk files found; streaming from API…")
            console.print(
                "  [yellow]Tip: For large-scale runs, download bulk files from "
                "https://www.courtlistener.com/api/bulk-info/[/]"
            )
            try:
                records = stream_courtlistener_api(
                    api_key=api_key,
                    after_date="1970-01-01",
                    max_cases=max_per_source or 10_000,
                )
                ins, skip = db.bulk_insert(records)
                console.print(f"  [green]CourtListener API: {ins} inserted, {skip} skipped[/]")
            except Exception as e:
                console.print(f"  [red]CourtListener API failed: {e}[/]")
        else:
            console.print(
                "  [yellow]Skipping CourtListener: no bulk files and no API key.\n"
                "  Set COURTLISTENER_API_KEY env var or place bulk JSONL files "
                f"in {bulk_dir}[/]"
            )

    # ── CAP ───────────────────────────────────────────────────────────────────
    if "cap" in sources:
        console.print("[bold cyan]▶ Loading Harvard CAP…[/]")
        api_key = config.data.cap_api_key
        cap_dir = raw_dir / "cap"
        bulk_files = list(cap_dir.glob("*.jsonl")) + list(cap_dir.glob("*.json"))

        if bulk_files:
            console.print(f"  Found {len(bulk_files)} CAP bulk file(s)")
            for bf in bulk_files:
                console.print(f"  Loading {bf.name}…")
                try:
                    records = load_cap_bulk(bf, max_cases=max_per_source)
                    ins, skip = db.bulk_insert(records)
                    console.print(f"  [green]{bf.name}: {ins} inserted, {skip} skipped[/]")
                except Exception as e:
                    console.print(f"  [red]Error loading {bf.name}: {e}[/]")
        elif api_key:
            console.print("  No bulk files found; streaming from CAP API…")
            console.print(
                "  [yellow]Tip: Request bulk download at https://case.law/bulk/download/[/]"
            )
            try:
                records = stream_cap_api(
                    api_key=api_key,
                    jurisdictions=["us"],
                    after_date="1945-01-01",
                    max_cases=max_per_source or 5_000,
                )
                ins, skip = db.bulk_insert(records)
                console.print(f"  [green]CAP API: {ins} inserted, {skip} skipped[/]")
            except Exception as e:
                console.print(f"  [red]CAP API failed: {e}[/]")
        else:
            console.print(
                "  [yellow]Skipping CAP: no bulk files and no API key.\n"
                "  Set CAP_API_KEY env var or place bulk JSONL files in "
                f"{cap_dir}[/]"
            )

    # ── Oyez ──────────────────────────────────────────────────────────────────
    if "oyez" in sources:
        console.print("[bold cyan]▶ Loading Oyez oral argument transcripts…[/]")
        try:
            records = stream_oyez(
                start_term=1990,
                end_term=2023,
                fetch_transcripts=True,
                max_cases=max_per_source or 2_000,
            )
            ins, skip = db.bulk_insert(records)
            console.print(f"  [green]Oyez: {ins} inserted, {skip} skipped[/]")
        except Exception as e:
            console.print(f"  [red]Oyez failed: {e}[/]")

    # ── Eval split ────────────────────────────────────────────────────────────
    console.print("\n[bold cyan]▶ Creating eval split…[/]")
    n_eval = db.mark_eval_split(eval_fraction=eval_fraction, seed=eval_seed)

    # ── Stats summary ─────────────────────────────────────────────────────────
    stats = db.stats()
    console.print(f"\n[bold green]✓ Pipeline complete. Database: {db_path}[/]")

    table = Table(title="Database Statistics", show_header=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Total cases", str(stats["total"]))
    table.add_row("Train cases", str(stats["train"]))
    table.add_row("Eval cases", str(stats["eval"]))

    for source, count in sorted(stats["by_source"].items()):
        table.add_row(f"  Source: {source}", str(count))

    for stage, count in sorted(stats["by_stage"].items()):
        label = {1: "Stage 1 (clear-cut)", 2: "Stage 2 (contested)", 3: "Stage 3 (hard)"}
        table.add_row(f"  Curriculum {label.get(stage, stage)}", str(count))

    console.print(table)
    return db


def main():
    parser = argparse.ArgumentParser(
        description="AI Courtroom data ingestion pipeline"
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["scdb"],
        choices=["scdb", "courtlistener", "cap", "oyez", "all"],
        help="Data sources to ingest (default: scdb). Use 'all' for everything.",
    )
    parser.add_argument(
        "--output", type=Path, default=DB_PATH,
        help=f"Output SQLite database path (default: {DB_PATH})"
    )
    parser.add_argument(
        "--raw-dir", type=Path, default=RAW_DATA_DIR,
        help=f"Directory for raw downloaded files (default: {RAW_DATA_DIR})"
    )
    parser.add_argument(
        "--max-per-source", type=int, default=None,
        help="Cap cases per source (useful for testing)"
    )
    parser.add_argument(
        "--eval-fraction", type=float, default=0.1,
        help="Fraction of cases to hold out for evaluation (default: 0.1)"
    )

    args = parser.parse_args()
    sources = (
        ["scdb", "courtlistener", "cap", "oyez"]
        if "all" in args.sources else args.sources
    )

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )

    run_pipeline(
        sources=sources,
        raw_dir=args.raw_dir,
        db_path=args.output,
        max_per_source=args.max_per_source,
        eval_fraction=args.eval_fraction,
    )


if __name__ == "__main__":
    main()
