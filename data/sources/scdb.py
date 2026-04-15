"""
data/sources/scdb.py — Washington University Supreme Court Database loader.

SCDB is the gold-standard structured dataset for SCOTUS cases.
It covers every Supreme Court case from 1791–2023 with 247 coded variables
including winning party, vote counts, issue area, and decision direction.

Download URL (no auth required):
  http://scdb.wustl.edu/data/SCDB_2023_01_caseCentered_Citation.csv.zip

SCDB variable reference:
  http://scdb.wustl.edu/documentation.php?s=1
"""

from __future__ import annotations

import csv
import io
import logging
import zipfile
from pathlib import Path
from typing import Iterator, Optional

import requests
from tqdm import tqdm

from ai_courtroom.data.schema import (
    CaseRecord, CurriculumStage, DataSource, Domain, Outcome,
    clean_legal_text, compute_difficulty, infer_domain_from_text,
    truncate_to_tokens,
)

logger = logging.getLogger(__name__)

# SCDB case-centered CSV download (one row per case, not per justice)
SCDB_CASE_URL = (
    "http://scdb.wustl.edu/data/SCDB_2023_01_caseCentered_Citation.csv.zip"
)

# ── SCDB issue area codes → Domain mapping ──────────────────────────────────
ISSUE_AREA_TO_DOMAIN = {
    1:  Domain.CRIMINAL,          # Criminal Procedure
    2:  Domain.CIVIL,             # Civil Rights → mapped to civil as catch-all
    3:  Domain.CONSTITUTIONAL,    # First Amendment
    4:  Domain.CONSTITUTIONAL,    # Due Process
    5:  Domain.CONSTITUTIONAL,    # Privacy
    6:  Domain.CONSTITUTIONAL,    # Attorneys
    7:  Domain.LABOR,             # Unions
    8:  Domain.ADMINISTRATIVE,    # Economic Activity
    9:  Domain.ADMINISTRATIVE,    # Judicial Power
    10: Domain.ADMINISTRATIVE,    # Federalism
    11: Domain.ADMINISTRATIVE,    # Interstate Relations
    12: Domain.TAX,               # Federal Taxation
    13: Domain.ADMINISTRATIVE,    # Miscellaneous
    14: Domain.CIVIL,             # Private Action
}

# SCDB decisionDirection: 1=Conservative, 2=Liberal, 3=Unspecifiable
# SCDB partyWinning:       0=petitioner lost, 1=petitioner won
# SCDB petitioner/respondent:  1=US Gov, 2=State Gov, 3=Criminal defendant, ...


def download_scdb(output_dir: Path, force: bool = False) -> Path:
    """
    Download the SCDB case-centered CSV zip and extract it.

    Returns the path to the extracted CSV file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    zip_path = output_dir / "scdb_cases.zip"
    csv_path = output_dir / "SCDB_cases.csv"

    if csv_path.exists() and not force:
        logger.info(f"SCDB already downloaded at {csv_path}")
        return csv_path

    logger.info(f"Downloading SCDB from {SCDB_CASE_URL} …")
    response = requests.get(SCDB_CASE_URL, stream=True, timeout=60)
    response.raise_for_status()

    total = int(response.headers.get("content-length", 0))
    with open(zip_path, "wb") as f:
        with tqdm(total=total, unit="B", unit_scale=True, desc="SCDB download") as bar:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                bar.update(len(chunk))

    # Extract the CSV from the zip
    with zipfile.ZipFile(zip_path) as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        if not csv_names:
            raise RuntimeError("No CSV found in SCDB zip archive")
        first_csv = csv_names[0]
        logger.info(f"Extracting {first_csv} …")
        with zf.open(first_csv) as src, open(csv_path, "wb") as dst:
            dst.write(src.read())

    zip_path.unlink()  # Clean up zip
    logger.info(f"SCDB saved to {csv_path}")
    return csv_path


def _map_outcome(party_winning: str, petitioner_type: str) -> Outcome:
    """
    Map SCDB partyWinning + petitioner type to Outcome enum.

    SCDB partyWinning:
      0 = petitioner lost (respondent won)
      1 = petitioner won

    Prosecution = government (petitioner types 1, 2 = US Gov, State Gov)
    Defense     = individual / criminal defendant (types 3, 6, etc.)

    For civil cases without a clear gov/individual split, we use:
      petitioner_won → prosecution_wins (petitioner = plaintiff analog)
      petitioner_lost → defense_wins
    """
    try:
        winning = int(party_winning)
    except (ValueError, TypeError):
        return Outcome.UNKNOWN

    try:
        pet_type = int(petitioner_type)
    except (ValueError, TypeError):
        pet_type = 0

    # Criminal cases: government is typically the petitioner in SCOTUS
    # (they're appealing a lower court ruling favorable to the defendant)
    is_government_petitioner = pet_type in (1, 2, 13, 14)

    if winning == 1:
        return Outcome.PROSECUTION_WINS if is_government_petitioner else Outcome.DEFENSE_WINS
    elif winning == 0:
        return Outcome.DEFENSE_WINS if is_government_petitioner else Outcome.PROSECUTION_WINS
    else:
        return Outcome.UNKNOWN


def _build_facts_summary(row: dict) -> str:
    """
    Construct a facts summary from SCDB metadata fields.

    Note: SCDB doesn't include full case text — it's metadata only.
    The facts summary is built from structured fields. For full opinion
    text, pair with CourtListener or CAP by matching on citation/docket.
    """
    parts = []

    case_name = row.get("caseName", "").strip()
    if case_name:
        parts.append(f"Case: {case_name}")

    court = "United States Supreme Court"
    parts.append(f"Court: {court}")

    term = row.get("term", "")
    if term:
        parts.append(f"Term: {term}")

    # Issue description from issue code
    issue = row.get("issue", "").strip()
    issue_desc = row.get("issueArea", "").strip()
    if issue_desc:
        parts.append(f"Legal Issue Area: {issue_desc}")

    # Petitioner and respondent
    petitioner = row.get("petitioner", "").strip()
    respondent = row.get("respondent", "").strip()
    if petitioner and respondent:
        parts.append(f"Petitioner: {petitioner}")
        parts.append(f"Respondent: {respondent}")

    # Lower court disposition
    lc_disposition = row.get("lcDispositionDirection", "").strip()
    if lc_disposition:
        parts.append(f"Lower Court Disposition Direction: {lc_disposition}")

    # Decision direction
    direction = row.get("decisionDirection", "")
    direction_label = {1: "Conservative", 2: "Liberal", 3: "Unspecifiable"}.get(
        _safe_int(direction), ""
    )
    if direction_label and direction_label != "Unspecifiable":
        parts.append(f"Decision Direction: {direction_label}")

    return "\n".join(parts)


def _build_prosecution_position(row: dict) -> str:
    petitioner = row.get("petitioner", "Unknown petitioner")
    issue = row.get("issueArea", "the matter before the Court")
    return (
        f"The petitioner ({petitioner}) argues that the lower court erred "
        f"regarding {issue} and seeks reversal of the lower court's decision."
    )


def _build_defense_position(row: dict) -> str:
    respondent = row.get("respondent", "Unknown respondent")
    return (
        f"The respondent ({respondent}) argues that the lower court's decision "
        f"was correct and should be affirmed."
    )


def _safe_int(val: str, default: int = 0) -> int:
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return default


def _compute_scdb_difficulty(row: dict) -> float:
    """Compute difficulty from SCOTUS vote split (majVotes vs minVotes)."""
    maj = _safe_int(row.get("majVotes", ""))
    min_v = _safe_int(row.get("minVotes", ""))
    total = maj + min_v
    if total == 0:
        return 0.5
    return compute_difficulty(maj, total)


def _assign_curriculum_stage(difficulty: float, year: Optional[int]) -> CurriculumStage:
    """
    SCDB cases are all SCOTUS — categorize by difficulty score.
    Unanimous or near-unanimous → Stage 1 (easier for Judge to learn from).
    Close decisions → Stage 2.
    """
    if difficulty <= 0.2:
        return CurriculumStage.STAGE_1
    elif difficulty <= 0.7:
        return CurriculumStage.STAGE_2
    else:
        return CurriculumStage.STAGE_3


def load_scdb(csv_path: Path, max_cases: int | None = None) -> Iterator[CaseRecord]:
    """
    Parse the SCDB CSV and yield CaseRecord objects.

    Args:
        csv_path: Path to the extracted SCDB CSV file.
        max_cases: Optional cap on number of cases to load (useful for testing).

    Yields:
        CaseRecord instances for each usable SCDB case.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"SCDB CSV not found at {csv_path}")

    count = 0
    skipped = 0

    with open(csv_path, encoding="utf-8-sig", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in tqdm(reader, desc="Loading SCDB cases"):
            if max_cases and count >= max_cases:
                break

            # Skip rows without a usable outcome
            party_winning = row.get("partyWinning", "")
            if party_winning not in ("0", "1"):
                skipped += 1
                continue

            # Skip pre-modern era cases (facts summaries will be too sparse)
            year = _safe_int(row.get("term", "0"))
            if year < 1946:
                skipped += 1
                continue

            source_id = row.get("caseId", "").strip()
            if not source_id:
                skipped += 1
                continue

            outcome = _map_outcome(party_winning, row.get("petitionerType", ""))
            if outcome == Outcome.UNKNOWN:
                skipped += 1
                continue

            difficulty = _compute_scdb_difficulty(row)
            stage = _assign_curriculum_stage(difficulty, year)
            domain_code = _safe_int(row.get("issueArea", "0"))
            domain = ISSUE_AREA_TO_DOMAIN.get(domain_code, Domain.OTHER)

            # Build docket number for URL
            docket = row.get("docket", "").strip()
            source_url = (
                f"https://www.courtlistener.com/?q={docket}&type=o&order_by=score+desc"
                if docket else ""
            )

            facts = _build_facts_summary(row)
            case_name = row.get("caseName", f"Case {source_id}").strip()

            record = CaseRecord(
                case_id=CaseRecord.make_id(DataSource.SCDB.value, source_id),
                title=case_name,
                source=DataSource.SCDB,
                source_id=source_id,
                source_url=source_url,
                court="United States Supreme Court",
                jurisdiction="federal",
                year=year,
                domain=domain,
                facts_summary=truncate_to_tokens(facts, 600),
                charges_or_claims=[row.get("issueArea", "").strip()],
                prosecution_position=_build_prosecution_position(row),
                defense_position=_build_defense_position(row),
                actual_outcome=outcome,
                outcome_notes=row.get("decisionType", "").strip(),
                difficulty=difficulty,
                curriculum_stage=stage,
            )

            if record.is_usable:
                yield record
                count += 1
            else:
                skipped += 1

    logger.info(f"SCDB: loaded {count} cases, skipped {skipped}")
