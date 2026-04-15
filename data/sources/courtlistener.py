"""
data/sources/courtlistener.py — CourtListener API + bulk data loader.

CourtListener (Free Law Project) provides:
  - REST API with structured opinion metadata
  - Bulk data downloads (JSON) for all federal and state courts
  - 8M+ opinions with docket info, party names, citations

API docs:    https://www.courtlistener.com/help/api/rest/
Bulk data:   https://www.courtlistener.com/api/bulk-info/
Auth:        Free API key from https://www.courtlistener.com/register/

Set COURTLISTENER_API_KEY environment variable before running.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Iterator, Optional
from urllib.parse import urlencode

import requests
from tqdm import tqdm

from ai_courtroom.data.schema import (
    CaseRecord, CurriculumStage, DataSource, Domain, Outcome,
    clean_legal_text, infer_domain_from_text, truncate_to_tokens,
)

logger = logging.getLogger(__name__)

BASE_URL = "https://www.courtlistener.com/api/rest/v4"

# Courts that are good sources of training data — federal appellate
# and district courts with clear win/loss outcomes.
PRIORITY_COURTS = {
    "scotus":  ("United States Supreme Court", "federal"),
    "ca1":     ("First Circuit Court of Appeals", "federal"),
    "ca2":     ("Second Circuit Court of Appeals", "federal"),
    "ca3":     ("Third Circuit Court of Appeals", "federal"),
    "ca4":     ("Fourth Circuit Court of Appeals", "federal"),
    "ca5":     ("Fifth Circuit Court of Appeals", "federal"),
    "ca6":     ("Sixth Circuit Court of Appeals", "federal"),
    "ca7":     ("Seventh Circuit Court of Appeals", "federal"),
    "ca8":     ("Eighth Circuit Court of Appeals", "federal"),
    "ca9":     ("Ninth Circuit Court of Appeals", "federal"),
    "ca10":    ("Tenth Circuit Court of Appeals", "federal"),
    "ca11":    ("Eleventh Circuit Court of Appeals", "federal"),
    "cadc":    ("D.C. Circuit Court of Appeals", "federal"),
    "cafc":    ("Federal Circuit Court of Appeals", "federal"),
}

# CourtListener nature_of_suit codes → Domain mapping (partial)
SUIT_TO_DOMAIN: dict[str, Domain] = {
    "110": Domain.CONTRACT,      # Insurance
    "120": Domain.CONTRACT,      # Marine
    "130": Domain.CONTRACT,      # Miller Act
    "140": Domain.CONTRACT,      # Negotiable Instrument
    "150": Domain.CONTRACT,      # Recovery of Overpayment
    "160": Domain.CONTRACT,      # Stockholders' Suits
    "190": Domain.CONTRACT,      # Other Contract
    "195": Domain.CONTRACT,      # Contract Product Liability
    "196": Domain.CONTRACT,      # Franchise
    "210": Domain.PROPERTY,      # Land Condemnation
    "220": Domain.PROPERTY,      # Foreclosure
    "230": Domain.PROPERTY,      # Rent Lease & Ejectment
    "240": Domain.TORT,          # Torts to Land
    "245": Domain.TORT,          # Tort Product Liability
    "290": Domain.PROPERTY,      # All Other Real Property
    "310": Domain.TORT,          # Airplane
    "315": Domain.TORT,          # Airplane Product Liability
    "320": Domain.TORT,          # Assault, Libel & Slander
    "330": Domain.TORT,          # Federal Employers' Liability
    "340": Domain.TORT,          # Marine
    "345": Domain.TORT,          # Marine Product Liability
    "350": Domain.TORT,          # Motor Vehicle
    "355": Domain.TORT,          # Motor Vehicle Product Liability
    "360": Domain.TORT,          # Other Personal Injury
    "362": Domain.TORT,          # Medical Malpractice
    "365": Domain.TORT,          # Products Liability
    "367": Domain.TORT,          # Health Care
    "368": Domain.TORT,          # Asbestos
    "370": Domain.TORT,          # Other Fraud
    "371": Domain.TORT,          # Truth in Lending
    "380": Domain.TORT,          # Other Personal Property Damage
    "385": Domain.TORT,          # Property Damage Product Liability
    "422": Domain.BANKRUPTCY,    # Bankruptcy Appeal
    "423": Domain.BANKRUPTCY,    # Bankruptcy Withdrawal
    "440": Domain.CIVIL,         # Other Civil Rights
    "441": Domain.CIVIL,         # Voting
    "442": Domain.LABOR,         # Employment
    "443": Domain.LABOR,         # Housing/Accommodations
    "444": Domain.CIVIL,         # Welfare
    "445": Domain.CIVIL,         # Americans w/Disabilities - Employment
    "446": Domain.CIVIL,         # Americans w/Disabilities - Other
    "448": Domain.ADMINISTRATIVE, # Education
    "510": Domain.CRIMINAL,      # Motions to Vacate Sentence
    "530": Domain.CRIMINAL,      # Habeas Corpus
    "535": Domain.CRIMINAL,      # Death Penalty
    "540": Domain.CRIMINAL,      # Mandamus & Other
    "550": Domain.CIVIL,         # Civil Rights
    "555": Domain.CRIMINAL,      # Prison Condition
    "610": Domain.ADMINISTRATIVE, # Agriculture
    "620": Domain.ADMINISTRATIVE, # Food & Drug
    "625": Domain.CRIMINAL,      # Drug Related Seizure
    "630": Domain.CRIMINAL,      # Liquor Laws
    "640": Domain.CRIMINAL,      # R.R. & Truck
    "650": Domain.ADMINISTRATIVE, # Airline Regs
    "660": Domain.LABOR,         # Occupational Safety/Health
    "690": Domain.ADMINISTRATIVE, # Other
    "710": Domain.LABOR,         # Fair Labor Standards
    "720": Domain.LABOR,         # Labor/Mgmt. Relations
    "730": Domain.LABOR,         # Labor/Mgmt.Reporting & Disclosure
    "740": Domain.LABOR,         # Railway Labor Act
    "751": Domain.LABOR,         # Family and Medical Leave Act
    "790": Domain.LABOR,         # Other Labor Litigation
    "791": Domain.LABOR,         # Empl. Ret. Inc. Sec. Act
    "810": Domain.INTELLECTUAL_PROPERTY,  # Selective Service
    "820": Domain.INTELLECTUAL_PROPERTY,  # Copyright
    "830": Domain.INTELLECTUAL_PROPERTY,  # Patent
    "840": Domain.INTELLECTUAL_PROPERTY,  # Trademark
    "850": Domain.TAX,           # Securities/Commodities/Exchange
    "870": Domain.TAX,           # Tax Suits
    "875": Domain.ADMINISTRATIVE, # Customer Challenge
    "890": Domain.ADMINISTRATIVE, # Other Statutory Actions
    "891": Domain.ADMINISTRATIVE, # Agricultural Act
    "892": Domain.ADMINISTRATIVE, # Economic Stabilization Act
    "893": Domain.ADMINISTRATIVE, # Environmental Matters
    "894": Domain.ADMINISTRATIVE, # Energy Allocation Act
    "896": Domain.ADMINISTRATIVE, # Arbitration
    "950": Domain.CONSTITUTIONAL, # Constitutionality of State Statutes
}


class CourtListenerClient:
    """
    Thin wrapper around the CourtListener REST API.

    Rate limits:
        - Authenticated: 5,000 requests/day, 100/hour (burst)
        - Unauthenticated: 100/day
    Always use an API key.
    """

    def __init__(self, api_key: str, rate_limit_delay: float = 0.5):
        self.session = requests.Session()
        if api_key:
            self.session.headers.update({"Authorization": f"Token {api_key}"})
        else:
            logger.warning(
                "No CourtListener API key provided. Rate limits will be very low. "
                "Get a free key at https://www.courtlistener.com/register/"
            )
        self.rate_limit_delay = rate_limit_delay

    def _get(self, endpoint: str, params: dict | None = None) -> dict:
        url = f"{BASE_URL}/{endpoint.lstrip('/')}/"
        response = self.session.get(url, params=params, timeout=30)
        response.raise_for_status()
        time.sleep(self.rate_limit_delay)  # Respect rate limits
        return response.json()

    def search_opinions(
        self,
        court: str | None = None,
        after_date: str | None = None,
        before_date: str | None = None,
        nature_of_suit: str | None = None,
        page_size: int = 100,
        max_results: int = 1000,
    ) -> Iterator[dict]:
        """
        Search for opinions with filtering.

        Args:
            court: Court slug (e.g. "ca9", "scotus")
            after_date: ISO date string "YYYY-MM-DD"
            before_date: ISO date string "YYYY-MM-DD"
            nature_of_suit: NOS code string
            page_size: Results per page (max 100)
            max_results: Total results cap

        Yields:
            Raw opinion dicts from the API.
        """
        params = {"page_size": min(page_size, 100)}
        if court:
            params["court"] = court
        if after_date:
            params["date_filed__gte"] = after_date
        if before_date:
            params["date_filed__lte"] = before_date
        if nature_of_suit:
            params["nature_of_suit"] = nature_of_suit

        fetched = 0
        next_url: Optional[str] = None

        while True:
            if next_url:
                # Follow pagination cursors directly
                resp = self.session.get(next_url, timeout=30)
                resp.raise_for_status()
                time.sleep(self.rate_limit_delay)
                data = resp.json()
            else:
                data = self._get("opinions", params)

            results = data.get("results", [])
            for item in results:
                if fetched >= max_results:
                    return
                yield item
                fetched += 1

            next_url = data.get("next")
            if not next_url or fetched >= max_results:
                break

    def get_docket(self, docket_id: int) -> dict:
        return self._get(f"dockets/{docket_id}")

    def get_opinion_full_text(self, opinion_id: int) -> str:
        """Fetch the full text of a single opinion."""
        data = self._get(f"opinions/{opinion_id}")
        # Prefer plain text; fall back to HTML-stripped version
        return (
            data.get("plain_text")
            or data.get("html_with_citations", "")
            or data.get("html", "")
            or ""
        )


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def _extract_outcome_from_opinion(opinion: dict) -> tuple[Outcome, str]:
    """
    Attempt to extract win/loss from CourtListener opinion metadata.

    CourtListener doesn't always provide a clean win/loss flag — we infer
    from disposition fields and opinion text heuristics.
    """
    # Check cluster disposition
    cluster = opinion.get("cluster", {})
    if isinstance(cluster, dict):
        disposition = (cluster.get("procedural_history") or "").lower()
        nature = (cluster.get("nature_of_suit") or "").lower()
    else:
        disposition = ""
        nature = ""

    # Heuristic keyword matching on disposition text
    prosecution_wins_keywords = [
        "affirmed", "conviction affirmed", "sentence affirmed",
        "judgment for plaintiff", "reversed and remanded for defendant",
        "government prevailed", "upheld"
    ]
    defense_wins_keywords = [
        "reversed", "vacated", "acquittal", "judgment for defendant",
        "conviction reversed", "sentence vacated", "suppressed",
        "dismissed", "habeas granted"
    ]

    text = opinion.get("plain_text", "") or ""
    text_lower = (text[:2000] + disposition).lower()

    prosecution_score = sum(1 for kw in prosecution_wins_keywords if kw in text_lower)
    defense_score = sum(1 for kw in defense_wins_keywords if kw in text_lower)

    if prosecution_score > defense_score:
        return Outcome.PROSECUTION_WINS, disposition
    elif defense_score > prosecution_score:
        return Outcome.DEFENSE_WINS, disposition
    else:
        return Outcome.UNKNOWN, disposition


def _extract_year(opinion: dict) -> Optional[int]:
    date_filed = opinion.get("date_filed") or ""
    if date_filed and len(date_filed) >= 4:
        try:
            return int(date_filed[:4])
        except ValueError:
            pass
    return None


def opinion_to_case_record(
    opinion: dict,
    full_text: str = "",
    court_slug: str = "",
) -> Optional[CaseRecord]:
    """
    Convert a CourtListener opinion dict to a CaseRecord.

    Args:
        opinion: Raw opinion dict from the API or bulk file
        full_text: Full opinion text (fetched separately if needed)
        court_slug: Court identifier slug (e.g. "ca9")

    Returns:
        CaseRecord or None if the record is not usable.
    """
    source_id = str(opinion.get("id", ""))
    if not source_id:
        return None

    cluster = opinion.get("cluster", {}) or {}
    if not isinstance(cluster, dict):
        cluster = {}

    case_name = (
        cluster.get("case_name")
        or opinion.get("case_name")
        or f"Case {source_id}"
    ).strip()

    year = _extract_year(opinion)
    court_name, jurisdiction = PRIORITY_COURTS.get(
        court_slug, (cluster.get("court_id", "Unknown Court"), "federal")
    )

    # Nature of suit → Domain
    nos_code = str(cluster.get("nature_of_suit") or "")
    domain = SUIT_TO_DOMAIN.get(nos_code)
    if domain is None:
        combined_text = case_name + " " + (cluster.get("procedural_history") or "")
        domain = infer_domain_from_text(combined_text)

    # Build facts summary from available metadata
    facts_parts = [f"Case: {case_name}", f"Court: {court_name}"]
    if year:
        facts_parts.append(f"Year: {year}")

    syllabus = cluster.get("syllabus") or ""
    if syllabus:
        facts_parts.append(f"Summary: {clean_legal_text(syllabus[:1500])}")
    elif full_text:
        # Use first 1500 chars of opinion as a facts proxy
        facts_parts.append(f"Opinion excerpt: {clean_legal_text(full_text[:1500])}")

    facts_summary = truncate_to_tokens("\n".join(facts_parts), 600)

    outcome, outcome_notes = _extract_outcome_from_opinion(opinion)

    # Positions — build from available metadata
    judges = cluster.get("judges") or ""
    prosecution_position = (
        f"The appellant/plaintiff argues that the lower court erred and "
        f"seeks reversal or relief in {case_name}."
    )
    defense_position = (
        f"The appellee/defendant argues that the lower court's ruling was "
        f"correct and should be affirmed in {case_name}."
    )

    # Difficulty: CourtListener doesn't have vote counts for circuit courts.
    # Use a heuristic: if outcome is unknown, assume moderate difficulty.
    difficulty = 0.5 if outcome == Outcome.UNKNOWN else 0.3

    record = CaseRecord(
        case_id=CaseRecord.make_id(DataSource.COURTLISTENER.value, source_id),
        title=case_name,
        source=DataSource.COURTLISTENER,
        source_id=source_id,
        source_url=f"https://www.courtlistener.com/opinion/{source_id}/",
        court=court_name,
        jurisdiction=jurisdiction,
        year=year,
        domain=domain,
        facts_summary=facts_summary,
        charges_or_claims=[nos_code] if nos_code else [],
        prosecution_position=prosecution_position,
        defense_position=defense_position,
        actual_outcome=outcome,
        outcome_notes=outcome_notes[:200] if outcome_notes else "",
        difficulty=difficulty,
        curriculum_stage=(
            CurriculumStage.STAGE_1 if difficulty < 0.3
            else CurriculumStage.STAGE_2
        ),
    )

    return record if record.is_usable else None


# ---------------------------------------------------------------------------
# Bulk JSONL loader (for pre-downloaded bulk exports)
# ---------------------------------------------------------------------------

def load_courtlistener_bulk(
    jsonl_path: Path,
    court_slug: str = "",
    max_cases: int | None = None,
) -> Iterator[CaseRecord]:
    """
    Load CaseRecords from a CourtListener bulk JSONL export file.

    CourtListener bulk files are available at:
    https://www.courtlistener.com/api/bulk-info/

    Each line is a JSON object representing one opinion.
    """
    jsonl_path = Path(jsonl_path)
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Bulk file not found: {jsonl_path}")

    count = 0
    skipped = 0

    with open(jsonl_path, encoding="utf-8", errors="replace") as f:
        for line in tqdm(f, desc=f"Loading CourtListener bulk ({court_slug or 'unknown'})"):
            if max_cases and count >= max_cases:
                break
            line = line.strip()
            if not line:
                continue
            try:
                opinion = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue

            record = opinion_to_case_record(opinion, court_slug=court_slug)
            if record:
                yield record
                count += 1
            else:
                skipped += 1

    logger.info(f"CourtListener bulk: loaded {count} cases, skipped {skipped}")


# ---------------------------------------------------------------------------
# API streaming loader (when you don't have bulk files)
# ---------------------------------------------------------------------------

def stream_courtlistener_api(
    api_key: str,
    courts: list[str] | None = None,
    after_date: str = "1970-01-01",
    max_cases: int = 10_000,
    fetch_full_text: bool = False,
) -> Iterator[CaseRecord]:
    """
    Stream CaseRecords live from the CourtListener API.

    Significantly slower than bulk loading — use bulk files for large runs.
    Good for smaller targeted pulls (e.g., specific courts or date ranges).

    Args:
        api_key: CourtListener API token.
        courts: List of court slugs to query. Defaults to PRIORITY_COURTS.
        after_date: Only fetch opinions filed on or after this date.
        max_cases: Total case cap across all courts.
        fetch_full_text: If True, fetch full opinion text for each case
                         (much slower; uses extra API quota).
    """
    client = CourtListenerClient(api_key)
    target_courts = courts or list(PRIORITY_COURTS.keys())
    total = 0

    for court_slug in target_courts:
        if total >= max_cases:
            break
        logger.info(f"Fetching from court: {court_slug}")

        per_court_max = max(1, (max_cases - total) // max(1, len(target_courts) - target_courts.index(court_slug)))

        for opinion in client.search_opinions(
            court=court_slug,
            after_date=after_date,
            max_results=per_court_max,
        ):
            full_text = ""
            if fetch_full_text:
                try:
                    full_text = client.get_opinion_full_text(opinion["id"])
                except Exception as e:
                    logger.debug(f"Could not fetch full text for {opinion.get('id')}: {e}")

            record = opinion_to_case_record(opinion, full_text=full_text, court_slug=court_slug)
            if record:
                yield record
                total += 1
                if total >= max_cases:
                    break
