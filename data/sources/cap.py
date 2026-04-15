"""
data/sources/cap.py — Harvard Caselaw Access Project (CAP) loader.

CAP provides the entire corpus of published US case law from 1658–2020:
  ~6.9 million cases, all 50 states + federal, full text in JSON.

Bulk download requires a free researcher API token:
  https://case.law/user/register/

API docs: https://case.law/api/

Set CAP_API_KEY environment variable before running.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Iterator, Optional

import requests
from tqdm import tqdm

from ai_courtroom.data.schema import (
    CaseRecord, CurriculumStage, DataSource, Domain, Outcome,
    clean_legal_text, infer_domain_from_text, truncate_to_tokens,
)

logger = logging.getLogger(__name__)

CAP_BASE_URL = "https://api.case.law/v1"


class CAPClient:
    """Thin wrapper around the Harvard CAP REST API."""

    def __init__(self, api_key: str, rate_limit_delay: float = 0.3):
        self.session = requests.Session()
        if api_key:
            self.session.headers.update({"Authorization": f"Token {api_key}"})
        else:
            logger.warning(
                "No CAP API key provided. Full text access requires authentication. "
                "Register at https://case.law/user/register/"
            )
        self.rate_limit_delay = rate_limit_delay

    def search(
        self,
        jurisdiction: str | None = None,
        court: str | None = None,
        after_date: str | None = None,
        before_date: str | None = None,
        full_case: bool = True,
        page_size: int = 100,
        max_results: int = 1000,
    ) -> Iterator[dict]:
        """
        Search cases via the CAP API.

        Args:
            jurisdiction: State slug (e.g. "us", "cal", "tex") or None for all
            court: Court slug
            after_date: "YYYY-MM-DD"
            before_date: "YYYY-MM-DD"
            full_case: If True, include full case body (requires API key)
            page_size: Results per page
            max_results: Total results cap

        Yields:
            Raw case dicts from the API.
        """
        params: dict = {"page_size": min(page_size, 100)}
        if jurisdiction:
            params["jurisdiction"] = jurisdiction
        if court:
            params["court"] = court
        if after_date:
            params["decision_date_min"] = after_date
        if before_date:
            params["decision_date_max"] = before_date
        if full_case:
            params["full_case"] = "true"

        url: Optional[str] = f"{CAP_BASE_URL}/cases/"
        fetched = 0

        while url and fetched < max_results:
            try:
                resp = self.session.get(url, params=params if url.endswith("/cases/") else None, timeout=30)
                resp.raise_for_status()
                time.sleep(self.rate_limit_delay)
                data = resp.json()
                params = {}  # Only on first request; pagination uses next URL
            except requests.RequestException as e:
                logger.error(f"CAP API request failed: {e}")
                break

            for case in data.get("results", []):
                if fetched >= max_results:
                    return
                yield case
                fetched += 1

            url = data.get("next")


def _extract_cap_outcome(case: dict) -> tuple[Outcome, str]:
    """
    Infer outcome from CAP case body text.

    CAP doesn't provide a structured win/loss field — we analyze
    the opinion text for disposition language.
    """
    body = ""
    casebody = case.get("casebody", {})
    if isinstance(casebody, dict):
        # Full text is nested under data.opinions
        data = casebody.get("data", {})
        if isinstance(data, dict):
            opinions = data.get("opinions", [])
            for op in opinions:
                if op.get("type") == "majority":
                    body = op.get("text", "")
                    break
            if not body and opinions:
                body = opinions[0].get("text", "")

    body_lower = body[:3000].lower()

    prosecution_signals = [
        "affirmed", "conviction affirmed", "judgment affirmed",
        "we affirm", "sentence affirmed", "upheld", "guilty verdict affirmed",
        "petition denied", "plaintiff prevails"
    ]
    defense_signals = [
        "reversed", "vacated", "we reverse", "conviction reversed",
        "sentence vacated", "judgment reversed", "acquitted",
        "suppression granted", "dismissed", "habeas corpus granted",
        "defendant prevails"
    ]

    p_score = sum(1 for s in prosecution_signals if s in body_lower)
    d_score = sum(1 for s in defense_signals if s in body_lower)

    notes = ""
    if p_score > d_score:
        return Outcome.PROSECUTION_WINS, "Affirmed / Prosecution-favorable disposition"
    elif d_score > p_score:
        return Outcome.DEFENSE_WINS, "Reversed / Defense-favorable disposition"
    else:
        return Outcome.UNKNOWN, notes


def _extract_facts_from_cap(case: dict, max_tokens: int = 600) -> str:
    """Extract a facts summary from CAP case data."""
    parts = []

    name = case.get("name_abbreviation") or case.get("name") or "Unknown"
    parts.append(f"Case: {name}")

    court_info = case.get("court", {})
    if isinstance(court_info, dict):
        court_name = court_info.get("name_abbreviation") or court_info.get("name") or ""
        if court_name:
            parts.append(f"Court: {court_name}")

    decision_date = case.get("decision_date", "")
    if decision_date:
        parts.append(f"Decision Date: {decision_date}")

    jurisdiction_info = case.get("jurisdiction", {})
    if isinstance(jurisdiction_info, dict):
        jname = jurisdiction_info.get("name_long") or jurisdiction_info.get("name") or ""
        if jname:
            parts.append(f"Jurisdiction: {jname}")

    # Try to get the first few hundred words of the majority opinion
    casebody = case.get("casebody", {})
    if isinstance(casebody, dict):
        data = casebody.get("data", {})
        if isinstance(data, dict):
            opinions = data.get("opinions", [])
            for op in opinions:
                if op.get("type") == "majority":
                    text = clean_legal_text(op.get("text", ""))
                    if text:
                        parts.append(f"Opinion excerpt: {text[:1000]}")
                    break

    return truncate_to_tokens("\n".join(parts), max_tokens)


def cap_case_to_record(case: dict) -> Optional[CaseRecord]:
    """Convert a CAP API case dict to a CaseRecord."""
    source_id = str(case.get("id", ""))
    if not source_id:
        return None

    name = (case.get("name_abbreviation") or case.get("name") or f"Case {source_id}").strip()

    year = None
    date_str = case.get("decision_date", "")
    if date_str and len(date_str) >= 4:
        try:
            year = int(date_str[:4])
        except ValueError:
            pass

    if year and year < 1900:
        return None  # Too old for meaningful facts summaries

    court_info = case.get("court", {}) or {}
    court_name = (
        (court_info.get("name_abbreviation") or court_info.get("name") or "")
        if isinstance(court_info, dict) else ""
    )

    jurisdiction_info = case.get("jurisdiction", {}) or {}
    jurisdiction = (
        (jurisdiction_info.get("name_long") or jurisdiction_info.get("name") or "unknown")
        if isinstance(jurisdiction_info, dict) else "unknown"
    )

    facts_summary = _extract_facts_from_cap(case)
    domain = infer_domain_from_text(facts_summary + " " + name)
    outcome, outcome_notes = _extract_cap_outcome(case)
    url = case.get("url", f"https://api.case.law/v1/cases/{source_id}/")

    record = CaseRecord(
        case_id=CaseRecord.make_id(DataSource.CAP.value, source_id),
        title=name,
        source=DataSource.CAP,
        source_id=source_id,
        source_url=url,
        court=court_name,
        jurisdiction=jurisdiction,
        year=year,
        domain=domain,
        facts_summary=facts_summary,
        charges_or_claims=[],
        prosecution_position=(
            f"The appellant/petitioner seeks reversal of the lower court's "
            f"ruling in {name}."
        ),
        defense_position=(
            f"The appellee/respondent argues the lower court's decision in "
            f"{name} was correct and should be affirmed."
        ),
        actual_outcome=outcome,
        outcome_notes=outcome_notes,
        difficulty=0.5,
        curriculum_stage=CurriculumStage.STAGE_2,
    )

    return record if record.is_usable else None


def load_cap_bulk(
    jsonl_path: Path,
    max_cases: int | None = None,
) -> Iterator[CaseRecord]:
    """
    Load CaseRecords from a CAP bulk export JSONL file.

    CAP bulk files are available for download from https://case.law after
    signing up for researcher access. Files are organized by jurisdiction.
    Each line is a JSON case object.
    """
    jsonl_path = Path(jsonl_path)
    if not jsonl_path.exists():
        raise FileNotFoundError(f"CAP bulk file not found: {jsonl_path}")

    count = 0
    skipped = 0

    with open(jsonl_path, encoding="utf-8", errors="replace") as f:
        for line in tqdm(f, desc=f"Loading CAP: {jsonl_path.name}"):
            if max_cases and count >= max_cases:
                break
            line = line.strip()
            if not line:
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue

            record = cap_case_to_record(case)
            if record:
                yield record
                count += 1
            else:
                skipped += 1

    logger.info(f"CAP bulk: loaded {count} cases, skipped {skipped}")


def stream_cap_api(
    api_key: str,
    jurisdictions: list[str] | None = None,
    after_date: str = "1945-01-01",
    max_cases: int = 5000,
) -> Iterator[CaseRecord]:
    """
    Stream CaseRecords from the CAP API.

    Args:
        api_key: CAP API token.
        jurisdictions: List of jurisdiction slugs (e.g. ["us", "cal", "tex"])
        after_date: Only fetch cases decided on or after this date.
        max_cases: Total case cap.
    """
    client = CAPClient(api_key)
    jurisdictions = jurisdictions or ["us"]
    total = 0

    for jur in jurisdictions:
        if total >= max_cases:
            break
        logger.info(f"Fetching CAP cases for jurisdiction: {jur}")
        per_jur_max = (max_cases - total) // max(1, len(jurisdictions) - jurisdictions.index(jur))

        for case in client.search(
            jurisdiction=jur,
            after_date=after_date,
            full_case=True,
            max_results=per_jur_max,
        ):
            record = cap_case_to_record(case)
            if record:
                yield record
                total += 1
