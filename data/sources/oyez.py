"""
data/sources/oyez.py — Oyez oral argument transcript loader.

Oyez (oyez.org) provides SCOTUS-only data including:
  - Structured case metadata
  - Audio + transcripts of oral arguments
  - Justice-level voting records

The oral argument transcripts are valuable as style seeds for the
Prosecutor and Defense agents — they represent real adversarial
legal argument between counsel and justices.

API docs: https://api.oyez.org
No authentication required.
"""

from __future__ import annotations

import logging
import time
from typing import Iterator, Optional

import requests
from tqdm import tqdm

from ai_courtroom.data.schema import (
    CaseRecord, CurriculumStage, DataSource, Domain, Outcome,
    compute_difficulty, truncate_to_tokens,
)

logger = logging.getLogger(__name__)

OYEZ_BASE_URL = "https://api.oyez.org"


class OyezClient:
    def __init__(self, rate_limit_delay: float = 0.5):
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/json"})
        self.rate_limit_delay = rate_limit_delay

    def _get(self, url: str, params: dict | None = None) -> dict | list:
        resp = self.session.get(url, params=params, timeout=30)
        resp.raise_for_status()
        time.sleep(self.rate_limit_delay)
        return resp.json()

    def get_cases_by_term(self, term: int) -> list[dict]:
        """Fetch all cases from a given SCOTUS term year (e.g. 2022)."""
        try:
            return self._get(f"{OYEZ_BASE_URL}/cases", params={"filter": f"term:{term}"})
        except Exception as e:
            logger.warning(f"Oyez: could not fetch term {term}: {e}")
            return []

    def get_case_detail(self, href: str) -> Optional[dict]:
        """Fetch full detail for a case by its Oyez href URL."""
        try:
            return self._get(href)
        except Exception as e:
            logger.warning(f"Oyez: could not fetch {href}: {e}")
            return None

    def get_oral_argument_transcript(self, argument_url: str) -> Optional[str]:
        """
        Fetch and flatten the oral argument transcript for a given argument URL.

        Returns a plain-text transcript or None if unavailable.
        """
        try:
            data = self._get(argument_url)
        except Exception as e:
            logger.debug(f"Oyez transcript fetch failed for {argument_url}: {e}")
            return None

        if not isinstance(data, dict):
            return None

        sections = data.get("transcript", {}).get("sections", [])
        if not sections:
            return None

        lines = []
        for section in sections:
            for turn in section.get("turns", []):
                speaker_info = turn.get("speaker", {}) or {}
                speaker_name = (
                    speaker_info.get("name")
                    or speaker_info.get("identifier", "Unknown")
                )
                role = speaker_info.get("roles", [{}])[0].get("role_title", "") if speaker_info.get("roles") else ""
                speaker_label = f"{speaker_name} ({role})" if role else speaker_name

                for block in turn.get("text_blocks", []):
                    text = block.get("text", "").strip()
                    if text:
                        lines.append(f"{speaker_label}: {text}")

        return "\n".join(lines) if lines else None


def _oyez_outcome(decision: dict) -> tuple[Outcome, str]:
    """
    Map Oyez decision data to Outcome.

    Oyez decision fields:
      - winning_party: "petitioner" | "respondent" | None
      - decision_type: e.g. "majority opinion", "per curiam"
      - votes: list of {member, vote: "majority"|"dissent"|"concurrence"}
    """
    winning = (decision.get("winning_party") or "").lower()
    notes = decision.get("description") or ""

    if "petitioner" in winning:
        return Outcome.PROSECUTION_WINS, notes
    elif "respondent" in winning:
        return Outcome.DEFENSE_WINS, notes
    else:
        return Outcome.UNKNOWN, notes


def _oyez_difficulty(votes: list[dict]) -> float:
    """Compute difficulty from Oyez vote counts."""
    majority = sum(1 for v in votes if v.get("vote") == "majority")
    dissent = sum(1 for v in votes if v.get("vote") == "dissent")
    total = majority + dissent
    if total == 0:
        return 0.5
    return compute_difficulty(majority, total)


def oyez_case_to_record(case_detail: dict, transcript: Optional[str] = None) -> Optional[CaseRecord]:
    """Convert an Oyez case detail dict to a CaseRecord."""
    source_id = str(case_detail.get("ID", "")).strip()
    if not source_id:
        return None

    name = (
        case_detail.get("name")
        or case_detail.get("citation", {}).get("case_name", "")
        or f"Oyez case {source_id}"
    ).strip()

    year = None
    term = case_detail.get("term") or ""
    if term:
        try:
            year = int(str(term)[:4])
        except ValueError:
            pass

    # Decision
    decisions = case_detail.get("decisions") or []
    if not decisions:
        return None

    decision = decisions[0] if isinstance(decisions[0], dict) else {}
    votes = decision.get("votes") or []
    outcome, outcome_notes = _oyez_outcome(decision)
    difficulty = _oyez_difficulty(votes)

    # Facts from description
    facts_parts = [f"Case: {name}", "Court: United States Supreme Court"]
    if year:
        facts_parts.append(f"Term: {year}")

    description = case_detail.get("description") or ""
    if description:
        facts_parts.append(f"Background: {description}")

    facts_sheet = case_detail.get("facts_of_the_case") or ""
    if facts_sheet:
        facts_parts.append(f"Facts: {facts_sheet}")

    question = case_detail.get("question") or ""
    if question:
        facts_parts.append(f"Legal Question: {question}")

    facts_summary = truncate_to_tokens("\n".join(facts_parts), 700)

    # Advocates
    advocates = case_detail.get("advocates") or []
    petitioner_advocate = ""
    respondent_advocate = ""
    for adv in advocates:
        if not isinstance(adv, dict):
            continue
        role = (adv.get("advocate_description") or "").lower()
        advocate_name = (adv.get("advocate", {}) or {}).get("name", "counsel")
        if "petitioner" in role:
            petitioner_advocate = advocate_name
        elif "respondent" in role:
            respondent_advocate = advocate_name

    prosecution_position = (
        f"{'Counsel ' + petitioner_advocate if petitioner_advocate else 'The petitioner'} "
        f"argues that the lower court erred and seeks reversal in {name}."
    )
    defense_position = (
        f"{'Counsel ' + respondent_advocate if respondent_advocate else 'The respondent'} "
        f"argues the lower court's decision in {name} was correct and should be affirmed."
    )

    record = CaseRecord(
        case_id=CaseRecord.make_id(DataSource.OYEZ.value, source_id),
        title=name,
        source=DataSource.OYEZ,
        source_id=source_id,
        source_url=case_detail.get("href", f"https://api.oyez.org/cases/{source_id}"),
        court="United States Supreme Court",
        jurisdiction="federal",
        year=year,
        domain=Domain.CONSTITUTIONAL,  # Oyez is SCOTUS-only; mostly constitutional
        facts_summary=facts_summary,
        charges_or_claims=[question[:200]] if question else [],
        prosecution_position=prosecution_position,
        defense_position=defense_position,
        actual_outcome=outcome,
        outcome_notes=outcome_notes[:200] if outcome_notes else "",
        difficulty=difficulty,
        curriculum_stage=(
            CurriculumStage.STAGE_1 if difficulty < 0.3
            else CurriculumStage.STAGE_2 if difficulty < 0.7
            else CurriculumStage.STAGE_3
        ),
        oyez_transcript=transcript,
    )

    return record if record.is_usable else None


def stream_oyez(
    start_term: int = 1990,
    end_term: int = 2023,
    fetch_transcripts: bool = True,
    max_cases: int | None = None,
) -> Iterator[CaseRecord]:
    """
    Stream CaseRecords from the Oyez API across a range of SCOTUS terms.

    Args:
        start_term: First SCOTUS term year to fetch (e.g. 1990).
        end_term: Last SCOTUS term year to fetch (inclusive).
        fetch_transcripts: If True, also download oral argument transcripts.
                           This is slower but provides invaluable style data.
        max_cases: Optional cap on total cases.

    Yields:
        CaseRecord instances with optional oyez_transcript field populated.
    """
    client = OyezClient()
    total = 0

    for term in tqdm(range(start_term, end_term + 1), desc="Oyez terms"):
        if max_cases and total >= max_cases:
            break

        cases = client.get_cases_by_term(term)
        if not cases:
            continue

        for case_stub in cases:
            if max_cases and total >= max_cases:
                break

            href = case_stub.get("href")
            if not href:
                continue

            detail = client.get_case_detail(href)
            if not detail:
                continue

            transcript = None
            if fetch_transcripts:
                oral_args = detail.get("oral_argument_audio") or []
                for oa in oral_args:
                    if isinstance(oa, dict) and oa.get("href"):
                        transcript = client.get_oral_argument_transcript(oa["href"])
                        if transcript:
                            break  # Use first available transcript

            record = oyez_case_to_record(detail, transcript=transcript)
            if record:
                yield record
                total += 1
