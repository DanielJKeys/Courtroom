"""
data/sources/scdb_enrichment.py — Enrich SCDB cases with full opinion text.

SCDB provides excellent structured metadata (votes, outcome, issue area)
but NO full case text. CourtListener and CAP have the full text but weaker
structured metadata. This module bridges the two by matching SCDB cases to
their CourtListener counterparts via docket numbers and citation strings,
then injecting the full facts summary into the CaseRecord.

This is called automatically by the pipeline when both SCDB data and a
CourtListener API key are available.

Matching strategy (in order of reliability):
  1. SCDB docket number → CourtListener docket search
  2. Case name fuzzy match + term year filter
  3. U.S. Reports citation (e.g. "347 U.S. 483") → CourtListener citation search
"""

from __future__ import annotations

import logging
import re
import time
from typing import Optional

import requests

from ai_courtroom.data.schema import CaseRecord, truncate_to_tokens, clean_legal_text

logger = logging.getLogger(__name__)

CL_BASE = "https://www.courtlistener.com/api/rest/v4"


class SCDBEnricher:
    """
    Fetches full opinion text from CourtListener for SCDB-sourced CaseRecords
    and injects it into the facts_summary field.

    Usage:
        enricher = SCDBEnricher(api_key="your_cl_token")
        enriched = enricher.enrich(record)   # Returns updated CaseRecord (or original on failure)
        enricher.enrich_batch(records)       # In-place enrichment of a list
    """

    def __init__(self, api_key: str, rate_limit_delay: float = 0.6):
        self.session = requests.Session()
        if api_key:
            self.session.headers["Authorization"] = f"Token {api_key}"
        else:
            logger.warning("No CourtListener API key — enrichment will be rate-limited.")
        self.rate_limit_delay = rate_limit_delay
        self._cache: dict[str, Optional[str]] = {}   # case_id → opinion text

    # ── Public interface ─────────────────────────────────────────────────────

    def enrich(self, record: CaseRecord, max_tokens: int = 700) -> CaseRecord:
        """
        Attempt to find and inject the full opinion text for one SCDB record.

        Returns the same record with facts_summary updated if text was found,
        otherwise returns it unchanged.
        """
        if record.case_id in self._cache:
            text = self._cache[record.case_id]
        else:
            text = self._fetch_opinion_text(record)
            self._cache[record.case_id] = text

        if not text:
            return record

        # Build enriched facts summary: keep structured metadata + prepend excerpt
        metadata_lines = record.facts_summary.split("\n")
        # Remove any prior "Opinion excerpt:" block to avoid duplication
        metadata_lines = [
            ln for ln in metadata_lines
            if not ln.startswith("Opinion excerpt:")
        ]
        cleaned = clean_legal_text(text[:3000])
        excerpt = f"Opinion excerpt: {cleaned}"
        enriched_summary = "\n".join(metadata_lines) + "\n" + excerpt
        record.facts_summary = truncate_to_tokens(enriched_summary, max_tokens)
        return record

    def enrich_batch(
        self,
        records: list[CaseRecord],
        max_tokens: int = 700,
        skip_already_enriched: bool = True,
    ) -> tuple[int, int]:
        """
        Enrich a list of records in-place.

        Args:
            records: List of CaseRecord objects to enrich.
            max_tokens: Token budget for the enriched facts_summary.
            skip_already_enriched: If True, skip records whose facts_summary
                                   already contains an "Opinion excerpt:" block.

        Returns:
            (enriched_count, failed_count)
        """
        enriched = 0
        failed = 0

        for i, record in enumerate(records):
            if skip_already_enriched and "Opinion excerpt:" in record.facts_summary:
                continue
            try:
                original_len = len(record.facts_summary)
                updated = self.enrich(record, max_tokens=max_tokens)
                if len(updated.facts_summary) > original_len:
                    records[i] = updated
                    enriched += 1
                else:
                    failed += 1
            except Exception as e:
                logger.debug(f"Enrichment failed for {record.title}: {e}")
                failed += 1

            if (i + 1) % 50 == 0:
                logger.info(f"Enrichment progress: {i+1}/{len(records)} — "
                            f"{enriched} enriched, {failed} failed")

        return enriched, failed

    # ── Private helpers ──────────────────────────────────────────────────────

    def _fetch_opinion_text(self, record: CaseRecord) -> Optional[str]:
        """Try multiple strategies to find the opinion text."""
        # Strategy 1: docket number search
        if record.source_url and "docket" in record.source_url:
            docket = self._extract_docket_from_url(record.source_url)
            if docket:
                text = self._search_by_docket(docket, record.year)
                if text:
                    return text

        # Strategy 2: US Reports citation search
        citation = self._extract_us_citation(record.facts_summary + " " + record.outcome_notes)
        if citation:
            text = self._search_by_citation(citation)
            if text:
                return text

        # Strategy 3: Case name + year search
        return self._search_by_name(record.title, record.year)

    def _search_by_docket(self, docket: str, year: Optional[int]) -> Optional[str]:
        """Search CourtListener for a case by docket number."""
        params = {"docket_number": docket, "court": "scotus", "page_size": 3}
        if year:
            params["filed_after"] = f"{year - 1}-01-01"
            params["filed_before"] = f"{year + 1}-12-31"
        return self._fetch_first_result(params)

    def _search_by_citation(self, citation: str) -> Optional[str]:
        """Search CourtListener by U.S. Reports citation string."""
        params = {"citation": citation, "court": "scotus", "page_size": 3}
        return self._fetch_first_result(params)

    def _search_by_name(self, case_name: str, year: Optional[int]) -> Optional[str]:
        """Search CourtListener by case name with year filter."""
        # Simplify name for better search matching
        simplified = re.sub(r"\s+v\.?\s+", " ", case_name, flags=re.IGNORECASE).strip()
        params = {"case_name": simplified, "court": "scotus", "page_size": 3}
        if year:
            params["filed_after"] = f"{year - 1}-01-01"
            params["filed_before"] = f"{year + 1}-12-31"
        return self._fetch_first_result(params)

    def _fetch_first_result(self, params: dict) -> Optional[str]:
        """Run a CourtListener opinion search and return the first result's text."""
        try:
            resp = self.session.get(
                f"{CL_BASE}/opinions/", params=params, timeout=20
            )
            resp.raise_for_status()
            time.sleep(self.rate_limit_delay)
            results = resp.json().get("results", [])
            if not results:
                return None

            opinion_id = results[0].get("id")
            if not opinion_id:
                return None

            return self._fetch_opinion_text_by_id(int(opinion_id))
        except Exception as e:
            logger.debug(f"CourtListener search failed: {e}")
            return None

    def _fetch_opinion_text_by_id(self, opinion_id: int) -> Optional[str]:
        """Fetch the plain text of a specific opinion by its CourtListener ID."""
        try:
            resp = self.session.get(
                f"{CL_BASE}/opinions/{opinion_id}/", timeout=20
            )
            resp.raise_for_status()
            time.sleep(self.rate_limit_delay)
            data = resp.json()
            return (
                data.get("plain_text")
                or data.get("html_with_citations", "")
                or data.get("html", "")
                or ""
            ) or None
        except Exception as e:
            logger.debug(f"Opinion text fetch failed for {opinion_id}: {e}")
            return None

    @staticmethod
    def _extract_docket_from_url(url: str) -> Optional[str]:
        """Extract a docket number from a CourtListener search URL."""
        match = re.search(r"[?&]q=([^&]+)", url)
        if match:
            return requests.utils.unquote(match.group(1))
        return None

    @staticmethod
    def _extract_us_citation(text: str) -> Optional[str]:
        """
        Extract a U.S. Reports citation from text.
        E.g. "347 U.S. 483" → "347 U.S. 483"
        """
        match = re.search(r"\b(\d{1,4})\s+U\.S\.\s+(\d{1,4})\b", text)
        if match:
            return match.group(0)
        return None
