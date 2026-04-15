"""
data/schema.py — CaseRecord dataclass and normalization utilities.

Every data source normalizes its output into a CaseRecord before
it enters the case database. This is the canonical data contract
for the entire system.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class Outcome(str, Enum):
    PROSECUTION_WINS = "prosecution_wins"
    DEFENSE_WINS = "defense_wins"
    MIXED = "mixed"
    UNKNOWN = "unknown"


class Domain(str, Enum):
    CRIMINAL = "criminal"
    CIVIL = "civil"
    CONSTITUTIONAL = "constitutional"
    TORT = "tort"
    CONTRACT = "contract"
    PROPERTY = "property"
    FAMILY = "family"
    ADMINISTRATIVE = "administrative"
    LABOR = "labor"
    IMMIGRATION = "immigration"
    INTELLECTUAL_PROPERTY = "intellectual_property"
    TAX = "tax"
    BANKRUPTCY = "bankruptcy"
    OTHER = "other"


class CurriculumStage(int, Enum):
    STAGE_1 = 1   # Simple, clear-cut cases
    STAGE_2 = 2   # Contested cases
    STAGE_3 = 3   # Hard / novel cases


class DataSource(str, Enum):
    SCDB = "scdb"
    COURTLISTENER = "courtlistener"
    CAP = "cap"
    OYEZ = "oyez"
    MANUAL = "manual"


# ---------------------------------------------------------------------------
# CaseRecord
# ---------------------------------------------------------------------------

@dataclass
class CaseRecord:
    """
    Canonical representation of a historical legal case.

    All data sources normalize their output into this schema before
    ingestion into the CaseDatabase.
    """

    # --- Identity ---
    case_id: str                        # UUID derived from source + source_id
    title: str                          # e.g. "Brown v. Board of Education"
    source: DataSource
    source_id: str                      # Original ID in the source system
    source_url: str = ""

    # --- Metadata ---
    court: str = ""                     # e.g. "US Supreme Court", "9th Circuit"
    jurisdiction: str = ""              # "federal" | state name
    year: Optional[int] = None
    domain: Domain = Domain.OTHER

    # --- Case Content (seeds the episode) ---
    facts_summary: str = ""             # Neutral summary of facts (500-1000 tokens)
    charges_or_claims: list[str] = field(default_factory=list)
    prosecution_position: str = ""      # Brief statement of prosecution/plaintiff argument
    defense_position: str = ""          # Brief statement of defense argument

    # --- Ground Truth (used only for Judge reward, never shown during debate) ---
    actual_outcome: Outcome = Outcome.UNKNOWN
    outcome_notes: str = ""             # e.g. "Reversed 5-4, remanded for sentencing"

    # --- Training Metadata ---
    difficulty: float = 0.5            # 0.0 = easy/unanimous, 1.0 = very contested
    curriculum_stage: CurriculumStage = CurriculumStage.STAGE_2
    is_eval: bool = False              # Reserved for held-out evaluation set
    oyez_transcript: Optional[str] = None  # Oral argument transcript if available

    def __post_init__(self):
        # Normalize types
        if isinstance(self.source, str):
            self.source = DataSource(self.source)
        if isinstance(self.domain, str):
            try:
                self.domain = Domain(self.domain.lower())
            except ValueError:
                self.domain = Domain.OTHER
        if isinstance(self.actual_outcome, str):
            try:
                self.actual_outcome = Outcome(self.actual_outcome.lower())
            except ValueError:
                self.actual_outcome = Outcome.UNKNOWN
        if isinstance(self.curriculum_stage, int):
            self.curriculum_stage = CurriculumStage(self.curriculum_stage)

    @classmethod
    def make_id(cls, source: str, source_id: str) -> str:
        """Deterministic UUID from source + source_id."""
        raw = f"{source}:{source_id}"
        return hashlib.sha256(raw.encode()).hexdigest()[:32]

    @property
    def has_ground_truth(self) -> bool:
        return self.actual_outcome not in (Outcome.UNKNOWN, Outcome.MIXED)

    @property
    def is_usable(self) -> bool:
        """Minimum quality check — must have facts and ground truth."""
        return (
            len(self.facts_summary.strip()) > 100
            and self.has_ground_truth
            and self.year is not None
        )

    def to_dict(self) -> dict:
        return {
            "case_id": self.case_id,
            "title": self.title,
            "source": self.source.value,
            "source_id": self.source_id,
            "source_url": self.source_url,
            "court": self.court,
            "jurisdiction": self.jurisdiction,
            "year": self.year,
            "domain": self.domain.value,
            "facts_summary": self.facts_summary,
            "charges_or_claims": "|".join(self.charges_or_claims),
            "prosecution_position": self.prosecution_position,
            "defense_position": self.defense_position,
            "actual_outcome": self.actual_outcome.value,
            "outcome_notes": self.outcome_notes,
            "difficulty": self.difficulty,
            "curriculum_stage": self.curriculum_stage.value,
            "is_eval": int(self.is_eval),
            "oyez_transcript": self.oyez_transcript or "",
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CaseRecord":
        charges = d.get("charges_or_claims", "")
        return cls(
            case_id=d["case_id"],
            title=d["title"],
            source=DataSource(d["source"]),
            source_id=d["source_id"],
            source_url=d.get("source_url", ""),
            court=d.get("court", ""),
            jurisdiction=d.get("jurisdiction", ""),
            year=d.get("year"),
            domain=Domain(d.get("domain", "other")),
            facts_summary=d.get("facts_summary", ""),
            charges_or_claims=charges.split("|") if charges else [],
            prosecution_position=d.get("prosecution_position", ""),
            defense_position=d.get("defense_position", ""),
            actual_outcome=Outcome(d.get("actual_outcome", "unknown")),
            outcome_notes=d.get("outcome_notes", ""),
            difficulty=float(d.get("difficulty", 0.5)),
            curriculum_stage=CurriculumStage(int(d.get("curriculum_stage", 2))),
            is_eval=bool(int(d.get("is_eval", 0))),
            oyez_transcript=d.get("oyez_transcript") or None,
        )


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------

def truncate_to_tokens(text: str, max_tokens: int, chars_per_token: float = 4.0) -> str:
    """
    Rough token-budget truncation without a tokenizer dependency.
    Uses a 4 chars/token heuristic; the actual tokenizer will enforce
    hard limits at inference time.
    """
    max_chars = int(max_tokens * chars_per_token)
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + " [truncated]"


def clean_legal_text(text: str) -> str:
    """Remove common boilerplate artifacts from scraped legal text."""
    # Remove page headers/footers like "Page 3 of 12"
    text = re.sub(r"Page \d+ of \d+", "", text, flags=re.IGNORECASE)
    # Remove citation artifacts like "[*123]"
    text = re.sub(r"\[\*\d+\]", "", text)
    # Collapse excessive whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def infer_domain_from_text(text: str) -> Domain:
    """
    Heuristic domain classification from case text.
    Used when a source doesn't provide an explicit domain code.
    """
    text_lower = text.lower()
    domain_keywords = {
        Domain.CRIMINAL: ["criminal", "guilty", "defendant", "felony", "misdemeanor",
                          "sentencing", "prison", "murder", "assault", "robbery"],
        Domain.CONSTITUTIONAL: ["constitutional", "first amendment", "fourth amendment",
                                "due process", "equal protection", "bill of rights"],
        Domain.TORT: ["negligence", "personal injury", "damages", "liability",
                      "malpractice", "defamation", "nuisance"],
        Domain.CONTRACT: ["breach of contract", "consideration", "agreement",
                          "contract", "warranty", "promissory estoppel"],
        Domain.IMMIGRATION: ["immigration", "deportation", "asylum", "visa",
                             "citizenship", "alien", "naturalization"],
        Domain.LABOR: ["employment", "labor", "union", "discrimination",
                       "wrongful termination", "title vii", "adea"],
        Domain.INTELLECTUAL_PROPERTY: ["patent", "trademark", "copyright",
                                        "trade secret", "infringement"],
        Domain.TAX: ["tax", "irs", "revenue", "deduction", "income tax"],
        Domain.BANKRUPTCY: ["bankruptcy", "chapter 7", "chapter 11", "debtor",
                            "creditor", "discharge"],
        Domain.FAMILY: ["divorce", "custody", "adoption", "marriage",
                        "domestic", "alimony", "child support"],
        Domain.PROPERTY: ["property", "easement", "mortgage", "zoning",
                          "eminent domain", "landlord", "tenant"],
        Domain.ADMINISTRATIVE: ["administrative", "agency", "regulation",
                                "rulemaking", "epa", "fda", "sec"],
    }
    best_domain = Domain.OTHER
    best_count = 0
    for domain, keywords in domain_keywords.items():
        count = sum(1 for kw in keywords if kw in text_lower)
        if count > best_count:
            best_count = count
            best_domain = domain
    return best_domain


def compute_difficulty(vote_margin: int | None, total_votes: int | None) -> float:
    """
    Convert vote counts to a 0-1 difficulty score.
    0.0 = unanimous; 1.0 = single-vote margin (maximum contest).

    Examples:
        9-0 SCOTUS → difficulty 0.0
        5-4 SCOTUS → difficulty 1.0
        6-3 SCOTUS → difficulty 0.44
    """
    if vote_margin is None or total_votes is None or total_votes <= 1:
        return 0.5  # Unknown — assume moderate
    max_margin = total_votes  # Unanimous
    # Minority count = total - majority. Min minority = 0 (unanimous).
    # Contested = minority / (total/2)
    minority = total_votes - vote_margin
    return round(minority / (total_votes / 2), 3)
