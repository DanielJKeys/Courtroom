"""
tests/conftest.py — Shared pytest configuration and fixtures.

Registers custom markers and provides fixtures shared across all test modules.
"""

from __future__ import annotations

import pytest


# ── Custom markers ────────────────────────────────────────────────────────────
# Register in pytest.ini or pyproject.toml too, but also define here for
# IDE discovery.

def pytest_configure(config):
    config.addinivalue_line(
        "markers", "gpu: test requires a CUDA-capable GPU (skip in CI)"
    )
    config.addinivalue_line(
        "markers", "slow: test takes >5 seconds (skip with -m 'not slow')"
    )
    config.addinivalue_line(
        "markers", "integration: end-to-end integration test"
    )
    config.addinivalue_line(
        "markers", "network: test makes live network requests"
    )


# ── Skip helpers ─────────────────────────────────────────────────────────────

def pytest_collection_modifyitems(config, items):
    """Auto-skip GPU and network tests unless explicitly requested."""
    import os

    skip_gpu = pytest.mark.skip(reason="GPU not available — run with a CUDA device")
    skip_network = pytest.mark.skip(reason="Network tests disabled — set RUN_NETWORK_TESTS=1")

    for item in items:
        if "gpu" in item.keywords:
            try:
                import torch
                if not torch.cuda.is_available():
                    item.add_marker(skip_gpu)
            except ImportError:
                item.add_marker(skip_gpu)

        if "network" in item.keywords:
            if not os.environ.get("RUN_NETWORK_TESTS"):
                item.add_marker(skip_network)


# ── Shared fixtures ───────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def base_config():
    """Session-scoped Config with fast settings for tests (no GPU needed)."""
    from ai_courtroom.config import Config
    cfg = Config()
    cfg.env.max_turns = 4
    cfg.reward.grounding_bonus = 0.0
    cfg.reward.repetition_penalty = 0.0
    cfg.train.batch_size = 2
    cfg.train.max_episodes = 10
    cfg.wandb_project = None   # Never log to W&B in tests
    cfg.model.load_in_4bit = False
    return cfg


@pytest.fixture
def minimal_case():
    """A minimal valid CaseRecord with realistic content."""
    from ai_courtroom.data.schema import (
        CaseRecord, CurriculumStage, DataSource, Domain, Outcome,
    )
    return CaseRecord(
        case_id=CaseRecord.make_id("scdb", "test-001"),
        title="United States v. Jones",
        source=DataSource.SCDB,
        source_id="test-001",
        court="United States Supreme Court",
        jurisdiction="federal",
        year=2012,
        domain=Domain.CONSTITUTIONAL,
        facts_summary=(
            "Police officers attached a GPS device to Jones's vehicle without a valid "
            "warrant and monitored his movements for 28 days. The Government used "
            "evidence from the GPS surveillance to convict Jones of drug conspiracy. "
            "The D.C. Circuit reversed the conviction, holding the warrantless "
            "attachment of the GPS device violated the Fourth Amendment."
        ),
        charges_or_claims=["Fourth Amendment violation", "Drug conspiracy"],
        prosecution_position=(
            "The Government argues that attaching a GPS device to a vehicle parked "
            "in a public place does not constitute a Fourth Amendment search, and "
            "that no warrant was required for the 28-day surveillance."
        ),
        defense_position=(
            "Jones argues that the warrantless attachment of the GPS device and "
            "subsequent long-term monitoring constituted an unreasonable search "
            "under the Fourth Amendment, requiring suppression of all evidence."
        ),
        actual_outcome=Outcome.DEFENSE_WINS,
        outcome_notes="Affirmed (in favor of Jones) 9-0",
        difficulty=0.0,
        curriculum_stage=CurriculumStage.STAGE_1,
    )


@pytest.fixture
def populated_db(tmp_path, minimal_case):
    """
    A file-backed CaseDatabase with a mix of cases covering all stages,
    domains, and outcomes. Used by tests that need realistic sampling.
    """
    from ai_courtroom.data.case_db import CaseDatabase
    from ai_courtroom.data.schema import (
        CaseRecord, CurriculumStage, DataSource, Domain, Outcome,
    )

    db = CaseDatabase(tmp_path / "test_cases.db")
    db.insert(minimal_case)

    cases = [
        # Stage 1 — clear prosecution win
        CaseRecord(
            case_id=CaseRecord.make_id("scdb", "test-002"),
            title="United States v. Smith",
            source=DataSource.SCDB, source_id="test-002",
            court="US Supreme Court", jurisdiction="federal", year=2005,
            domain=Domain.CRIMINAL,
            facts_summary=(
                "Defendant was convicted of federal bank robbery after a jury trial. "
                "The FBI recovered the stolen cash, a weapon, and surveillance footage "
                "showing the defendant inside the bank during the robbery. The defendant "
                "admitted to being present but claimed he was coerced. "
                "The Eleventh Circuit affirmed the conviction."
            ),
            charges_or_claims=["Bank robbery", "Use of firearm"],
            prosecution_position="The evidence of guilt is overwhelming and conviction should stand.",
            defense_position="Defendant acted under duress and his conviction should be reversed.",
            actual_outcome=Outcome.PROSECUTION_WINS,
            outcome_notes="Affirmed 8-1",
            difficulty=0.1, curriculum_stage=CurriculumStage.STAGE_1,
        ),
        # Stage 2 — contested civil rights case
        CaseRecord(
            case_id=CaseRecord.make_id("cap", "test-003"),
            title="Brown v. City of Springfield",
            source=DataSource.CAP, source_id="test-003",
            court="7th Circuit Court of Appeals", jurisdiction="federal", year=2018,
            domain=Domain.CIVIL,
            facts_summary=(
                "Plaintiff Brown was terminated from a city government position after "
                "filing an internal ethics complaint. Brown sued alleging retaliatory "
                "discharge under 42 U.S.C. § 1983. The district court granted summary "
                "judgment for the City, finding insufficient evidence of causal connection "
                "between the complaint and the termination."
            ),
            charges_or_claims=["Retaliatory discharge", "42 U.S.C. § 1983"],
            prosecution_position="The timing of termination clearly demonstrates retaliation for protected activity.",
            defense_position="The city had independent, legitimate grounds to terminate Brown unrelated to the complaint.",
            actual_outcome=Outcome.DEFENSE_WINS,
            outcome_notes="Affirmed",
            difficulty=0.5, curriculum_stage=CurriculumStage.STAGE_2,
        ),
        # Stage 2 — contested contract case
        CaseRecord(
            case_id=CaseRecord.make_id("courtlistener", "test-004"),
            title="Acme Corp v. Widget LLC",
            source=DataSource.COURTLISTENER, source_id="test-004",
            court="2nd Circuit Court of Appeals", jurisdiction="federal", year=2019,
            domain=Domain.CONTRACT,
            facts_summary=(
                "Acme Corp entered a five-year exclusive supply agreement with Widget LLC. "
                "Widget terminated the contract in year three, citing a material breach by "
                "Acme in failing to meet minimum order quantities. Acme disputes the breach "
                "allegation and claims Widget terminated to accept a more lucrative deal "
                "with a third party. The district court found for Widget after a bench trial."
            ),
            charges_or_claims=["Breach of contract", "Wrongful termination"],
            prosecution_position="Widget had clear contractual right to terminate given Acme's failure to meet minimums.",
            defense_position="Acme's shortfall was within allowable variance; Widget's real motive was opportunistic.",
            actual_outcome=Outcome.PROSECUTION_WINS,
            outcome_notes="Affirmed",
            difficulty=0.45, curriculum_stage=CurriculumStage.STAGE_2,
        ),
        # Stage 3 — hard, split decision
        CaseRecord(
            case_id=CaseRecord.make_id("scdb", "test-005"),
            title="State v. Rodriguez",
            source=DataSource.SCDB, source_id="test-005",
            court="US Supreme Court", jurisdiction="federal", year=2022,
            domain=Domain.CRIMINAL,
            facts_summary=(
                "Rodriguez was sentenced to life without parole for a crime committed "
                "at age 17. The sentencing court applied a mandatory scheme without "
                "individualized consideration of youth-related mitigating factors. "
                "Rodriguez argues the sentence violates the Eighth Amendment under "
                "Miller v. Alabama. The state argues Miller applies only to homicide "
                "offenses and does not govern this non-homicide case."
            ),
            charges_or_claims=["Eighth Amendment — juvenile sentencing"],
            prosecution_position="Miller's categorical rule is limited to homicide; this sentence is constitutional.",
            defense_position="Miller's rationale applies broadly to all mandatory LWOP sentences for juveniles.",
            actual_outcome=Outcome.DEFENSE_WINS,
            outcome_notes="Reversed 5-4",
            difficulty=0.9, curriculum_stage=CurriculumStage.STAGE_3,
        ),
    ]

    for c in cases:
        db.insert(c)

    db.mark_eval_split(eval_fraction=0.3, seed=42)
    return db


@pytest.fixture
def fast_env(populated_db, base_config):
    """A CourtRoomEnv using the populated_db and fast base_config."""
    from ai_courtroom.env.courtroom_env import CourtRoomEnv
    return CourtRoomEnv(populated_db, base_config)
