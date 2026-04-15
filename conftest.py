"""
conftest.py — Shared pytest fixtures and configuration.

Placed at the project root so fixtures are available across all test files.
Also registers custom markers to categorize tests by speed/dependency.
"""

import sys
from pathlib import Path

import pytest

# Ensure the project root is on the path regardless of how pytest is invoked
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ---------------------------------------------------------------------------
# Markers
# ---------------------------------------------------------------------------

def pytest_configure(config):
    """Register custom test markers."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (require model loading or large data)"
    )
    config.addinivalue_line(
        "markers", "gpu: marks tests that require a CUDA-capable GPU"
    )
    config.addinivalue_line(
        "markers", "integration: marks end-to-end integration tests"
    )
    config.addinivalue_line(
        "markers", "data: marks tests that require external data sources"
    )


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def project_root() -> Path:
    """Absolute path to the project root directory."""
    return Path(__file__).parent


@pytest.fixture(scope="session")
def default_config():
    """Default Config instance shared across all tests in the session."""
    from ai_courtroom.config import Config
    cfg = Config()
    # Speed up everything for tests
    cfg.env.max_turns = 4
    cfg.train.batch_size = 2
    cfg.train.max_episodes = 10
    cfg.train.stage1_episodes = 2
    cfg.train.stage2_episodes = 4
    cfg.reward.grounding_bonus = 0.0
    cfg.reward.repetition_penalty = 0.0
    cfg.wandb_project = None   # Never run W&B in tests
    return cfg


@pytest.fixture
def tmp_db(tmp_path, default_config):
    """
    An in-memory CaseDatabase with 10 balanced test cases.
    Used by env and trainer tests that need a realistic case mix.
    """
    from ai_courtroom.data.case_db import CaseDatabase
    from ai_courtroom.data.schema import (
        CaseRecord, CurriculumStage, DataSource, Domain, Outcome,
    )

    db = CaseDatabase(":memory:")

    domains = [Domain.CRIMINAL, Domain.CONSTITUTIONAL, Domain.TORT,
               Domain.CONTRACT, Domain.LABOR]
    outcomes = [Outcome.PROSECUTION_WINS, Outcome.DEFENSE_WINS]
    stages   = [CurriculumStage.STAGE_1, CurriculumStage.STAGE_2, CurriculumStage.STAGE_3]

    for i in range(10):
        record = CaseRecord(
            case_id=f"test-case-{i:04d}",
            title=f"Test Party A v. Test Party B No. {i}",
            source=DataSource.SCDB,
            source_id=f"scdb-test-{i:04d}",
            court="United States Supreme Court",
            jurisdiction="federal",
            year=1990 + i,
            domain=domains[i % len(domains)],
            facts_summary=(
                f"In case {i}, the petitioner challenged the lower court ruling "
                f"on grounds of procedural error and insufficient evidence. "
                f"The respondent argued the judgment was well-founded and supported "
                f"by the record. Both parties presented extensive briefing to this Court."
            ),
            charges_or_claims=[f"Legal claim {i}"],
            prosecution_position=f"Prosecution position for case {i}.",
            defense_position=f"Defense position for case {i}.",
            actual_outcome=outcomes[i % 2],
            outcome_notes=f"{'Affirmed' if i % 2 == 0 else 'Reversed'} {5 + i % 4}-{4 - i % 4}",
            difficulty=round(0.1 * (i % 10), 2),
            curriculum_stage=stages[i % 3],
        )
        db.insert(record)

    db.mark_eval_split(eval_fraction=0.2, seed=42)
    return db


@pytest.fixture
def minimal_env(tmp_db, default_config):
    """A CourtRoomEnv with minimal config — 4-turn episodes, no shaped rewards."""
    from ai_courtroom.env.courtroom_env import CourtRoomEnv
    return CourtRoomEnv(tmp_db, default_config)


@pytest.fixture
def run_full_episode(minimal_env):
    """
    Helper that runs a complete episode using stub responses.

    Returns a callable:
        rewards = run_full_episode()   ->  EpisodeRewards
    """
    def _run():
        minimal_env.reset()
        while minimal_env.agents:
            agent = minimal_env.agent_selection
            _, _, terminated, truncated, _ = minimal_env.last()
            if terminated or truncated:
                minimal_env.step(None)
                continue
            if agent == "judge":
                minimal_env.step(
                    "RULING: prosecution_wins\nCONFIDENCE: 0.75\n"
                    "RATIONALE: The prosecution presented the more persuasive case."
                )
            else:
                minimal_env.step(f"Stub {agent} argument for this turn.")
        return minimal_env.last_episode_rewards
    return _run
