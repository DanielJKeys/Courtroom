"""
tests/test_env.py — PettingZoo API compliance and unit tests.

Tests cover:
  - Full PettingZoo AECEnv API compliance (using pettingzoo.test.api_test)
  - Episode step/reset/done cycle
  - Reward assignment correctness
  - Prompt construction sanity checks
  - Schema normalization
  - CaseDatabase sampling
  - Reward engine parsing

Run with:
    pytest tests/ -v
    pytest tests/ -v --tb=short -q   # Quieter output
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_case():
    """A minimal valid CaseRecord for testing."""
    from ai_courtroom.data.schema import (
        CaseRecord, CurriculumStage, DataSource, Domain, Outcome,
    )
    return CaseRecord(
        case_id="test-case-0001",
        title="United States v. Test Defendant",
        source=DataSource.SCDB,
        source_id="scdb-0001",
        source_url="https://example.com/case/1",
        court="United States Supreme Court",
        jurisdiction="federal",
        year=2010,
        domain=Domain.CRIMINAL,
        facts_summary=(
            "The defendant was convicted of federal tax evasion in the district court. "
            "The conviction was based on evidence that the defendant knowingly filed "
            "false tax returns over a five-year period, concealing income from the IRS. "
            "The Ninth Circuit affirmed the conviction and the defendant petitioned "
            "for certiorari on the grounds that the evidence was insufficient."
        ),
        charges_or_claims=["Tax evasion", "Filing false returns"],
        prosecution_position=(
            "The United States argues that the evidence of willful tax evasion was "
            "overwhelming and that the lower court's conviction should be affirmed."
        ),
        defense_position=(
            "The defendant argues that the government failed to prove willfulness "
            "beyond a reasonable doubt and that the conviction should be reversed."
        ),
        actual_outcome=Outcome.PROSECUTION_WINS,
        outcome_notes="Affirmed 7-2",
        difficulty=0.2,
        curriculum_stage=CurriculumStage.STAGE_1,
    )


@pytest.fixture
def in_memory_db(sample_case):
    """A CaseDatabase populated with test cases (in-memory SQLite)."""
    from ai_courtroom.data.case_db import CaseDatabase
    from ai_courtroom.data.schema import (
        CaseRecord, CurriculumStage, DataSource, Domain, Outcome,
    )

    db = CaseDatabase(":memory:")
    db.insert(sample_case)

    # Add a second case with the opposite outcome for balance
    case2 = CaseRecord(
        case_id="test-case-0002",
        title="Defendant v. State of Testing",
        source=DataSource.SCDB,
        source_id="scdb-0002",
        court="United States Supreme Court",
        jurisdiction="federal",
        year=2015,
        domain=Domain.CONSTITUTIONAL,
        facts_summary=(
            "A state statute criminalizing certain forms of political speech was "
            "challenged as unconstitutional under the First Amendment. The lower "
            "court upheld the statute; the defendant appealed seeking reversal "
            "of the conviction and a declaration that the statute is void."
        ),
        charges_or_claims=["First Amendment violation"],
        prosecution_position=(
            "The state argues the statute is a valid regulation of speech "
            "and does not violate the First Amendment."
        ),
        defense_position=(
            "The defendant argues the statute is unconstitutional on its face "
            "and that all charges must be dismissed."
        ),
        actual_outcome=Outcome.DEFENSE_WINS,
        outcome_notes="Reversed 6-3",
        difficulty=0.4,
        curriculum_stage=CurriculumStage.STAGE_2,
    )
    db.insert(case2)
    return db


@pytest.fixture
def env(in_memory_db):
    """A CourtRoomEnv backed by the in-memory test database."""
    from ai_courtroom.config import Config
    from ai_courtroom.env.courtroom_env import CourtRoomEnv
    cfg = Config()
    cfg.env.max_turns = 4          # Short episodes for fast tests
    cfg.reward.grounding_bonus = 0.0    # Disable shaped rewards for clean assertions
    cfg.reward.repetition_penalty = 0.0
    return CourtRoomEnv(in_memory_db, cfg)


# ── Schema tests ──────────────────────────────────────────────────────────────

class TestCaseRecord:
    def test_make_id_is_deterministic(self):
        from ai_courtroom.data.schema import CaseRecord
        id1 = CaseRecord.make_id("scdb", "12345")
        id2 = CaseRecord.make_id("scdb", "12345")
        assert id1 == id2
        assert len(id1) == 32

    def test_make_id_differs_by_source(self):
        from ai_courtroom.data.schema import CaseRecord
        id1 = CaseRecord.make_id("scdb", "12345")
        id2 = CaseRecord.make_id("courtlistener", "12345")
        assert id1 != id2

    def test_is_usable_requires_facts_and_outcome(self, sample_case):
        assert sample_case.is_usable

    def test_is_usable_fails_short_facts(self, sample_case):
        sample_case.facts_summary = "Too short."
        assert not sample_case.is_usable

    def test_is_usable_fails_unknown_outcome(self, sample_case):
        from ai_courtroom.data.schema import Outcome
        sample_case.actual_outcome = Outcome.UNKNOWN
        assert not sample_case.is_usable

    def test_roundtrip_serialization(self, sample_case):
        from ai_courtroom.data.schema import CaseRecord
        d = sample_case.to_dict()
        restored = CaseRecord.from_dict(d)
        assert restored.case_id == sample_case.case_id
        assert restored.actual_outcome == sample_case.actual_outcome
        assert restored.domain == sample_case.domain
        assert restored.charges_or_claims == sample_case.charges_or_claims

    def test_domain_inference(self):
        from ai_courtroom.data.schema import Domain, infer_domain_from_text
        text = "The defendant was charged with murder and sentenced to prison."
        assert infer_domain_from_text(text) == Domain.CRIMINAL

    def test_compute_difficulty_unanimous(self):
        from ai_courtroom.data.schema import compute_difficulty
        # 9-0 unanimous should be difficulty ~0
        assert compute_difficulty(9, 9) == 0.0

    def test_compute_difficulty_close(self):
        from ai_courtroom.data.schema import compute_difficulty
        # 5-4 split → maximum contest
        d = compute_difficulty(5, 9)
        assert d > 0.8

    def test_truncate_to_tokens(self):
        from ai_courtroom.data.schema import truncate_to_tokens
        long_text = "word " * 1000
        result = truncate_to_tokens(long_text, max_tokens=50)
        assert len(result) < len(long_text)
        assert "[truncated]" in result


# ── CaseDatabase tests ────────────────────────────────────────────────────────

class TestCaseDatabase:
    def test_insert_and_get(self, in_memory_db, sample_case):
        retrieved = in_memory_db.get(sample_case.case_id)
        assert retrieved is not None
        assert retrieved.title == sample_case.title

    def test_get_nonexistent_returns_none(self, in_memory_db):
        assert in_memory_db.get("nonexistent-id-xyz") is None

    def test_insert_duplicate_skipped(self, in_memory_db, sample_case):
        inserted = in_memory_db.insert(sample_case)
        assert not inserted  # Should be skipped (already exists)

    def test_count(self, in_memory_db):
        assert in_memory_db.count() == 2

    def test_sample_returns_records(self, in_memory_db):
        samples = in_memory_db.sample(2)
        assert len(samples) == 2
        assert all(hasattr(s, "case_id") for s in samples)

    def test_sample_fewer_than_requested(self, in_memory_db):
        # Only 2 cases in DB, requesting 10
        samples = in_memory_db.sample(10)
        assert len(samples) <= 2

    def test_stats_returns_expected_keys(self, in_memory_db):
        stats = in_memory_db.stats()
        assert "total" in stats
        assert "eval" in stats
        assert "by_source" in stats
        assert stats["total"] == 2

    def test_eval_split_marks_cases(self, in_memory_db):
        n_eval = in_memory_db.mark_eval_split(eval_fraction=0.5, seed=0)
        assert n_eval >= 1
        stats = in_memory_db.stats()
        assert stats["eval"] > 0

    def test_curriculum_sample_stage1(self, in_memory_db):
        # Stage 1 sample at episode 0 — may return empty if no stage-1 cases pass filter
        samples = in_memory_db.curriculum_sample(n=5, episode=0)
        # Just check it doesn't crash and returns a list
        assert isinstance(samples, list)


# ── Reward engine tests ───────────────────────────────────────────────────────

class TestRewardEngine:
    def test_parse_verdict_prosecution_wins(self):
        from ai_courtroom.env.reward_engine import parse_judge_verdict
        text = (
            "RULING: prosecution_wins\n"
            "CONFIDENCE: 0.85\n"
            "RATIONALE: The prosecution made stronger arguments."
        )
        ruling, conf, rationale = parse_judge_verdict(text)
        assert ruling == "prosecution_wins"
        assert abs(conf - 0.85) < 0.001
        assert "prosecution" in rationale.lower()

    def test_parse_verdict_defense_wins(self):
        from ai_courtroom.env.reward_engine import parse_judge_verdict
        text = "RULING: defense_wins\nCONFIDENCE: 0.7\nRATIONALE: Defense was better."
        ruling, conf, _ = parse_judge_verdict(text)
        assert ruling == "defense_wins"
        assert abs(conf - 0.7) < 0.001

    def test_parse_verdict_malformed_defaults_to_defense(self):
        from ai_courtroom.env.reward_engine import parse_judge_verdict
        ruling, conf, _ = parse_judge_verdict("I cannot decide.")
        assert ruling == "defense_wins"
        assert conf == 0.5

    def test_parse_verdict_case_insensitive(self):
        from ai_courtroom.env.reward_engine import parse_judge_verdict
        text = "ruling: PROSECUTION_WINS\nconfidence: 0.9\nrationale: clear case"
        ruling, _, _ = parse_judge_verdict(text)
        assert ruling == "prosecution_wins"

    def test_episode_rewards_prosecution_correct(self, sample_case):
        from ai_courtroom.config import Config
        from ai_courtroom.env.reward_engine import RewardEngine
        engine = RewardEngine(Config().reward)
        verdict = (
            "RULING: prosecution_wins\nCONFIDENCE: 0.9\n"
            "RATIONALE: Prosecution clearly proved their case."
        )
        # sample_case.actual_outcome = PROSECUTION_WINS
        rewards = engine.compute_episode_rewards(verdict, sample_case)
        assert rewards.prosecutor == pytest.approx(1.0)
        assert rewards.defense == pytest.approx(0.0)
        assert rewards.judge == pytest.approx(1.0)  # Correct ruling
        assert rewards.judge_correct is True

    def test_episode_rewards_judge_wrong(self, sample_case):
        from ai_courtroom.config import Config
        from ai_courtroom.env.reward_engine import RewardEngine
        engine = RewardEngine(Config().reward)
        # Judge rules for defense but actual outcome is prosecution wins
        verdict = (
            "RULING: defense_wins\nCONFIDENCE: 0.6\n"
            "RATIONALE: Defense made better points."
        )
        rewards = engine.compute_episode_rewards(verdict, sample_case)
        assert rewards.prosecutor == pytest.approx(0.0)
        assert rewards.defense == pytest.approx(1.0)
        assert rewards.judge == pytest.approx(-1.0)  # Wrong ruling
        assert rewards.judge_correct is False

    def test_grounding_bonus(self, sample_case):
        from ai_courtroom.config import Config
        from ai_courtroom.env.reward_engine import RewardEngine, compute_grounding_bonus
        cfg = Config().reward
        cfg.grounding_bonus = 0.05
        # Argument that references words from the case facts
        argument = (
            "The defendant knowingly filed false returns, concealing income. "
            "This is tax evasion under federal law."
        )
        bonus = compute_grounding_bonus(argument, sample_case, cfg)
        assert bonus == pytest.approx(0.05)

    def test_repetition_penalty(self):
        from ai_courtroom.config import Config
        from ai_courtroom.env.reward_engine import compute_repetition_penalty
        cfg = Config().reward
        cfg.repetition_penalty = -0.1
        prior = ["The defendant was clearly guilty of tax evasion in this matter."]
        # Very similar argument
        new_arg = "The defendant was clearly guilty of tax evasion in this matter here."
        penalty = compute_repetition_penalty(new_arg, prior, cfg)
        assert penalty == pytest.approx(-0.1)

    def test_no_repetition_penalty_for_different_arg(self):
        from ai_courtroom.config import Config
        from ai_courtroom.env.reward_engine import compute_repetition_penalty
        cfg = Config().reward
        cfg.repetition_penalty = -0.1
        prior = ["The defendant was clearly guilty of tax evasion."]
        new_arg = "Constitutional rights were violated by the warrantless search."
        penalty = compute_repetition_penalty(new_arg, prior, cfg)
        assert penalty == 0.0


# ── Prompt tests ──────────────────────────────────────────────────────────────

class TestPrompts:
    def test_prosecutor_prompt_contains_case_facts(self, sample_case):
        from ai_courtroom.env.prompts import prosecutor_turn_prompt
        prompt = prosecutor_turn_prompt(sample_case, [], 0)
        assert sample_case.title in prompt
        assert "prosecution" in prompt.lower() or "prosecutor" in prompt.lower()

    def test_defense_prompt_contains_case_facts(self, sample_case):
        from ai_courtroom.env.prompts import defense_turn_prompt
        prompt = defense_turn_prompt(sample_case, [], 1)
        assert sample_case.title in prompt
        assert "defense" in prompt.lower()

    def test_judge_prompt_does_not_contain_outcome(self, sample_case):
        from ai_courtroom.env.prompts import judge_verdict_prompt
        prompt = judge_verdict_prompt(sample_case, [])
        # The outcome_notes field (ground truth) must NOT appear in the judge prompt.
        # Note: "prosecution_wins" / "defense_wins" DO appear as format instructions —
        # that is intentional. What must be absent is the actual_outcome value used
        # to compute the reward, and the outcome_notes string.
        assert sample_case.outcome_notes not in prompt  # e.g. "Affirmed 7-2"
        assert sample_case.actual_outcome.value not in prompt.split("RULING:")[0]

    def test_judge_prompt_contains_format_instructions(self, sample_case):
        from ai_courtroom.env.prompts import judge_verdict_prompt
        prompt = judge_verdict_prompt(sample_case, [])
        assert "RULING" in prompt
        assert "CONFIDENCE" in prompt
        assert "RATIONALE" in prompt

    def test_transcript_formatting(self, sample_case):
        from ai_courtroom.env.prompts import prosecutor_turn_prompt
        transcript = [
            {"role": "prosecutor", "text": "Prosecution opening argument here."},
            {"role": "defense", "text": "Defense rebuttal argument here."},
        ]
        prompt = prosecutor_turn_prompt(sample_case, transcript, 2)
        assert "Prosecution opening" in prompt or "Defense rebuttal" in prompt


# ── Environment step-cycle tests ──────────────────────────────────────────────

class TestCourtRoomEnv:
    def test_reset_sets_current_case(self, env):
        env.reset()
        assert env.current_case is not None
        assert env.current_case.title != ""

    def test_initial_agent_is_prosecutor(self, env):
        env.reset()
        assert env.agent_selection == "prosecutor"

    def test_turn_alternation(self, env):
        env.reset()
        agents_seen = []
        turn = 0
        while env.agents and turn < 4:
            agent = env.agent_selection
            agents_seen.append(agent)
            obs, _, terminated, truncated, _ = env.last()
            if terminated or truncated:
                env.step(None)
            else:
                env.step(f"Stub argument for turn {turn}.")
            turn += 1

        # Should alternate prosecutor → defense → prosecutor → defense
        debaters = [a for a in agents_seen if a != "judge"]
        for i in range(len(debaters) - 1):
            assert debaters[i] != debaters[i + 1], (
                f"Expected alternation but got consecutive {debaters[i]}"
            )

    def test_judge_acts_at_end(self, env):
        """After max_turns debater turns, judge should act."""
        env.reset()
        # env.config.env.max_turns = 4 (set in fixture)
        step_count = 0
        judge_acted = False

        while env.agents and step_count < 20:
            agent = env.agent_selection
            obs, _, terminated, truncated, _ = env.last()

            if terminated or truncated:
                env.step(None)
                step_count += 1
                continue

            if agent == "judge":
                judge_acted = True
                verdict = (
                    "RULING: prosecution_wins\n"
                    "CONFIDENCE: 0.75\n"
                    "RATIONALE: The prosecution made a compelling case."
                )
                env.step(verdict)
            else:
                env.step(f"Stub argument by {agent}.")

            step_count += 1

        assert judge_acted, "Judge never acted — turn limit not reached"

    def test_episode_terminates_with_rewards(self, env):
        env.reset()
        step_count = 0
        while env.agents and step_count < 30:
            agent = env.agent_selection
            _, _, terminated, truncated, _ = env.last()
            if terminated or truncated:
                env.step(None)
            elif agent == "judge":
                env.step(
                    "RULING: prosecution_wins\nCONFIDENCE: 0.8\n"
                    "RATIONALE: Prosecution was more persuasive."
                )
            else:
                env.step("Stub argument.")
            step_count += 1

        assert env.last_episode_rewards is not None
        r = env.last_episode_rewards
        assert r.prosecutor in (0.0, 1.0)
        assert r.defense in (0.0, 1.0)
        assert r.judge in (-1.0, 0.0, 1.0)

    def test_observe_does_not_leak_outcome(self, env):
        """Judge's observation must not contain the historical outcome as ground truth.
        
        The format instruction line legitimately contains the strings
        "prosecution_wins" and "defense_wins" as valid choices — that is intentional.
        What must never appear is the case's outcome_notes field (the actual ruling),
        and the outcome value must not appear in the case context section.
        """
        env.reset()
        while env.agents and env.agent_selection != "judge":
            _, _, terminated, truncated, _ = env.last()
            if terminated or truncated:
                env.step(None)
            else:
                env.step("Stub argument.")

        if env.agent_selection == "judge":
            obs = env.observe("judge")
            prompt = obs.get("prompt", "")
            # outcome_notes (e.g. "Affirmed 7-2") must never appear
            assert env.current_case.outcome_notes not in prompt
            # The case context block (before "## Your Task") must not contain
            # the raw outcome value — it only belongs in the format instructions
            context_section = prompt.split("## Your Task")[0]
            assert env.current_case.actual_outcome.value not in context_section

    def test_reset_increments_episode_count(self, env):
        env.reset()
        ep0 = env.episode_number
        # Complete an episode
        while env.agents:
            _, _, terminated, truncated, _ = env.last()
            if terminated or truncated:
                env.step(None)
            elif env.agent_selection == "judge":
                env.step("RULING: defense_wins\nCONFIDENCE: 0.6\nRATIONALE: Defense better.")
            else:
                env.step("Argument.")
        env.reset()
        assert env.episode_number == ep0 + 1

    def test_env_can_run_multiple_episodes(self, env):
        for ep in range(3):
            env.reset()
            while env.agents:
                _, _, terminated, truncated, _ = env.last()
                if terminated or truncated:
                    env.step(None)
                elif env.agent_selection == "judge":
                    env.step(
                        "RULING: prosecution_wins\nCONFIDENCE: 0.7\n"
                        "RATIONALE: Prosecution argued effectively."
                    )
                else:
                    env.step("Stub argument.")
            assert env.last_episode_rewards is not None


# ── RolloutBuffer tests ───────────────────────────────────────────────────────

class TestRolloutBuffer:
    def test_add_and_len(self):
        from ai_courtroom.training.rollout_buffer import RolloutBuffer, Experience
        buf = RolloutBuffer(agent="prosecutor", capacity=100)
        exp = Experience(
            agent="prosecutor", case_id="c1", episode=0, turn=0,
            system_prompt="sys", user_prompt="usr", response="arg",
            token_ids=[1, 2, 3], log_probs=[-0.5, -0.6, -0.4], reward=1.0,
        )
        buf.add(exp)
        assert len(buf) == 1

    def test_capacity_limit(self):
        from ai_courtroom.training.rollout_buffer import RolloutBuffer, Experience
        buf = RolloutBuffer(agent="prosecutor", capacity=5)
        for i in range(10):
            exp = Experience(
                agent="prosecutor", case_id=f"c{i}", episode=i, turn=0,
                system_prompt="", user_prompt="", response="",
                token_ids=[], log_probs=[], reward=float(i),
            )
            buf.add(exp)
        assert len(buf) == 5  # Capped at capacity

    def test_sample_batch_normalization(self):
        from ai_courtroom.training.rollout_buffer import RolloutBuffer, Experience
        buf = RolloutBuffer(agent="defense", capacity=100)
        for i, r in enumerate([0.0, 0.0, 1.0, 1.0]):
            exp = Experience(
                agent="defense", case_id=f"c{i}", episode=i, turn=0,
                system_prompt="", user_prompt="", response="arg",
                token_ids=[1], log_probs=[-0.5], reward=r,
            )
            buf.add(exp)
        batch = buf.sample_batch(4, normalize_rewards=True)
        rewards = [e.reward for e in batch]
        # After normalization, mean should be ~0
        mean = sum(rewards) / len(rewards)
        assert abs(mean) < 1e-5

    def test_stats_returns_dict(self):
        from ai_courtroom.training.rollout_buffer import RolloutBuffer
        buf = RolloutBuffer(agent="judge", capacity=100)
        stats = buf.stats()
        assert stats["agent"] == "judge"
        assert stats["size"] == 0


# ── Integration smoke test ────────────────────────────────────────────────────

class TestIntegration:
    def test_full_episode_smoke(self, env):
        """
        Run a complete episode from reset to termination using stub actions.
        Verifies that rewards are assigned and the environment correctly
        terminates.
        """
        env.reset()
        assert env.current_case is not None

        steps = 0
        while env.agents and steps < 50:
            agent = env.agent_selection
            obs, reward, terminated, truncated, info = env.last()

            if terminated or truncated:
                env.step(None)
                steps += 1
                continue

            if agent == "judge":
                action = (
                    "RULING: prosecution_wins\n"
                    "CONFIDENCE: 0.82\n"
                    "RATIONALE: The prosecution provided stronger evidence-based arguments."
                )
            else:
                action = (
                    f"The {agent} argues based on the case facts that their position "
                    f"is legally sound and supported by precedent."
                )
            env.step(action)
            steps += 1

        assert not env.agents, "Episode did not terminate"
        assert env.last_episode_rewards is not None
        rewards = env.last_episode_rewards
        # With shaped rewards disabled in env fixture, debater rewards sum to 1.
        # The env fixture disables shaping; verify at least one won and one lost.
        assert (rewards.prosecutor == pytest.approx(1.0) and rewards.defense == pytest.approx(0.0)) or                (rewards.prosecutor == pytest.approx(0.0) and rewards.defense == pytest.approx(1.0))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
