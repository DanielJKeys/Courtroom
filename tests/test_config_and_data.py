"""
tests/test_config_and_data.py — Tests for Config, data pipeline, league play,
rollout buffer persistence, and data source normalizers.

These tests cover the areas not exercised by test_env.py:
  - Config.from_yaml with nested and top-level overrides
  - CaseDatabase.count() with all filter combinations
  - LeagueManager checkpoint lifecycle
  - RolloutBuffer.save() / load() round-trip
  - Data source normalizers (SCDB, CourtListener, CAP, Oyez)
  - Pipeline.run_pipeline with mock sources
"""

from __future__ import annotations

import csv
import io
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


# ── Config tests ──────────────────────────────────────────────────────────────

class TestConfigFromYaml:
    def _write_yaml(self, content: str, tmp_path: Path) -> Path:
        p = tmp_path / "test_config.yaml"
        p.write_text(content)
        return p

    def test_nested_model_override(self, tmp_path):
        from ai_courtroom.config import Config
        p = self._write_yaml("model:\n  lora_rank: 8\n  temperature: 0.7\n", tmp_path)
        cfg = Config.from_yaml(p)
        assert cfg.model.lora_rank == 8
        assert abs(cfg.model.temperature - 0.7) < 1e-6
        # Unchanged fields keep defaults
        assert cfg.model.lora_alpha == 32

    def test_nested_train_override(self, tmp_path):
        from ai_courtroom.config import Config
        p = self._write_yaml(
            "train:\n  max_episodes: 999\n  batch_size: 4\n  save_interval: 100\n",
            tmp_path,
        )
        cfg = Config.from_yaml(p)
        assert cfg.train.max_episodes == 999
        assert cfg.train.batch_size == 4
        assert cfg.train.save_interval == 100

    def test_top_level_scalar_wandb_project(self, tmp_path):
        from ai_courtroom.config import Config
        p = self._write_yaml("wandb_project: my-project\n", tmp_path)
        cfg = Config.from_yaml(p)
        assert cfg.wandb_project == "my-project"

    def test_top_level_scalar_null_wandb(self, tmp_path):
        from ai_courtroom.config import Config
        p = self._write_yaml("wandb_project: null\n", tmp_path)
        cfg = Config.from_yaml(p)
        assert cfg.wandb_project is None

    def test_top_level_scalar_log_level(self, tmp_path):
        from ai_courtroom.config import Config
        p = self._write_yaml("log_level: DEBUG\n", tmp_path)
        cfg = Config.from_yaml(p)
        assert cfg.log_level == "DEBUG"

    def test_top_level_eval_interval(self, tmp_path):
        from ai_courtroom.config import Config
        p = self._write_yaml("eval_interval: 250\n", tmp_path)
        cfg = Config.from_yaml(p)
        assert cfg.eval_interval == 250

    def test_mixed_nested_and_scalar(self, tmp_path):
        from ai_courtroom.config import Config
        yaml = (
            "model:\n  lora_rank: 4\n"
            "train:\n  max_episodes: 500\n  save_interval: 50\n"
            "wandb_project: null\n"
            "log_level: WARNING\n"
        )
        p = self._write_yaml(yaml, tmp_path)
        cfg = Config.from_yaml(p)
        assert cfg.model.lora_rank == 4
        assert cfg.train.max_episodes == 500
        assert cfg.train.save_interval == 50
        assert cfg.wandb_project is None
        assert cfg.log_level == "WARNING"

    def test_unknown_keys_ignored(self, tmp_path):
        from ai_courtroom.config import Config
        p = self._write_yaml("nonexistent_key: 999\nmodel:\n  bogus_field: abc\n", tmp_path)
        cfg = Config.from_yaml(p)  # Should not raise
        assert cfg.model.lora_rank == 16  # Default unchanged

    def test_empty_yaml_returns_defaults(self, tmp_path):
        from ai_courtroom.config import Config
        p = self._write_yaml("", tmp_path)
        cfg = Config.from_yaml(p)
        assert cfg.train.max_episodes == 50_000  # Default

    def test_full_config_yaml_roundtrip(self, tmp_path):
        """The bundled config.yaml parses without errors."""
        from ai_courtroom.config import Config
        yaml_path = Path(__file__).parent.parent / "config.yaml"
        if yaml_path.exists():
            cfg = Config.from_yaml(yaml_path)
            assert cfg.model.base_model_id  # Non-empty
            assert cfg.train.max_episodes > 0


# ── CaseDatabase.count() tests ────────────────────────────────────────────────

class TestCaseDatabaseCount:
    @pytest.fixture
    def db_with_mix(self):
        from ai_courtroom.data.case_db import CaseDatabase
        from ai_courtroom.data.schema import (
            CaseRecord, CurriculumStage, DataSource, Domain, Outcome,
        )
        db = CaseDatabase(":memory:")
        for i in range(12):
            r = CaseRecord(
                case_id=f"count-{i:04d}",
                title=f"Count Case {i}",
                source=DataSource.SCDB,
                source_id=f"c{i}",
                court="SCOTUS",
                jurisdiction="federal",
                year=1990 + i,
                domain=Domain.CRIMINAL,
                facts_summary="The petitioner challenges the lower court ruling on constitutional grounds. The evidence was obtained through procedures the defendant argues violated the Fourth and Fifth Amendments of the Constitution.",
                charges_or_claims=["claim"],
                prosecution_position="Prosecution position.",
                defense_position="Defense position.",
                actual_outcome=Outcome.PROSECUTION_WINS if i % 2 == 0 else Outcome.DEFENSE_WINS,
                outcome_notes="Affirmed",
                difficulty=0.3,
                curriculum_stage=(
                    CurriculumStage.STAGE_1 if i < 4
                    else CurriculumStage.STAGE_2 if i < 8
                    else CurriculumStage.STAGE_3
                ),
            )
            db.insert(r)
        db.mark_eval_split(eval_fraction=0.25, seed=99)
        return db

    def test_count_all(self, db_with_mix):
        assert db_with_mix.count() == 12

    def test_count_train_only(self, db_with_mix):
        train = db_with_mix.count(is_eval=False)
        eval_ = db_with_mix.count(is_eval=True)
        assert train + eval_ == 12

    def test_count_eval_only(self, db_with_mix):
        n_eval = db_with_mix.count(is_eval=True)
        assert n_eval >= 1  # At least one eval case

    def test_count_by_stage(self, db_with_mix):
        from ai_courtroom.data.schema import CurriculumStage
        s1 = db_with_mix.count(stage=CurriculumStage.STAGE_1)
        s2 = db_with_mix.count(stage=CurriculumStage.STAGE_2)
        s3 = db_with_mix.count(stage=CurriculumStage.STAGE_3)
        assert s1 == 4
        assert s2 == 4
        assert s3 == 4

    def test_count_stage_and_eval(self, db_with_mix):
        from ai_courtroom.data.schema import CurriculumStage
        # Stage 1 train cases
        s1_train = db_with_mix.count(stage=CurriculumStage.STAGE_1, is_eval=False)
        s1_eval = db_with_mix.count(stage=CurriculumStage.STAGE_1, is_eval=True)
        assert s1_train + s1_eval == 4  # Total stage 1 is always 4


# ── LeagueManager tests ───────────────────────────────────────────────────────

class TestLeagueManager:
    @pytest.fixture
    def league(self, tmp_path):
        from ai_courtroom.config import Config
        from ai_courtroom.training.league import LeagueManager
        cfg = Config()
        cfg.train.league_pool_size = 3
        cfg.train.league_mix_ratio = 0.5
        return LeagueManager(cfg, league_dir=tmp_path / "league")

    def test_initial_state_empty(self, league):
        assert league.total_entries == 0
        assert league.pool_sizes() == {"prosecutor": 0, "defense": 0, "judge": 0}

    def test_should_use_historical_false_when_empty(self, league):
        # No entries → always False regardless of mix_ratio
        for _ in range(20):
            assert league.should_use_historical() is False

    def test_add_checkpoint_creates_entries(self, league, tmp_path):
        # Create fake adapter dirs
        ckpt_dir = tmp_path / "ep_1000"
        for agent in ["prosecutor", "defense", "judge"]:
            (ckpt_dir / agent).mkdir(parents=True)
            (ckpt_dir / agent / "adapter_config.json").write_text('{"r": 16}')

        league.add_checkpoint(
            episode=1000,
            checkpoint_dir=ckpt_dir,
            metrics={"judge_accuracy": 0.62, "prosecutor_win_rate": 0.55},
        )
        assert league.total_entries == 3
        sizes = league.pool_sizes()
        assert sizes["prosecutor"] == 1
        assert sizes["defense"] == 1
        assert sizes["judge"] == 1

    def test_sample_opponent_returns_path(self, league, tmp_path):
        ckpt_dir = tmp_path / "ep_1000"
        for agent in ["prosecutor", "defense", "judge"]:
            (ckpt_dir / agent).mkdir(parents=True)
            (ckpt_dir / agent / "adapter_config.json").write_text('{"r": 16}')
        league.add_checkpoint(1000, ckpt_dir, {})

        path = league.sample_opponent("prosecutor")
        assert path is not None
        assert path.exists()

    def test_sample_opponent_none_when_empty(self, league):
        assert league.sample_opponent("prosecutor") is None

    def test_pool_eviction_respects_max_size(self, league, tmp_path):
        # Add 5 checkpoints to a pool with size=3 — oldest should be evicted
        for ep in range(1, 6):
            ckpt_dir = tmp_path / f"ep_{ep * 1000}"
            for agent in ["prosecutor", "defense", "judge"]:
                (ckpt_dir / agent).mkdir(parents=True)
                (ckpt_dir / agent / "adapter_config.json").write_text('{"r": 16}')
            league.add_checkpoint(ep * 1000, ckpt_dir, {})

        # Pool size is 3 — should never exceed it
        sizes = league.pool_sizes()
        assert sizes["prosecutor"] <= 3
        assert sizes["defense"] <= 3
        assert sizes["judge"] <= 3

    def test_should_use_historical_probabilistic(self, league, tmp_path):
        # Add one checkpoint so pool is non-empty
        ckpt_dir = tmp_path / "ep_1000"
        for agent in ["prosecutor", "defense", "judge"]:
            (ckpt_dir / agent).mkdir(parents=True)
            (ckpt_dir / agent / "adapter_config.json").write_text('{"r": 16}')
        league.add_checkpoint(1000, ckpt_dir, {})

        # With mix_ratio=0.5, should return True roughly half the time
        results = [league.should_use_historical() for _ in range(200)]
        true_rate = sum(results) / len(results)
        assert 0.3 < true_rate < 0.7, f"Expected ~0.5, got {true_rate}"

    def test_registry_persists_across_instances(self, tmp_path):
        from ai_courtroom.config import Config
        from ai_courtroom.training.league import LeagueManager

        cfg = Config()
        cfg.train.league_pool_size = 5

        league_dir = tmp_path / "league"

        # Create and populate first instance
        league1 = LeagueManager(cfg, league_dir=league_dir)
        ckpt_dir = tmp_path / "ep_500"
        for agent in ["prosecutor", "defense", "judge"]:
            (ckpt_dir / agent).mkdir(parents=True)
            (ckpt_dir / agent / "adapter_config.json").write_text("{}")
        league1.add_checkpoint(500, ckpt_dir, {"judge_accuracy": 0.55})

        # Load a second instance from same dir — should see the saved entry
        league2 = LeagueManager(cfg, league_dir=league_dir)
        assert league2.total_entries == 3  # prosecutor + defense + judge


# ── RolloutBuffer persistence tests ──────────────────────────────────────────

class TestRolloutBufferPersistence:
    def _make_exp(self, agent: str, i: int):
        from ai_courtroom.training.rollout_buffer import Experience
        return Experience(
            agent=agent,
            case_id=f"case-{i}",
            episode=i,
            turn=0,
            system_prompt=f"system {i}",
            user_prompt=f"prompt {i}",
            response=f"response {i}",
            token_ids=[1, 2, 3, i],
            log_probs=[-0.5, -0.4, -0.6, -0.3],
            reward=1.0 if i % 2 == 0 else 0.0,
            shaped_reward=0.05,
        )

    def test_save_and_load_roundtrip(self, tmp_path):
        from ai_courtroom.training.rollout_buffer import RolloutBuffer
        buf = RolloutBuffer("prosecutor", capacity=50)
        for i in range(10):
            buf.add(self._make_exp("prosecutor", i))

        path = tmp_path / "prosecutor_buffer.jsonl"
        buf.save(path)
        assert path.exists()

        buf2 = RolloutBuffer("prosecutor", capacity=50)
        loaded = buf2.load(path)
        assert loaded == 10
        assert len(buf2) == 10

    def test_load_preserves_rewards(self, tmp_path):
        from ai_courtroom.training.rollout_buffer import RolloutBuffer
        buf = RolloutBuffer("defense", capacity=20)
        for i in range(5):
            buf.add(self._make_exp("defense", i))

        path = tmp_path / "defense_buffer.jsonl"
        buf.save(path)

        buf2 = RolloutBuffer("defense", capacity=20)
        buf2.load(path)
        original_rewards = sorted(e.reward for e in buf._buffer)
        loaded_rewards = sorted(e.reward for e in buf2._buffer)
        assert original_rewards == loaded_rewards

    def test_load_append_mode(self, tmp_path):
        from ai_courtroom.training.rollout_buffer import RolloutBuffer
        buf = RolloutBuffer("judge", capacity=50)
        for i in range(4):
            buf.add(self._make_exp("judge", i))
        path = tmp_path / "judge.jsonl"
        buf.save(path)

        buf2 = RolloutBuffer("judge", capacity=50)
        buf2.add(self._make_exp("judge", 99))
        buf2.load(path, append=True)  # Should add 4 more to existing 1
        assert len(buf2) == 5

    def test_load_nonexistent_returns_zero(self, tmp_path):
        from ai_courtroom.training.rollout_buffer import RolloutBuffer
        buf = RolloutBuffer("prosecutor", capacity=10)
        loaded = buf.load(tmp_path / "nonexistent.jsonl")
        assert loaded == 0
        assert len(buf) == 0

    def test_multiagent_save_load(self, tmp_path):
        from ai_courtroom.training.rollout_buffer import MultiAgentRolloutBuffer
        mb = MultiAgentRolloutBuffer(capacity_per_agent=50)
        for agent in ["prosecutor", "defense", "judge"]:
            for i in range(5):
                mb[agent].add(self._make_exp(agent, i))

        mb.save_all(tmp_path / "buffers")
        assert (tmp_path / "buffers" / "prosecutor_buffer.jsonl").exists()
        assert (tmp_path / "buffers" / "defense_buffer.jsonl").exists()
        assert (tmp_path / "buffers" / "judge_buffer.jsonl").exists()

        mb2 = MultiAgentRolloutBuffer(capacity_per_agent=50)
        mb2.load_all(tmp_path / "buffers")
        assert len(mb2["prosecutor"]) == 5
        assert len(mb2["defense"]) == 5
        assert len(mb2["judge"]) == 5

    def test_iter_batches_covers_all(self):
        from ai_courtroom.training.rollout_buffer import RolloutBuffer
        buf = RolloutBuffer("prosecutor", capacity=100)
        for i in range(17):
            buf.add(self._make_exp("prosecutor", i))

        all_seen = []
        for batch in buf.iter_batches(batch_size=5, shuffle=False, normalize_rewards=False):
            all_seen.extend(batch)
        assert len(all_seen) == 17

    def test_normalize_rewards_zero_mean(self):
        from ai_courtroom.training.rollout_buffer import RolloutBuffer
        buf = RolloutBuffer("defense", capacity=50)
        for reward in [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]:
            e = self._make_exp("defense", 0)
            object.__setattr__(e, "reward", reward)
            buf.add(e)
        batch = buf.sample_batch(6, normalize_rewards=True)
        mean = sum(e.reward for e in batch) / len(batch)
        assert abs(mean) < 1e-5


# ── Data source normalizer tests ──────────────────────────────────────────────

class TestSCDBLoader:
    def _write_csv(self, rows: list[dict], tmp_path: Path) -> Path:
        if not rows:
            return tmp_path / "empty.csv"
        path = tmp_path / "scdb.csv"
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        return path

    def _base_row(self, **overrides) -> dict:
        row = {
            "caseId": "1966-001",
            "caseName": "Miranda v. Arizona",
            "term": "1966",
            "petitioner": "Ernesto Miranda",
            "respondent": "Arizona",
            "petitionerType": "3",
            "respondentType": "2",
            "partyWinning": "0",
            "issueArea": "1",
            "majVotes": "5",
            "minVotes": "4",
            "decisionDirection": "2",
            "docket": "759",
            "lcDispositionDirection": "2",
            "decisionType": "1",
        }
        row.update(overrides)
        return row

    def test_loads_valid_row(self, tmp_path):
        from ai_courtroom.data.sources.scdb import load_scdb
        path = self._write_csv([self._base_row()], tmp_path)
        records = list(load_scdb(path))
        assert len(records) == 1
        assert records[0].title == "Miranda v. Arizona"
        assert records[0].is_usable

    def test_skips_pre_1946_cases(self, tmp_path):
        from ai_courtroom.data.sources.scdb import load_scdb
        path = self._write_csv([self._base_row(term="1940")], tmp_path)
        records = list(load_scdb(path))
        assert len(records) == 0

    def test_skips_unknown_party_winning(self, tmp_path):
        from ai_courtroom.data.sources.scdb import load_scdb
        path = self._write_csv([self._base_row(partyWinning="9")], tmp_path)
        records = list(load_scdb(path))
        assert len(records) == 0

    def test_unanimous_difficulty_near_zero(self, tmp_path):
        from ai_courtroom.data.sources.scdb import load_scdb
        path = self._write_csv([self._base_row(majVotes="9", minVotes="0")], tmp_path)
        records = list(load_scdb(path))
        assert len(records) == 1
        assert records[0].difficulty == pytest.approx(0.0)

    def test_close_decision_difficulty_high(self, tmp_path):
        from ai_courtroom.data.sources.scdb import load_scdb
        path = self._write_csv([self._base_row(majVotes="5", minVotes="4")], tmp_path)
        records = list(load_scdb(path))
        assert len(records) == 1
        assert records[0].difficulty > 0.8

    def test_domain_mapping_criminal(self, tmp_path):
        from ai_courtroom.data.sources.scdb import load_scdb
        from ai_courtroom.data.schema import Domain
        path = self._write_csv([self._base_row(issueArea="1")], tmp_path)
        records = list(load_scdb(path))
        assert records[0].domain == Domain.CRIMINAL

    def test_max_cases_respected(self, tmp_path):
        from ai_courtroom.data.sources.scdb import load_scdb
        rows = [self._base_row(caseId=f"case-{i}") for i in range(10)]
        path = self._write_csv(rows, tmp_path)
        records = list(load_scdb(path, max_cases=3))
        assert len(records) == 3

    def test_outcome_prosecution_wins_when_petitioner_wins_and_is_govt(self, tmp_path):
        from ai_courtroom.data.sources.scdb import load_scdb
        from ai_courtroom.data.schema import Outcome
        # petitionerType=1 (US Gov), partyWinning=1 → prosecution wins
        path = self._write_csv([self._base_row(petitionerType="1", partyWinning="1")], tmp_path)
        records = list(load_scdb(path))
        assert records[0].actual_outcome == Outcome.PROSECUTION_WINS

    def test_outcome_defense_wins_when_govt_loses(self, tmp_path):
        from ai_courtroom.data.sources.scdb import load_scdb
        from ai_courtroom.data.schema import Outcome
        # petitionerType=1 (US Gov), partyWinning=0 → defense wins
        path = self._write_csv([self._base_row(petitionerType="1", partyWinning="0")], tmp_path)
        records = list(load_scdb(path))
        assert records[0].actual_outcome == Outcome.DEFENSE_WINS


class TestCourtListenerNormalizer:
    def _base_opinion(self, **overrides) -> dict:
        op = {
            "id": 123456,
            "date_filed": "2019-06-15",
            "plain_text": (
                "The conviction is reversed and the case is remanded. "
                "The defendant prevailed on the Fourth Amendment suppression issue."
            ),
            "cluster": {
                "case_name": "United States v. Smith",
                "nature_of_suit": "530",
                "procedural_history": "reversed",
                "syllabus": "Warrantless search violated Fourth Amendment.",
                "court_id": "ca9",
                "judges": "Jones, Williams",
            },
        }
        op.update(overrides)
        return op

    def test_basic_normalization(self):
        from ai_courtroom.data.sources.courtlistener import opinion_to_case_record
        r = opinion_to_case_record(self._base_opinion(), court_slug="ca9")
        assert r is not None
        assert r.title == "United States v. Smith"
        assert r.year == 2019
        assert r.is_usable

    def test_defense_outcome_from_reversed(self):
        from ai_courtroom.data.sources.courtlistener import opinion_to_case_record
        from ai_courtroom.data.schema import Outcome
        r = opinion_to_case_record(self._base_opinion(), court_slug="ca9")
        assert r.actual_outcome == Outcome.DEFENSE_WINS

    def test_prosecution_outcome_from_affirmed(self):
        from ai_courtroom.data.sources.courtlistener import opinion_to_case_record
        from ai_courtroom.data.schema import Outcome
        op = self._base_opinion()
        op["plain_text"] = "The conviction is affirmed. Judgment for plaintiff. We affirm."
        op["cluster"]["procedural_history"] = "affirmed"
        r = opinion_to_case_record(op, court_slug="ca9")
        assert r.actual_outcome == Outcome.PROSECUTION_WINS

    def test_court_name_mapped_correctly(self):
        from ai_courtroom.data.sources.courtlistener import opinion_to_case_record
        r = opinion_to_case_record(self._base_opinion(), court_slug="ca9")
        assert "Ninth Circuit" in r.court

    def test_returns_none_for_missing_id(self):
        from ai_courtroom.data.sources.courtlistener import opinion_to_case_record
        op = self._base_opinion()
        del op["id"]
        r = opinion_to_case_record(op, court_slug="ca9")
        assert r is None

    def test_nos_to_domain_criminal(self):
        from ai_courtroom.data.sources.courtlistener import opinion_to_case_record
        from ai_courtroom.data.schema import Domain
        op = self._base_opinion()
        op["cluster"]["nature_of_suit"] = "530"  # Habeas corpus → Criminal
        r = opinion_to_case_record(op, court_slug="ca9")
        assert r.domain == Domain.CRIMINAL

    def test_year_extracted_from_date_filed(self):
        from ai_courtroom.data.sources.courtlistener import opinion_to_case_record
        op = self._base_opinion(date_filed="2005-03-22")
        r = opinion_to_case_record(op)
        assert r.year == 2005


class TestCAPNormalizer:
    def _base_case(self, **overrides) -> dict:
        case = {
            "id": 789,
            "name_abbreviation": "Doe v. State",
            "name": "John Doe v. State of California",
            "decision_date": "2010-09-01",
            "court": {"name_abbreviation": "Cal. S.C.", "name": "Supreme Court of California"},
            "jurisdiction": {"name": "California", "name_long": "State of California"},
            "url": "https://api.case.law/v1/cases/789/",
            "casebody": {
                "data": {
                    "opinions": [{
                        "type": "majority",
                        "text": "The judgment of the lower court is reversed and the conviction is vacated. The defendant's constitutional rights were violated.",
                    }]
                }
            },
        }
        case.update(overrides)
        return case

    def test_basic_normalization(self):
        from ai_courtroom.data.sources.cap import cap_case_to_record
        r = cap_case_to_record(self._base_case())
        assert r is not None
        assert r.title == "Doe v. State"
        assert r.year == 2010
        assert r.is_usable

    def test_defense_outcome_from_reversed(self):
        from ai_courtroom.data.sources.cap import cap_case_to_record
        from ai_courtroom.data.schema import Outcome
        r = cap_case_to_record(self._base_case())
        assert r.actual_outcome == Outcome.DEFENSE_WINS

    def test_prosecution_outcome_from_affirmed(self):
        from ai_courtroom.data.sources.cap import cap_case_to_record
        from ai_courtroom.data.schema import Outcome
        case = self._base_case()
        case["casebody"]["data"]["opinions"][0]["text"] = (
            "We affirm the conviction. Judgment affirmed. Plaintiff prevails."
        )
        r = cap_case_to_record(case)
        assert r.actual_outcome == Outcome.PROSECUTION_WINS

    def test_skips_pre_1900_cases(self):
        from ai_courtroom.data.sources.cap import cap_case_to_record
        case = self._base_case(decision_date="1885-01-01")
        r = cap_case_to_record(case)
        assert r is None

    def test_returns_none_for_missing_id(self):
        from ai_courtroom.data.sources.cap import cap_case_to_record
        case = self._base_case()
        del case["id"]
        r = cap_case_to_record(case)
        assert r is None

    def test_court_name_extracted(self):
        from ai_courtroom.data.sources.cap import cap_case_to_record
        r = cap_case_to_record(self._base_case())
        assert "Cal" in r.court or "California" in r.court


class TestOyezNormalizer:
    def _base_detail(self, **overrides) -> dict:
        detail = {
            "ID": "obergefell-v-hodges",
            "name": "Obergefell v. Hodges",
            "term": "2014",
            "href": "https://api.oyez.org/cases/2014/14-556",
            "description": "Same-sex marriage rights case.",
            "facts_of_the_case": "Same-sex couples sued in four states.",
            "question": "Does the Fourteenth Amendment require states to license same-sex marriages?",
            "decisions": [{
                "winning_party": "petitioner",
                "description": "Reversed and remanded.",
                "votes": [
                    {"member": {"name": "Kennedy"}, "vote": "majority"},
                    {"member": {"name": "Ginsburg"}, "vote": "majority"},
                    {"member": {"name": "Breyer"}, "vote": "majority"},
                    {"member": {"name": "Sotomayor"}, "vote": "majority"},
                    {"member": {"name": "Kagan"}, "vote": "majority"},
                    {"member": {"name": "Roberts"}, "vote": "dissent"},
                    {"member": {"name": "Scalia"}, "vote": "dissent"},
                    {"member": {"name": "Thomas"}, "vote": "dissent"},
                    {"member": {"name": "Alito"}, "vote": "dissent"},
                ],
            }],
            "advocates": [],
        }
        detail.update(overrides)
        return detail

    def test_basic_normalization(self):
        from ai_courtroom.data.sources.oyez import oyez_case_to_record
        r = oyez_case_to_record(self._base_detail())
        assert r is not None
        assert r.title == "Obergefell v. Hodges"
        assert r.year == 2014
        assert r.is_usable

    def test_prosecution_wins_when_petitioner_wins(self):
        from ai_courtroom.data.sources.oyez import oyez_case_to_record
        from ai_courtroom.data.schema import Outcome
        r = oyez_case_to_record(self._base_detail())
        assert r.actual_outcome == Outcome.PROSECUTION_WINS

    def test_defense_wins_when_respondent_wins(self):
        from ai_courtroom.data.sources.oyez import oyez_case_to_record
        from ai_courtroom.data.schema import Outcome
        detail = self._base_detail()
        detail["decisions"][0]["winning_party"] = "respondent"
        r = oyez_case_to_record(detail)
        assert r.actual_outcome == Outcome.DEFENSE_WINS

    def test_difficulty_from_votes(self):
        from ai_courtroom.data.sources.oyez import oyez_case_to_record
        r = oyez_case_to_record(self._base_detail())  # 5-4
        assert r.difficulty > 0.8

    def test_unanimous_low_difficulty(self):
        from ai_courtroom.data.sources.oyez import oyez_case_to_record
        detail = self._base_detail()
        detail["decisions"][0]["votes"] = [
            {"member": {"name": f"Justice{i}"}, "vote": "majority"} for i in range(9)
        ]
        r = oyez_case_to_record(detail)
        assert r.difficulty == pytest.approx(0.0)

    def test_returns_none_without_decisions(self):
        from ai_courtroom.data.sources.oyez import oyez_case_to_record
        detail = self._base_detail()
        detail["decisions"] = []
        r = oyez_case_to_record(detail)
        assert r is None

    def test_transcript_stored(self):
        from ai_courtroom.data.sources.oyez import oyez_case_to_record
        transcript = "KENNEDY: Counsel, what is your argument?\nCOUNSEL: Your Honor, the petitioner argues..."
        r = oyez_case_to_record(self._base_detail(), transcript=transcript)
        assert r.oyez_transcript == transcript

    def test_question_stored_as_claim(self):
        from ai_courtroom.data.sources.oyez import oyez_case_to_record
        r = oyez_case_to_record(self._base_detail())
        assert len(r.charges_or_claims) == 1
        assert "Fourteenth Amendment" in r.charges_or_claims[0]


# ── Pipeline tests (with mock sources) ───────────────────────────────────────

class TestPipeline:
    def _make_records(self, n: int):
        from ai_courtroom.data.schema import (
            CaseRecord, CurriculumStage, DataSource, Domain, Outcome,
        )
        records = []
        for i in range(n):
            records.append(CaseRecord(
                case_id=f"pipeline-{i:04d}",
                title=f"Pipeline Case {i}",
                source=DataSource.SCDB,
                source_id=f"p{i}",
                court="SCOTUS",
                jurisdiction="federal",
                year=1990 + i,
                domain=Domain.CRIMINAL,
                facts_summary="The petitioner challenges the lower court ruling on constitutional grounds involving Fourth Amendment search and seizure protections that were allegedly violated.",
                charges_or_claims=["constitutional challenge"],
                prosecution_position="Prosecution position.",
                defense_position="Defense position.",
                actual_outcome=Outcome.PROSECUTION_WINS if i % 2 == 0 else Outcome.DEFENSE_WINS,
                outcome_notes="Affirmed" if i % 2 == 0 else "Reversed",
                difficulty=0.3,
                curriculum_stage=CurriculumStage.STAGE_1,
            ))
        return records

    def test_bulk_insert_and_stats(self, tmp_path):
        from ai_courtroom.data.case_db import CaseDatabase
        db = CaseDatabase(tmp_path / "test.db")
        records = self._make_records(20)
        inserted, skipped = db.bulk_insert(iter(records))
        assert inserted == 20
        assert skipped == 0
        stats = db.stats()
        assert stats["total"] == 20

    def test_bulk_insert_skips_duplicates(self, tmp_path):
        from ai_courtroom.data.case_db import CaseDatabase
        db = CaseDatabase(tmp_path / "test.db")
        records = self._make_records(5)
        db.bulk_insert(iter(records))
        _, skipped = db.bulk_insert(iter(records))  # Same records again
        assert skipped == 5

    def test_eval_split_fraction(self, tmp_path):
        from ai_courtroom.data.case_db import CaseDatabase
        db = CaseDatabase(tmp_path / "test.db")
        db.bulk_insert(iter(self._make_records(100)))
        n_eval = db.mark_eval_split(eval_fraction=0.2, seed=42)
        assert 15 <= n_eval <= 25  # ~20% of 100

    def test_iter_eval_yields_batches(self, tmp_path):
        from ai_courtroom.data.case_db import CaseDatabase
        db = CaseDatabase(tmp_path / "test.db")
        db.bulk_insert(iter(self._make_records(50)))
        db.mark_eval_split(eval_fraction=0.2, seed=0)

        all_eval = []
        for batch in db.iter_eval(batch_size=8):
            assert len(batch) <= 8
            all_eval.extend(batch)

        n_eval = db.count(is_eval=True)
        assert len(all_eval) == n_eval

    def test_curriculum_sample_stage_progression(self, tmp_path):
        from ai_courtroom.data.case_db import CaseDatabase
        from ai_courtroom.data.schema import CurriculumStage, CaseRecord, DataSource, Domain, Outcome
        db = CaseDatabase(tmp_path / "test.db")

        # Add cases across all stages
        for i in range(30):
            stage = CurriculumStage.STAGE_1 if i < 10 else CurriculumStage.STAGE_2 if i < 20 else CurriculumStage.STAGE_3
            r = CaseRecord(
                case_id=f"cur-{i}", title=f"Cur {i}",
                source=DataSource.SCDB, source_id=f"s{i}",
                court="SCOTUS", jurisdiction="federal", year=1990,
                domain=Domain.CRIMINAL,
                facts_summary="The defendant appeals the lower court conviction asserting violations of constitutional protections guaranteed under the Bill of Rights.",
                charges_or_claims=["claim"],
                prosecution_position="Prosecution.", defense_position="Defense.",
                actual_outcome=Outcome.PROSECUTION_WINS if i % 2 == 0 else Outcome.DEFENSE_WINS,
                outcome_notes="Affirmed", difficulty=0.3, curriculum_stage=stage,
            )
            db.insert(r)

        # Episode 0 → Stage 1 only
        s1 = db.curriculum_sample(n=5, episode=0,
                                   stage1_episodes=100, stage2_episodes=500)
        assert all(r.curriculum_stage.value == 1 for r in s1)

        # Episode 200 → Stage 2 only
        s2 = db.curriculum_sample(n=5, episode=200,
                                   stage1_episodes=100, stage2_episodes=500)
        assert all(r.curriculum_stage.value == 2 for r in s2)

        # Episode 700 → Mix of Stage 2 and Stage 3
        s3_mix = db.curriculum_sample(n=10, episode=700,
                                       stage1_episodes=100, stage2_episodes=500)
        stages = {r.curriculum_stage.value for r in s3_mix}
        # Should have at least Stage 2 (always present in stage3 mix)
        assert 2 in stages


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
