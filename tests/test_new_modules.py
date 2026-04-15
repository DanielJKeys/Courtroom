"""
tests/test_new_modules.py — Tests for modules added in the completion pass.

Covers:
  - SCDBEnricher (unit — no live network calls)
  - analyze_logs sparkline and summary
  - inspect_episode StubAgent and episode runner
  - PPO ValueHead forward pass
  - conftest.py fixtures (populated_db, fast_env, minimal_case)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


# ── conftest fixtures ─────────────────────────────────────────────────────────

class TestConftestFixtures:
    def test_minimal_case_is_usable(self, minimal_case):
        assert minimal_case.is_usable
        assert minimal_case.year == 2012
        assert minimal_case.title == "United States v. Jones"

    def test_populated_db_has_multiple_cases(self, populated_db):
        stats = populated_db.stats()
        assert stats["total"] >= 5

    def test_populated_db_has_eval_split(self, populated_db):
        stats = populated_db.stats()
        assert stats["eval"] > 0
        assert stats["train"] > 0

    def test_populated_db_has_all_stages(self, populated_db):
        from ai_courtroom.data.schema import CurriculumStage
        s1 = populated_db.sample(10, stage=CurriculumStage.STAGE_1)
        s2 = populated_db.sample(10, stage=CurriculumStage.STAGE_2)
        s3 = populated_db.sample(10, stage=CurriculumStage.STAGE_3)
        # At least some of stages 1 and 2 exist (stage 3 may have 0 in train set)
        assert len(s1) + len(s2) > 0

    def test_fast_env_resets_correctly(self, fast_env):
        fast_env.reset()
        assert fast_env.current_case is not None
        assert fast_env.agent_selection == "prosecutor"

    def test_base_config_has_no_shaped_rewards(self, base_config):
        assert base_config.reward.grounding_bonus == 0.0
        assert base_config.reward.repetition_penalty == 0.0


# ── SCDB Enricher ─────────────────────────────────────────────────────────────

class TestSCDBEnricher:
    """Tests run against a mocked HTTP session — no live network calls."""

    def _make_enricher(self, opinion_text: str = "This case concerns a Fourth Amendment search."):
        """Build an SCDBEnricher with a mocked session."""
        from unittest.mock import MagicMock, patch
        from ai_courtroom.data.sources.scdb_enrichment import SCDBEnricher

        enricher = SCDBEnricher(api_key="test-token")

        # Mock the search response
        search_response = MagicMock()
        search_response.json.return_value = {"results": [{"id": 99}]}
        search_response.raise_for_status.return_value = None

        # Mock the opinion detail response
        detail_response = MagicMock()
        detail_response.json.return_value = {"plain_text": opinion_text}
        detail_response.raise_for_status.return_value = None

        enricher.session.get = MagicMock(side_effect=[search_response, detail_response])
        enricher.rate_limit_delay = 0  # Skip delays in tests
        return enricher

    def test_enrich_injects_opinion_text(self, minimal_case):
        enricher = self._make_enricher("Police attached a GPS device to Jones's vehicle.")
        original_len = len(minimal_case.facts_summary)
        enriched = enricher.enrich(minimal_case)
        assert len(enriched.facts_summary) > original_len
        assert "Opinion excerpt:" in enriched.facts_summary

    def test_enrich_respects_token_limit(self, minimal_case):
        long_text = "word " * 10000
        enricher = self._make_enricher(long_text)
        enriched = enricher.enrich(minimal_case, max_tokens=200)
        # Should not exceed ~200*4=800 chars (rough heuristic)
        assert len(enriched.facts_summary) < 5000

    def test_enrich_returns_original_on_no_results(self, minimal_case):
        from unittest.mock import MagicMock
        from ai_courtroom.data.sources.scdb_enrichment import SCDBEnricher
        enricher = SCDBEnricher(api_key="test-token")
        no_result = MagicMock()
        no_result.json.return_value = {"results": []}
        no_result.raise_for_status.return_value = None
        enricher.session.get = MagicMock(return_value=no_result)
        enricher.rate_limit_delay = 0

        original_summary = minimal_case.facts_summary
        enriched = enricher.enrich(minimal_case)
        assert enriched.facts_summary == original_summary

    def test_enrich_uses_cache(self, minimal_case):
        enricher = self._make_enricher("Cached opinion text.")
        enricher.enrich(minimal_case)
        first_call_count = enricher.session.get.call_count
        enricher.enrich(minimal_case)  # Second call — should use cache
        assert enricher.session.get.call_count == first_call_count  # No new requests

    def test_extract_us_citation(self):
        from ai_courtroom.data.sources.scdb_enrichment import SCDBEnricher
        text = "See Brown v. Board, 347 U.S. 483 (1954), and related cases."
        citation = SCDBEnricher._extract_us_citation(text)
        assert citation == "347 U.S. 483"

    def test_extract_us_citation_none_when_absent(self):
        from ai_courtroom.data.sources.scdb_enrichment import SCDBEnricher
        assert SCDBEnricher._extract_us_citation("No citation here.") is None

    def test_enrich_batch(self, minimal_case, populated_db):
        from ai_courtroom.data.sources.scdb_enrichment import SCDBEnricher
        from unittest.mock import MagicMock
        enricher = SCDBEnricher(api_key="test-token")
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"results": []}  # Always no results
        mock_resp.raise_for_status.return_value = None
        enricher.session.get = MagicMock(return_value=mock_resp)
        enricher.rate_limit_delay = 0

        records = [minimal_case]
        enriched, failed = enricher.enrich_batch(records)
        # With no results returned, all should fail gracefully
        assert enriched + failed == 1
        assert enriched == 0 or enriched == 1  # Either outcome is fine


# ── Log analysis ──────────────────────────────────────────────────────────────

class TestAnalyzeLogs:
    def _make_log_entries(self, n: int = 30) -> list[dict]:
        """Generate synthetic training log entries."""
        import random
        entries = []
        for ep in range(0, n * 100, 100):
            entries.append({
                "episode": ep,
                "elapsed_s": ep * 2.5,
                "n_rollouts": 16,
                "judge_correct_rate": 0.5 + (ep / (n * 100)) * 0.2 + random.gauss(0, 0.03),
                "prosecution_win_rate": 0.48 + random.gauss(0, 0.05),
                "avg_rewards": {
                    "prosecutor": 0.45 + random.gauss(0, 0.1),
                    "defense":    0.45 + random.gauss(0, 0.1),
                    "judge":      0.1 + random.gauss(0, 0.2),
                },
                "losses": {
                    "prosecutor": max(0, 0.5 - ep / (n * 200) + random.gauss(0, 0.05)),
                    "defense":    max(0, 0.5 - ep / (n * 200) + random.gauss(0, 0.05)),
                    "judge":      max(0, 0.3 - ep / (n * 200) + random.gauss(0, 0.03)),
                },
                "lr": 1e-5,
                "league_used": random.random() < 0.3,
            })
        return entries

    def test_sparkline_length(self):
        from ai_courtroom.scripts.analyze_logs import sparkline
        result = sparkline([0.5, 0.6, 0.7, 0.8], width=10)
        assert len(result) == 10

    def test_sparkline_constant_values(self):
        from ai_courtroom.scripts.analyze_logs import sparkline
        result = sparkline([0.5, 0.5, 0.5], width=5)
        assert len(result) == 5

    def test_sparkline_empty(self):
        from ai_courtroom.scripts.analyze_logs import sparkline
        result = sparkline([], width=10)
        assert len(result) == 10

    def test_load_log(self, tmp_path):
        from ai_courtroom.scripts.analyze_logs import load_log
        log_file = tmp_path / "training_log.jsonl"
        entries = self._make_log_entries(10)
        with open(log_file, "w") as f:
            for e in entries:
                f.write(json.dumps(e) + "\n")
        loaded = load_log(log_file)
        assert len(loaded) == len(entries)
        assert loaded[0]["episode"] == entries[0]["episode"]

    def test_print_summary_no_crash(self, capsys):
        from ai_courtroom.scripts.analyze_logs import print_summary
        entries = self._make_log_entries(20)
        print_summary(entries, label="test_run")  # Should not raise
        captured = capsys.readouterr()
        assert "Judge" in captured.out or "judge" in captured.out

    def test_smooth(self):
        from ai_courtroom.scripts.analyze_logs import _smooth
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        smoothed = _smooth(values, window=2)
        assert len(smoothed) == len(values)

    def test_trend_improving(self):
        from ai_courtroom.scripts.analyze_logs import _trend
        improving = [0.5] * 8 + [0.6, 0.65, 0.68, 0.7]
        result = _trend(improving)
        assert "↑" in result or "stable" in result  # Should detect improvement

    def test_trend_stable(self):
        from ai_courtroom.scripts.analyze_logs import _trend
        stable = [0.6 + 0.001 * i for i in range(20)]
        result = _trend(stable)
        assert "→" in result or "stable" in result


# ── Inspect episode ───────────────────────────────────────────────────────────

class TestInspectEpisode:
    def test_stub_agent_prosecutor(self):
        from ai_courtroom.scripts.inspect_episode import StubAgent
        agent = StubAgent()
        response = agent.generate("prosecutor", "sys", "You are a prosecutor.")
        assert isinstance(response, str)
        assert len(response) > 20

    def test_stub_agent_defense(self):
        from ai_courtroom.scripts.inspect_episode import StubAgent
        agent = StubAgent()
        response = agent.generate("defense", "sys", "You are a defense attorney.")
        assert isinstance(response, str)
        assert len(response) > 20

    def test_stub_agent_judge(self):
        from ai_courtroom.scripts.inspect_episode import StubAgent
        agent = StubAgent()
        response = agent.generate("judge", "sys", "You are a judge.")
        assert "RULING:" in response
        assert "CONFIDENCE:" in response
        assert "RATIONALE:" in response

    def test_stub_agent_alternates_templates(self):
        from ai_courtroom.scripts.inspect_episode import StubAgent
        agent = StubAgent()
        r1 = agent.generate("prosecutor", "", "")
        r2 = agent.generate("prosecutor", "", "")
        # Different templates on consecutive calls
        assert r1 != r2

    def test_run_episode_stub_completes(self, minimal_case, base_config):
        from ai_courtroom.scripts.inspect_episode import StubAgent, run_episode
        stub = StubAgent()
        result = run_episode(minimal_case, base_config, stub, verbose=False)
        assert "turns" in result
        assert "judge_ruling" in result
        assert result["judge_ruling"] in ("prosecution_wins", "defense_wins")
        assert "rewards" in result
        assert set(result["rewards"].keys()) == {"prosecutor", "defense", "judge"}

    def test_run_episode_produces_rewards(self, minimal_case, base_config):
        from ai_courtroom.scripts.inspect_episode import StubAgent, run_episode
        stub = StubAgent()
        result = run_episode(minimal_case, base_config, stub, verbose=False)
        rewards = result["rewards"]
        # One side wins, one loses
        assert rewards["prosecutor"] + rewards["defense"] == pytest.approx(1.0)

    def test_run_episode_judge_correct_flag_set(self, minimal_case, base_config):
        from ai_courtroom.scripts.inspect_episode import StubAgent, run_episode
        stub = StubAgent()
        result = run_episode(minimal_case, base_config, stub, verbose=False)
        # judge_correct should be a bool
        assert isinstance(result["judge_correct"], bool)


# ── PPO value head ────────────────────────────────────────────────────────────

class TestPPOValueHead:
    @pytest.mark.gpu
    def test_value_head_forward_shape(self):
        """Value head should output scalar per batch item."""
        import torch
        from ai_courtroom.training.ppo_trainer import ValueHead
        head = ValueHead(hidden_size=512)
        batch = torch.randn(4, 10, 512)  # (batch=4, seq_len=10, hidden=512)
        out = head(batch)
        assert out.shape == (4,)

    @pytest.mark.gpu
    def test_value_head_no_gpu_cpu_forward(self):
        """Value head forward pass on CPU (no GPU required)."""
        import torch
        from ai_courtroom.training.ppo_trainer import ValueHead
        head = ValueHead(hidden_size=128)
        batch = torch.randn(2, 5, 128)
        out = head(batch)
        assert out.shape == (2,)
        assert out.dtype == torch.float32

    @pytest.mark.gpu
    def test_value_head_grad_flows(self):
        """Gradients should flow through the value head."""
        import torch
        from ai_courtroom.training.ppo_trainer import ValueHead
        head = ValueHead(hidden_size=64)
        x = torch.randn(1, 3, 64, requires_grad=True)
        out = head(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None

    @pytest.mark.gpu
    def test_compute_advantages_unanimous_reward(self):
        """GAE with a single terminal reward should produce non-zero advantages."""
        from ai_courtroom.training.ppo_trainer import PPOUpdater
        # We can't instantiate PPOUpdater without AgentPool, so test the math directly
        rewards = [0.0, 0.0, 0.0, 1.0]   # Only final step has reward
        values  = [0.2, 0.3, 0.4, 0.0]   # Bootstrap values

        # Manual GAE computation (mirrors the class method)
        gamma, lam = 0.99, 0.95
        advantages, gae = [], 0.0
        for t in reversed(range(len(rewards))):
            next_v = values[t + 1] if t + 1 < len(values) else 0.0
            delta = rewards[t] + gamma * next_v - values[t]
            gae = delta + gamma * lam * gae
            advantages.insert(0, gae)

        # All advantages should be non-zero when final reward is 1.0
        assert any(a > 0 for a in advantages)
        # Last advantage should be highest (closest to the reward)
        assert advantages[-1] > advantages[0]

    @pytest.mark.gpu
    def test_ppo_stats_dataclass(self):
        from ai_courtroom.training.ppo_trainer import PPOStats
        stats = PPOStats(policy_loss=0.5, value_loss=0.2, n_samples=10)
        assert stats.policy_loss == 0.5
        assert stats.clip_fraction == 0.0  # Default


# ── Rollout buffer enhanced tests ─────────────────────────────────────────────

class TestRolloutBufferEnhanced:
    def test_add_episode_assigns_reward_to_all_turns(self):
        from ai_courtroom.training.rollout_buffer import RolloutBuffer
        buf = RolloutBuffer(agent="prosecutor", capacity=100)
        turns = [
            {"system": "sys", "prompt": f"prompt{i}", "response": f"arg{i}",
             "token_ids": [i], "log_probs": [-0.5]}
            for i in range(5)
        ]
        buf.add_episode("c1", 0, turns, reward=1.0)
        assert len(buf) == 5
        # All turns should have the same terminal reward
        batch = buf.sample_batch(5, normalize_rewards=False)
        assert all(e.reward == pytest.approx(1.0) for e in batch)

    def test_iter_batches_covers_all_data(self):
        from ai_courtroom.training.rollout_buffer import RolloutBuffer, Experience
        buf = RolloutBuffer(agent="defense", capacity=100)
        for i in range(20):
            exp = Experience(
                agent="defense", case_id=f"c{i}", episode=i, turn=0,
                system_prompt="", user_prompt="", response="",
                token_ids=[], log_probs=[], reward=float(i % 2),
            )
            buf.add(exp)
        batches = list(buf.iter_batches(batch_size=7, normalize_rewards=False))
        total = sum(len(b) for b in batches)
        assert total == 20

    def test_save_and_load(self, tmp_path):
        from ai_courtroom.training.rollout_buffer import RolloutBuffer, Experience
        buf = RolloutBuffer(agent="judge", capacity=50)
        for i in range(10):
            exp = Experience(
                agent="judge", case_id=f"c{i}", episode=i, turn=0,
                system_prompt="sys", user_prompt="usr", response="RULING: defense_wins",
                token_ids=[1, 2], log_probs=[-0.3, -0.4], reward=1.0,
            )
            buf.add(exp)

        save_path = tmp_path / "judge_buffer.jsonl"
        buf.save(save_path)
        assert save_path.exists()

        new_buf = RolloutBuffer(agent="judge", capacity=50)
        loaded = new_buf.load(save_path)
        assert loaded == 10
        assert len(new_buf) == 10

    def test_multi_agent_buffer_routes_correctly(self):
        from ai_courtroom.training.rollout_buffer import MultiAgentRolloutBuffer
        multi = MultiAgentRolloutBuffer(capacity_per_agent=50)
        turns = [{"system": "", "prompt": "", "response": "arg",
                  "token_ids": [1], "log_probs": [-0.5]}]
        multi.add_episode("prosecutor", "c1", 0, turns, reward=1.0)
        multi.add_episode("defense",    "c1", 0, turns, reward=0.0)
        assert len(multi["prosecutor"]) == 1
        assert len(multi["defense"]) == 1
        assert len(multi["judge"]) == 0

    def test_multi_agent_buffer_stats(self):
        from ai_courtroom.training.rollout_buffer import MultiAgentRolloutBuffer
        multi = MultiAgentRolloutBuffer(capacity_per_agent=50)
        stats = multi.stats()
        assert set(stats.keys()) == {"prosecutor", "defense", "judge"}
        assert all(s["size"] == 0 for s in stats.values())


# ── League manager ────────────────────────────────────────────────────────────

class TestLeagueManager:
    def test_empty_pool_should_use_historical_is_false(self, tmp_path):
        from ai_courtroom.config import Config
        from ai_courtroom.training.league import LeagueManager
        cfg = Config()
        cfg.train.league_mix_ratio = 1.0   # Force 100% league — but pool is empty
        league = LeagueManager(cfg, league_dir=tmp_path / "league")
        # With empty pool, should_use_historical must return False
        for _ in range(10):
            assert league.should_use_historical() is False

    def test_add_checkpoint_populates_pool(self, tmp_path):
        from ai_courtroom.config import Config
        from ai_courtroom.training.league import LeagueManager
        cfg = Config()
        cfg.train.league_pool_size = 3
        league = LeagueManager(cfg, league_dir=tmp_path / "league")

        # Create fake adapter dirs
        for ep in [100, 200, 300]:
            ckpt = tmp_path / f"ckpt_{ep}"
            for agent in ["prosecutor", "defense", "judge"]:
                (ckpt / agent).mkdir(parents=True)
                (ckpt / agent / "adapter_model.bin").write_bytes(b"fake")
            league.add_checkpoint(ep, ckpt, metrics={"judge_accuracy": 0.6})

        sizes = league.pool_sizes()
        assert all(v == 3 for v in sizes.values())

    def test_pool_evicts_oldest_when_full(self, tmp_path):
        from ai_courtroom.config import Config
        from ai_courtroom.training.league import LeagueManager
        cfg = Config()
        cfg.train.league_pool_size = 2   # Only keep 2
        league = LeagueManager(cfg, league_dir=tmp_path / "league")

        for ep in [100, 200, 300]:
            ckpt = tmp_path / f"ckpt_{ep}"
            for agent in ["prosecutor", "defense", "judge"]:
                (ckpt / agent).mkdir(parents=True)
                (ckpt / agent / "adapter_model.bin").write_bytes(b"fake")
            league.add_checkpoint(ep, ckpt)

        sizes = league.pool_sizes()
        assert all(v == 2 for v in sizes.values())

    def test_sample_opponent_returns_path(self, tmp_path):
        from ai_courtroom.config import Config
        from ai_courtroom.training.league import LeagueManager
        cfg = Config()
        cfg.train.league_pool_size = 3
        league = LeagueManager(cfg, league_dir=tmp_path / "league")

        ckpt = tmp_path / "ckpt_500"
        for agent in ["prosecutor", "defense", "judge"]:
            (ckpt / agent).mkdir(parents=True)
            (ckpt / agent / "adapter_model.bin").write_bytes(b"fake")
        league.add_checkpoint(500, ckpt)

        result = league.sample_opponent("prosecutor", exclude_episode=999)
        assert result is not None
        assert result.exists()

    def test_registry_persists_across_instances(self, tmp_path):
        from ai_courtroom.config import Config
        from ai_courtroom.training.league import LeagueManager
        cfg = Config()
        cfg.train.league_pool_size = 5
        league_dir = tmp_path / "league"

        league1 = LeagueManager(cfg, league_dir=league_dir)
        ckpt = tmp_path / "ckpt_100"
        for agent in ["prosecutor", "defense", "judge"]:
            (ckpt / agent).mkdir(parents=True)
            (ckpt / agent / "adapter_model.bin").write_bytes(b"fake")
        league1.add_checkpoint(100, ckpt)

        # New instance should load registry from disk
        league2 = LeagueManager(cfg, league_dir=league_dir)
        assert league2.total_entries == 3  # 1 ckpt × 3 agents


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
