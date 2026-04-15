"""
training/league.py — League play checkpoint manager.

League play is a key stabilization technique for multi-agent RL.
Without it, agents can "cycle" — each generation overfits to the
current opponent, leading to non-stationary training and collapse.

How it works:
  - Every N episodes, save a snapshot of each agent's adapter weights.
  - Maintain a pool of the K most recent snapshots per agent.
  - When generating rollouts, mix opponents: with probability
    league_mix_ratio, use a random historical checkpoint as the
    opponent instead of the current policy.
  - This means each agent trains against a distribution of opponents,
    not just the latest version — providing a stable learning signal.

Reference: AlphaStar league training (Vinyals et al., 2019).
"""

from __future__ import annotations

import json
import logging
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


from ai_courtroom.config import Config, DEFAULT_CONFIG, CHECKPOINT_DIR

logger = logging.getLogger(__name__)

AGENT_NAMES = ["prosecutor", "defense", "judge"]


@dataclass
class LeagueEntry:
    """A single checkpoint entry in the league pool."""
    agent: str
    episode: int
    checkpoint_dir: Path
    judge_accuracy: float = 0.0    # Judge accuracy when this checkpoint was saved
    win_rate: float = 0.0          # Win rate for prosecutor/defense
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "agent": self.agent,
            "episode": self.episode,
            "checkpoint_dir": str(self.checkpoint_dir),
            "judge_accuracy": self.judge_accuracy,
            "win_rate": self.win_rate,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LeagueEntry":
        return cls(
            agent=d["agent"],
            episode=d["episode"],
            checkpoint_dir=Path(d["checkpoint_dir"]),
            judge_accuracy=d.get("judge_accuracy", 0.0),
            win_rate=d.get("win_rate", 0.0),
            metadata=d.get("metadata", {}),
        )


class LeagueManager:
    """
    Manages the checkpoint pool for league play.

    Usage:
        league = LeagueManager(config, pool)

        # After each checkpoint save:
        league.add_checkpoint(episode=1000, metrics={"judge_accuracy": 0.62})

        # Before each rollout, decide which opponent to use:
        use_historical = league.should_use_historical()
        if use_historical:
            opponent_ckpt = league.sample_opponent("prosecutor")
            pool.load_adapters(opponent_ckpt, agents=["prosecutor"])
    """

    def __init__(
        self,
        config: Config = DEFAULT_CONFIG,
        league_dir: Optional[Path] = None,
    ):
        self.config = config
        self.league_dir = Path(league_dir or CHECKPOINT_DIR / "league")
        self.league_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path = self.league_dir / "registry.json"

        # In-memory pool: agent_name -> list of LeagueEntry (newest last)
        self._pool: dict[str, list[LeagueEntry]] = {a: [] for a in AGENT_NAMES}
        self._load_registry()

    # ── Registry persistence ─────────────────────────────────────────────────

    def _load_registry(self) -> None:
        """Load the league registry from disk."""
        if not self.registry_path.exists():
            return
        try:
            with open(self.registry_path) as f:
                data = json.load(f)
            for agent, entries in data.items():
                self._pool[agent] = [LeagueEntry.from_dict(e) for e in entries]
            total = sum(len(v) for v in self._pool.values())
            logger.info(f"League registry loaded: {total} entries")
        except Exception as e:
            logger.warning(f"Could not load league registry: {e}")

    def _save_registry(self) -> None:
        """Persist the league registry to disk."""
        data = {
            agent: [e.to_dict() for e in entries]
            for agent, entries in self._pool.items()
        }
        with open(self.registry_path, "w") as f:
            json.dump(data, f, indent=2)

    # ── Checkpoint management ────────────────────────────────────────────────

    def add_checkpoint(
        self,
        episode: int,
        checkpoint_dir: Path,
        metrics: Optional[dict] = None,
    ) -> None:
        """
        Register a new checkpoint with the league pool.

        This should be called every time a training checkpoint is saved.
        If the pool exceeds league_pool_size, the oldest entry is evicted.

        Args:
            episode: Current training episode number.
            checkpoint_dir: Directory where adapter weights are saved.
            metrics: Optional dict with keys like "judge_accuracy", "win_rate".
        """
        metrics = metrics or {}
        pool_size = self.config.train.league_pool_size

        for agent in AGENT_NAMES:
            agent_ckpt_dir = Path(checkpoint_dir) / agent
            if not agent_ckpt_dir.exists():
                logger.debug(f"No checkpoint dir for {agent} at {agent_ckpt_dir}, skipping")
                continue

            entry = LeagueEntry(
                agent=agent,
                episode=episode,
                checkpoint_dir=agent_ckpt_dir,
                judge_accuracy=metrics.get("judge_accuracy", 0.0),
                win_rate=metrics.get(f"{agent}_win_rate", 0.0),
                metadata=metrics,
            )

            # Copy adapter files to league directory for independent storage
            league_agent_dir = self.league_dir / f"{agent}_ep{episode:07d}"
            if agent_ckpt_dir.exists():
                shutil.copytree(str(agent_ckpt_dir), str(league_agent_dir), dirs_exist_ok=True)
            entry.checkpoint_dir = league_agent_dir

            self._pool[agent].append(entry)

            # Evict oldest if pool is full
            while len(self._pool[agent]) > pool_size:
                evicted = self._pool[agent].pop(0)
                # Clean up evicted checkpoint files
                if evicted.checkpoint_dir.exists():
                    try:
                        shutil.rmtree(str(evicted.checkpoint_dir))
                        logger.debug(f"Evicted league entry: {evicted.checkpoint_dir}")
                    except Exception as e:
                        logger.warning(f"Could not remove evicted checkpoint: {e}")

        self._save_registry()
        logger.info(
            f"League updated at episode {episode}. "
            f"Pool sizes: {', '.join(f'{a}={len(self._pool[a])}' for a in AGENT_NAMES)}"
        )

    def sample_opponent(self, agent: str, exclude_episode: Optional[int] = None) -> Optional[Path]:
        """
        Sample a historical checkpoint directory for the given agent.

        Args:
            agent: "prosecutor", "defense", or "judge"
            exclude_episode: Exclude entries from this episode (current policy).

        Returns:
            Path to the sampled checkpoint directory, or None if pool is empty.
        """
        pool = self._pool.get(agent, [])
        candidates = [
            e for e in pool
            if (exclude_episode is None or e.episode != exclude_episode)
            and e.checkpoint_dir.exists()
        ]
        if not candidates:
            return None

        # Weighted sampling: prefer more recent opponents (higher weight)
        # but occasionally use older ones for diversity
        weights = [1.0 + (i / max(1, len(candidates) - 1)) for i in range(len(candidates))]
        selected = random.choices(candidates, weights=weights, k=1)[0]
        return selected.checkpoint_dir

    def should_use_historical(self) -> bool:
        """
        Return True with probability league_mix_ratio.

        Called before each rollout to decide whether to use a historical
        opponent instead of the current policy.
        """
        has_entries = any(len(v) > 0 for v in self._pool.values())
        if not has_entries:
            return False
        return random.random() < self.config.train.league_mix_ratio

    def pool_sizes(self) -> dict[str, int]:
        """Return the current pool size for each agent."""
        return {agent: len(entries) for agent, entries in self._pool.items()}

    def all_entries(self, agent: str) -> list[LeagueEntry]:
        """Return all pool entries for an agent (oldest first)."""
        return list(self._pool.get(agent, []))

    @property
    def total_entries(self) -> int:
        return sum(len(v) for v in self._pool.values())
