"""
training/rollout_buffer.py — Per-agent rollout experience buffer.

Stores (prompt, response, reward, log_prob) tuples collected during
environment rollouts. Provides batching utilities for the GRPO updater.

Design notes:
  - One RolloutBuffer instance per agent (prosecutor, defense, judge)
  - Supports reward normalization within the buffer (GRPO requirement)
  - Provides a simple FIFO capacity limit to prevent memory accumulation
  - Serializable to disk for checkpoint/resume across training runs
"""

from __future__ import annotations

import json
import logging
import math
import random
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator, Optional

logger = logging.getLogger(__name__)


@dataclass
class Experience:
    """
    A single (prompt → response → reward) experience tuple.

    Stored in the rollout buffer after each episode turn.
    """
    agent: str
    case_id: str
    episode: int
    turn: int
    system_prompt: str
    user_prompt: str
    response: str
    token_ids: list[int]
    log_probs: list[float]        # Per-token log probs at collection time (old policy)
    reward: float                 # Terminal reward assigned to this turn
    shaped_reward: float = 0.0   # Intermediate shaped reward (optional)

    @property
    def total_reward(self) -> float:
        return self.reward + self.shaped_reward

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Experience":
        return cls(**d)


class RolloutBuffer:
    """
    FIFO buffer storing Experience tuples for one agent.

    Capacity-limited: when full, oldest experiences are dropped.
    Thread safety: not thread-safe — use one buffer per worker process.

    Usage:
        buffer = RolloutBuffer(agent="prosecutor", capacity=2000)
        buffer.add(exp)
        batch = buffer.sample_batch(batch_size=32)
        buffer.clear()
    """

    def __init__(
        self,
        agent: str,
        capacity: int = 2000,
    ):
        self.agent = agent
        self.capacity = capacity
        self._buffer: deque[Experience] = deque(maxlen=capacity)
        self._episode_count = 0

    def add(self, experience: Experience) -> None:
        """Add a single experience to the buffer."""
        assert experience.agent == self.agent, (
            f"Buffer for '{self.agent}' received experience for '{experience.agent}'"
        )
        self._buffer.append(experience)

    def add_batch(self, experiences: list[Experience]) -> None:
        """Add a list of experiences."""
        for exp in experiences:
            self.add(exp)

    def add_episode(
        self,
        case_id: str,
        episode: int,
        turns: list[dict],
        reward: float,
        shaped_rewards: Optional[list[float]] = None,
    ) -> int:
        """
        Convenience method: add all turns from one episode to the buffer.

        Args:
            case_id: Case identifier.
            episode: Episode number.
            turns: List of turn dicts from the rollout collector.
                   Each must have: system, prompt, response, token_ids, log_probs.
            reward: Terminal reward for this episode (assigned to all turns).
            shaped_rewards: Optional per-turn shaped rewards (same length as turns).

        Returns:
            Number of experiences added.
        """
        shaped = shaped_rewards or [0.0] * len(turns)
        added = 0
        for i, (turn, sr) in enumerate(zip(turns, shaped)):
            exp = Experience(
                agent=self.agent,
                case_id=case_id,
                episode=episode,
                turn=i,
                system_prompt=turn.get("system", ""),
                user_prompt=turn.get("prompt", ""),
                response=turn.get("response", ""),
                token_ids=turn.get("token_ids", []),
                log_probs=turn.get("log_probs", []),
                reward=reward,
                shaped_reward=sr,
            )
            self.add(exp)
            added += 1
        self._episode_count += 1
        return added

    # ── Sampling ─────────────────────────────────────────────────────────────

    def sample_batch(self, batch_size: int, normalize_rewards: bool = True) -> list[Experience]:
        """
        Sample a random batch from the buffer.

        Args:
            batch_size: Number of experiences to sample.
            normalize_rewards: If True, normalize total_reward across the batch
                               to zero mean, unit variance (GRPO requirement).

        Returns:
            List of Experience objects (copies with normalized rewards if requested).
        """
        if len(self._buffer) == 0:
            return []

        n = min(batch_size, len(self._buffer))
        batch = random.sample(list(self._buffer), n)

        if normalize_rewards and len(batch) > 1:
            rewards = [e.total_reward for e in batch]
            mean = sum(rewards) / len(rewards)
            std = math.sqrt(
                sum((r - mean) ** 2 for r in rewards) / len(rewards) + 1e-8
            )
            batch = [
                Experience(
                    **{**e.to_dict(),
                       "reward": (e.total_reward - mean) / std,
                       "shaped_reward": 0.0}  # Folded into reward
                )
                for e in batch
            ]

        return batch

    def iter_batches(
        self,
        batch_size: int,
        shuffle: bool = True,
        normalize_rewards: bool = True,
    ) -> Iterator[list[Experience]]:
        """
        Iterate over the full buffer in batches.

        Useful for doing multiple epochs over collected data.
        """
        all_exp = list(self._buffer)
        if shuffle:
            random.shuffle(all_exp)

        if normalize_rewards and len(all_exp) > 1:
            rewards = [e.total_reward for e in all_exp]
            mean = sum(rewards) / len(rewards)
            std = math.sqrt(
                sum((r - mean) ** 2 for r in rewards) / len(rewards) + 1e-8
            )
            all_exp = [
                Experience(
                    **{**e.to_dict(),
                       "reward": (e.total_reward - mean) / std,
                       "shaped_reward": 0.0}
                )
                for e in all_exp
            ]

        for i in range(0, len(all_exp), batch_size):
            yield all_exp[i:i + batch_size]

    def clear(self) -> None:
        """Clear all experiences from the buffer."""
        self._buffer.clear()

    # ── Stats ─────────────────────────────────────────────────────────────────

    def stats(self) -> dict:
        """Return summary statistics about the buffer contents."""
        if not self._buffer:
            return {"size": 0, "agent": self.agent, "episodes": self._episode_count}

        rewards = [e.total_reward for e in self._buffer]
        return {
            "agent": self.agent,
            "size": len(self._buffer),
            "capacity": self.capacity,
            "episodes": self._episode_count,
            "reward_mean": round(sum(rewards) / len(rewards), 4),
            "reward_min": round(min(rewards), 4),
            "reward_max": round(max(rewards), 4),
            "reward_std": round(
                math.sqrt(sum((r - sum(rewards)/len(rewards))**2 for r in rewards) / len(rewards)),
                4
            ),
        }

    def __len__(self) -> int:
        return len(self._buffer)

    def __repr__(self) -> str:
        return f"RolloutBuffer(agent={self.agent}, size={len(self)}/{self.capacity})"

    # ── Serialization ─────────────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        """Save buffer contents to a JSONL file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for exp in self._buffer:
                f.write(json.dumps(exp.to_dict()) + "\n")
        logger.info(f"Saved {len(self)} experiences for '{self.agent}' to {path}")

    def load(self, path: Path, append: bool = False) -> int:
        """
        Load experiences from a JSONL file.

        Args:
            path: Path to the JSONL file.
            append: If False (default), clears the buffer before loading.

        Returns:
            Number of experiences loaded.
        """
        path = Path(path)
        if not path.exists():
            logger.warning(f"Buffer file not found: {path}")
            return 0

        if not append:
            self.clear()

        loaded = 0
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        exp = Experience.from_dict(json.loads(line))
                        if exp.agent == self.agent:
                            self._buffer.append(exp)
                            loaded += 1
                    except Exception as e:
                        logger.debug(f"Could not parse experience: {e}")

        logger.info(f"Loaded {loaded} experiences for '{self.agent}' from {path}")
        return loaded


class MultiAgentRolloutBuffer:
    """
    Container holding one RolloutBuffer per agent.

    Convenience wrapper for managing all three buffers together.

    Usage:
        buffers = MultiAgentRolloutBuffer(config)
        buffers.add_episode("prosecutor", case_id, episode, turns, reward)
        batch = buffers["prosecutor"].sample_batch(32)
        buffers.clear_all()
    """

    def __init__(self, capacity_per_agent: int = 2000):
        self.buffers = {
            agent: RolloutBuffer(agent=agent, capacity=capacity_per_agent)
            for agent in ["prosecutor", "defense", "judge"]
        }

    def __getitem__(self, agent: str) -> RolloutBuffer:
        return self.buffers[agent]

    def add_episode(
        self,
        agent: str,
        case_id: str,
        episode: int,
        turns: list[dict],
        reward: float,
        shaped_rewards: Optional[list[float]] = None,
    ) -> int:
        """Add episode turns to the specified agent's buffer."""
        return self.buffers[agent].add_episode(
            case_id=case_id,
            episode=episode,
            turns=turns,
            reward=reward,
            shaped_rewards=shaped_rewards,
        )

    def clear_all(self) -> None:
        """Clear all agent buffers."""
        for buf in self.buffers.values():
            buf.clear()

    def stats(self) -> dict[str, dict]:
        """Return stats for all agent buffers."""
        return {agent: buf.stats() for agent, buf in self.buffers.items()}

    def save_all(self, directory: Path) -> None:
        """Save all buffers to the given directory."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for agent, buf in self.buffers.items():
            buf.save(directory / f"{agent}_buffer.jsonl")

    def load_all(self, directory: Path) -> None:
        """Load all buffers from the given directory."""
        directory = Path(directory)
        for agent, buf in self.buffers.items():
            path = directory / f"{agent}_buffer.jsonl"
            if path.exists():
                buf.load(path)
