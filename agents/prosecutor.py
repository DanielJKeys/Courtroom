"""
agents/prosecutor.py — Prosecutor agent interface.

Wraps AgentPool.generate() with prosecutor-specific logic:
  - Argument history tracking for repetition detection
  - Strategy adaptation based on debate position
  - Structured interface matching the environment's expectations
"""

from __future__ import annotations

import logging
from typing import Optional

from ai_courtroom.data.schema import CaseRecord
from ai_courtroom.env.prompts import PROSECUTOR_SYSTEM, prosecutor_turn_prompt

logger = logging.getLogger(__name__)


class ProsecutorAgent:
    """
    Stateful wrapper for the Prosecutor LLM agent.

    Maintains per-episode argument history and builds turn prompts.
    The actual LLM inference is delegated to AgentPool to avoid
    loading a separate model instance.

    Usage — typically you don't instantiate this directly; the
    CourtRoomEnv calls AgentPool.generate() directly. This class
    is useful for standalone testing or custom inference pipelines.
    """

    ROLE = "prosecutor"
    SYSTEM_PROMPT = PROSECUTOR_SYSTEM

    def __init__(self):
        self._argument_history: list[str] = []
        self._turn_count: int = 0

    def reset(self) -> None:
        """Reset state at the start of a new episode."""
        self._argument_history.clear()
        self._turn_count = 0

    def build_prompt(
        self,
        case: CaseRecord,
        transcript: list[dict],
    ) -> tuple[str, str]:
        """
        Build (system_prompt, user_prompt) for the current turn.

        Args:
            case: Current case record.
            transcript: Full debate transcript so far.

        Returns:
            (system_prompt, user_prompt) tuple ready for AgentPool.generate().
        """
        user_prompt = prosecutor_turn_prompt(case, transcript, self._turn_count)
        return self.SYSTEM_PROMPT, user_prompt

    def record_argument(self, text: str) -> None:
        """Record a generated argument to history (called after generation)."""
        self._argument_history.append(text)
        self._turn_count += 1

    @property
    def argument_history(self) -> list[str]:
        return list(self._argument_history)

    @property
    def turn_count(self) -> int:
        return self._turn_count
