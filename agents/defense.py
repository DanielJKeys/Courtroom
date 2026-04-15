"""
agents/defense.py — Defense Attorney agent interface.

Mirror of prosecutor.py for the defense side. Maintains per-episode
argument history and builds turn prompts with defense-specific framing.
"""

from __future__ import annotations

import logging

from ai_courtroom.data.schema import CaseRecord
from ai_courtroom.env.prompts import DEFENSE_SYSTEM, defense_turn_prompt

logger = logging.getLogger(__name__)


class DefenseAgent:
    """
    Stateful wrapper for the Defense Attorney LLM agent.

    See prosecutor.py for full documentation — this class is symmetric.
    """

    ROLE = "defense"
    SYSTEM_PROMPT = DEFENSE_SYSTEM

    def __init__(self):
        self._argument_history: list[str] = []
        self._turn_count: int = 0

    def reset(self) -> None:
        self._argument_history.clear()
        self._turn_count = 0

    def build_prompt(
        self,
        case: CaseRecord,
        transcript: list[dict],
    ) -> tuple[str, str]:
        """
        Build (system_prompt, user_prompt) for the current turn.

        Returns:
            (system_prompt, user_prompt) ready for AgentPool.generate().
        """
        user_prompt = defense_turn_prompt(case, transcript, self._turn_count)
        return self.SYSTEM_PROMPT, user_prompt

    def record_argument(self, text: str) -> None:
        self._argument_history.append(text)
        self._turn_count += 1

    @property
    def argument_history(self) -> list[str]:
        return list(self._argument_history)

    @property
    def turn_count(self) -> int:
        return self._turn_count
