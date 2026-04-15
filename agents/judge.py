"""
agents/judge.py — Judge agent interface.

The Judge acts once per episode at the terminal step. It reads the
full debate transcript and issues a structured verdict:
    RULING: prosecution_wins | defense_wins
    CONFIDENCE: 0.0 – 1.0
    RATIONALE: ...

Key design constraint: the Judge NEVER sees the historical outcome
during its action. The outcome is only used post-episode to compute
the Judge's reward signal.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from ai_courtroom.data.schema import CaseRecord, Outcome
from ai_courtroom.env.prompts import JUDGE_SYSTEM, judge_verdict_prompt
from ai_courtroom.env.reward_engine import parse_judge_verdict

logger = logging.getLogger(__name__)


class JudgeAgent:
    """
    Stateful wrapper for the Judge LLM agent.

    Acts once per episode. Parses its own structured output into
    (ruling, confidence, rationale) for downstream reward computation.
    """

    ROLE = "judge"
    SYSTEM_PROMPT = JUDGE_SYSTEM

    def __init__(self):
        self._verdict_history: list[dict] = []

    def reset(self) -> None:
        pass  # Judge has no intra-episode state; history persists across episodes

    def build_prompt(
        self,
        case: CaseRecord,
        transcript: list[dict],
    ) -> tuple[str, str]:
        """
        Build (system_prompt, user_prompt) for the verdict turn.

        IMPORTANT: case.actual_outcome is NOT included in the prompt.
        The verdict prompt only contains facts and debate transcript.

        Returns:
            (system_prompt, user_prompt) ready for AgentPool.generate().
        """
        user_prompt = judge_verdict_prompt(case, transcript)
        return self.SYSTEM_PROMPT, user_prompt

    def parse_verdict(self, verdict_text: str) -> dict:
        """
        Parse the Judge's raw verdict text into structured fields.

        Args:
            verdict_text: Raw text from the LLM.

        Returns:
            dict with keys: ruling, confidence, rationale, raw_text
        """
        ruling, confidence, rationale = parse_judge_verdict(verdict_text)
        result = {
            "ruling": ruling,
            "confidence": confidence,
            "rationale": rationale,
            "raw_text": verdict_text,
        }
        self._verdict_history.append(result)
        return result

    def compute_accuracy(self, actual_outcome: Outcome) -> bool:
        """
        Check whether the most recent verdict matches the historical outcome.
        """
        if not self._verdict_history:
            return False
        last = self._verdict_history[-1]
        if actual_outcome == Outcome.PROSECUTION_WINS:
            return last["ruling"] == "prosecution_wins"
        elif actual_outcome == Outcome.DEFENSE_WINS:
            return last["ruling"] == "defense_wins"
        return False

    @property
    def recent_accuracy(self) -> Optional[float]:
        """Accuracy over the last 100 verdicts (rolling window)."""
        if not self._verdict_history:
            return None
        window = self._verdict_history[-100:]
        correct = sum(1 for v in window if v.get("correct", False))
        return correct / len(window)

    @property
    def verdict_history(self) -> list[dict]:
        return list(self._verdict_history)
