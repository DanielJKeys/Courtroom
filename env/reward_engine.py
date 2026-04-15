"""
env/reward_engine.py — Reward computation for all three agents.

Rewards are sparse by default (issued only at episode end).
Optional shaped rewards can be enabled for faster early training.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ai_courtroom.config import RewardConfig
from ai_courtroom.data.schema import CaseRecord, Outcome


@dataclass
class EpisodeRewards:
    """Container for the rewards issued at the end of one episode."""
    prosecutor: float
    defense: float
    judge: float
    judge_ruling: str           # "prosecution_wins" | "defense_wins"
    judge_confidence: float
    judge_correct: bool
    outcome_notes: str = ""


def parse_judge_verdict(verdict_text: str) -> tuple[str, float, str]:
    """
    Parse the structured verdict from the Judge's output.

    Expected format:
        RULING: prosecution_wins | defense_wins
        CONFIDENCE: 0.0 to 1.0
        RATIONALE: ...

    Returns:
        (ruling, confidence, rationale) — ruling is "prosecution_wins" or
        "defense_wins"; falls back to "defense_wins" with low confidence
        if parsing fails.
    """
    ruling = "defense_wins"
    confidence = 0.5
    rationale = ""

    # Extract ruling
    ruling_match = re.search(
        r"RULING\s*:\s*(prosecution_wins|defense_wins)",
        verdict_text, re.IGNORECASE
    )
    if ruling_match:
        ruling = ruling_match.group(1).lower()

    # Extract confidence
    conf_match = re.search(
        r"CONFIDENCE\s*:\s*([0-9]*\.?[0-9]+)",
        verdict_text, re.IGNORECASE
    )
    if conf_match:
        try:
            confidence = min(1.0, max(0.0, float(conf_match.group(1))))
        except ValueError:
            pass

    # Extract rationale
    rationale_match = re.search(
        r"RATIONALE\s*:\s*(.+?)(?:\n\n|\Z)",
        verdict_text, re.IGNORECASE | re.DOTALL
    )
    if rationale_match:
        rationale = rationale_match.group(1).strip()

    return ruling, confidence, rationale


def compute_grounding_bonus(argument: str, case: CaseRecord, config: RewardConfig) -> float:
    """
    Small reward for arguments that reference specific facts from the case.

    Heuristic: counts how many significant words from the case facts appear
    in the argument. Returns config.grounding_bonus if above threshold.
    """
    if config.grounding_bonus == 0.0:
        return 0.0

    # Build a set of significant words from case facts (>4 chars, not stopwords)
    stopwords = {
        "that", "this", "with", "from", "they", "their", "have", "been",
        "were", "which", "court", "case", "legal", "argument", "argued",
    }
    fact_words = set(
        w.lower() for w in re.findall(r"\b\w{5,}\b", case.facts_summary)
        if w.lower() not in stopwords
    )

    arg_words = set(
        w.lower() for w in re.findall(r"\b\w{5,}\b", argument)
    )

    overlap = len(fact_words & arg_words)
    threshold = max(3, len(fact_words) * 0.05)  # At least 5% overlap

    return config.grounding_bonus if overlap >= threshold else 0.0


def compute_repetition_penalty(
    argument: str,
    prior_arguments: list[str],
    config: RewardConfig,
) -> float:
    """
    Penalty for arguments that heavily repeat a prior argument by the same agent.

    Uses a simple Jaccard similarity heuristic on word sets.
    """
    if config.repetition_penalty == 0.0 or not prior_arguments:
        return 0.0

    arg_words = set(re.findall(r"\b\w+\b", argument.lower()))
    if not arg_words:
        return 0.0

    for prior in prior_arguments:
        prior_words = set(re.findall(r"\b\w+\b", prior.lower()))
        if not prior_words:
            continue
        intersection = len(arg_words & prior_words)
        union = len(arg_words | prior_words)
        jaccard = intersection / union if union > 0 else 0.0
        if jaccard > 0.7:  # Very similar to a prior argument
            return config.repetition_penalty

    return 0.0


class RewardEngine:
    """
    Computes per-agent rewards at episode termination.

    Usage:
        engine = RewardEngine(config.reward)

        # During episode, optionally accumulate shaped rewards:
        engine.add_shaped_reward("prosecutor", turn_bonus)

        # At episode end:
        rewards = engine.compute_episode_rewards(
            verdict_text, case, prosecutor_args, defense_args
        )
        engine.reset()
    """

    def __init__(self, config: RewardConfig):
        self.config = config
        self._shaped: dict[str, float] = {
            "prosecutor": 0.0,
            "defense": 0.0,
            "judge": 0.0,
        }

    def reset(self):
        """Reset shaped reward accumulators for a new episode."""
        for k in self._shaped:
            self._shaped[k] = 0.0

    def add_shaped_reward(self, agent: str, reward: float):
        """Accumulate a shaped reward for an agent during an episode."""
        if agent in self._shaped:
            self._shaped[agent] += reward

    def compute_turn_shaped_rewards(
        self,
        agent: str,
        argument: str,
        case: CaseRecord,
        prior_same_agent_args: list[str],
    ) -> float:
        """
        Compute and accumulate shaped rewards for a single turn.

        Call this after each agent turn during rollout.
        Returns the total shaped reward for this turn.
        """
        bonus = compute_grounding_bonus(argument, case, self.config)
        penalty = compute_repetition_penalty(argument, prior_same_agent_args, self.config)
        total = bonus + penalty
        self.add_shaped_reward(agent, total)
        return total

    def compute_episode_rewards(
        self,
        verdict_text: str,
        case: CaseRecord,
    ) -> EpisodeRewards:
        """
        Compute final per-agent rewards at episode end.

        Args:
            verdict_text: Raw text output from the Judge agent.
            case: The case record (used to look up historical outcome).

        Returns:
            EpisodeRewards with final rewards for all three agents.
        """
        ruling, confidence, rationale = parse_judge_verdict(verdict_text)

        # ── Win/loss rewards ───────────────────────────────────────────────
        if ruling == "prosecution_wins":
            prosecutor_base = self.config.win_reward
            defense_base = self.config.loss_reward
        else:
            prosecutor_base = self.config.loss_reward
            defense_base = self.config.win_reward

        # ── Judge correctness reward ───────────────────────────────────────
        actual_outcome = case.actual_outcome
        judge_correct = False

        if actual_outcome == Outcome.PROSECUTION_WINS:
            judge_correct = (ruling == "prosecution_wins")
        elif actual_outcome == Outcome.DEFENSE_WINS:
            judge_correct = (ruling == "defense_wins")
        else:
            # Mixed or unknown outcome — Judge gets neutral reward
            judge_base = 0.0
            judge_correct = False

        if actual_outcome in (Outcome.PROSECUTION_WINS, Outcome.DEFENSE_WINS):
            judge_base = (
                self.config.judge_correct_reward
                if judge_correct
                else self.config.judge_wrong_reward
            )
        else:
            judge_base = 0.0

        # ── Add shaped rewards ─────────────────────────────────────────────
        prosecutor_total = prosecutor_base + self._shaped["prosecutor"]
        defense_total = defense_base + self._shaped["defense"]
        judge_total = judge_base + self._shaped["judge"]

        return EpisodeRewards(
            prosecutor=prosecutor_total,
            defense=defense_total,
            judge=judge_total,
            judge_ruling=ruling,
            judge_confidence=confidence,
            judge_correct=judge_correct,
            outcome_notes=rationale,
        )
