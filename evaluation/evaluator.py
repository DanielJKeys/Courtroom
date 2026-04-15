"""
evaluation/evaluator.py — Held-out evaluation harness.

Runs the Judge and debater agents against the held-out eval set
and computes accuracy, calibration, and argument quality metrics.

Key metrics:
  - Judge accuracy: % of cases where Judge ruling matches historical outcome
  - Calibration: does judge confidence correlate with correctness?
  - Debate quality: argument length, factual grounding rate
  - Win rates: prosecution vs. defense win rates over time
"""

from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ai_courtroom.agents.agent_pool import AgentPool
from ai_courtroom.config import Config, DEFAULT_CONFIG
from ai_courtroom.data.case_db import CaseDatabase
from ai_courtroom.data.schema import CaseRecord, Domain, Outcome
from ai_courtroom.env.courtroom_env import CourtRoomEnv

logger = logging.getLogger(__name__)


@dataclass
class EvalResult:
    case_id: str
    case_title: str
    domain: str
    actual_outcome: str
    judge_ruling: str
    judge_confidence: float
    judge_correct: bool
    n_turns: int
    prosecutor_win: bool
    curriculum_stage: int


@dataclass
class EvalSummary:
    n_cases: int = 0
    judge_accuracy: float = 0.0
    judge_accuracy_by_domain: dict[str, float] = field(default_factory=dict)
    judge_accuracy_by_stage: dict[int, float] = field(default_factory=dict)
    prosecution_win_rate: float = 0.0
    avg_confidence_correct: float = 0.0
    avg_confidence_wrong: float = 0.0
    ece: float = 0.0          # Expected Calibration Error
    avg_turns: float = 0.0
    results: list[EvalResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "n_cases": self.n_cases,
            "judge_accuracy": round(self.judge_accuracy, 4),
            "judge_accuracy_by_domain": {
                k: round(v, 4) for k, v in self.judge_accuracy_by_domain.items()
            },
            "judge_accuracy_by_stage": {
                str(k): round(v, 4)
                for k, v in self.judge_accuracy_by_stage.items()
            },
            "prosecution_win_rate": round(self.prosecution_win_rate, 4),
            "avg_confidence_correct": round(self.avg_confidence_correct, 4),
            "avg_confidence_wrong": round(self.avg_confidence_wrong, 4),
            "expected_calibration_error": round(self.ece, 4),
            "avg_turns": round(self.avg_turns, 2),
        }

    def print_summary(self) -> None:
        print(f"\n{'='*55}")
        print(f"  EVALUATION SUMMARY  ({self.n_cases} cases)")
        print(f"{'='*55}")
        print(f"  Judge Accuracy:           {self.judge_accuracy:.1%}")
        print(f"  Prosecution Win Rate:     {self.prosecution_win_rate:.1%}")
        print(f"  Avg Confidence (Correct): {self.avg_confidence_correct:.3f}")
        print(f"  Avg Confidence (Wrong):   {self.avg_confidence_wrong:.3f}")
        print(f"  Calibration Error (ECE):  {self.ece:.4f}")
        print(f"  Avg Turns Per Episode:    {self.avg_turns:.1f}")

        if self.judge_accuracy_by_domain:
            print(f"\n  Accuracy by Domain:")
            for domain, acc in sorted(
                self.judge_accuracy_by_domain.items(), key=lambda x: -x[1]
            ):
                print(f"    {domain:<25} {acc:.1%}")

        if self.judge_accuracy_by_stage:
            print(f"\n  Accuracy by Curriculum Stage:")
            labels = {
                1: "Stage 1 (clear-cut)",
                2: "Stage 2 (contested)",
                3: "Stage 3 (hard)",
            }
            for stage, acc in sorted(self.judge_accuracy_by_stage.items()):
                print(f"    {labels.get(stage, str(stage)):<25} {acc:.1%}")
        print(f"{'='*55}\n")


def _compute_ece(results: list[EvalResult], n_bins: int = 10) -> float:
    """
    Expected Calibration Error.

    Bins predictions by confidence and checks whether confidence matches
    actual accuracy within each bin. Lower ECE = better calibrated.
    """
    if not results:
        return 0.0

    bins: dict[int, list[bool]] = defaultdict(list)
    for r in results:
        bin_idx = min(int(r.judge_confidence * n_bins), n_bins - 1)
        bins[bin_idx].append(r.judge_correct)

    ece = 0.0
    n = len(results)
    for bin_idx, corrects in bins.items():
        bin_confidence = (bin_idx + 0.5) / n_bins
        bin_accuracy = sum(corrects) / len(corrects)
        ece += (len(corrects) / n) * abs(bin_accuracy - bin_confidence)

    return ece


class Evaluator:
    """
    Runs the current agent pool against the held-out eval set and
    computes accuracy and calibration metrics.

    Usage:
        evaluator = Evaluator(pool, case_db, config)
        summary = evaluator.evaluate(n_cases=200)
        summary.print_summary()
        evaluator.save_results("logs/eval_episode_5000.json", summary)
    """

    def __init__(
        self,
        pool: AgentPool,
        case_db: CaseDatabase,
        config: Config = DEFAULT_CONFIG,
    ):
        self.pool = pool
        self.case_db = case_db
        self.config = config
        # Each evaluation episode must pin the specific eval case,
        # so we pass it through env.reset(options={"case": case}).
        self.env = CourtRoomEnv(case_db, config)

    def evaluate(
        self,
        n_cases: Optional[int] = None,
        verbose: bool = True,
    ) -> EvalSummary:
        """
        Run evaluation on the held-out eval set.

        Args:
            n_cases: Number of cases to evaluate. None = entire eval set.
            verbose: If True, log per-case results.

        Returns:
            EvalSummary with all metrics.
        """
        self.pool.eval_mode()
        results: list[EvalResult] = []
        evaluated = 0

        for batch in self.case_db.iter_eval(batch_size=16):
            if n_cases and evaluated >= n_cases:
                break

            for case in batch:
                if n_cases and evaluated >= n_cases:
                    break

                try:
                    result = self._evaluate_case(case)
                    results.append(result)
                    evaluated += 1

                    if verbose:
                        status = "✓" if result.judge_correct else "✗"
                        logger.info(
                            f"{status} [{result.domain}] {result.case_title[:50]} | "
                            f"actual={result.actual_outcome} "
                            f"ruling={result.judge_ruling} "
                            f"conf={result.judge_confidence:.2f}"
                        )
                except Exception as e:
                    logger.error(f"Eval error on {case.case_id}: {e}", exc_info=True)

        return self._compute_summary(results)

    def _evaluate_case(self, case: CaseRecord) -> EvalResult:
        """
        Run one episode pinned to a specific case and return an EvalResult.

        The case is injected via env.reset(options={"case": case}) so the
        evaluator always measures the agents on the exact held-out case,
        not a randomly sampled one.
        """
        # Override the env's sampling by pinning this specific case
        self.env.reset(options={"case": case})

        # Run the full episode using the collector's generation loop,
        # but since env is already reset we drive it manually here to
        # avoid a double-reset inside collect_episode.
        while self.env.agents:
            agent = self.env.agent_selection
            obs, _, terminated, truncated, _ = self.env.last()

            if terminated or truncated:
                self.env.step(None)
                continue

            response = self.pool.generate(
                agent=agent,
                system_prompt=obs["system"],
                user_prompt=obs["prompt"],
            )
            self.env.step(response)

        er = self.env.last_episode_rewards
        ruling = er.judge_ruling if er else "defense_wins"
        confidence = er.judge_confidence if er else 0.5
        correct = er.judge_correct if er else False
        n_turns = self.env.turn_number

        return EvalResult(
            case_id=case.case_id,
            case_title=case.title,
            domain=case.domain.value,
            actual_outcome=case.actual_outcome.value,
            judge_ruling=ruling,
            judge_confidence=confidence,
            judge_correct=correct,
            n_turns=n_turns,
            prosecutor_win=(ruling == "prosecution_wins"),
            curriculum_stage=case.curriculum_stage.value,
        )

    def _compute_summary(self, results: list[EvalResult]) -> EvalSummary:
        if not results:
            return EvalSummary()

        n = len(results)
        correct = [r for r in results if r.judge_correct]
        wrong = [r for r in results if not r.judge_correct]

        domain_groups: dict[str, list[bool]] = defaultdict(list)
        for r in results:
            domain_groups[r.domain].append(r.judge_correct)
        domain_accuracy = {
            d: sum(vals) / len(vals)
            for d, vals in domain_groups.items()
        }

        stage_groups: dict[int, list[bool]] = defaultdict(list)
        for r in results:
            stage_groups[r.curriculum_stage].append(r.judge_correct)
        stage_accuracy = {
            s: sum(vals) / len(vals)
            for s, vals in stage_groups.items()
        }

        return EvalSummary(
            n_cases=n,
            judge_accuracy=len(correct) / n,
            judge_accuracy_by_domain=domain_accuracy,
            judge_accuracy_by_stage=stage_accuracy,
            prosecution_win_rate=sum(r.prosecutor_win for r in results) / n,
            avg_confidence_correct=(
                sum(r.judge_confidence for r in correct) / len(correct)
                if correct else 0.0
            ),
            avg_confidence_wrong=(
                sum(r.judge_confidence for r in wrong) / len(wrong)
                if wrong else 0.0
            ),
            ece=_compute_ece(results),
            avg_turns=sum(r.n_turns for r in results) / n,
            results=results,
        )

    def save_results(self, path: str | Path, summary: EvalSummary) -> None:
        """Save evaluation results to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = summary.to_dict()
        data["cases"] = [
            {
                "case_id": r.case_id,
                "title": r.case_title,
                "domain": r.domain,
                "actual_outcome": r.actual_outcome,
                "judge_ruling": r.judge_ruling,
                "judge_confidence": r.judge_confidence,
                "judge_correct": r.judge_correct,
                "n_turns": r.n_turns,
            }
            for r in summary.results
        ]
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Eval results saved to {path}")
