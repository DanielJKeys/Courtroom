"""evaluation — Held-out evaluation harness.

Evaluator requires torch (via AgentPool). Import directly:
    from ai_courtroom.evaluation.evaluator import Evaluator, EvalSummary
"""
from ai_courtroom.evaluation.evaluator import Evaluator, EvalSummary

__all__ = ["Evaluator", "EvalSummary"]
