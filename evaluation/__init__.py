"""evaluation — Held-out evaluation harness.

Evaluator requires torch (via AgentPool). Import directly:
    from courtroom.evaluation.evaluator import Evaluator, EvalSummary
"""
from courtroom.evaluation.evaluator import Evaluator, EvalSummary

__all__ = ["Evaluator", "EvalSummary"]
