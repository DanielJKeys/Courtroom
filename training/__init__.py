"""training — GRPO trainer, rollout buffer, and league play.

Heavy imports (torch, transformers) are deferred — import submodules
directly to avoid loading GPU dependencies in test environments.

    from ai_courtroom.training.rollout_buffer import RolloutBuffer  # no torch
    from ai_courtroom.training.league import LeagueManager          # no torch
    from ai_courtroom.training.trainer import CourtroomTrainer      # requires torch
"""
# Do NOT import CourtroomTrainer at package level — it imports torch,
# which forces GPU dependencies even when only rollout_buffer is needed.
from ai_courtroom.training.rollout_buffer import RolloutBuffer, MultiAgentRolloutBuffer
from ai_courtroom.training.league import LeagueManager

__all__ = ["RolloutBuffer", "MultiAgentRolloutBuffer", "LeagueManager"]
