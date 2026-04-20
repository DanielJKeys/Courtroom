"""agents — LLM agent wrappers for the AI Courtroom.

AgentPool (requires torch/transformers) is NOT imported at package level
to avoid GPU dependencies in test and data-pipeline environments.

Import it directly when needed:
    from courtroom.agents.agent_pool import AgentPool
"""
from .prosecutor import ProsecutorAgent
from .defense import DefenseAgent
from .judge import JudgeAgent

__all__ = ["ProsecutorAgent", "DefenseAgent", "JudgeAgent"]
