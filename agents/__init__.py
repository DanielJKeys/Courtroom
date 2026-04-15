"""agents — LLM agent wrappers for the AI Courtroom.

AgentPool (requires torch/transformers) is NOT imported at package level
to avoid GPU dependencies in test and data-pipeline environments.

Import it directly when needed:
    from ai_courtroom.agents.agent_pool import AgentPool
"""
from ai_courtroom.agents.prosecutor import ProsecutorAgent
from ai_courtroom.agents.defense import DefenseAgent
from ai_courtroom.agents.judge import JudgeAgent

__all__ = ["ProsecutorAgent", "DefenseAgent", "JudgeAgent"]
