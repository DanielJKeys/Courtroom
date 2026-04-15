"""
ai_courtroom — Multi-Agent Reinforcement Learning Courtroom System.

Three LLM agents (Prosecutor, Defense Attorney, Judge) train through
adversarial legal debate over historical court cases using a PettingZoo
AEC environment and GRPO-based reinforcement learning.

Quick start:
    from ai_courtroom.config import Config
    from ai_courtroom.data.case_db import CaseDatabase
    from ai_courtroom.env.courtroom_env import CourtRoomEnv
    from ai_courtroom.agents.agent_pool import AgentPool
    from ai_courtroom.training.trainer import CourtroomTrainer

    trainer = CourtroomTrainer(Config(), db_path="data/cases.db")
    trainer.setup()
    trainer.train()
"""

__version__ = "0.1.0"
