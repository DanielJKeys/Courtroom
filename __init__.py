"""
courtroom — Multi-Agent Reinforcement Learning Courtroom System.

Three LLM agents (Prosecutor, Defense Attorney, Judge) train through
adversarial legal debate over historical court cases using a PettingZoo
AEC environment and GRPO-based reinforcement learning.

Quick start:
    from courtroom.config import Config
    from courtroom.data.case_db import CaseDatabase
    from courtroom.env.courtroom_env import CourtRoomEnv
    from courtroom.agents.agent_pool import AgentPool
    from courtroom.training.trainer import CourtroomTrainer

    trainer = CourtroomTrainer(Config(), db_path="data/cases.db")
    trainer.setup()
    trainer.train()
"""

__version__ = "0.1.0"
