"""
config.py — Centralized configuration for the AI Courtroom system.

All hyperparameters, paths, and model settings live here.
Override at runtime with environment variables or a YAML config file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ROOT_DIR = Path(__file__).parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
DB_PATH = DATA_DIR / "cases.db"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
LOG_DIR = ROOT_DIR / "logs"

for _d in (RAW_DATA_DIR, CHECKPOINT_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    # Base model — swap to a larger model for production runs
    base_model_id: str = "mistralai/Mistral-7B-Instruct-v0.3"

    # Quantization
    load_in_4bit: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"

    # LoRA — Prosecutor & Defense share these settings
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "v_proj"]
    )

    # Judge gets a slightly larger adapter — its task is harder
    judge_lora_rank: int = 32
    judge_lora_alpha: int = 64
    judge_lora_target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "v_proj", "o_proj"]
    )

    # Generation
    max_new_tokens_argument: int = 512   # Prosecutor / Defense turns
    max_new_tokens_verdict: int = 256    # Judge verdict
    temperature: float = 0.85
    top_p: float = 0.95
    do_sample: bool = True


# ---------------------------------------------------------------------------
# Environment configuration
# ---------------------------------------------------------------------------

@dataclass
class EnvConfig:
    max_turns: int = 20             # Total turns (10 per side)
    early_stop_confidence: float = 0.92  # Judge confidence threshold for early ruling
    use_early_stop: bool = True
    max_case_facts_tokens: int = 600     # Truncate facts to this length


# ---------------------------------------------------------------------------
# Reward configuration
# ---------------------------------------------------------------------------

@dataclass
class RewardConfig:
    win_reward: float = 1.0
    loss_reward: float = 0.0
    judge_correct_reward: float = 1.0
    judge_wrong_reward: float = -1.0

    # Optional dense / shaped rewards (set to 0.0 to disable)
    grounding_bonus: float = 0.05    # Per turn if argument cites case facts
    repetition_penalty: float = -0.1 # If argument repeats prior argument


# ---------------------------------------------------------------------------
# Training configuration
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    algorithm: Literal["grpo", "ppo"] = "grpo"

    # Rollout
    batch_size: int = 16            # Episodes per gradient update
    num_rollouts_per_update: int = 4  # GRPO group size
    max_episodes: int = 50_000

    # Optimiser
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    warmup_steps: int = 100

    # KL penalty against base model (prevents catastrophic drift)
    kl_coeff: float = 0.05

    # League play
    use_league_play: bool = True
    league_checkpoint_interval: int = 500   # Save checkpoint every N episodes
    league_pool_size: int = 5               # Keep N historical checkpoints
    league_mix_ratio: float = 0.3           # 30% of opponents from historical pool

    # Asymmetric update: Judge trains less frequently
    judge_update_interval: int = 5          # Update Judge every N episodes

    # Checkpointing
    save_interval: int = 2_000      # Save checkpoint every N episodes

    # Curriculum stages
    stage1_episodes: int = 1_000    # SCOTUS only — clear-cut cases
    stage2_episodes: int = 5_000    # Mixed sources — contested cases
    # Stage 3 = remaining episodes, hard cases + stage2 mix


# ---------------------------------------------------------------------------
# Data configuration
# ---------------------------------------------------------------------------

@dataclass
class DataConfig:
    # CourtListener
    courtlistener_base_url: str = "https://www.courtlistener.com/api/rest/v4"
    courtlistener_api_key: str = field(
        default_factory=lambda: os.getenv("COURTLISTENER_API_KEY", "")
    )

    # Harvard CAP
    cap_api_key: str = field(
        default_factory=lambda: os.getenv("CAP_API_KEY", "")
    )
    cap_base_url: str = "https://api.case.law/v1"

    # SCDB — no auth needed, direct file download
    scdb_download_url: str = (
        "http://scdb.wustl.edu/data/SCDB_2023_01_justiceCentered_Citation.csv.zip"
    )
    scdb_modern_url: str = (
        "http://scdb.wustl.edu/data/SCDB_2023_01_caseCentered_Citation.csv.zip"
    )

    # Oyez
    oyez_base_url: str = "https://api.oyez.org"

    # Curriculum sampling weights per stage
    stage1_sources: list[str] = field(
        default_factory=lambda: ["scdb"]
    )
    stage2_sources: list[str] = field(
        default_factory=lambda: ["scdb", "courtlistener", "cap"]
    )
    stage3_sources: list[str] = field(
        default_factory=lambda: ["courtlistener", "cap"]
    )

    # Domains to include (None = all)
    allowed_domains: list[str] | None = None

    # Held-out evaluation split
    eval_fraction: float = 0.1
    eval_seed: int = 42


# ---------------------------------------------------------------------------
# Top-level config object
# ---------------------------------------------------------------------------

@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)

    # Logging
    log_level: str = "INFO"
    wandb_project: str | None = "ai-courtroom"
    wandb_entity: str | None = None
    eval_interval: int = 1_000      # Evaluate every N episodes

    def __post_init__(self):
        # Coerce any sub-configs that were passed as plain dicts (e.g. from YAML)
        # back into their proper dataclass types.
        from dataclasses import fields as dc_fields
        for f in dc_fields(self):
            val = getattr(self, f.name)
            if isinstance(val, dict):
                expected_type = f.type if isinstance(f.type, type) else None
                if expected_type is not None and hasattr(expected_type, "__dataclass_fields__"):
                    setattr(self, f.name, expected_type(**val))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        """Load config from a YAML file, overriding defaults."""
        import yaml
        with open(path) as f:
            raw = yaml.safe_load(f)
        cfg = cls()
        for section, values in (raw or {}).items():
            if hasattr(cfg, section) and isinstance(values, dict):
                # Nested section (e.g. model.lora_rank)
                section_obj = getattr(cfg, section)
                for k, v in values.items():
                    if hasattr(section_obj, k):
                        setattr(section_obj, k, v)
            elif hasattr(cfg, section) and not isinstance(values, dict):
                # Top-level scalar (e.g. wandb_project, log_level, eval_interval)
                setattr(cfg, section, values)
        return cfg


# Default singleton — import this everywhere
DEFAULT_CONFIG = Config()
