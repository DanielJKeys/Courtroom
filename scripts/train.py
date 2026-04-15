#!/usr/bin/env python3
"""
scripts/train.py — Main training entry point for the AI Courtroom system.

Examples:
    # Basic run using default config (requires data/cases.db):
    python scripts/train.py

    # With a YAML config override:
    python scripts/train.py --config config.yaml

    # Resume from checkpoint:
    python scripts/train.py --resume checkpoints/episode_5000/

    # Dry run (5 episodes, no GPU required — uses random stub responses):
    python scripts/train.py --dry-run --episodes 5

    # Evaluate only (no training):
    python scripts/train.py --eval-only --n-eval 100
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ai_courtroom.config import Config, DEFAULT_CONFIG, DB_PATH
from ai_courtroom.data.case_db import CaseDatabase


def parse_args():
    parser = argparse.ArgumentParser(
        description="AI Courtroom — Multi-Agent RL Training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config", type=Path, default=None,
        help="Path to a YAML config file (overrides defaults)",
    )
    parser.add_argument(
        "--db", type=Path, default=DB_PATH,
        help=f"Path to the case SQLite database (default: {DB_PATH})",
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to a checkpoint directory to resume training from",
    )
    parser.add_argument(
        "--episodes", type=int, default=None,
        help="Override max_episodes from config",
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help="Override batch_size (episodes per gradient update) from config",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Override base model ID (e.g. 'microsoft/phi-3-mini-4k-instruct')",
    )
    parser.add_argument(
        "--eval-only", action="store_true",
        help="Skip training; run evaluation only",
    )
    parser.add_argument(
        "--n-eval", type=int, default=None,
        help="Number of eval cases (default: full eval set)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help=(
            "Use stub (random) agents instead of loading a real model. "
            "Useful for testing the environment loop without a GPU."
        ),
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    parser.add_argument(
        "--no-wandb", action="store_true",
        help="Disable Weights & Biases logging",
    )
    return parser.parse_args()


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("logs/train.log", mode="a"),
        ],
    )


def build_config(args) -> Config:
    """Build a Config object from args and optional YAML file."""
    if args.config and args.config.exists():
        config = Config.from_yaml(args.config)
    else:
        config = Config()

    # Apply CLI overrides
    if args.episodes is not None:
        config.train.max_episodes = args.episodes
    if args.batch_size is not None:
        config.train.batch_size = args.batch_size
    if args.model is not None:
        config.model.base_model_id = args.model
    if args.no_wandb:
        config.wandb_project = None

    return config


def run_dry_run(config: Config, db_path: Path, n_episodes: int = 5) -> None:
    """
    Run the environment loop with stub agents (no GPU required).

    Useful for testing data loading, environment step logic, and
    reward computation without a real LLM.
    """
    from ai_courtroom.data.case_db import CaseDatabase
    from ai_courtroom.env.courtroom_env import CourtRoomEnv

    # Disable shaped rewards for dry-run — keeps reward output clean and
    # makes it obvious whether the env loop and reward engine are working.
    config.reward.grounding_bonus = 0.0
    config.reward.repetition_penalty = 0.0

    print("\n🔧 DRY RUN MODE — using stub agents (no LLM loaded)\n")

    db = CaseDatabase(db_path)
    stats = db.stats()
    if stats["total"] == 0:
        print(
            "❌ No cases in database. Run the data pipeline first:\n"
            "   python scripts/download_data.py --source scdb\n"
        )
        sys.exit(1)

    print(f"✓ Database: {stats['total']} cases ({stats['train']} train, {stats['eval']} eval)")

    env = CourtRoomEnv(db, config)

    for ep in range(n_episodes):
        env.reset()
        print(f"\n── Episode {ep + 1} ─────────────────────────────────────")
        print(f"   Case: {env.current_case.title}")
        print(f"   Domain: {env.current_case.domain.value}")
        print(f"   Outcome: {env.current_case.actual_outcome.value}")

        turn_count = 0
        while env.agents:
            agent = env.agent_selection
            obs, _, terminated, truncated, _ = env.last()

            if terminated or truncated:
                env.step(None)
                continue

            # Stub response based on agent role
            if agent == "judge":
                stub_action = (
                    "RULING: prosecution_wins\n"
                    "CONFIDENCE: 0.6\n"
                    "RATIONALE: The prosecution presented stronger factual arguments "
                    "and better addressed the key legal questions in this case."
                )
            elif agent == "prosecutor":
                stub_action = (
                    f"[Turn {turn_count + 1}] The prosecution argues that based on the "
                    f"case facts, the evidence clearly supports our position. "
                    f"The lower court's analysis was sound and should be upheld."
                )
            else:
                stub_action = (
                    f"[Turn {turn_count + 1}] The defense counters that the prosecution "
                    f"has failed to meet the requisite legal standard. "
                    f"The defendant's rights were clearly violated in this proceeding."
                )

            env.step(stub_action)
            turn_count += 1

        if env.last_episode_rewards:
            r = env.last_episode_rewards
            print(f"   Ruling: {r.judge_ruling} (correct={r.judge_correct})")
            print(f"   Rewards → P:{r.prosecutor:.2f}  D:{r.defense:.2f}  J:{r.judge:.2f}")
            print(f"   Debate turns: {env.turn_number}  (+ 1 judge verdict)")

    print(f"\n✓ Dry run complete ({n_episodes} episodes). Environment is working correctly.\n")


def main():
    args = parse_args()
    Path("logs").mkdir(exist_ok=True)
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)

    config = build_config(args)

    # ── Validate database ─────────────────────────────────────────────────────
    if not args.db.exists():
        print(
            f"\n❌ Database not found at {args.db}\n\n"
            "Run the data pipeline first to download and ingest cases:\n"
            "   python scripts/download_data.py --source scdb\n\n"
            "Then retry training.\n"
        )
        sys.exit(1)

    db = CaseDatabase(args.db)
    stats = db.stats()
    logger.info(
        f"Database loaded: {stats['total']} total cases, "
        f"{stats['train']} train, {stats['eval']} eval"
    )
    if stats["train"] < config.train.batch_size:
        print(
            f"\n⚠️  Only {stats['train']} training cases found "
            f"(batch_size={config.train.batch_size}). "
            "Consider downloading more data.\n"
        )

    # ── Dry run ───────────────────────────────────────────────────────────────
    if args.dry_run:
        run_dry_run(config, args.db, n_episodes=args.episodes or 5)
        return

    # ── Training ──────────────────────────────────────────────────────────────
    print(f"\n🏛  AI Courtroom Training")
    print(f"   Model:    {config.model.base_model_id}")
    print(f"   Episodes: {config.train.max_episodes:,}")
    print(f"   DB:       {args.db} ({stats['train']} train cases)")
    print(f"   Resume:   {args.resume or 'no'}\n")

    from ai_courtroom.training.trainer import CourtroomTrainer
    trainer = CourtroomTrainer(config=config, case_db=db)
    trainer.setup()

    if args.eval_only:
        logger.info("Eval-only mode: skipping training")
        from ai_courtroom.evaluation.evaluator import Evaluator
        evaluator = Evaluator(trainer.pool, db, config)
        summary = evaluator.evaluate(n_cases=args.n_eval, verbose=True)
        summary.print_summary()
        evaluator.save_results("logs/eval_standalone.json", summary)
        return

    trainer.train(resume_from=args.resume)

    # ── Final evaluation ──────────────────────────────────────────────────────
    logger.info("Training complete. Running final evaluation…")
    from ai_courtroom.evaluation.evaluator import Evaluator
    evaluator = Evaluator(trainer.pool, db, config)
    summary = evaluator.evaluate(verbose=True)
    summary.print_summary()
    evaluator.save_results("logs/eval_final.json", summary)


if __name__ == "__main__":
    main()
