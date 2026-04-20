"""
scripts/export.py — Export merged models for inference deployment.

Exports trained models by merging LoRA adapters into the base model.
Resulting models are standalone and don't require the base model for inference.

Usage:
    python -m scripts.export --checkpoint-dir checkpoints/best_judge --output-dir exports/judge_v1
    python -m scripts.export --checkpoint-dir checkpoints/latest --output-dir exports/latest
    python -m scripts.export --checkpoint-dir checkpoints/best_judge --output-dir exports/judge_v1 --agents prosecutor defense
"""

import argparse
import logging
from pathlib import Path

from courtroom.agents.agent_pool import AgentPool
from courtroom.config import DEFAULT_CONFIG

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(name)s — %(levelname)s — %(message)s",
)


def main():
    parser = argparse.ArgumentParser(
        description="Export merged models for inference deployment"
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        required=True,
        help="Path to checkpoint directory (e.g., checkpoints/best_judge)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Output directory for merged models",
    )
    parser.add_argument(
        "--agents",
        type=str,
        nargs="+",
        default=["prosecutor", "defense", "judge"],
        help="Which agents to export (default: all)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config.yaml (optional)",
    )

    args = parser.parse_args()

    # Validate paths
    checkpoint_path = Path(args.checkpoint_dir)
    if not checkpoint_path.exists():
        logger.error(f"Checkpoint directory not found: {checkpoint_path}")
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    output_path = Path(args.output_dir)

    # Load config
    config = DEFAULT_CONFIG
    if args.config:
        try:
            import yaml
            with open(args.config) as f:
                cfg_dict = yaml.safe_load(f)
            logger.info(f"Loaded config from {args.config}")
        except Exception as e:
            logger.warning(f"Failed to load config: {e}, using defaults")

    # Export models
    logger.info(
        f"Exporting models from {checkpoint_path} to {output_path}"
    )
    logger.info(f"Agents: {', '.join(args.agents)}")

    pool = AgentPool(config)
    pool.load()

    pool.export_merged_model(
        checkpoint_dir=str(checkpoint_path),
        output_dir=str(output_path),
        agents=args.agents,
    )

    logger.info("✅ Export complete!")
    logger.info(f"📁 Models saved to: {output_path}")

    # Print usage info
    print("\n" + "=" * 70)
    print("✅ Export Complete!")
    print("=" * 70)
    print(f"📁 Location: {output_path}")
    print("\nYou can now use these models for inference:")
    for agent in args.agents:
        print(f"\n  # Load {agent} model:")
        print(f"  from transformers import AutoModelForCausalLM, AutoTokenizer")
        print(f"  model = AutoModelForCausalLM.from_pretrained('{output_path}/agent_{agent}')")
        print(f"  tokenizer = AutoTokenizer.from_pretrained('{output_path}/agent_{agent}')")
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
