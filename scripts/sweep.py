"""
scripts/sweep.py — Run hyperparameter sweeps for systematic tuning.

Runs multiple training experiments with different hyperparameter configurations
and tracks results for comparison.

Usage:
    # Simple 2x2 grid search
    python -m scripts.sweep --sweep-config sweep_config.yaml --output-dir sweeps/exp1

    # Dry run (show configs without training)
    python -m scripts.sweep --sweep-config sweep_config.yaml --dry-run

Example sweep_config.yaml:
    ---
    experiments:
      - name: "lr_1e-4"
        config:
          train.learning_rate: 1e-4

      - name: "lr_1e-5"
        config:
          train.learning_rate: 1e-5

      - name: "batch_8_lr_1e-4"
        config:
          train.batch_size: 8
          train.learning_rate: 1e-4
"""

import argparse
import json
import logging
import shutil
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import yaml

from courtroom.config import Config, DEFAULT_CONFIG
from courtroom.training.trainer import CourtroomTrainer

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(name)s — %(levelname)s — %(message)s",
)


def set_nested_dict(obj: Any, path: str, value: Any) -> None:
    """Set a nested attribute using dot notation."""
    parts = path.split(".")
    current = obj

    # Navigate to parent
    for part in parts[:-1]:
        if hasattr(current, part):
            current = getattr(current, part)
        else:
            raise AttributeError(f"Cannot set {path}: {part} not found on {type(current)}")

    # Set final attribute
    final_key = parts[-1]
    if not hasattr(current, final_key):
        raise AttributeError(f"Cannot set {path}: {final_key} not found on {type(current)}")

    setattr(current, final_key, value)


def create_config_variant(base_config: Config, overrides: dict) -> Config:
    """Create a new config with the given overrides."""
    # Convert to dict, apply overrides, convert back
    config_dict = asdict(base_config)

    for key_path, value in overrides.items():
        parts = key_path.split(".")
        d = config_dict
        for part in parts[:-1]:
            if part not in d:
                d[part] = {}
            d = d[part]
        d[parts[-1]] = value

    # Reconstruct config object (simplified - in practice you'd need proper reconstruction)
    config = replace(base_config)
    for key_path, value in overrides.items():
        try:
            set_nested_dict(config, key_path, value)
        except Exception as e:
            logger.warning(f"Could not set {key_path}: {e}")

    return config


def load_sweep_config(config_path: str) -> list[dict]:
    """Load sweep configuration from YAML file."""
    with open(config_path) as f:
        data = yaml.safe_load(f)

    if "experiments" not in data:
        raise ValueError("Sweep config must contain 'experiments' key")

    return data["experiments"]


def main():
    parser = argparse.ArgumentParser(
        description="Run hyperparameter sweeps"
    )
    parser.add_argument(
        "--sweep-config",
        type=str,
        required=True,
        help="Path to sweep configuration YAML file",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="sweeps/default",
        help="Directory to save sweep results",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show configurations without training",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Override max_episodes for sweep (useful for quick testing)",
    )
    parser.add_argument(
        "--base-config",
        type=str,
        default=None,
        help="Path to base config.yaml (optional)",
    )

    args = parser.parse_args()

    # Validate sweep config
    sweep_path = Path(args.sweep_config)
    if not sweep_path.exists():
        logger.error(f"Sweep config not found: {sweep_path}")
        sys.exit(1)

    # Load sweep experiments
    experiments = load_sweep_config(str(sweep_path))
    logger.info(f"Loaded {len(experiments)} experiments from {sweep_path}")

    # Setup output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create results tracking
    results = {
        "sweep_config": str(sweep_path),
        "output_dir": str(output_dir),
        "experiments": [],
    }

    # Run each experiment
    for exp_idx, experiment in enumerate(experiments, 1):
        exp_name = experiment.get("name", f"exp_{exp_idx:03d}")
        overrides = experiment.get("config", {})

        logger.info(f"\n{'='*70}")
        logger.info(f"Experiment {exp_idx}/{len(experiments)}: {exp_name}")
        logger.info(f"{'='*70}")

        # Print configuration
        logger.info("Configuration overrides:")
        for key, value in overrides.items():
            logger.info(f"  {key}: {value}")

        if args.dry_run:
            logger.info("[DRY RUN] Skipping training")
            results["experiments"].append({
                "name": exp_name,
                "status": "dry_run",
                "config_overrides": overrides,
            })
            continue

        try:
            # Create config variant
            config = DEFAULT_CONFIG
            if args.base_config:
                # Load custom base config if provided
                try:
                    import yaml
                    with open(args.base_config) as f:
                        cfg_dict = yaml.safe_load(f)
                    logger.info(f"Loaded base config from {args.base_config}")
                except Exception as e:
                    logger.warning(f"Could not load base config: {e}, using defaults")

            # Apply overrides
            for key, value in overrides.items():
                set_nested_dict(config, key, value)

            # Override max_episodes if specified
            if args.max_episodes:
                config.train.max_episodes = args.max_episodes

            # Create experiment directory
            exp_dir = output_dir / exp_name
            exp_dir.mkdir(parents=True, exist_ok=True)

            # Save config used for this experiment
            with open(exp_dir / "config.json", "w") as f:
                json.dump(asdict(config), f, indent=2, default=str)

            # Run training
            logger.info(f"Training {exp_name}...")
            trainer = CourtroomTrainer(config)
            trainer.setup()

            # Save checkpoints to experiment directory
            checkpoints_dir = exp_dir / "checkpoints"
            try:
                shutil.rmtree(checkpoints_dir, ignore_errors=True)
            except:
                pass

            # Train
            trainer.train(resume_from=None)

            # Save results
            result = {
                "name": exp_name,
                "status": "completed",
                "config_overrides": overrides,
                "checkpoint_dir": str(exp_dir / "checkpoints"),
                "best_judge_accuracy": trainer.best_judge_accuracy,
                "best_avg_reward": trainer.best_avg_reward,
            }

            logger.info(f"✓ {exp_name} complete:")
            logger.info(f"  Best judge accuracy: {trainer.best_judge_accuracy:.1%}")
            logger.info(f"  Best avg reward: {trainer.best_avg_reward:.3f}")

            results["experiments"].append(result)

        except KeyboardInterrupt:
            logger.info(f"⚠ Experiment interrupted: {exp_name}")
            results["experiments"].append({
                "name": exp_name,
                "status": "interrupted",
                "config_overrides": overrides,
            })
            break

        except Exception as e:
            logger.error(f"✗ Experiment failed: {exp_name}", exc_info=True)
            results["experiments"].append({
                "name": exp_name,
                "status": "failed",
                "config_overrides": overrides,
                "error": str(e),
            })

    # Save sweep results
    results_file = output_dir / "sweep_results.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"\n{'='*70}")
    logger.info("✅ Sweep Complete!")
    logger.info(f"{'='*70}")
    logger.info(f"📊 Results saved to: {results_file}")

    # Summary table
    if results["experiments"]:
        print("\nExperiment Summary:")
        print("-" * 70)
        print(f"{'Name':<20} {'Status':<15} {'Judge Acc':<15} {'Avg Reward':<15}")
        print("-" * 70)

        for exp in results["experiments"]:
            judge_acc = exp.get("best_judge_accuracy", 0)
            avg_reward = exp.get("best_avg_reward", 0)
            status = exp.get("status", "unknown")

            judge_acc_str = f"{judge_acc:.1%}" if judge_acc else "N/A"
            avg_reward_str = f"{avg_reward:.3f}" if avg_reward else "N/A"

            print(
                f"{exp['name']:<20} {status:<15} {judge_acc_str:<15} {avg_reward_str:<15}"
            )

        print("-" * 70)


if __name__ == "__main__":
    main()
