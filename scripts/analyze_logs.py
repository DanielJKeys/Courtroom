#!/usr/bin/env python3
"""
scripts/analyze_logs.py — Parse training logs and print/plot learning curves.

Reads the JSONL training log produced by trainer.py and outputs:
  - Console summary table (key metrics at regular intervals)
  - ASCII sparklines for quick terminal inspection
  - Optional matplotlib plots saved to logs/plots/

Usage:
    # Console summary only (no matplotlib needed):
    python scripts/analyze_logs.py

    # With plots:
    python scripts/analyze_logs.py --plot

    # Specific log file:
    python scripts/analyze_logs.py --log logs/training_log.jsonl

    # Compare two runs:
    python scripts/analyze_logs.py --log run1/training_log.jsonl run2/training_log.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).parent.parent))


# ── ASCII sparkline ───────────────────────────────────────────────────────────

_SPARKS = "▁▂▃▄▅▆▇█"

def sparkline(values: list[float], width: int = 20) -> str:
    """Render a list of floats as a compact ASCII sparkline string."""
    if not values:
        return "─" * width
    # Downsample or upsample to `width` points
    n = len(values)
    if n > width:
        step = n / width
        values = [values[int(i * step)] for i in range(width)]
    elif n < width:
        values = values + [values[-1]] * (width - n)

    lo, hi = min(values), max(values)
    span = hi - lo or 1.0
    chars = [
        _SPARKS[min(7, int((v - lo) / span * 8))]
        for v in values
    ]
    return "".join(chars)


# ── Log loading ───────────────────────────────────────────────────────────────

def load_log(path: Path) -> list[dict]:
    """Load a JSONL training log into a list of dicts."""
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records


# ── Summary table ─────────────────────────────────────────────────────────────

def print_summary(records: list[dict], label: str = "", interval: int = 10) -> None:
    """Print a formatted summary table sampled every `interval` log entries."""
    if not records:
        print("No log records found.")
        return

    header = f"{'Episode':>8}  {'J_acc':>7}  {'P_win':>6}  {'P_rew':>6}  {'D_rew':>6}  {'J_rew':>6}  {'P_loss':>8}  {'D_loss':>8}"
    sep = "─" * len(header)

    title = f"  Training Log{' — ' + label if label else ''}"
    print(f"\n{title}")
    print(sep)
    print(header)
    print(sep)

    sampled = records[::max(1, len(records) // 50)]  # ~50 rows
    for r in sampled:
        ep    = r.get("episode", 0)
        jacc  = r.get("judge_correct_rate", 0.0)
        pwin  = r.get("prosecution_win_rate", 0.0)
        rews  = r.get("avg_rewards", {})
        prew  = rews.get("prosecutor", 0.0)
        drew  = rews.get("defense", 0.0)
        jrew  = rews.get("judge", 0.0)
        losses = r.get("losses", {})
        ploss = losses.get("prosecutor", 0.0)
        dloss = losses.get("defense", 0.0)
        print(
            f"{ep:>8,}  {jacc:>7.1%}  {pwin:>6.1%}  "
            f"{prew:>6.3f}  {drew:>6.3f}  {jrew:>6.3f}  "
            f"{ploss:>8.5f}  {dloss:>8.5f}"
        )

    print(sep)

    # Aggregate stats
    j_accs   = [r.get("judge_correct_rate", 0.0) for r in records]
    p_losses = [r.get("losses", {}).get("prosecutor", 0.0) for r in records if r.get("losses", {}).get("prosecutor")]
    d_losses = [r.get("losses", {}).get("defense", 0.0) for r in records if r.get("losses", {}).get("defense")]

    if j_accs:
        best_ep = records[j_accs.index(max(j_accs))].get("episode", 0)
        print(f"\n  Peak judge accuracy: {max(j_accs):.1%}  (episode {best_ep:,})")
        print(f"  Final judge accuracy: {j_accs[-1]:.1%}")
        print(f"  Trend (last 20%): {_trend(j_accs)}")

    print(f"\n  Sparklines (last {len(j_accs)} episodes):")
    print(f"  Judge accuracy:    {sparkline(j_accs)}")
    if p_losses:
        print(f"  Prosecutor loss:   {sparkline(p_losses)}")
    if d_losses:
        print(f"  Defense loss:      {sparkline(d_losses)}")

    elapsed = records[-1].get("elapsed_s", 0)
    total_ep = records[-1].get("episode", 0)
    eps_per_hr = total_ep / max(1, elapsed) * 3600
    print(f"\n  Total episodes: {total_ep:,}  |  Elapsed: {elapsed/3600:.1f}h  |  "
          f"Speed: {eps_per_hr:.0f} ep/hr")
    print()


def _trend(values: list[float]) -> str:
    """Return '↑ improving', '↓ degrading', or '→ stable' based on last 20%."""
    n = max(1, len(values) // 5)
    recent = values[-n:]
    earlier = values[-2*n:-n] if len(values) >= 2*n else values[:n]
    if not earlier or not recent:
        return "→ stable"
    delta = sum(recent) / len(recent) - sum(earlier) / len(earlier)
    if delta > 0.01:
        return f"↑ improving (+{delta:.1%})"
    elif delta < -0.01:
        return f"↓ degrading ({delta:.1%})"
    return f"→ stable ({delta:+.1%})"


# ── Eval log summary ──────────────────────────────────────────────────────────

def print_eval_summaries(log_dir: Path) -> None:
    """Find and print all eval checkpoint JSONs from the log directory."""
    eval_files = sorted(log_dir.glob("eval_ep*.json"))
    if not eval_files:
        return

    print(f"\n  Eval Checkpoints ({len(eval_files)} found)")
    print("  " + "─" * 55)
    print(f"  {'Episode':>10}  {'J_acc':>7}  {'P_win':>6}  {'ECE':>6}  {'n':>5}")
    print("  " + "─" * 55)

    for fp in eval_files[-20:]:  # Last 20
        try:
            data = json.loads(fp.read_text())
            ep_str = fp.stem.replace("eval_ep", "")
            ep = int(ep_str) if ep_str.isdigit() else 0
            print(
                f"  {ep:>10,}  "
                f"{data.get('judge_accuracy', 0):>7.1%}  "
                f"{data.get('prosecution_win_rate', 0):>6.1%}  "
                f"{data.get('expected_calibration_error', 0):>6.4f}  "
                f"{data.get('n_cases', 0):>5}"
            )
        except Exception:
            pass
    print()


# ── Optional matplotlib plots ─────────────────────────────────────────────────

def plot_curves(records: list[dict], output_dir: Path, label: str = "") -> None:
    """Generate and save training curve plots using matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed — skipping plots. Run: pip install matplotlib")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    episodes = [r.get("episode", i) for i, r in enumerate(records)]
    j_accs   = [r.get("judge_correct_rate", 0.0) for r in records]
    p_wins   = [r.get("prosecution_win_rate", 0.0) for r in records]
    p_rews   = [r.get("avg_rewards", {}).get("prosecutor", 0.0) for r in records]
    d_rews   = [r.get("avg_rewards", {}).get("defense", 0.0) for r in records]
    j_rews   = [r.get("avg_rewards", {}).get("judge", 0.0) for r in records]
    p_losses = [r.get("losses", {}).get("prosecutor", 0.0) for r in records]
    d_losses = [r.get("losses", {}).get("defense", 0.0) for r in records]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"AI Courtroom Training Curves{' — ' + label if label else ''}", fontsize=14)

    # ── Judge accuracy ────────────────────────────────────────────────────
    ax = axes[0, 0]
    ax.plot(episodes, j_accs, color="#2E5F8A", linewidth=1.5, label="Judge accuracy")
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, label="Random baseline")
    ax.axhline(0.68, color="orange", linestyle=":", linewidth=0.8, label="Human expert ~68%")
    ax.set_title("Judge Accuracy vs. Historical Outcome")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ── Win rates ─────────────────────────────────────────────────────────
    ax = axes[0, 1]
    ax.plot(episodes, p_wins, color="#C0392B", linewidth=1.5, label="Prosecution win rate")
    ax.plot(episodes, [1 - p for p in p_wins], color="#27AE60", linewidth=1.5,
            label="Defense win rate", linestyle="--")
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, label="50/50")
    ax.set_title("Prosecution vs. Defense Win Rate")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Win rate")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ── Average rewards ───────────────────────────────────────────────────
    ax = axes[1, 0]
    ax.plot(episodes, _smooth(p_rews), color="#C0392B", linewidth=1.5, label="Prosecutor")
    ax.plot(episodes, _smooth(d_rews), color="#27AE60", linewidth=1.5, label="Defense")
    ax.plot(episodes, _smooth(j_rews), color="#8E44AD", linewidth=1.5, label="Judge")
    ax.set_title("Average Rewards per Agent")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Avg reward")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ── Policy losses ─────────────────────────────────────────────────────
    ax = axes[1, 1]
    if any(v != 0.0 for v in p_losses):
        ax.plot(episodes, _smooth(p_losses), color="#C0392B", linewidth=1.5, label="Prosecutor loss")
    if any(v != 0.0 for v in d_losses):
        ax.plot(episodes, _smooth(d_losses), color="#27AE60", linewidth=1.5, label="Defense loss")
    ax.set_title("Policy Loss")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Loss")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out_path = output_dir / f"training_curves{'_' + label if label else ''}.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved: {out_path}")


def _smooth(values: list[float], window: int = 20) -> list[float]:
    """Apply a simple moving average for plot smoothing."""
    result = []
    for i, v in enumerate(values):
        start = max(0, i - window // 2)
        end = min(len(values), i + window // 2)
        result.append(sum(values[start:end]) / (end - start))
    return result


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Analyze AI Courtroom training logs")
    parser.add_argument(
        "--log", nargs="+",
        default=None,
        help="Path(s) to training_log.jsonl files. Defaults to logs/training_log.jsonl",
    )
    parser.add_argument("--plot", action="store_true", help="Generate matplotlib plots")
    parser.add_argument(
        "--plot-dir", type=Path, default=Path("logs/plots"),
        help="Directory for saved plots (default: logs/plots/)",
    )
    args = parser.parse_args()

    log_paths = args.log or ["logs/training_log.jsonl"]

    for i, log_path_str in enumerate(log_paths):
        log_path = Path(log_path_str)
        if not log_path.exists():
            print(f"Log not found: {log_path}")
            continue

        label = log_path.parent.name if len(log_paths) > 1 else ""
        records = load_log(log_path)

        if not records:
            print(f"No records in {log_path}")
            continue

        print_summary(records, label=label)
        print_eval_summaries(log_path.parent)

        if args.plot:
            plot_curves(records, output_dir=args.plot_dir, label=label)


if __name__ == "__main__":
    main()
