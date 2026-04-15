#!/usr/bin/env python3
"""
scripts/inspect_episode.py — Run and inspect a single episode interactively.

Useful for:
  - Qualitative evaluation of argument quality
  - Debugging prompt construction
  - Demonstrating the system to stakeholders
  - Checking how a specific case is being argued

Usage:
    # Dry run (stub agents, no GPU needed):
    python scripts/inspect_episode.py --case-id <id> --dry-run

    # Real model from a checkpoint:
    python scripts/inspect_episode.py --case-id <id> --checkpoint checkpoints/episode_5000/

    # Random case from Stage 2:
    python scripts/inspect_episode.py --stage 2

    # Browse and pick a case interactively:
    python scripts/inspect_episode.py --search "fourth amendment"
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from ai_courtroom.config import Config, DB_PATH
from ai_courtroom.data.case_db import CaseDatabase
from ai_courtroom.data.schema import CaseRecord, CurriculumStage


# ── Formatting helpers ────────────────────────────────────────────────────────

def _box(title: str, content: str, width: int = 78, color_code: str = "") -> str:
    reset = "\033[0m" if color_code else ""
    top    = f"{color_code}┌─ {title} {'─' * max(0, width - len(title) - 4)}┐{reset}"
    bottom = f"{color_code}└{'─' * (width - 1)}┘{reset}"
    lines = []
    for para in content.split("\n"):
        wrapped = textwrap.wrap(para, width=width - 4) or [""]
        for ln in wrapped:
            lines.append(f"{color_code}│{reset}  {ln:<{width - 4}}  {color_code}│{reset}")
    return "\n".join([top] + lines + [bottom])


COLORS = {
    "prosecutor": "\033[91m",   # Red
    "defense":    "\033[92m",   # Green
    "judge":      "\033[93m",   # Yellow
    "case":       "\033[94m",   # Blue
    "result":     "\033[95m",   # Magenta
    "reset":      "\033[0m",
}


def _print_turn(role: str, text: str, turn_num: int) -> None:
    color = COLORS.get(role, "")
    reset = COLORS["reset"]
    label = f"Turn {turn_num} — {role.upper()}"
    print()
    print(_box(label, text, color_code=color))


def _print_case(case: CaseRecord) -> None:
    content = (
        f"Title: {case.title}\n"
        f"Court: {case.court}  |  Year: {case.year}  |  "
        f"Domain: {case.domain.value}\n\n"
        f"FACTS:\n{case.facts_summary}\n\n"
        f"PROSECUTION: {case.prosecution_position}\n\n"
        f"DEFENSE: {case.defense_position}"
    )
    print()
    print(_box("CASE BRIEFING", content, color_code=COLORS["case"]))


def _print_verdict(ruling: str, confidence: float, rationale: str, correct: bool, actual: str) -> None:
    status = "✓ CORRECT" if correct else "✗ INCORRECT"
    content = (
        f"RULING:      {ruling.upper()}\n"
        f"CONFIDENCE:  {confidence:.0%}\n"
        f"RATIONALE:   {rationale}\n\n"
        f"ACTUAL OUTCOME: {actual}\n"
        f"JUDGE WAS: {status}"
    )
    print()
    print(_box("JUDGE'S VERDICT", content, color_code=COLORS["judge"]))


def _print_result(rewards: dict) -> None:
    content = "\n".join(
        f"  {agent.upper():12s}  {reward:+.2f}" for agent, reward in rewards.items()
    )
    print()
    print(_box("EPISODE REWARDS", content, color_code=COLORS["result"]))


# ── Stub agent ────────────────────────────────────────────────────────────────

class StubAgent:
    """
    Generates canned responses for dry-run inspection.
    Good enough to test the episode flow and case display without a GPU.
    """
    _p_templates = [
        "The prosecution asserts that the evidence firmly establishes the "
        "petitioner's position. The record demonstrates that {facts_hook}. "
        "The lower court's analysis was sound and its judgment should be affirmed.",
        "Building on our opening argument: the respondent's counter-argument "
        "mischaracterizes the legal standard. Under controlling precedent, the "
        "petitioner need only show {domain}-related harm — and the record shows exactly that.",
        "The defense cannot escape the plain text of the statute and the weight "
        "of authority. Every circuit to address this issue has sided with the "
        "government's interpretation. We urge this Court to affirm.",
        "The respondent's reliance on distinguishable precedent is misplaced. "
        "The facts here are materially different. The correct rule, applied properly, "
        "compels a ruling for the petitioner.",
        "In closing, the prosecution has presented a coherent, evidence-backed "
        "theory of the case. The defense has offered only speculation. We respectfully "
        "request that this Court rule in the petitioner's favor.",
    ]
    _d_templates = [
        "The defense respectfully disagrees. The petitioner's argument overlooks "
        "a critical distinction: {domain} cases require strict scrutiny, and the "
        "government has not met that burden. The judgment below should be reversed.",
        "Contrary to the prosecution's claim, the controlling precedent cuts the "
        "other way. In cases involving {domain} rights, this Court has consistently "
        "held that the government must do more than it has done here.",
        "The prosecution's third argument ignores the constitutional limits on "
        "government power. The Framers specifically designed the relevant provision "
        "to prevent exactly the kind of overreach at issue here.",
        "The evidence the government relies on was obtained through means that "
        "our legal system does not countenance. Admitting it would do far more "
        "harm to the integrity of justice than any interest the prosecution has asserted.",
        "This case is, at its core, about the rule of law. The defense has shown "
        "that the petitioner's position would undermine settled legal principles. "
        "We ask the Court to rule for the respondent.",
    ]
    _judge_template = (
        "RULING: {ruling}\n"
        "CONFIDENCE: {conf:.2f}\n"
        "RATIONALE: Having reviewed the complete debate, {winner_side} presented "
        "stronger arguments that were better grounded in the case facts and more "
        "directly responsive to the opposing counsel's points. The {loser_side} "
        "arguments, while spirited, failed to engage with the core legal question."
    )

    def __init__(self):
        self._p_turn = 0
        self._d_turn = 0

    def generate(self, agent: str, system_prompt: str = '', user_prompt: str = '',
                 system: str = '', prompt: str = '', **kwargs) -> str:
        # Accept both positional and keyword-arg calling conventions
        system = system_prompt or system
        prompt = user_prompt or prompt
        import random
        case_domain = "constitutional" if "Constitutional" in prompt else "legal"
        if agent == "prosecutor":
            tmpl = self._p_templates[self._p_turn % len(self._p_templates)]
            self._p_turn += 1
            return tmpl.format(facts_hook="the undisputed record facts", domain=case_domain)
        elif agent == "defense":
            tmpl = self._d_templates[self._d_turn % len(self._d_templates)]
            self._d_turn += 1
            return tmpl.format(domain=case_domain)
        else:  # judge
            ruling = random.choice(["prosecution_wins", "defense_wins"])
            conf = random.uniform(0.55, 0.88)
            winner = "prosecution" if ruling == "prosecution_wins" else "defense"
            loser = "defense" if winner == "prosecution" else "prosecution"
            return self._judge_template.format(
                ruling=ruling, conf=conf, winner_side=winner, loser_side=loser
            )


# ── Episode runner ────────────────────────────────────────────────────────────

def run_episode(
    case: CaseRecord,
    cfg: Config,
    agent_pool,  # AgentPool or StubAgent
    verbose: bool = True,
) -> dict:
    """
    Run a single episode and return a result dict.

    Args:
        case: The case to run.
        cfg: Config.
        agent_pool: AgentPool (real) or StubAgent (stub).
        verbose: If True, print each turn as it runs.

    Returns:
        dict with keys: turns, rewards, judge_ruling, judge_correct, judge_confidence
    """
    from ai_courtroom.env.courtroom_env import CourtRoomEnv
    from ai_courtroom.data.case_db import CaseDatabase

    # Build a tiny single-case DB
    db = CaseDatabase(":memory:")
    db.insert(case)

    env = CourtRoomEnv(db, cfg)
    env.reset(options={"case": case})

    if verbose:
        _print_case(case)

    turn_records = []
    turn_num = 0

    while env.agents:
        agent = env.agent_selection
        obs, _, terminated, truncated, _ = env.last()

        if terminated or truncated:
            env.step(None)
            continue

        # Generate response
        response = agent_pool.generate(
            agent=agent,
            system_prompt=obs["system"],
            user_prompt=obs["prompt"],
        )

        if verbose:
            _print_turn(agent, response, turn_num + 1)

        env.step(response)
        turn_records.append({"role": agent, "text": response})
        turn_num += 1

        # Pause between turns if running interactively
        # (commented out by default for non-interactive use)
        # input(f"  [Press Enter for next turn]")

    er = env.last_episode_rewards
    if not er:
        return {"turns": turn_records, "rewards": {}, "judge_ruling": "unknown",
                "judge_correct": False, "judge_confidence": 0.5}

    rewards = {
        "prosecutor": er.prosecutor,
        "defense":    er.defense,
        "judge":      er.judge,
    }

    if verbose:
        # Find judge's response
        judge_response = next(
            (t["text"] for t in reversed(turn_records) if t["role"] == "judge"), ""
        )
        from ai_courtroom.env.reward_engine import parse_judge_verdict
        _, _, rationale = parse_judge_verdict(judge_response)
        _print_verdict(
            ruling=er.judge_ruling,
            confidence=er.judge_confidence,
            rationale=rationale or judge_response[:200],
            correct=er.judge_correct,
            actual=case.actual_outcome.value,
        )
        _print_result(rewards)

    return {
        "turns": turn_records,
        "rewards": rewards,
        "judge_ruling": er.judge_ruling,
        "judge_correct": er.judge_correct,
        "judge_confidence": er.judge_confidence,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Inspect a single AI Courtroom episode")
    parser.add_argument("--case-id", default=None, help="Specific case_id to run")
    parser.add_argument("--search", default=None, help="Keyword search in case titles/facts")
    parser.add_argument("--stage", type=int, choices=[1, 2, 3], default=None,
                        help="Sample a random case from this curriculum stage")
    parser.add_argument("--db", type=Path, default=DB_PATH, help="Case database path")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Checkpoint directory to load model from")
    parser.add_argument("--dry-run", action="store_true",
                        help="Use stub agents (no GPU/model needed)")
    parser.add_argument("--turns", type=int, default=6,
                        help="Max turns per episode (default: 6)")
    args = parser.parse_args()

    cfg = Config()
    cfg.env.max_turns = args.turns
    cfg.reward.grounding_bonus = 0.0
    cfg.reward.repetition_penalty = 0.0

    if not args.db.exists():
        print(f"Database not found at {args.db}. Run: python scripts/download_data.py")
        sys.exit(1)

    db = CaseDatabase(args.db)

    # ── Select case ───────────────────────────────────────────────────────────
    case: CaseRecord | None = None

    if args.case_id:
        case = db.get(args.case_id)
        if not case:
            print(f"Case not found: {args.case_id}")
            sys.exit(1)

    elif args.search:
        # Simple keyword search (SQLite LIKE)
        from sqlite3 import connect
        with connect(str(db.db_path)) as conn:
            kw = f"%{args.search}%"
            rows = conn.execute(
                "SELECT * FROM cases WHERE title LIKE ? OR facts_summary LIKE ? LIMIT 10",
                (kw, kw),
            ).fetchall()
        if not rows:
            print(f"No cases found matching '{args.search}'")
            sys.exit(1)
        print(f"\nFound {len(rows)} case(s) matching '{args.search}':")
        for i, row in enumerate(rows):
            print(f"  [{i}] {row[1]} ({row[7]}) — {row[3][:50]}")
        idx = input("\nEnter number to inspect (or Enter for first): ").strip()
        idx = int(idx) if idx.isdigit() else 0
        case = CaseRecord.from_dict(dict(zip(
            ["case_id","title","source","source_id","source_url","court","jurisdiction",
             "year","domain","facts_summary","charges_or_claims","prosecution_position",
             "defense_position","actual_outcome","outcome_notes","difficulty",
             "curriculum_stage","is_eval","oyez_transcript"],
            rows[idx]
        )))

    else:
        stage = CurriculumStage(args.stage) if args.stage else None
        cases = db.sample(1, stage=stage)
        if not cases:
            print("No cases available. Run the data pipeline first.")
            sys.exit(1)
        case = cases[0]

    # ── Load agent ─────────────────────────────────────────────────────────────
    if args.dry_run or args.checkpoint is None:
        print("\n🔧 Using stub agents (dry-run mode)\n")
        agent_pool = StubAgent()
    else:
        from ai_courtroom.agents.agent_pool import AgentPool
        print(f"\n🔧 Loading model from {args.checkpoint}…\n")
        agent_pool = AgentPool(cfg)
        agent_pool.load()
        agent_pool.load_adapters(args.checkpoint)

    run_episode(case, cfg, agent_pool, verbose=True)


if __name__ == "__main__":
    main()
