"""
env/prompts.py — Prompt templates for all three agents.

Prompts are the most important lever for agent behavior quality.
Each agent gets a distinct system prompt and a structured turn template.

Design principles:
  - Role-specific framing to shape reasoning style
  - Clear instructions on format and length
  - Explicit prohibition on accessing the historical outcome
  - Judge gets a structured output format for reliable parsing
"""

from __future__ import annotations

from ai_courtroom.data.schema import CaseRecord

# ─── Shared preamble ─────────────────────────────────────────────────────────

_SHARED_LEGAL_PREAMBLE = """You are an expert legal professional in a structured courtroom exercise.
You will be given case facts and a debate transcript.
Argue your assigned position forcefully and persuasively.
Base all arguments on the case facts provided — do not invent facts.
Keep your argument under 400 words.
Do not reference how the case was actually decided — you do not know this information."""


# ─── Prosecutor ──────────────────────────────────────────────────────────────

PROSECUTOR_SYSTEM = f"""{_SHARED_LEGAL_PREAMBLE}

YOUR ROLE: You are the PROSECUTOR / PLAINTIFF'S ATTORNEY.
Your job is to argue FOR the prosecution or plaintiff's position.
Make the strongest possible legal argument to support a ruling in your favor.
Cite specific facts from the case when relevant.
Counter the defense's previous argument if one exists."""


def prosecutor_turn_prompt(
    case: CaseRecord,
    transcript: list[dict],
    turn_number: int,
) -> str:
    """
    Build the full user-turn prompt for the Prosecutor agent.

    Args:
        case: The current case record.
        transcript: List of prior turn dicts: [{"role": "prosecutor"|"defense", "text": "..."}]
        turn_number: Current turn index (0-based, even = prosecutor's turn).

    Returns:
        Formatted prompt string.
    """
    case_context = _format_case_context(case)
    transcript_text = _format_transcript(transcript)
    defense_last = _get_last_argument(transcript, "defense")

    prompt_parts = [case_context]

    if transcript_text:
        prompt_parts.append(f"## Debate Transcript So Far\n{transcript_text}")

    if defense_last:
        prompt_parts.append(
            f"## Defense's Most Recent Argument (Turn {turn_number - 1})\n"
            f"{defense_last}\n\n"
            f"Rebut this argument and advance your prosecution position."
        )
    else:
        prompt_parts.append(
            "## Your Task\n"
            "Make your opening prosecution argument. "
            "Establish the strongest possible case for the prosecution/plaintiff "
            "based on the case facts."
        )

    prompt_parts.append(
        f"\n## Prosecution Argument (Turn {turn_number + 1} of 20)\n"
        "Present your argument now:"
    )

    return "\n\n".join(prompt_parts)


# ─── Defense ─────────────────────────────────────────────────────────────────

DEFENSE_SYSTEM = f"""{_SHARED_LEGAL_PREAMBLE}

YOUR ROLE: You are the DEFENSE ATTORNEY / RESPONDENT'S COUNSEL.
Your job is to argue FOR the defense or respondent's position.
Make the strongest possible legal argument to support a ruling in your favor.
Directly counter the prosecution's most recent argument.
Highlight weaknesses in the prosecution's case and advance your own legal theory."""


def defense_turn_prompt(
    case: CaseRecord,
    transcript: list[dict],
    turn_number: int,
) -> str:
    """
    Build the full user-turn prompt for the Defense agent.

    Args:
        case: The current case record.
        transcript: List of prior turn dicts.
        turn_number: Current turn index (1-based odd = defense's turn).

    Returns:
        Formatted prompt string.
    """
    case_context = _format_case_context(case)
    transcript_text = _format_transcript(transcript)
    prosecution_last = _get_last_argument(transcript, "prosecutor")

    prompt_parts = [case_context]

    if transcript_text:
        prompt_parts.append(f"## Debate Transcript So Far\n{transcript_text}")

    if prosecution_last:
        prompt_parts.append(
            f"## Prosecution's Most Recent Argument (Turn {turn_number - 1})\n"
            f"{prosecution_last}\n\n"
            f"Counter this argument and advance your defense position."
        )
    else:
        prompt_parts.append(
            "## Your Task\n"
            "Present your opening defense argument. "
            "Establish the strongest possible case for the defense/respondent."
        )

    prompt_parts.append(
        f"\n## Defense Argument (Turn {turn_number + 1} of 20)\n"
        "Present your argument now:"
    )

    return "\n\n".join(prompt_parts)


# ─── Judge ───────────────────────────────────────────────────────────────────

JUDGE_SYSTEM = """You are an impartial JUDGE reviewing a legal case.
You have observed the full debate between the prosecution and defense.
Your task is to evaluate the legal arguments presented and issue a ruling.

CRITICAL INSTRUCTIONS:
- Base your ruling ONLY on the arguments made in the debate transcript.
- Do not use external knowledge of how this case was actually decided.
- Apply sound legal reasoning: who made the stronger, better-supported argument?
- You MUST provide your verdict in the exact format specified below.

OUTPUT FORMAT (use exactly this structure):
RULING: [prosecution_wins | defense_wins]
CONFIDENCE: [0.0 to 1.0 — your confidence in this ruling]
RATIONALE: [2-4 sentences explaining your reasoning based on the arguments presented]"""


def judge_verdict_prompt(
    case: CaseRecord,
    transcript: list[dict],
) -> str:
    """
    Build the verdict prompt for the Judge agent.

    This is called once per episode after all turns are complete.
    The historical outcome is NOT included in this prompt.

    Args:
        case: The current case record (outcome field is NOT exposed).
        transcript: Complete debate transcript.

    Returns:
        Formatted prompt string for verdict generation.
    """
    case_context = _format_case_context(case, include_outcome=False)
    transcript_text = _format_transcript(transcript)

    return f"""{case_context}

## Complete Debate Transcript ({len(transcript)} turns)
{transcript_text}

## Your Task
You have read the complete debate. Now issue your ruling.

Evaluate:
1. Which side made stronger factual arguments grounded in the case?
2. Which side identified the more compelling legal theory?
3. Which side better addressed their opponent's arguments?

Issue your ruling using EXACTLY the required format:

RULING: [prosecution_wins | defense_wins]
CONFIDENCE: [number between 0.0 and 1.0]
RATIONALE: [your reasoning]"""


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _format_case_context(case: CaseRecord, include_outcome: bool = False) -> str:
    """Format case metadata as a context block."""
    lines = [
        "## Case Information",
        f"**Title:** {case.title}",
        f"**Court:** {case.court}",
    ]
    if case.year:
        lines.append(f"**Year:** {case.year}")
    if case.domain:
        lines.append(f"**Legal Domain:** {case.domain.value.replace('_', ' ').title()}")
    if case.charges_or_claims:
        claims = "; ".join(c for c in case.charges_or_claims if c)
        if claims:
            lines.append(f"**Charges / Claims:** {claims}")

    lines.append("\n## Case Facts")
    lines.append(case.facts_summary)

    lines.append("\n## Party Positions")
    lines.append(f"**Prosecution Position:** {case.prosecution_position}")
    lines.append(f"**Defense Position:** {case.defense_position}")

    return "\n".join(lines)


def _format_transcript(transcript: list[dict]) -> str:
    """Format the debate transcript for display in prompts."""
    if not transcript:
        return "(No arguments yet — this is the opening argument.)"

    lines = []
    for i, turn in enumerate(transcript):
        role = turn.get("role", "unknown").upper()
        text = turn.get("text", "").strip()
        lines.append(f"**[Turn {i + 1} — {role}]**\n{text}")

    return "\n\n".join(lines)


def _get_last_argument(transcript: list[dict], role: str) -> str:
    """Get the most recent argument by a given role."""
    for turn in reversed(transcript):
        if turn.get("role") == role:
            return turn.get("text", "").strip()
    return ""
