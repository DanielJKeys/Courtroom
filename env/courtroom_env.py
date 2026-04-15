"""
env/courtroom_env.py — PettingZoo AEC environment for the AI Courtroom.

Implements the Farama PettingZoo Agent-Environment Cycle (AEC) interface:
  https://pettingzoo.farama.org/api/aec/

Turn order within each episode:
  Turn 0:  prosecutor
  Turn 1:  defense
  Turn 2:  prosecutor
  ...
  Turn 18: prosecutor
  Turn 19: defense
  Turn 20: judge (terminal — issues verdict)

The Judge only acts once per episode, at the terminal step.
If early_stop is enabled, the Judge may rule before turn 20 if confidence
exceeds the configured threshold on a mid-episode check.

Usage:
    from ai_courtroom.env.courtroom_env import CourtRoomEnv
    from ai_courtroom.data.case_db import CaseDatabase

    db = CaseDatabase("data/cases.db")
    env = CourtRoomEnv(db, config)

    env.reset()
    for agent in env.agent_iter():
        obs, reward, terminated, truncated, info = env.last()
        action = your_agent.act(obs)   # str for prosecutor/defense, str for judge
        env.step(action)
"""

from __future__ import annotations

import copy
import logging
from typing import Any, Optional

import gymnasium
import numpy as np
from pettingzoo import AECEnv
from pettingzoo.utils.agent_selector import AgentSelector

from ai_courtroom.config import Config, DEFAULT_CONFIG
from ai_courtroom.data.case_db import CaseDatabase
from ai_courtroom.data.schema import CaseRecord, CurriculumStage
from ai_courtroom.env.prompts import (
    PROSECUTOR_SYSTEM,
    DEFENSE_SYSTEM,
    JUDGE_SYSTEM,
    prosecutor_turn_prompt,
    defense_turn_prompt,
    judge_verdict_prompt,
)
from ai_courtroom.env.reward_engine import RewardEngine, EpisodeRewards

logger = logging.getLogger(__name__)

AGENTS = ["prosecutor", "defense", "judge"]


class CourtRoomEnv(AECEnv):
    """
    PettingZoo AEC environment for the AI Courtroom multi-agent RL system.

    Observation space: dict with string fields (case context + transcript)
    Action space: Text (str) — free-form argument or structured verdict

    The environment handles:
      - Turn ordering (prosecutor → defense alternation, judge at terminal)
      - Prompt construction per agent
      - Reward computation via RewardEngine
      - Early stop if Judge confidence exceeds threshold mid-episode
    """

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "name": "courtroom_v0",
        "is_parallelizable": False,
    }

    def __init__(
        self,
        case_db: CaseDatabase,
        config: Config = DEFAULT_CONFIG,
        render_mode: str | None = None,
    ):
        super().__init__()

        self.case_db = case_db
        self.config = config
        self.render_mode = render_mode

        # PettingZoo required attributes
        self.possible_agents = AGENTS[:]
        self.agents = AGENTS[:]

        # Gymnasium observation and action spaces (text-based — use Text space proxy)
        # We use gymnasium.spaces.Text for the action; observations are dicts of text.
        # Since most RL libraries work with token IDs, the actual tokenization happens
        # in the AgentPool — the environment passes raw strings.
        self.observation_spaces = {
            agent: gymnasium.spaces.Dict({
                "prompt": gymnasium.spaces.Text(max_length=8192),
                "system": gymnasium.spaces.Text(max_length=2048),
                "turn_number": gymnasium.spaces.Discrete(21),
                "active_agent": gymnasium.spaces.Text(max_length=16),
            })
            for agent in self.possible_agents
        }
        self.action_spaces = {
            agent: gymnasium.spaces.Text(max_length=2048)
            for agent in self.possible_agents
        }

        # Episode state (reset on each call to reset())
        self._current_case: Optional[CaseRecord] = None
        self._transcript: list[dict] = []         # [{role, text, turn}]
        self._turn_number: int = 0                # 0-indexed global turn counter
        self._episode_number: int = 0             # Increments across episodes
        self.rewards: dict[str, float] = {a: 0.0 for a in AGENTS}
        self._cumulative_rewards: dict[str, float] = {a: 0.0 for a in AGENTS}
        self._terminations: dict[str, bool] = {a: False for a in AGENTS}
        self._truncations: dict[str, bool] = {a: False for a in AGENTS}
        self._infos: dict[str, dict] = {a: {} for a in AGENTS}

        # Per-agent argument history (for repetition penalty)
        self._prosecutor_args: list[str] = []
        self._defense_args: list[str] = []

        # Reward engine
        self._reward_engine = RewardEngine(config.reward)

        # Agent selector drives the AEC turn order
        self._agent_selector = AgentSelector(self.possible_agents)
        self.agent_selection: str = AGENTS[0]

        # Most recent episode rewards (set at episode termination)
        self.last_episode_rewards: Optional[EpisodeRewards] = None

    # ── PettingZoo required properties ───────────────────────────────────────

    def observation_space(self, agent: str) -> gymnasium.Space:
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> gymnasium.Space:
        return self.action_spaces[agent]

    # ── Core AEC interface ───────────────────────────────────────────────────

    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ) -> None:
        """
        Reset the environment and sample a new case from the database.

        Args:
            seed: Optional RNG seed (currently unused; sampling is via SQLite RANDOM()).
            options: Optional dict with keys:
                - ``"case"`` (CaseRecord): Pin a specific case instead of sampling.
                  Used by the Evaluator to guarantee held-out cases are measured
                  exactly. The case is used as-is without curriculum filtering.
                - ``"curriculum_stage"`` (CurriculumStage): Override the stage
                  used for sampling instead of deriving it from episode number.

        Raises:
            RuntimeError: If the database returns no cases (pipeline not run yet).
        """
        self.agents = self.possible_agents[:]
        self.rewards = {a: 0.0 for a in AGENTS}
        self._cumulative_rewards = {a: 0.0 for a in AGENTS}
        self._terminations = {a: False for a in AGENTS}
        self._truncations = {a: False for a in AGENTS}
        self._infos = {a: {} for a in AGENTS}
        self._transcript = []
        self._turn_number = 0
        self._prosecutor_args = []
        self._defense_args = []
        self._reward_engine.reset()
        self.last_episode_rewards = None

        # Load a case
        if options and "case" in options:
            self._current_case = options["case"]
        else:
            stage = None
            if options and "curriculum_stage" in options:
                stage = options["curriculum_stage"]

            cases = self.case_db.curriculum_sample(
                n=1,
                episode=self._episode_number,
                stage1_episodes=self.config.train.stage1_episodes,
                stage2_episodes=self.config.train.stage2_episodes,
            )
            if not cases:
                raise RuntimeError(
                    "CaseDatabase returned no cases. "
                    "Run the data pipeline first: python -m ai_courtroom.data.pipeline"
                )
            self._current_case = cases[0]

        # Set agent selector to start with prosecutor
        self._agent_selector = AgentSelector(["prosecutor", "defense"])
        self._agent_selector.reset()
        self.agent_selection = "prosecutor"

        logger.debug(
            f"Episode {self._episode_number}: {self._current_case.title} "
            f"[{self._current_case.domain.value}] stage={self._current_case.curriculum_stage}"
        )

    def step(self, action: str) -> None:
        """
        Process one agent's action (argument text or verdict text).

        This is the main AEC step function. The acting agent is
        self.agent_selection at the time of calling.
        """
        if not self.agents:
            raise RuntimeError("step() called on a done environment. Call reset() first.")

        agent = self.agent_selection

        # Clear rewards from the previous step
        self.rewards = {a: 0.0 for a in AGENTS}

        if self._terminations[agent] or self._truncations[agent]:
            # Agent already done — PettingZoo convention: call step with None
            self._was_dead_step(action)
            return

        # ── Handle Judge verdict (terminal step) ──────────────────────────
        if agent == "judge":
            self._process_judge_verdict(action)
            return

        # ── Handle Prosecutor or Defense turn ─────────────────────────────
        role = agent  # "prosecutor" or "defense"
        argument = (action or "").strip()

        if not argument:
            argument = f"[{role.upper()} offered no argument this turn]"

        # Compute and accumulate shaped rewards
        prior_args = self._prosecutor_args if role == "prosecutor" else self._defense_args
        turn_reward = self._reward_engine.compute_turn_shaped_rewards(
            role, argument, self._current_case, prior_args
        )

        # Record argument
        self._transcript.append({
            "role": role,
            "text": argument,
            "turn": self._turn_number,
        })
        if role == "prosecutor":
            self._prosecutor_args.append(argument)
        else:
            self._defense_args.append(argument)

        self._turn_number += 1

        # ── Check if debate is over (turn limit reached) ───────────────────
        max_turns = self.config.env.max_turns
        if self._turn_number >= max_turns:
            # Time for the Judge to act
            self._transition_to_judge()
        else:
            # Advance to next debater (prosecutor ↔ defense alternation)
            next_agent = self._agent_selector.next()
            self.agent_selection = next_agent

        # Update infos for the acting agent
        self._infos[agent] = {
            "turn_number": self._turn_number,
            "shaped_reward": turn_reward,
            "transcript_length": len(self._transcript),
        }

    def _transition_to_judge(self):
        """Move the agent selector to the Judge for verdict."""
        self.agent_selection = "judge"
        self._infos["judge"] = {
            "case_id": self._current_case.case_id,
            "transcript_length": len(self._transcript),
        }

    def _process_judge_verdict(self, verdict_text: str):
        """
        Process the Judge's verdict, compute final rewards, and terminate.
        """
        verdict_text = (verdict_text or "").strip()
        if not verdict_text:
            verdict_text = "RULING: defense_wins\nCONFIDENCE: 0.5\nRATIONALE: No verdict provided."

        # Compute episode rewards
        rewards = self._reward_engine.compute_episode_rewards(
            verdict_text=verdict_text,
            case=self._current_case,
        )
        self.last_episode_rewards = rewards

        # Assign terminal rewards
        self.rewards["prosecutor"] = rewards.prosecutor
        self.rewards["defense"] = rewards.defense
        self.rewards["judge"] = rewards.judge
        for a in AGENTS:
            self._cumulative_rewards[a] += self.rewards[a]

        # Terminate all agents
        for a in AGENTS:
            self._terminations[a] = True
        self.agents = []

        # Store episode info
        episode_info = {
            "case_id": self._current_case.case_id,
            "case_title": self._current_case.title,
            "judge_ruling": rewards.judge_ruling,
            "judge_confidence": rewards.judge_confidence,
            "judge_correct": rewards.judge_correct,
            "actual_outcome": self._current_case.actual_outcome.value,
            "turns": self._turn_number,
        }
        for a in AGENTS:
            self._infos[a] = episode_info

        self._episode_number += 1
        logger.debug(
            f"Episode done. Ruling: {rewards.judge_ruling} "
            f"(correct={rewards.judge_correct}). "
            f"Rewards: P={rewards.prosecutor:.2f} D={rewards.defense:.2f} "
            f"J={rewards.judge:.2f}"
        )

    def observe(self, agent: str) -> dict:
        """
        Return the observation dict for the given agent.

        Called internally by last() in the AEC loop.
        The observation contains the formatted prompt + system message
        that the agent's LLM will receive.
        """
        if self._current_case is None:
            return {
                "prompt": "",
                "system": "",
                "turn_number": 0,
                "active_agent": agent,
            }

        case = self._current_case
        transcript = self._transcript
        turn = self._turn_number

        if agent == "prosecutor":
            prompt = prosecutor_turn_prompt(case, transcript, turn)
            system = PROSECUTOR_SYSTEM
        elif agent == "defense":
            prompt = defense_turn_prompt(case, transcript, turn)
            system = DEFENSE_SYSTEM
        else:  # judge
            prompt = judge_verdict_prompt(case, transcript)
            system = JUDGE_SYSTEM

        return {
            "prompt": prompt,
            "system": system,
            "turn_number": turn,
            "active_agent": agent,
        }

    def last(self, observe: bool = True) -> tuple[Any, float, bool, bool, dict]:
        """
        Returns (observation, reward, terminated, truncated, info) for
        the current agent (self.agent_selection).
        """
        agent = self.agent_selection
        obs = self.observe(agent) if observe else None
        return (
            obs,
            self.rewards.get(agent, 0.0),
            self._terminations.get(agent, False),
            self._truncations.get(agent, False),
            self._infos.get(agent, {}),
        )

    def render(self) -> None:
        """Print a human-readable summary of the current episode state."""
        if self._current_case is None:
            print("CourtRoomEnv: not started (call reset())")
            return

        print(f"\n{'='*60}")
        print(f"CASE: {self._current_case.title}")
        print(f"COURT: {self._current_case.court} ({self._current_case.year})")
        print(f"TURN: {self._turn_number} / {self.config.env.max_turns}")
        print(f"ACTIVE AGENT: {self.agent_selection}")
        print(f"{'-'*60}")
        if self._transcript:
            for turn in self._transcript[-4:]:  # Last 4 turns
                role = turn["role"].upper()
                text = turn["text"][:200] + "…" if len(turn["text"]) > 200 else turn["text"]
                print(f"[{role}] {text}")
        if self.last_episode_rewards:
            r = self.last_episode_rewards
            print(f"\nVERDICT: {r.judge_ruling.upper()}")
            print(f"JUDGE CORRECT: {r.judge_correct}")
            print(f"REWARDS → P:{r.prosecutor:.2f}  D:{r.defense:.2f}  J:{r.judge:.2f}")
        print(f"{'='*60}\n")

    def close(self):
        pass

    # ── Convenience accessors ─────────────────────────────────────────────────

    @property
    def current_case(self) -> Optional[CaseRecord]:
        return self._current_case

    @property
    def transcript(self) -> list[dict]:
        return copy.deepcopy(self._transcript)

    @property
    def turn_number(self) -> int:
        return self._turn_number

    @property
    def episode_number(self) -> int:
        return self._episode_number
