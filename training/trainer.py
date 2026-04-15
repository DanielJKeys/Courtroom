"""
training/trainer.py — GRPO-based training loop for all three agents.

Architecture:
  - RolloutCollector: runs N episodes, captures (prompt, response, log_prob) per turn
  - GRPOUpdater: normalizes rewards within group, applies policy gradient + KL loss
  - LeagueManager: checkpoint pool for self-play stability
  - WandbLogger: optional W&B experiment tracking
  - MultiAgentRolloutBuffer: persistent experience storage per agent

GRPO reference: DeepSeekMath https://arxiv.org/abs/2402.03300
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from ai_courtroom.agents.agent_pool import AgentPool
from ai_courtroom.config import Config, DEFAULT_CONFIG, CHECKPOINT_DIR, LOG_DIR
from ai_courtroom.data.case_db import CaseDatabase
from ai_courtroom.env.courtroom_env import CourtRoomEnv, AGENTS
from ai_courtroom.training.league import LeagueManager
from ai_courtroom.training.rollout_buffer import MultiAgentRolloutBuffer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Rollout data structures
# ---------------------------------------------------------------------------

@dataclass
class Turn:
    agent: str
    prompt: str
    system: str
    response: str
    token_ids: list[int]
    log_probs: list[float]
    shaped_reward: float = 0.0


@dataclass
class EpisodeRollout:
    case_id: str
    case_title: str
    turns: list[Turn] = field(default_factory=list)
    prosecutor_reward: float = 0.0
    defense_reward: float = 0.0
    judge_reward: float = 0.0
    judge_ruling: str = ""
    judge_correct: bool = False
    actual_outcome: str = ""
    episode_idx: int = 0


@dataclass
class AgentBatch:
    agent: str
    prompts: list[str]
    systems: list[str]
    responses: list[str]
    token_ids: list[list[int]]
    log_probs: list[list[float]]
    rewards: list[float]
    episode_indices: list[int]


# ---------------------------------------------------------------------------
# Rollout collection
# ---------------------------------------------------------------------------

class RolloutCollector:
    """
    Runs episodes through CourtRoomEnv, capturing turns with per-token
    log probabilities for importance-weighted GRPO updates.
    """

    def __init__(self, env: CourtRoomEnv, agent_pool: AgentPool, config: Config = DEFAULT_CONFIG):
        self.env = env
        self.pool = agent_pool
        self.config = config

    def collect_episode(self, episode_idx: int = 0, case=None) -> EpisodeRollout:
        """
        Run one complete episode and return the rollout.

        Args:
            episode_idx: Episode counter (used for curriculum sampling).
            case: Optional CaseRecord to pin. If None, env samples from DB.
        """
        options = {"case": case} if case is not None else None
        self.env.reset(options=options)

        rollout = EpisodeRollout(
            case_id=self.env.current_case.case_id,
            case_title=self.env.current_case.title,
            episode_idx=episode_idx,
        )

        while self.env.agents:
            agent = self.env.agent_selection
            obs, _, terminated, truncated, _ = self.env.last()

            if terminated or truncated:
                self.env.step(None)
                continue

            response, token_ids, log_probs = self._generate_with_log_probs(
                agent, obs["system"], obs["prompt"]
            )
            rollout.turns.append(Turn(
                agent=agent, prompt=obs["prompt"], system=obs["system"],
                response=response, token_ids=token_ids, log_probs=log_probs,
            ))
            self.env.step(response)

        if self.env.last_episode_rewards:
            er = self.env.last_episode_rewards
            rollout.prosecutor_reward = er.prosecutor
            rollout.defense_reward = er.defense
            rollout.judge_reward = er.judge
            rollout.judge_ruling = er.judge_ruling
            rollout.judge_correct = er.judge_correct
            rollout.actual_outcome = self.env.current_case.actual_outcome.value

        return rollout

    def collect_batch(self, n_episodes: int) -> list[EpisodeRollout]:
        rollouts = []
        for i in range(n_episodes):
            try:
                rollouts.append(self.collect_episode(episode_idx=i))
            except Exception as e:
                logger.error(f"Episode {i} failed: {e}", exc_info=True)
        return rollouts

    def _generate_with_log_probs(
        self, agent: str, system: str, prompt: str
    ) -> tuple[str, list[int], list[float]]:
        """Generate a response and capture per-token log probabilities."""
        mc = self.config.model
        pool = self.pool
        tokenizer, model = pool.tokenizer, pool.model

        pool._switch_adapter(agent)
        model.eval()

        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        try:
            input_ids = tokenizer.apply_chat_template(
                messages, return_tensors="pt", add_generation_prompt=True,
                truncation=True, max_length=3072,
            ).to(pool.device)
        except Exception:
            combined = f"[INST] <<SYS>>\n{system}\n<</SYS>>\n\n{prompt} [/INST]"
            input_ids = tokenizer(
                combined, return_tensors="pt", truncation=True, max_length=3072,
            ).input_ids.to(pool.device)

        max_new = mc.max_new_tokens_verdict if agent == "judge" else mc.max_new_tokens_argument

        with torch.inference_mode():
            output = model.generate(
                input_ids,
                max_new_tokens=max_new,
                do_sample=mc.do_sample,
                temperature=mc.temperature,
                top_p=mc.top_p,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )

        response_ids = output.sequences[0][input_ids.shape[-1]:]
        text = tokenizer.decode(response_ids, skip_special_tokens=True).strip()

        log_probs = []
        for step_idx, score in enumerate(output.scores):
            if step_idx >= len(response_ids):
                break
            lp = F.log_softmax(score[0], dim=-1)[response_ids[step_idx].item()].item()
            log_probs.append(lp)

        return text, response_ids.tolist(), log_probs


# ---------------------------------------------------------------------------
# Reward normalization + batch building
# ---------------------------------------------------------------------------

def _assign_rewards_to_turns(rollouts: list[EpisodeRollout]) -> dict[str, AgentBatch]:
    batches: dict[str, AgentBatch] = {
        a: AgentBatch(agent=a, prompts=[], systems=[], responses=[],
                      token_ids=[], log_probs=[], rewards=[], episode_indices=[])
        for a in AGENTS
    }
    for rollout in rollouts:
        reward_map = {
            "prosecutor": rollout.prosecutor_reward,
            "defense": rollout.defense_reward,
            "judge": rollout.judge_reward,
        }
        for turn in rollout.turns:
            b = batches[turn.agent]
            b.prompts.append(turn.prompt)
            b.systems.append(turn.system)
            b.responses.append(turn.response)
            b.token_ids.append(turn.token_ids)
            b.log_probs.append(turn.log_probs)
            b.rewards.append(reward_map[turn.agent])
            b.episode_indices.append(rollout.episode_idx)
    return batches


def _normalize_rewards(rewards: list[float]) -> list[float]:
    if len(rewards) < 2:
        return rewards
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards) + 1e-8)
    return [(r - mean) / std for r in rewards]


# ---------------------------------------------------------------------------
# GRPO Updater
# ---------------------------------------------------------------------------

class GRPOUpdater:
    """
    Computes and applies a GRPO policy gradient update for one agent.

    Loss = -E[R_norm * sum(log_pi(a|s))] + kl_coeff * KL(pi || pi_ref)
    """

    def __init__(self, agent: str, pool: AgentPool, config: Config = DEFAULT_CONFIG):
        self.agent = agent
        self.pool = pool
        self.config = config
        tc = config.train

        pool.train_mode(agent)
        trainable = [p for p in pool.model.parameters() if p.requires_grad]
        self.optimizer = AdamW(trainable, lr=tc.learning_rate, weight_decay=tc.weight_decay)

        # Linear warmup then cosine decay — warmup_steps from config
        warmup_steps = max(1, tc.warmup_steps)
        cosine_steps = max(1, tc.max_episodes - warmup_steps)
        warmup   = LinearLR(self.optimizer, start_factor=0.01, end_factor=1.0,
                            total_iters=warmup_steps)
        cosine   = CosineAnnealingLR(self.optimizer, T_max=cosine_steps,
                                     eta_min=tc.learning_rate * 0.1)
        self.scheduler = SequentialLR(self.optimizer, schedulers=[warmup, cosine],
                                      milestones=[warmup_steps])

    def update(self, batch: AgentBatch) -> dict[str, float]:
        if not batch.rewards:
            return {"loss": 0.0, "n_samples": 0}

        self.pool.train_mode(self.agent)
        norm_rewards = _normalize_rewards(batch.rewards)
        tokenizer, model = self.pool.tokenizer, self.pool.model

        total_loss = torch.tensor(0.0, device=self.pool.device, requires_grad=True)
        n_valid = 0

        for prompt, system, response, old_lps, r_norm in zip(
            batch.prompts, batch.systems, batch.responses, batch.log_probs, norm_rewards
        ):
            if not response or not old_lps:
                continue

            messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
            try:
                input_ids = tokenizer.apply_chat_template(
                    messages, return_tensors="pt", add_generation_prompt=True,
                    truncation=True, max_length=3072,
                ).to(self.pool.device)
            except Exception:
                combined = f"[INST] <<SYS>>\n{system}\n<</SYS>>\n\n{prompt} [/INST]"
                input_ids = tokenizer(
                    combined, return_tensors="pt", truncation=True, max_length=3072,
                ).input_ids.to(self.pool.device)

            resp_ids = tokenizer(
                response, return_tensors="pt", add_special_tokens=False,
            ).input_ids.to(self.pool.device)
            if resp_ids.shape[-1] == 0:
                continue

            full_ids = torch.cat([input_ids, resp_ids], dim=-1)
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                logits = model(full_ids, use_cache=False).logits

            n_tok = min(resp_ids.shape[-1], logits.shape[1] - input_ids.shape[-1])
            resp_logits = logits[0, input_ids.shape[-1] - 1: input_ids.shape[-1] - 1 + n_tok]
            new_lps = F.log_softmax(resp_logits, dim=-1)[
                torch.arange(n_tok), resp_ids[0, :n_tok]
            ]
            old_lp_t = torch.tensor(old_lps[:n_tok], dtype=torch.float32, device=self.pool.device)

            pg_loss  = -r_norm * new_lps.sum()
            kl_loss  = self.config.train.kl_coeff * (new_lps - old_lp_t).sum()
            total_loss = total_loss + pg_loss + kl_loss
            n_valid += 1

        if n_valid == 0:
            return {"loss": 0.0, "n_samples": 0}

        avg_loss = total_loss / n_valid
        self.optimizer.zero_grad()
        avg_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            self.config.train.max_grad_norm,
        )
        self.optimizer.step()
        self.scheduler.step()

        return {
            "loss": avg_loss.item(),
            "n_samples": n_valid,
            "mean_reward": sum(batch.rewards) / len(batch.rewards),
            "lr": self.scheduler.get_last_lr()[0],
        }


# ---------------------------------------------------------------------------
# W&B logger (graceful no-op if not installed)
# ---------------------------------------------------------------------------

class WandbLogger:
    def __init__(self, config: Config):
        self._run = None
        if not config.wandb_project:
            return
        try:
            import wandb
            self._run = wandb.init(
                project=config.wandb_project,
                entity=config.wandb_entity or None,
                config={
                    "model":        config.model.base_model_id,
                    "max_episodes": config.train.max_episodes,
                    "batch_size":   config.train.batch_size,
                    "lr":           config.train.learning_rate,
                    "kl_coeff":     config.train.kl_coeff,
                    "lora_rank":    config.model.lora_rank,
                    "max_turns":    config.env.max_turns,
                    "algorithm":    config.train.algorithm,
                },
                resume="allow",
            )
            self._wandb = wandb
            logger.info(f"W&B enabled — project={config.wandb_project}")
        except ImportError:
            logger.info("wandb not installed; skipping. Run: pip install wandb")
        except Exception as e:
            logger.warning(f"W&B init failed: {e}")

    def log(self, metrics: dict, step: int) -> None:
        if self._run:
            try:
                self._wandb.log(metrics, step=step)
            except Exception as e:
                logger.debug(f"W&B log error: {e}")

    def finish(self) -> None:
        if self._run:
            try:
                self._wandb.finish()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Main Trainer
# ---------------------------------------------------------------------------

class CourtroomTrainer:
    """
    Orchestrates rollout collection, GRPO updates, league play, W&B logging,
    and periodic evaluation for all three agents.

    Usage:
        trainer = CourtroomTrainer(config, db_path="data/cases.db")
        trainer.setup()
        trainer.train()
    """

    def __init__(self, config: Config = DEFAULT_CONFIG, case_db: Optional[CaseDatabase] = None):
        self.config = config
        self.case_db = case_db
        self.pool: Optional[AgentPool] = None
        self.env: Optional[CourtRoomEnv] = None
        self.collector: Optional[RolloutCollector] = None
        self.updaters: dict[str, GRPOUpdater] = {}
        self.league: Optional[LeagueManager] = None
        self.wb: Optional[WandbLogger] = None
        self._episode = 0
        self._buffers = MultiAgentRolloutBuffer(capacity_per_agent=4000)

    def setup(self, db_path: Optional[str] = None) -> None:
        """Load all components. Must be called before train()."""
        if self.case_db is None:
            if db_path is None:
                raise ValueError("Provide case_db or db_path")
            self.case_db = CaseDatabase(db_path)

        logger.info("Loading AgentPool…")
        self.pool = AgentPool(self.config)
        self.pool.load()

        logger.info("Setting up environment…")
        self.env = CourtRoomEnv(self.case_db, self.config)
        self.collector = RolloutCollector(self.env, self.pool, self.config)

        logger.info("Initializing GRPO updaters…")
        self.updaters = {a: GRPOUpdater(a, self.pool, self.config) for a in AGENTS}

        if self.config.train.use_league_play:
            logger.info("Initializing league play…")
            self.league = LeagueManager(self.config)

        self.wb = WandbLogger(self.config)
        logger.info("Trainer ready.")

    def train(self, resume_from: Optional[str] = None) -> None:
        """Run the full training loop, optionally resuming from a checkpoint."""
        if self.pool is None:
            raise RuntimeError("Call setup() first.")

        tc = self.config.train
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path = LOG_DIR / "training_log.jsonl"

        if resume_from:
            self.pool.load_adapters(resume_from)
            logger.info(f"Resumed from {resume_from}")

        logger.info(f"Starting training: {tc.max_episodes} episodes, batch={tc.batch_size}")
        start_time = time.time()

        while self._episode < tc.max_episodes:

            # ── League play: swap opponents with probability league_mix_ratio ─
            using_league = False
            swapped_agents: list[str] = []
            if self.league and self.league.should_use_historical():
                for agent in ["prosecutor", "defense"]:
                    ckpt = self.league.sample_opponent(agent, exclude_episode=self._episode)
                    if ckpt and ckpt.parent.exists():
                        self.pool.load_adapters(str(ckpt.parent), agents=[agent])
                        swapped_agents.append(agent)
                        using_league = True

            # ── Collect rollouts ───────────────────────────────────────────
            rollouts = self.collector.collect_batch(tc.batch_size)

            # Restore current policy after league-opponent collection
            if using_league and swapped_agents:
                latest = CHECKPOINT_DIR / "latest"
                if latest.exists():
                    self.pool.load_adapters(str(latest), agents=swapped_agents)

            if not rollouts:
                logger.warning(f"No rollouts at ep {self._episode}")
                self._episode += tc.batch_size
                continue

            # ── Store turns in persistent rollout buffers ──────────────────
            for rollout in rollouts:
                reward_map = {
                    "prosecutor": rollout.prosecutor_reward,
                    "defense":    rollout.defense_reward,
                    "judge":      rollout.judge_reward,
                }
                for agent in AGENTS:
                    turns = [
                        {"system": t.system, "prompt": t.prompt, "response": t.response,
                         "token_ids": t.token_ids, "log_probs": t.log_probs}
                        for t in rollout.turns if t.agent == agent
                    ]
                    if turns:
                        self._buffers.add_episode(
                            agent=agent, case_id=rollout.case_id,
                            episode=self._episode, turns=turns,
                            reward=reward_map[agent],
                        )

            # ── GRPO updates ───────────────────────────────────────────────
            batches = _assign_rewards_to_turns(rollouts)
            metrics: dict[str, dict] = {}

            for agent in ["prosecutor", "defense"]:
                if batches[agent].rewards:
                    metrics[agent] = self.updaters[agent].update(batches[agent])

            if self._episode % tc.judge_update_interval == 0:
                if batches["judge"].rewards:
                    metrics["judge"] = self.updaters["judge"].update(batches["judge"])

            # ── Compute stats ──────────────────────────────────────────────
            n = max(1, len(rollouts))
            j_correct   = sum(r.judge_correct for r in rollouts) / n
            p_win_rate  = sum(r.judge_ruling == "prosecution_wins" for r in rollouts) / n
            avg_rewards = {
                a: sum(getattr(r, f"{a}_reward") for r in rollouts) / n for a in AGENTS
            }
            elapsed = time.time() - start_time

            # ── Log to file and stdout ─────────────────────────────────────
            log_entry = {
                "episode":               self._episode,
                "elapsed_s":             round(elapsed, 1),
                "n_rollouts":            len(rollouts),
                "judge_correct_rate":    round(j_correct, 4),
                "prosecution_win_rate":  round(p_win_rate, 4),
                "avg_rewards":           {k: round(v, 4) for k, v in avg_rewards.items()},
                "losses":                {a: round(metrics.get(a, {}).get("loss", 0.0), 6)
                                          for a in AGENTS},
                "lr":                    round(metrics.get("prosecutor", {}).get("lr", 0.0), 8),
                "league_used":           using_league,
                "buffer_sizes":          {a: len(self._buffers[a]) for a in AGENTS},
            }
            logger.info(
                f"Ep {self._episode:6d} | J_acc={j_correct:.1%} | "
                f"P_win={p_win_rate:.1%} | "
                f"P={avg_rewards['prosecutor']:.3f} D={avg_rewards['defense']:.3f} "
                f"J={avg_rewards['judge']:.3f} | {elapsed/60:.1f}m"
            )
            with open(log_path, "a") as f:
                f.write(json.dumps(log_entry) + "\n")

            # W&B
            if self.wb:
                self.wb.log({
                    "judge_correct_rate":   j_correct,
                    "prosecution_win_rate": p_win_rate,
                    **{f"reward/{a}": v for a, v in avg_rewards.items()},
                    **{f"loss/{a}": metrics.get(a, {}).get("loss", 0.0) for a in AGENTS},
                    "lr":          metrics.get("prosecutor", {}).get("lr", 0.0),
                    "league_used": int(using_league),
                }, step=self._episode)

            self._episode += tc.batch_size

            # ── Periodic evaluation ────────────────────────────────────────
            if self._episode % self.config.eval_interval == 0:
                self._run_periodic_eval()

            # ── Checkpoint + league registration ──────────────────────────
            if self._episode % tc.save_interval == 0:
                ckpt_dir = CHECKPOINT_DIR / f"episode_{self._episode:07d}"
                self.pool.save_adapters(str(ckpt_dir))

                # "latest" symlink for easy --resume
                latest = CHECKPOINT_DIR / "latest"
                if latest.is_symlink():
                    latest.unlink()
                try:
                    latest.symlink_to(ckpt_dir.resolve())
                except OSError:
                    pass

                if self.league:
                    self.league.add_checkpoint(
                        episode=self._episode,
                        checkpoint_dir=ckpt_dir,
                        metrics={"judge_accuracy": j_correct, "prosecutor_win_rate": p_win_rate},
                    )
                logger.info(f"Checkpoint: {ckpt_dir}")

        logger.info(
            f"Training complete — {self._episode} episodes in "
            f"{(time.time()-start_time)/3600:.1f}h"
        )
        if self.wb:
            self.wb.finish()

    def _run_periodic_eval(self) -> None:
        """Run a quick mid-training evaluation (50 cases)."""
        try:
            from ai_courtroom.evaluation.evaluator import Evaluator
            ev = Evaluator(self.pool, self.case_db, self.config)
            summary = ev.evaluate(n_cases=50, verbose=False)
            logger.info(
                f"[Eval ep {self._episode}] Judge accuracy: "
                f"{summary.judge_accuracy:.1%} ({summary.n_cases} cases)"
            )
            ev.save_results(LOG_DIR / f"eval_ep{self._episode:07d}.json", summary)
            if self.wb:
                self.wb.log({
                    "eval/judge_accuracy":      summary.judge_accuracy,
                    "eval/prosecution_win_rate": summary.prosecution_win_rate,
                    "eval/ece":                  summary.ece,
                }, step=self._episode)
        except Exception as e:
            logger.warning(f"Periodic eval failed: {e}", exc_info=True)
