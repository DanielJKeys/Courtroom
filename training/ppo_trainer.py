"""
training/ppo_trainer.py — PPO (Proximal Policy Optimization) alternative to GRPO.

Use this when:
  - You need a critic/value baseline to reduce reward variance
  - Your reward signal is very noisy (PPO's value function helps)
  - You prefer the well-established PPO theoretical guarantees

Use GRPO (trainer.py) when:
  - You want to avoid the memory overhead of a separate value network
  - Your reward signal is clean (sparse win/loss)
  - You're working on a single GPU (GRPO fits better)

PPO reference: Schulman et al. 2017 https://arxiv.org/abs/1707.06347
Clipped objective: L^CLIP = E[min(r_t * A_t, clip(r_t, 1-ε, 1+ε) * A_t)]
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW

from ai_courtroom.agents.agent_pool import AgentPool
from ai_courtroom.config import Config, DEFAULT_CONFIG
from ai_courtroom.training.trainer import AgentBatch, _normalize_rewards

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lightweight value head (critic)
# ---------------------------------------------------------------------------

class ValueHead(nn.Module):
    """
    A small MLP that maps the last hidden state of the LLM to a scalar value
    estimate V(s). Trained separately from the policy (actor).

    Architecture:
        hidden_size → 512 → 256 → 1
    """

    def __init__(self, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, last_hidden_state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            last_hidden_state: (batch, seq_len, hidden_size)
        Returns:
            values: (batch,) scalar value estimates
        """
        # Use the last non-padding token's hidden state
        pooled = last_hidden_state[:, -1, :]   # (batch, hidden_size)
        return self.net(pooled).squeeze(-1)     # (batch,)


class PPOValueNetwork:
    """
    Wraps a ValueHead per agent. Each agent has its own value head
    (but shares the frozen LLM backbone for feature extraction).
    """

    def __init__(self, pool: AgentPool, config: Config = DEFAULT_CONFIG):
        self.pool = pool
        self.config = config
        self._heads: dict[str, ValueHead] = {}
        self._optimizers: dict[str, AdamW] = {}

    def _get_hidden_size(self) -> int:
        """Infer LLM hidden size from the model config."""
        model_config = self.pool.model.config
        return getattr(model_config, "hidden_size",
               getattr(model_config, "n_embd",
               getattr(model_config, "d_model", 4096)))

    def get_head(self, agent: str) -> ValueHead:
        """Get (or lazily create) the value head for an agent."""
        if agent not in self._heads:
            hidden_size = self._get_hidden_size()
            head = ValueHead(hidden_size).to(self.pool.device)
            self._heads[agent] = head
            self._optimizers[agent] = AdamW(
                head.parameters(),
                lr=self.config.train.learning_rate * 2,   # Value head trains faster
                weight_decay=self.config.train.weight_decay,
            )
            logger.info(f"Created value head for {agent} (hidden={hidden_size})")
        return self._heads[agent]

    @torch.inference_mode()
    def estimate_value(self, agent: str, input_ids: torch.Tensor) -> float:
        """
        Estimate V(s) for the current state (input token sequence).

        Args:
            agent: Agent name.
            input_ids: (1, seq_len) token IDs.

        Returns:
            Scalar value estimate.
        """
        self.pool._switch_adapter(agent)
        head = self.get_head(agent)
        head.eval()

        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            outputs = self.pool.model(
                input_ids, output_hidden_states=True, use_cache=False
            )
        last_hidden = outputs.hidden_states[-1].float()
        value = head(last_hidden).item()
        return value

    def update_value(
        self, agent: str, input_ids: torch.Tensor, returns: torch.Tensor
    ) -> float:
        """
        Perform one value head update step using MSE loss.

        Args:
            agent: Agent name.
            input_ids: (batch, seq_len) token IDs.
            returns: (batch,) discounted return targets.

        Returns:
            Value loss scalar.
        """
        self.pool._switch_adapter(agent)
        head = self.get_head(agent)
        head.train()
        optimizer = self._optimizers[agent]

        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            outputs = self.pool.model(
                input_ids, output_hidden_states=True, use_cache=False
            )
        last_hidden = outputs.hidden_states[-1].float()
        predicted = head(last_hidden)
        loss = F.mse_loss(predicted, returns.to(self.pool.device))

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
        return loss.item()

    def save(self, directory) -> None:
        """Save all value heads to disk."""
        from pathlib import Path
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for agent, head in self._heads.items():
            torch.save(head.state_dict(), directory / f"{agent}_value_head.pt")

    def load(self, directory) -> None:
        """Load value heads from disk."""
        from pathlib import Path
        directory = Path(directory)
        for agent in ["prosecutor", "defense", "judge"]:
            path = directory / f"{agent}_value_head.pt"
            if path.exists():
                head = self.get_head(agent)
                head.load_state_dict(torch.load(path, map_location=self.pool.device))
                logger.info(f"Loaded value head for {agent} from {path}")


# ---------------------------------------------------------------------------
# PPO Updater
# ---------------------------------------------------------------------------

@dataclass
class PPOStats:
    policy_loss: float = 0.0
    value_loss: float = 0.0
    entropy: float = 0.0
    kl: float = 0.0
    clip_fraction: float = 0.0
    n_samples: int = 0


class PPOUpdater:
    """
    Proximal Policy Optimization updater for one agent.

    Implements the clipped surrogate objective with:
      - Generalized Advantage Estimation (GAE) for variance reduction
      - Value function loss coefficient
      - Entropy bonus for exploration
      - KL penalty against base model (same as GRPO variant)

    The clipped objective prevents destructively large policy updates:
      r_t = pi(a|s) / pi_old(a|s)
      L_CLIP = E[min(r_t * A_t, clip(r_t, 1-eps, 1+eps) * A_t)]
    """

    def __init__(
        self,
        agent: str,
        pool: AgentPool,
        value_network: PPOValueNetwork,
        config: Config = DEFAULT_CONFIG,
    ):
        self.agent = agent
        self.pool = pool
        self.value_network = value_network
        self.config = config
        tc = config.train

        # Policy optimizer (LoRA adapter params only)
        pool.train_mode(agent)
        trainable = [p for p in pool.model.parameters() if p.requires_grad]
        self.policy_optimizer = AdamW(
            trainable,
            lr=tc.learning_rate,
            weight_decay=tc.weight_decay,
        )

        # PPO-specific hyperparameters
        self.clip_eps: float = 0.2          # Standard PPO clip range
        self.value_coeff: float = 0.5       # V loss weight in combined loss
        self.entropy_coeff: float = 0.01    # Entropy bonus weight
        self.gae_lambda: float = 0.95       # GAE lambda
        self.ppo_epochs: int = 4            # Epochs per batch update

    def compute_advantages(
        self,
        rewards: list[float],
        values: list[float],
        gamma: float = 0.99,
    ) -> list[float]:
        """
        Compute Generalized Advantage Estimates (GAE).

        GAE smooths the bias-variance tradeoff between TD and Monte Carlo:
          A_t = sum_{l=0}^{inf} (gamma * lambda)^l * delta_{t+l}
          delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)

        Args:
            rewards: Per-step reward list (terminal reward replicated across turns).
            values: Per-step value estimates from the value head.
            gamma: Discount factor.

        Returns:
            List of advantage estimates, same length as rewards.
        """
        advantages = []
        gae = 0.0
        n = len(rewards)

        for t in reversed(range(n)):
            next_value = values[t + 1] if t + 1 < n else 0.0
            delta = rewards[t] + gamma * next_value - values[t]
            gae = delta + gamma * self.gae_lambda * gae
            advantages.insert(0, gae)

        return advantages

    def update(self, batch: AgentBatch) -> PPOStats:
        """
        Run PPO_EPOCHS gradient update steps on the batch.

        Args:
            batch: Per-agent batch of rollout data.

        Returns:
            PPOStats with loss metrics.
        """
        if not batch.rewards:
            return PPOStats()

        normalized_rewards = _normalize_rewards(batch.rewards)
        stats = PPOStats()
        tokenizer = self.pool.tokenizer
        model = self.pool.model

        for epoch in range(self.ppo_epochs):
            for i, (system, prompt, response, old_lps, reward_norm) in enumerate(
                zip(
                    batch.systems, batch.prompts, batch.responses,
                    batch.log_probs, normalized_rewards,
                )
            ):
                if not response or not old_lps:
                    continue

                self.pool.train_mode(self.agent)

                # Build token sequences
                messages = [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ]
                try:
                    input_ids = tokenizer.apply_chat_template(
                        messages, return_tensors="pt",
                        add_generation_prompt=True,
                        truncation=True, max_length=3072,
                    ).to(self.pool.device)
                except Exception:
                    combined = f"[INST] <<SYS>>\n{system}\n<</SYS>>\n\n{prompt} [/INST]"
                    input_ids = tokenizer(
                        combined, return_tensors="pt",
                        truncation=True, max_length=3072,
                    ).input_ids.to(self.pool.device)

                response_ids = tokenizer(
                    response, return_tensors="pt", add_special_tokens=False,
                ).input_ids.to(self.pool.device)

                if response_ids.shape[-1] == 0:
                    continue

                full_ids = torch.cat([input_ids, response_ids], dim=-1)

                with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                    outputs = model(
                        full_ids, use_cache=False, output_hidden_states=True
                    )
                    logits = outputs.logits

                response_len = response_ids.shape[-1]
                response_logits = logits[0, input_ids.shape[-1] - 1:-1, :]
                new_log_probs = F.log_softmax(response_logits, dim=-1)

                n_tokens = min(response_len, new_log_probs.shape[0], len(old_lps))
                token_new_lps = new_log_probs[
                    torch.arange(n_tokens),
                    response_ids[0, :n_tokens],
                ]
                old_lp_tensor = torch.tensor(
                    old_lps[:n_tokens], dtype=torch.float32,
                    device=self.pool.device,
                )

                # PPO clipped ratio
                log_ratio = token_new_lps - old_lp_tensor
                ratio = log_ratio.exp()
                advantage = torch.tensor(
                    reward_norm, dtype=torch.float32, device=self.pool.device
                )

                surr1 = ratio * advantage
                surr2 = ratio.clamp(1 - self.clip_eps, 1 + self.clip_eps) * advantage
                policy_loss = -torch.min(surr1, surr2).mean()

                # Entropy bonus (encourages exploration)
                probs = new_log_probs.exp()
                entropy = -(probs * new_log_probs).sum(dim=-1).mean()
                entropy_loss = -self.entropy_coeff * entropy

                # KL penalty
                kl = (token_new_lps - old_lp_tensor).mean()
                kl_loss = self.config.train.kl_coeff * kl

                # Value loss
                last_hidden = outputs.hidden_states[-1].float()
                value_head = self.value_network.get_head(self.agent)
                predicted_value = value_head(last_hidden).squeeze(-1).mean()
                value_target = torch.tensor(
                    reward_norm, dtype=torch.float32, device=self.pool.device
                )
                value_loss = self.value_coeff * F.mse_loss(
                    predicted_value, value_target
                )

                total_loss = policy_loss + entropy_loss + kl_loss + value_loss

                self.policy_optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    self.config.train.max_grad_norm,
                )
                self.policy_optimizer.step()

                # Accumulate stats
                clip_frac = ((ratio - 1).abs() > self.clip_eps).float().mean().item()
                stats.policy_loss += policy_loss.item()
                stats.value_loss += value_loss.item()
                stats.entropy += entropy.item()
                stats.kl += kl.item()
                stats.clip_fraction += clip_frac
                stats.n_samples += 1

        if stats.n_samples > 0:
            n = stats.n_samples
            stats.policy_loss /= n
            stats.value_loss /= n
            stats.entropy /= n
            stats.kl /= n
            stats.clip_fraction /= n

        return stats
