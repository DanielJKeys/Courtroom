"""
agents/agent_pool.py — Manages all three LLM agents and their LoRA adapters.

Architecture:
  - One frozen base model (loaded in 4-bit quantization)
  - Three independent LoRA adapter sets (prosecutor, defense, judge)
  - Adapters are hot-swapped per turn via PEFT's set_adapter()

Memory budget (approximate, single 24GB GPU):
  - Mistral-7B in 4-bit: ~4GB
  - Three LoRA adapters (rank 16-32): ~200-400MB total
  - KV cache + activations: ~8GB peak
  Total: ~13GB — comfortable on a single A100/H100 40GB or 4090 24GB.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

import torch
from peft import LoraConfig, TaskType, get_peft_model, PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    GenerationConfig,
)

from courtroom.config import Config, DEFAULT_CONFIG

logger = logging.getLogger(__name__)

AGENT_NAMES = ["prosecutor", "defense", "judge"]


class AgentPool:
    """
    Manages the three LLM agents sharing a single base model.

    Each agent has its own LoRA adapter, which is activated when that
    agent's turn occurs. This avoids loading three separate full models
    into GPU memory.

    Usage:
        pool = AgentPool(config)
        pool.load()

        # Generate an argument:
        text = pool.generate("prosecutor", system_prompt, user_prompt)

        # Save adapters:
        pool.save_adapters("checkpoints/episode_1000/")

        # Load adapters:
        pool.load_adapters("checkpoints/episode_1000/")
    """

    def __init__(self, config: Config = DEFAULT_CONFIG):
        self.config = config
        self.model_config = config.model
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.tokenizer: Optional[AutoTokenizer] = None
        self.model: Optional[PeftModel] = None
        self._loaded: bool = False
        self._current_adapter: Optional[str] = None

    def load(self, base_model_id: Optional[str] = None) -> None:
        """
        Load the base model and initialize LoRA adapters for all three agents.

        Args:
            base_model_id: Override the model ID from config.
        """
        model_id = base_model_id or self.model_config.base_model_id
        mc = self.model_config

        logger.info(f"Loading base model: {model_id}")

        # ── Tokenizer ──────────────────────────────────────────────────────
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            padding_side="left",   # For decoder-only LM generation
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # ── Base model (4-bit quantized) ───────────────────────────────────
        bnb_config = None
        if mc.load_in_4bit and self.device == "cuda":
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )

        base_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            torch_dtype=torch.bfloat16,
            device_map="auto" if self.device == "cuda" else None,
            trust_remote_code=True,
        )
        base_model.config.use_cache = False  # Required for gradient checkpointing

        # ── LoRA adapters ──────────────────────────────────────────────────
        # Add the first adapter (prosecutor) via get_peft_model
        prosecutor_lora = LoraConfig(
            r=mc.lora_rank,
            lora_alpha=mc.lora_alpha,
            lora_dropout=mc.lora_dropout,
            target_modules=mc.lora_target_modules,
            task_type=TaskType.CAUSAL_LM,
            bias="none",
        )
        self.model = get_peft_model(base_model, prosecutor_lora, adapter_name="prosecutor")

        # Add defense adapter (same config, separate weights)
        defense_lora = LoraConfig(
            r=mc.lora_rank,
            lora_alpha=mc.lora_alpha,
            lora_dropout=mc.lora_dropout,
            target_modules=mc.lora_target_modules,
            task_type=TaskType.CAUSAL_LM,
            bias="none",
        )
        self.model.add_adapter("defense", defense_lora)

        # Add judge adapter (larger rank for harder task)
        judge_lora = LoraConfig(
            r=mc.judge_lora_rank,
            lora_alpha=mc.judge_lora_alpha,
            lora_dropout=mc.lora_dropout,
            target_modules=mc.judge_lora_target_modules,
            task_type=TaskType.CAUSAL_LM,
            bias="none",
        )
        self.model.add_adapter("judge", judge_lora)

        # Start with prosecutor active
        self.model.set_adapter("prosecutor")
        self._current_adapter = "prosecutor"
        self._loaded = True

        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(
            f"Model loaded. "
            f"Total params: {total_params/1e6:.1f}M, "
            f"Trainable (all adapters): {trainable_params/1e6:.1f}M"
        )

    def _switch_adapter(self, agent: str) -> None:
        """Activate the LoRA adapter for the given agent (no-op if already active)."""
        if agent not in AGENT_NAMES:
            raise ValueError(f"Unknown agent: {agent}. Must be one of {AGENT_NAMES}")
        if self._current_adapter != agent:
            self.model.set_adapter(agent)
            self._current_adapter = agent

    @torch.inference_mode()
    def generate(
        self,
        agent: str,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: Optional[int] = None,
    ) -> str:
        """
        Generate text from the specified agent.

        Automatically switches the active LoRA adapter before generation.

        Args:
            agent: "prosecutor", "defense", or "judge"
            system_prompt: System message for the agent
            user_prompt: User-turn message (case + transcript)
            max_new_tokens: Override token limit from config

        Returns:
            Generated text string (stripped of prompt).
        """
        if not self._loaded:
            raise RuntimeError("Call load() before generate()")

        self._switch_adapter(agent)
        mc = self.model_config

        if max_new_tokens is None:
            max_new_tokens = (
                mc.max_new_tokens_verdict
                if agent == "judge"
                else mc.max_new_tokens_argument
            )

        # Format as chat using the tokenizer's chat template
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        try:
            input_ids = self.tokenizer.apply_chat_template(
                messages,
                return_tensors="pt",
                add_generation_prompt=True,
                truncation=True,
                max_length=3072,  # Reserve headroom for generation
            ).to(self.device)
        except Exception:
            # Fallback for tokenizers without chat template
            combined = f"<s>[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{user_prompt} [/INST]"
            input_ids = self.tokenizer(
                combined,
                return_tensors="pt",
                truncation=True,
                max_length=3072,
            ).input_ids.to(self.device)

        gen_config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=mc.do_sample,
            temperature=mc.temperature,
            top_p=mc.top_p,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            output_ids = self.model.generate(input_ids, generation_config=gen_config)

        # Decode only the newly generated tokens
        new_tokens = output_ids[0][input_ids.shape[-1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return text.strip()

    def get_adapter_params(self, agent: str) -> dict[str, torch.Tensor]:
        """Return a dict of LoRA parameter tensors for the given agent."""
        self._switch_adapter(agent)
        return {
            name: param.data.clone()
            for name, param in self.model.named_parameters()
            if param.requires_grad and "lora" in name.lower()
        }

    def save_adapters(self, checkpoint_dir: str, agents: list[str] | None = None) -> None:
        """
        Save LoRA adapter weights to disk.

        Args:
            checkpoint_dir: Directory to save to. Subdirectories will be created
                            for each agent (e.g., checkpoint_dir/prosecutor/).
            agents: Which agents to save. Defaults to all.
        """
        from pathlib import Path
        checkpoint_dir = Path(checkpoint_dir)
        agents = agents or AGENT_NAMES

        for agent in agents:
            agent_dir = checkpoint_dir / agent
            agent_dir.mkdir(parents=True, exist_ok=True)
            self._switch_adapter(agent)
            self.model.save_pretrained(str(agent_dir), selected_adapters=[agent])
            logger.info(f"Saved {agent} adapter to {agent_dir}")

    def load_adapters(
        self,
        checkpoint_dir: str,
        agents: list[str] | None = None,
    ) -> None:
        """
        Load LoRA adapter weights from disk (in-place update).

        Args:
            checkpoint_dir: Directory containing per-agent subdirectories.
            agents: Which agents to load. Defaults to all.
        """
        from pathlib import Path
        checkpoint_dir = Path(checkpoint_dir)
        agents = agents or AGENT_NAMES

        for agent in agents:
            agent_dir = checkpoint_dir / agent
            if not agent_dir.exists():
                logger.warning(f"No checkpoint found for {agent} at {agent_dir}")
                continue
            self.model.load_adapter(str(agent_dir), adapter_name=agent)
            logger.info(f"Loaded {agent} adapter from {agent_dir}")

        self.model.set_adapter(AGENT_NAMES[0])
        self._current_adapter = AGENT_NAMES[0]

    def train_mode(self, agent: str) -> None:
        """Put the specified agent's adapter in training mode."""
        self._switch_adapter(agent)
        self.model.train()
        # Freeze base model, keep adapter trainable
        for name, param in self.model.named_parameters():
            if "lora" in name.lower() and self._current_adapter in name:
                param.requires_grad_(True)
            else:
                param.requires_grad_(False)

    def eval_mode(self) -> None:
        """Put all adapters in eval mode."""
        self.model.eval()

    def export_merged_model(
        self,
        checkpoint_dir: str,
        output_dir: str,
        agents: list[str] | None = None,
    ) -> None:
        """
        Export merged (adapter + base) models for inference deployment.

        Merges each agent's LoRA adapters into the base model and saves as
        standalone models. These can be loaded without the base model for faster inference.

        Args:
            checkpoint_dir: Directory containing saved adapters.
            output_dir: Directory to save merged models.
            agents: Which agents to export. Defaults to all.
        """
        from pathlib import Path
        checkpoint_dir = Path(checkpoint_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        agents = agents or AGENT_NAMES

        # Load adapters if not already loaded
        try:
            self.load_adapters(str(checkpoint_dir), agents=agents)
        except Exception as e:
            logger.warning(f"Could not load adapters: {e}")

        self.eval_mode()

        for agent in agents:
            try:
                # Switch to agent's adapter
                self._switch_adapter(agent)
                logger.info(f"Merging {agent} adapter...")

                # Merge adapter into base model
                merged_model = self.model.merge_and_unload()

                # Save merged model
                agent_output = output_dir / f"agent_{agent}"
                agent_output.mkdir(parents=True, exist_ok=True)
                merged_model.save_pretrained(str(agent_output))
                self.tokenizer.save_pretrained(str(agent_output))

                logger.info(f"✓ Exported {agent} to {agent_output}")

                # Reload adapter for next agent (merge_and_unload() removes it)
                self.model.load_adapter(
                    str(checkpoint_dir / agent),
                    adapter_name=agent,
                )

            except Exception as e:
                logger.error(f"Failed to export {agent}: {e}", exc_info=True)

        logger.info(f"✓ All models exported to {output_dir}")

    @property
    def is_loaded(self) -> bool:
        return self._loaded
