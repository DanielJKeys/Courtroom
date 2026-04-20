# AI Courtroom — Multi-Agent RL System

Three LLM agents — **Prosecutor**, **Defense Attorney**, and **Judge** — train through adversarial legal debate over historical court cases. Built on [Farama PettingZoo](https://pettingzoo.farama.org/) AEC and trained with GRPO.

```
Prosecutor argues → Defense counters → … (up to 20 turns) → Judge rules
                                                                    ↓
                    Historical outcome ──────────────── Judge reward (+1 / -1)
                    Win/loss ────────────────────────── Debater reward (1 / 0)
```

---

## Quick Start

```bash
# 1. Install (no GPU needed for data download + testing)
pip install -e ".[dev]"

# 2. Download SCDB — ~9,000 SCOTUS cases, free, no API key
make data

# 3. Verify the environment loop without a GPU
make dry-run

# 4. Run the test suite (149 tests, ~3s)
make test

# 5. Launch the Streamlit UI dashboard
courtroom-ui
# or
python -m streamlit run ui/app.py

# 6. Train (requires GPU + training deps)
pip install -e ".[train]"
make train
```

**Dry-run output** (no GPU, confirms data loading and env loop):

```
🔧 DRY RUN MODE — using stub agents (no LLM loaded)

✓ Database: 8972 cases (8075 train, 897 eval)

── Episode 1 ─────────────────────────────────────
   Case: Miranda v. Arizona
   Domain: criminal
   Outcome: defense_wins
   Ruling: prosecution_wins (correct=False)
   Rewards → P:1.00  D:0.00  J:-1.00
   Debate turns: 20  (+ 1 judge verdict)

✓ Dry run complete (5 episodes). Environment is working correctly.
```

---

## Project Structure

```
courtroom/
├── data/
│   ├── schema.py              # CaseRecord dataclass — canonical data contract
│   ├── case_db.py             # SQLite database with curriculum-aware sampling
│   ├── pipeline.py            # Unified ingestion pipeline (all sources → DB)
│   └── sources/
│       ├── scdb.py            # Washington Univ. Supreme Court Database
│       ├── courtlistener.py   # CourtListener bulk JSON + REST API
│       ├── cap.py             # Harvard Caselaw Access Project
│       └── oyez.py            # Oyez oral argument transcripts
├── env/
│   ├── courtroom_env.py       # PettingZoo AEC environment
│   ├── reward_engine.py       # Reward computation + verdict parsing
│   └── prompts.py             # Agent prompt templates
├── agents/
│   ├── agent_pool.py          # Shared base model + 3 LoRA adapters
│   ├── prosecutor.py          # Prosecutor agent wrapper
│   ├── defense.py             # Defense attorney wrapper
│   └── judge.py               # Judge agent wrapper
├── training/
│   ├── trainer.py             # GRPO training loop + W&B logging
│   ├── rollout_buffer.py      # Per-agent experience buffer with persistence
│   └── league.py              # League play checkpoint manager
├── evaluation/
│   └── evaluator.py           # Held-out accuracy + calibration metrics
├── scripts/
│   ├── download_data.py       # One-command data download
│   └── train.py               # Training entry point
├── tests/
│   ├── test_env.py            # Env, reward, prompt, schema tests (46)
│   └── test_config_and_data.py# Config, sources, DB, league, buffer (65)
├── config.py                  # All hyperparameters in one place
├── config.yaml                # Example YAML — copy and edit to customize
├── conftest.py                # Shared pytest fixtures
├── pyproject.toml             # Package metadata + optional dep groups
├── Makefile                   # Common dev commands
└── CONTRIBUTING.md            # How to add sources, agents, run tests
```

---

## Data Sources

| Source | Cases | Ground Truth | Access |
|--------|-------|--------------|--------|
| [SCDB](http://scdb.wustl.edu) | ~9,000 SCOTUS (1946–2023) | Excellent | Free download |
| [CourtListener](https://www.courtlistener.com) | 8M+ federal + state | Good | Free API key |
| [CAP (Harvard)](https://case.law) | 6.9M all US courts | Good | Free researcher token |
| [Oyez](https://www.oyez.org) | ~10,000 SCOTUS | SCOTUS + oral args | Free API |

```bash
# Recommended starting order:
python scripts/download_data.py --source scdb           # No key needed
python scripts/download_data.py --source oyez           # No key needed
python scripts/download_data.py --source courtlistener  # Needs API key
python scripts/download_data.py --source cap            # Needs researcher token
```

---

## Architecture

### Environment (PettingZoo AEC)

Turns alternate strictly: Prosecutor → Defense → … → Judge (terminal). The Judge acts once per episode and never sees the historical outcome — only the debate transcript and case facts.

### Agents (shared base + LoRA)

One frozen base model (Mistral-7B or LLaMA-3.1-8B in 4-bit) with three independent LoRA adapters. Fits in ~13 GB on a single 24 GB GPU.

### Training (GRPO)

Sparse terminal rewards: debaters get +1.0 for winning, Judge gets +1.0 for matching history and −1.0 for not matching. Optional shaped rewards for grounding and novelty.

**Curriculum:** Stage 1 (SCOTUS unanimous) → Stage 2 (contested) → Stage 3 (hard cases).

**League play:** Historical checkpoints are sampled as opponents with probability `league_mix_ratio` (default 30%) to prevent non-stationary cycling.

---

## Configuration

```yaml
# config.yaml — override any default
model:
  base_model_id: "microsoft/Phi-3-mini-4k-instruct"
  lora_rank: 8
train:
  max_episodes: 10000
  save_interval: 500
reward:
  grounding_bonus: 0.05
wandb_project: my-run
```

```bash
python scripts/train.py --config config.yaml
```

---

## Evaluation

```bash
make eval
# Judge accuracy target: >65% on held-out SCOTUS cases
# Human expert baseline: ~68%
```

---

## Makefile reference

| Command | Description |
|---------|-------------|
| `make install` | Install without GPU deps |
| `make install-train` | Install with torch/transformers |
| `make data` | Download SCDB (free) |
| `make data-all` | Download all sources |
| `make test` | Full test suite (149 tests) |
| `make dry-run` | Test env loop without GPU |
| `make train` | Train with config.yaml |
| `make eval` | Evaluate current checkpoint |

---

## License

MIT.
