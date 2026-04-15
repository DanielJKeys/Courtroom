# Makefile — AI Courtroom development commands
#
# Usage:
#   make install        Install package in editable mode (no GPU deps)
#   make install-train  Install with training dependencies (torch, transformers, etc.)
#   make data           Download SCDB data (free, no API key needed)
#   make data-all       Download all data sources
#   make test           Run the full test suite
#   make test-fast      Run only non-slow tests
#   make dry-run        Verify environment loop without a GPU
#   make train          Run training with default config
#   make eval           Run evaluation only
#   make lint           Lint with ruff
#   make typecheck      Type-check with mypy
#   make clean          Remove build artifacts and caches

PYTHON     ?= python3
PIP        ?= pip
DB         ?= data/cases.db
CONFIG     ?= config.yaml

.PHONY: all install install-train data data-all test test-fast dry-run \
        train eval lint typecheck clean help

# ── Installation ─────────────────────────────────────────────────────────────

install:
	$(PIP) install -e ".[dev]"

install-train:
	$(PIP) install -e ".[all]"

# ── Data pipeline ─────────────────────────────────────────────────────────────

data:
	@echo "▶ Downloading SCDB (free, ~9k SCOTUS cases)…"
	$(PYTHON) scripts/download_data.py --source scdb --output $(DB)

data-all:
	@echo "▶ Downloading all data sources…"
	@echo "  Make sure COURTLISTENER_API_KEY and CAP_API_KEY are set."
	$(PYTHON) scripts/download_data.py --source all --output $(DB)

data-test:
	@echo "▶ Downloading a small test slice (100 cases per source)…"
	$(PYTHON) scripts/download_data.py --source scdb --max 100 --output $(DB)

# ── Testing ───────────────────────────────────────────────────────────────────

test:
	$(PYTHON) -m pytest tests/ -v --tb=short

test-fast:
	$(PYTHON) -m pytest tests/ -v --tb=short -m "not slow and not gpu and not data"

test-cov:
	$(PYTHON) -m pytest tests/ --cov=ai_courtroom --cov-report=html --cov-report=term-missing

# ── Training ──────────────────────────────────────────────────────────────────

dry-run:
	@echo "▶ Dry-run: testing the episode loop without a GPU…"
	$(PYTHON) scripts/train.py --dry-run --episodes 5 --db $(DB)

train:
	$(PYTHON) scripts/train.py --config $(CONFIG) --db $(DB)

train-resume:
	$(PYTHON) scripts/train.py --config $(CONFIG) --db $(DB) --resume checkpoints/latest

eval:
	$(PYTHON) scripts/train.py --eval-only --db $(DB) --n-eval 200

# ── Code quality ──────────────────────────────────────────────────────────────

lint:
	$(PYTHON) -m ruff check ai_courtroom/ --fix

typecheck:
	$(PYTHON) -m mypy ai_courtroom/ --ignore-missing-imports

# ── Cleanup ───────────────────────────────────────────────────────────────────

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "htmlcov" -exec rm -rf {} + 2>/dev/null || true
	@echo "✓ Clean."

# ── Help ──────────────────────────────────────────────────────────────────────

help:
	@echo ""
	@echo "AI Courtroom — Multi-Agent RL Training System"
	@echo "════════════════════════════════════════════════"
	@echo ""
	@echo "  Setup:"
	@echo "    make install        Install (no GPU deps — for data + testing)"
	@echo "    make install-train  Install with GPU/training dependencies"
	@echo ""
	@echo "  Data:"
	@echo "    make data           Download SCDB (free, ~9k SCOTUS cases)"
	@echo "    make data-test      Download 100-case test slice"
	@echo "    make data-all       Download all sources (needs API keys)"
	@echo ""
	@echo "  Development:"
	@echo "    make test           Run full test suite (46 tests)"
	@echo "    make test-fast      Skip slow/GPU/data tests"
	@echo "    make dry-run        Verify env loop without GPU"
	@echo "    make lint           Lint with ruff"
	@echo "    make typecheck      Type-check with mypy"
	@echo ""
	@echo "  Training:"
	@echo "    make train          Train with config.yaml"
	@echo "    make train-resume   Resume from latest checkpoint"
	@echo "    make eval           Evaluate current checkpoint"
	@echo ""
	@echo "  Environment variables:"
	@echo "    COURTLISTENER_API_KEY   CourtListener API token (free)"
	@echo "    CAP_API_KEY             Harvard CAP API token (free)"
	@echo "    WANDB_API_KEY           Weights & Biases token (optional)"
	@echo ""
