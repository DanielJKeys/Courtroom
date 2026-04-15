# Contributing to AI Courtroom

Thank you for your interest in contributing. This guide covers the three most common contribution types: adding a new data source, extending the environment, and running the test suite.

---

## Development setup

```bash
# 1. Clone and install in editable mode (no GPU required for data + tests)
git clone https://github.com/your-org/ai-courtroom
cd ai-courtroom
pip install -e ".[dev]"

# 2. Run the test suite to verify your environment
make test-fast          # Skips GPU tests — runs in ~3s

# 3. Download a small data slice to work with
make data-test          # 100 SCDB cases, no API key needed
```

---

## Adding a new data source

Every data source lives in `ai_courtroom/data/sources/` and must produce `CaseRecord` objects. The contract is simple: parse your source, call `CaseRecord.from_dict()` or construct directly, yield valid records.

### Step 1 — Create the loader module

Create `ai_courtroom/data/sources/mysource.py`. Use an existing source as a template — `scdb.py` is the simplest.

The minimum your loader must provide:

```python
from ai_courtroom.data.schema import CaseRecord, DataSource, Outcome, Domain, ...

def load_mysource(path_or_config, ...) -> Iterator[CaseRecord]:
    for raw_item in your_data:
        record = CaseRecord(
            case_id=CaseRecord.make_id("mysource", raw_item["id"]),
            title=raw_item["name"],
            source=DataSource.MANUAL,          # or add a new enum value
            source_id=str(raw_item["id"]),
            court=raw_item["court"],
            jurisdiction=raw_item["jurisdiction"],
            year=raw_item["year"],
            domain=infer_domain_from_text(raw_item["text"]),
            facts_summary=truncate_to_tokens(raw_item["facts"], 600),
            charges_or_claims=[raw_item.get("charge", "")],
            prosecution_position=raw_item.get("prosecution_arg", ""),
            defense_position=raw_item.get("defense_arg", ""),
            actual_outcome=map_your_outcome(raw_item["outcome"]),
            outcome_notes=raw_item.get("notes", ""),
            difficulty=compute_difficulty(raw_item.get("majority"), raw_item.get("total")),
            curriculum_stage=CurriculumStage.STAGE_2,
        )
        if record.is_usable:
            yield record
```

**Key requirements:**
- `case_id` must be deterministic: always use `CaseRecord.make_id(source_name, source_id)`
- `facts_summary` must be ≥ 100 characters and ≤ 600 tokens
- `actual_outcome` must not be `Outcome.UNKNOWN` for the record to pass `is_usable`
- `year` must not be `None`

### Step 2 — Add a `DataSource` enum value (if needed)

In `ai_courtroom/data/schema.py`, add to the `DataSource` enum:

```python
class DataSource(str, Enum):
    SCDB = "scdb"
    COURTLISTENER = "courtlistener"
    CAP = "cap"
    OYEZ = "oyez"
    MANUAL = "manual"
    MYSOURCE = "mysource"      # Add here
```

### Step 3 — Wire into the pipeline

In `ai_courtroom/data/pipeline.py`, add a handler block inside `run_pipeline()`:

```python
if "mysource" in sources:
    console.print("[bold cyan]▶ Loading MySource…[/]")
    try:
        from ai_courtroom.data.sources.myource import load_myource
        records = load_myource(raw_dir / "myource_data.json")
        ins, skip = db.bulk_insert(records)
        console.print(f"  [green]MySource: {ins} inserted, {skip} skipped[/]")
    except Exception as e:
        console.print(f"  [red]MySource failed: {e}[/]")
```

Then add `"mysource"` to the `choices` list in `scripts/download_data.py`.

### Step 4 — Write tests

Add a `TestMySourceNormalizer` class in `tests/test_config_and_data.py` following the pattern of `TestSCDBLoader`. At minimum test:

- Basic normalization produces a usable `CaseRecord`
- Prosecution-wins and defense-wins outcomes are both detected
- Invalid/missing records return `None` or are skipped
- Domain inference produces a reasonable result

### Step 5 — Register in config

Add the source to `DataConfig.stage2_sources` (or `stage1_sources` if it has clean ground truth) in `config.py`.

---

## Modifying agent prompts

All prompts live in `ai_courtroom/env/prompts.py`. The functions `prosecutor_turn_prompt()`, `defense_turn_prompt()`, and `judge_verdict_prompt()` build the full prompt for each agent at each step.

**Important constraints:**
- `judge_verdict_prompt()` must never include `case.actual_outcome` or `case.outcome_notes` — these are ground truth only used for reward computation
- The Judge's output format (`RULING:`, `CONFIDENCE:`, `RATIONALE:`) must be preserved — `reward_engine.parse_judge_verdict()` depends on it
- Prompt changes should be validated against the existing tests: `TestPrompts` in `tests/test_env.py` checks the no-leakage constraint

---

## Modifying the reward function

The reward engine is in `ai_courtroom/env/reward_engine.py`. The main extension points are:

- `compute_grounding_bonus()` — add new signals for argument quality
- `compute_repetition_penalty()` — adjust the similarity threshold
- `RewardEngine.compute_episode_rewards()` — add new terminal reward terms

Any change to reward values must be reflected in the test assertions in `TestRewardEngine`.

---

## Running tests

```bash
# Full suite (149 tests, ~3s, no GPU needed)
make test

# Fast subset (skips slow/gpu/data marked tests)
make test-fast

# With coverage report
make test-cov

# Single file
python -m pytest tests/test_config_and_data.py -v

# Single test class
python -m pytest tests/test_env.py::TestRewardEngine -v

# Verify the environment loop works without a GPU
make dry-run
```

### Test markers

| Marker | Meaning |
|--------|---------|
| `@pytest.mark.slow` | Takes >1s or requires large data |
| `@pytest.mark.gpu` | Requires CUDA device |
| `@pytest.mark.integration` | End-to-end with real model |
| `@pytest.mark.data` | Hits external APIs |

Mark your tests appropriately so contributors without GPUs can still run the suite.

---

## Code style

The project uses `ruff` for linting and formatting:

```bash
make lint          # Lint and auto-fix
make typecheck     # mypy type checking
```

Line length is 100. All public functions should have docstrings. Type hints are required for function signatures.

---

## Pull request checklist

- [ ] All 149 existing tests still pass (`make test-fast`)
- [ ] New functionality has tests
- [ ] No torch imports at module level in non-training modules
- [ ] `Config.from_yaml` handles any new config fields you add
- [ ] Data source normalizers return `None` (not raise) for malformed input
- [ ] Judge prompt does not leak `actual_outcome` or `outcome_notes`
