# UI Implementation Summary

## What's New

A complete web-based interface for viewing training results and running live inference with the AI Courtroom agents.

## Components Created

### Main App (`ui/app.py`)
- Streamlit entry point with sidebar navigation
- Home dashboard with quick stats
- Database status and warnings
- Four main pages accessible from sidebar

### Pages (`ui/pages/`)

1. **Training Metrics** (`training.py`)
   - Real-time reward curves for all three agents
   - Judge accuracy tracking
   - Key metrics: episode count, average rewards, accuracy
   - Recent episodes table with detailed stats
   - Auto-refresh option (5s intervals)
   - Reads from `logs/training_*.json` (JSON Lines format)

2. **Live Inference** (`inference.py`)
   - Case selection with search
   - Case detail display (domain, outcome, charges, facts)
   - Run debate button to execute agents
   - Debate transcript with styled responses
   - Verdict comparison with historical outcome
   - Advanced options for checkpoint selection
   - Stub agents for demo (rule-based responses)
   - Extensible for real model loading

3. **Case Browser** (`case_browser.py`)
   - Full case database explorer
   - Multi-filter support: domain, outcome, dataset split
   - Search by title or case ID
   - Pagination (10/25/50/100 results per page)
   - Detailed case information in expandable cards
   - Database statistics
   - Word count and difficulty metrics

### Utilities
- `ui/utils.py`: Helper functions for DB/model loading
- `ui/.gitignore`: Ignore Streamlit cache files
- `.streamlit/config.toml`: Theme and UI configuration
- `ui/README.md`: Comprehensive UI documentation

## Installation

```bash
# Install UI dependencies
pip install -e ".[ui]"

# Or install all (including dev)
pip install -e ".[all]"
```

## Running

```bash
# Using Make (recommended)
make ui

# Or directly
streamlit run ui/app.py

# Or as command-line tool
courtroom-ui
```

UI will be available at: `http://localhost:8501`

## Key Features

✅ **Real-time training metrics** with auto-refresh  
✅ **Interactive case browser** with filtering & search  
✅ **Live inference** to run debates on any case  
✅ **Styled UI** with custom colors and layout  
✅ **Responsive design** works on all screen sizes  
✅ **Demo mode** runs without GPU (stub agents)  
✅ **Extensible** for loading trained checkpoints  

## Files Modified

1. `pyproject.toml`:
   - Added streamlit, plotly to dev deps
   - Created new `ui` extra dependencies
   - Fixed package script entries
   - Fixed all entry point references

2. `Makefile`:
   - Added `make ui` command
   - Fixed lint/typecheck to use `courtroom/` not `ai_courtroom/`
   - Updated help text with UI instructions

## Files Created

```
ui/
├── __init__.py                 # Package marker
├── .gitignore                  # Streamlit cache ignore
├── README.md                   # Comprehensive documentation
├── app.py                      # Main Streamlit app
├── utils.py                    # Helper utilities
└── pages/
    ├── __init__.py             # Package marker
    ├── training.py             # Training metrics dashboard
    ├── inference.py            # Live inference interface
    └── case_browser.py         # Case database explorer

.streamlit/
└── config.toml                 # Streamlit configuration
```

## Usage Examples

### Viewing Training Progress
1. In terminal 1: `make train`
2. In terminal 2: `make ui`
3. Go to "Training Metrics" page
4. Enable "Auto-refresh" to see updates

### Running Inference
1. Make sure database exists: `make data` or `make data-test`
2. Go to "Live Inference" page
3. Search for and select a case
4. Click "Start Debate" to run agents

### Exploring Cases
1. Go to "Case Browser" page
2. Use filters to narrow results
3. Click on cases to see full details
4. Check usability status for training-ready cases

## Next Steps

To make it production-ready:

1. **Real Model Integration**
   - Implement checkpoint loading in `utils.py`
   - Update inference page to use actual trained agents
   - Add GPU/CUDA configuration

2. **Enhanced Metrics**
   - Parse W&B logs if available
   - Add performance breakdowns by domain
   - League play standings visualization

3. **Export Features**
   - Download transcripts as JSON/PDF
   - Export metrics as CSV
   - Generate reports

4. **Advanced Features**
   - Human vs agents debate mode
   - Batch inference across multiple cases
   - Model comparison dashboard
   - Attention visualization

## Troubleshooting

See `ui/README.md` for detailed troubleshooting guide.

Common issues:
- Database not found → run `make data`
- Port already in use → `streamlit run ui/app.py --server.port 8502`
- No training logs → start training in another terminal
