# AI Courtroom UI — Dashboard & Inference Interface

A Streamlit-based web interface for viewing training results, exploring the case database, and running live inference with the prosecutor, defense, and judge agents.

## Quick Start

```bash
# Install UI dependencies
pip install -e ".[ui]"

# Launch the dashboard
make ui
```

The UI will be available at `http://localhost:8501`

## Features

### 📊 Training Metrics Dashboard
- Real-time reward curves for all three agents (Prosecutor, Defense, Judge)
- Judge accuracy tracking over time
- Episode statistics and trends
- Auto-refresh option for live updates
- Download logs for further analysis

### 🤖 Live Inference
- Select any case from the database
- Run a debate with stub agents (demo mode)
- View prosecution and defense arguments
- See judge's ruling and accuracy against historical outcome
- Advanced options to load trained checkpoints

### 📁 Case Browser
- Browse and search the case database
- Filter by domain (criminal, civil, etc.), outcome, and dataset split
- View case details, charges, facts, and statistics
- Pagination for efficient browsing
- Direct integration with database stats

### 📈 Home Dashboard
- Database overview (total cases, train/eval split)
- Quick navigation to all features
- System status and configuration

## Architecture

```
ui/
├── app.py                  # Main Streamlit entry point
├── pages/
│   ├── __init__.py
│   ├── training.py         # Training metrics dashboard
│   ├── inference.py        # Live inference interface
│   └── case_browser.py     # Case database explorer
└── README.md               # This file
```

## Running the UI

### Development Mode
```bash
# Start with auto-reload
streamlit run ui/app.py
```

### Using Make
```bash
make ui
```

### As Entry Point
```bash
pip install -e .
courtroom-ui
```

## Configuration

The UI reads data from:
- **Training logs**: `logs/training_*.json` (JSON Lines format)
- **Case database**: `data/cases.db` (SQLite)
- **Checkpoints**: `checkpoints/` (PyTorch model adapters)

### Environment Variables
- `COURTROOM_DB`: Path to case database (default: `data/cases.db`)
- `COURTROOM_LOGS`: Path to training logs (default: `logs/`)

## Tips

### Using the Training Dashboard
1. Start training with `make train` (in another terminal)
2. Open the UI with `make ui`
3. Enable "Auto-refresh" checkbox to see updates every 5 seconds
4. Metrics update as training progresses

### Live Inference
- **Stub mode** (default): Quick demo using rule-based agents
- **Trained mode** (coming): Load actual LLM checkpoints for real inference
  - Requires GPU and transformers library
  - Specify checkpoint paths for each agent

### Case Browser
- Use filters to narrow search space
- Expand cases to view full details
- Check "Usable" status to filter trainable cases
- Pagination helps with large result sets

## Development

### Adding a New Page
1. Create `ui/pages/your_page.py`
2. Define `show_your_page()` function
3. Import in `ui/app.py` and add to router:
```python
elif page == "🎯 Your Page":
    from pages.your_page import show_your_page
    show_your_page()
```

### Streamlit Tips
- Use `@st.cache_resource` for expensive operations (DB loads, model loading)
- Use `st.rerun()` to refresh the page
- `st.session_state` persists data across reruns
- Plots update automatically with new data

## Troubleshooting

### Database Not Found
```
⚠️ Database not found. Run `make data` to download cases.
```
**Solution**: Download data first with `make data` or `make data-test`

### No Training Logs
```
No training JSON logs found yet. Logs will appear as training progresses.
```
**Solution**: Start training with `make train` in another terminal

### Port 8501 Already in Use
```bash
# Use a different port
streamlit run ui/app.py --server.port 8502
```

### Models Not Loading
```
To use trained models instead of stubs...
```
**Solution**: Train models first with `make train`, then specify checkpoint paths

## Performance

- **Training Dashboard**: Optimized for 100+ episodes; larger logs may be slower
- **Case Browser**: Handles 10,000+ cases smoothly with pagination
- **Inference**: ~1-2s per agent turn (stub mode); depends on model size when using trained agents

## Future Enhancements

- [ ] Real-time training curves (WebSocket integration)
- [ ] Interactive debate playground (human vs agents)
- [ ] Model comparison dashboard
- [ ] Export debate transcripts
- [ ] Statistical analysis of model performance by domain
- [ ] Attention visualization for transformer models
- [ ] League play standings and history

## References

- [Streamlit Docs](https://docs.streamlit.io/)
- [Plotly Graphing](https://plotly.com/python/)
- [AI Courtroom Training](../README.md)
