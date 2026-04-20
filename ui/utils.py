"""UI utilities for loading models, cases, and logs."""

import sys
from pathlib import Path
from typing import Optional, Dict, Any

import streamlit as st

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from courtroom.config import Config, DEFAULT_CONFIG, DB_PATH
from courtroom.data.case_db import CaseDatabase


@st.cache_resource
def get_case_database() -> Optional[CaseDatabase]:
    """Load case database with caching."""
    if not Path(DB_PATH).exists():
        return None
    return CaseDatabase(DB_PATH)


@st.cache_resource
def get_config() -> Config:
    """Load default config."""
    return DEFAULT_CONFIG


def load_agent_checkpoint(agent_name: str, checkpoint_path: str) -> Optional[Any]:
    """
    Load a trained agent checkpoint.
    
    Args:
        agent_name: "prosecutor", "defense", or "judge"
        checkpoint_path: Path to checkpoint or "latest" for most recent
    
    Returns:
        Loaded agent or None if not found
    """
    if checkpoint_path == "latest":
        checkpoint_dir = Path("checkpoints/latest")
    else:
        checkpoint_dir = Path(checkpoint_path)
    
    if not checkpoint_dir.exists():
        return None
    
    try:
        # Try to load using AgentPool
        from courtroom.agents.agent_pool import AgentPool
        pool = AgentPool(get_config())
        pool.load()
        # This would need actual checkpoint loading implementation
        return pool
    except Exception as e:
        st.error(f"Could not load {agent_name} checkpoint: {e}")
        return None


def get_training_logs_path() -> Path:
    """Get path to training logs directory."""
    return Path("logs")


def read_training_log(log_path: Path) -> list[Dict[str, Any]]:
    """
    Read a training log file (JSON Lines format).
    
    Args:
        log_path: Path to log file
    
    Returns:
        List of log entries (dicts)
    """
    import json
    
    logs = []
    try:
        with open(log_path) as f:
            for line in f:
                if line.strip():
                    logs.append(json.loads(line))
    except Exception as e:
        st.error(f"Could not read log file: {e}")
    
    return logs


def get_case_statistics(db: CaseDatabase) -> Dict[str, int]:
    """Get statistics about the case database."""
    try:
        stats = db.stats()
        return stats
    except Exception as e:
        st.error(f"Could not get database statistics: {e}")
        return {}
