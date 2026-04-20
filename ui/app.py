#!/usr/bin/env python3
"""
Streamlit UI for AI Courtroom — View training results and run live inference.

Run with:
    streamlit run ui/app.py
"""

import sys
from pathlib import Path

import streamlit as st

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

st.set_page_config(
    page_title="AI Courtroom — Training & Inference",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main { padding: 2rem; }
    .metric-box { 
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .case-header {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .agent-response {
        border-left: 4px solid #667eea;
        padding: 1rem;
        margin: 0.5rem 0;
        background: #f9f9f9;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar navigation
st.sidebar.title("⚖️ AI Courtroom")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["🏠 Home", "📊 Training Metrics", "🤖 Live Inference", "📁 Case Browser"],
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Multi-Agent RL**\n\n"
    "Prosecutor vs. Defense vs. Judge\n\n"
    "Training via GRPO on historical cases"
)

# Page routing
if page == "🏠 Home":
    st.title("⚖️ AI Courtroom — Dashboard")
    st.markdown(
        """
    Welcome to the AI Courtroom training and inference dashboard.
    
    ## Features
    - **📊 Training Metrics**: View live training progress, win rates, and reward curves
    - **🤖 Live Inference**: Run the three agents on any case interactively
    - **📁 Case Browser**: Explore historical cases and replay debates
    
    ## Quick Start
    1. Select a page from the sidebar
    2. For inference, load a case and click "Run Debate"
    3. Watch the agents argue in real-time
    
    ---
    
    ### Current Status
    """
    )
    
    # Try to load basic status
    try:
        from courtroom.data.case_db import CaseDatabase
        from courtroom.config import DB_PATH
        
        if Path(DB_PATH).exists():
            db = CaseDatabase(DB_PATH)
            stats = db.stats()
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Cases", stats.get("total", 0))
            with col2:
                st.metric("Train Split", stats.get("train", 0))
            with col3:
                st.metric("Eval Split", stats.get("eval", 0))
            with col4:
                st.metric("Stages", f"1-3")
        else:
            st.warning("⚠️ Database not found. Run `make data` to download cases.")
    except Exception as e:
        st.warning(f"⚠️ Could not load database: {e}")

elif page == "📊 Training Metrics":
    from pages.training import show_training_page
    show_training_page()

elif page == "🤖 Live Inference":
    from pages.inference import show_inference_page
    show_inference_page()

elif page == "📁 Case Browser":
    from pages.case_browser import show_case_browser
    show_case_browser()


def main():
    """Entry point for the Streamlit UI."""
    import subprocess
    import sys
    from pathlib import Path
    
    # Get the path to this file
    app_path = Path(__file__)
    
    # Run streamlit
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)])


if __name__ == "__main__":
    main()
