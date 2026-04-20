"""Training metrics dashboard."""

import json
from pathlib import Path

import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from datetime import datetime, timedelta


def show_training_page():
    """Display training metrics and progress."""
    st.title("📊 Training Metrics")
    
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown("Monitor real-time training progress, agent performance, and reward curves.")
    with col2:
        refresh = st.checkbox("🔄 Auto-refresh (5s)", value=False)
    
    # Try to load training logs
    log_dir = Path("logs")
    if not log_dir.exists():
        st.warning("No training logs found. Start training with `make train` or `python scripts/train.py`")
        return
    
    # Find latest training log
    log_files = sorted(log_dir.glob("training_*.json"))
    if not log_files:
        st.info("No training JSON logs found yet. Logs will appear as training progresses.")
        return
    
    latest_log = log_files[-1]
    st.info(f"📄 Latest log: {latest_log.name}")
    
    # Load log data
    try:
        with open(latest_log) as f:
            logs = [json.loads(line) for line in f if line.strip()]
    except Exception as e:
        st.error(f"Could not parse logs: {e}")
        return
    
    if not logs:
        st.info("No log entries yet.")
        return
    
    # Extract data
    episodes = [log.get("episode", 0) for log in logs]
    prosecutor_rewards = [log.get("prosecutor_reward", 0) for log in logs]
    defense_rewards = [log.get("defense_reward", 0) for log in logs]
    judge_rewards = [log.get("judge_reward", 0) for log in logs]
    judge_accuracy = [log.get("judge_accuracy", 0) for log in logs]
    
    # Top metrics
    st.markdown("### Key Metrics")
    col1, col2, col3, col4, col5 = st.columns(5)
    
    if episodes:
        with col1:
            st.metric("Episodes", episodes[-1])
        with col2:
            st.metric("Prosecutor Avg Reward", f"{sum(prosecutor_rewards[-10:])/max(len(prosecutor_rewards[-10:]),1):.3f}")
        with col3:
            st.metric("Defense Avg Reward", f"{sum(defense_rewards[-10:])/max(len(defense_rewards[-10:]),1):.3f}")
        with col4:
            st.metric("Judge Avg Reward", f"{sum(judge_rewards[-10:])/max(len(judge_rewards[-10:]),1):.3f}")
        with col5:
            st.metric("Judge Accuracy", f"{judge_accuracy[-1]*100:.1f}%")
    
    # Reward curves
    st.markdown("### Reward Trends")
    fig_rewards = go.Figure()
    
    fig_rewards.add_trace(go.Scatter(
        x=episodes, y=prosecutor_rewards,
        mode='lines', name='Prosecutor',
        line=dict(color='#EF553B', width=2)
    ))
    fig_rewards.add_trace(go.Scatter(
        x=episodes, y=defense_rewards,
        mode='lines', name='Defense',
        line=dict(color='#00CC96', width=2)
    ))
    fig_rewards.add_trace(go.Scatter(
        x=episodes, y=judge_rewards,
        mode='lines', name='Judge',
        line=dict(color='#AB63FA', width=2)
    ))
    
    fig_rewards.update_layout(
        hovermode='x unified',
        template='plotly_white',
        height=400,
        xaxis_title='Episode',
        yaxis_title='Reward',
    )
    st.plotly_chart(fig_rewards, use_container_width=True)
    
    # Judge accuracy
    st.markdown("### Judge Accuracy Over Time")
    fig_accuracy = go.Figure()
    
    fig_accuracy.add_trace(go.Scatter(
        x=episodes, y=judge_accuracy,
        mode='lines', fill='tozeroy',
        name='Accuracy',
        line=dict(color='#636EFA'),
        fillcolor='rgba(99, 110, 250, 0.2)'
    ))
    
    fig_accuracy.update_layout(
        hovermode='x unified',
        template='plotly_white',
        height=350,
        xaxis_title='Episode',
        yaxis_title='Accuracy',
        yaxis=dict(range=[0, 1])
    )
    st.plotly_chart(fig_accuracy, use_container_width=True)
    
    # Recent episodes table
    st.markdown("### Recent Episodes")
    recent_count = min(10, len(logs))
    recent_data = {
        "Episode": [log.get("episode", 0) for log in logs[-recent_count:]],
        "Prosecutor": [f"{log.get('prosecutor_reward', 0):.3f}" for log in logs[-recent_count:]],
        "Defense": [f"{log.get('defense_reward', 0):.3f}" for log in logs[-recent_count:]],
        "Judge": [f"{log.get('judge_reward', 0):.3f}" for log in logs[-recent_count:]],
        "Judge Accuracy": [f"{log.get('judge_accuracy', 0)*100:.1f}%" for log in logs[-recent_count:]],
    }
    st.dataframe(recent_data, use_container_width=True)
    
    if refresh:
        st.rerun()
