"""
ui/pages/checkpoints.py — Checkpoint comparison and management dashboard.

Shows all saved checkpoints with their metrics, allows loading and exporting.
"""

import json
from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime


CHECKPOINT_DIR = Path(__file__).parent.parent.parent / "checkpoints"
EXPORT_DIR = Path(__file__).parent.parent.parent / "exports"


def load_checkpoint_metadata(ckpt_path: Path) -> dict | None:
    """Load metadata.json from a checkpoint directory."""
    metadata_file = ckpt_path / "metadata.json"
    if not metadata_file.exists():
        return None
    try:
        with open(metadata_file) as f:
            return json.load(f)
    except Exception:
        return None


def get_all_checkpoints() -> list[dict]:
    """Get all checkpoints with their metadata."""
    if not CHECKPOINT_DIR.exists():
        return []
    
    checkpoints = []
    for ckpt_dir in sorted(CHECKPOINT_DIR.glob("*")):
        if not ckpt_dir.is_dir() or ckpt_dir.name == "latest":
            continue
        
        metadata = load_checkpoint_metadata(ckpt_dir)
        if metadata:
            metadata["path"] = str(ckpt_dir)
            metadata["name"] = ckpt_dir.name
            metadata["size_mb"] = sum(
                f.stat().st_size for f in ckpt_dir.rglob("*") if f.is_file()
            ) / (1024 * 1024)
            checkpoints.append(metadata)
    
    return checkpoints


def format_timestamp(iso_str: str) -> str:
    """Format ISO timestamp to readable format."""
    try:
        dt = datetime.fromisoformat(iso_str)
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except:
        return iso_str


def main():
    st.set_page_config(
        page_title="🔖 Checkpoints",
        page_icon="🔖",
        layout="wide",
    )
    
    st.title("🔖 Model Checkpoints")
    st.markdown("Compare and manage all saved checkpoints.")
    
    # Refresh button
    col1, col2, col3 = st.columns([1, 1, 8])
    with col1:
        if st.button("🔄 Refresh", use_container_width=True):
            st.rerun()
    with col2:
        if st.button("📁 Open Folder", use_container_width=True):
            st.info(f"Checkpoints are saved at: `{CHECKPOINT_DIR}`")
    
    # Get all checkpoints
    checkpoints = get_all_checkpoints()
    
    if not checkpoints:
        st.info("No checkpoints found yet. Start training to create checkpoints!")
        return
    
    # Tabs for different views
    tab1, tab2, tab3 = st.tabs(["📊 Comparison", "📈 Metrics Trends", "🎯 Best Models"])
    
    # ══════════════════════════════════════════════════════════════════════
    # Tab 1: Checkpoint Comparison Table
    # ══════════════════════════════════════════════════════════════════════
    with tab1:
        st.subheader("All Checkpoints")
        
        # Filter by type
        checkpoint_types = set(cp.get("checkpoint_type", "regular") for cp in checkpoints)
        selected_types = st.multiselect(
            "Filter by type:",
            sorted(checkpoint_types),
            default=list(checkpoint_types),
        )
        
        filtered = [
            cp for cp in checkpoints 
            if cp.get("checkpoint_type", "regular") in selected_types
        ]
        
        if filtered:
            # Create comparison dataframe
            df_data = []
            for cp in sorted(filtered, key=lambda x: x.get("episode", 0), reverse=True):
                df_data.append({
                    "Name": cp["name"],
                    "Type": cp.get("checkpoint_type", "regular"),
                    "Episode": cp.get("episode", 0),
                    "Judge Acc": f"{cp.get('judge_accuracy', 0):.1%}",
                    "Win Rate": f"{cp.get('judge_win_rate', 0):.1%}",
                    "Prosecutor Reward": f"{cp.get('rewards', {}).get('prosecutor', 0):.3f}",
                    "Defense Reward": f"{cp.get('rewards', {}).get('defense', 0):.3f}",
                    "Judge Reward": f"{cp.get('rewards', {}).get('judge', 0):.3f}",
                    "Size (MB)": f"{cp.get('size_mb', 0):.1f}",
                    "Time": format_timestamp(cp.get("timestamp", "Unknown")),
                })
            
            df = pd.DataFrame(df_data)
            st.dataframe(df, use_container_width=True)
            
            # Selection and actions
            st.subheader("Checkpoint Actions")
            selected_checkpoint = st.selectbox(
                "Select checkpoint:",
                [cp["name"] for cp in filtered],
                key="selected_cp",
            )
            
            if selected_checkpoint:
                selected_cp = next((cp for cp in filtered if cp["name"] == selected_checkpoint), None)
                if selected_cp:
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        if st.button("📋 View Metadata", use_container_width=True):
                            st.json(selected_cp)
                    
                    with col2:
                        if st.button("🔗 Copy Path", use_container_width=True):
                            st.code(selected_cp["path"])
                    
                    with col3:
                        if st.button("💾 Export Model", use_container_width=True):
                            st.info("""
                            Use this command to export as merged model:
                            ```bash
                            python -m scripts.export --checkpoint-dir {} --output-dir {}
                            ```
                            """.format(selected_cp["path"], str(EXPORT_DIR)))
                    
                    with col4:
                        if st.button("🚀 Load for Training", use_container_width=True):
                            st.code(f'trainer.train(resume_from="{selected_cp["path"]}")')
        else:
            st.warning("No checkpoints match the selected filters.")
    
    # ══════════════════════════════════════════════════════════════════════
    # Tab 2: Metrics Trends
    # ══════════════════════════════════════════════════════════════════════
    with tab2:
        st.subheader("Performance Trends Across Episodes")
        
        if filtered:
            # Sort by episode
            sorted_cp = sorted(filtered, key=lambda x: x.get("episode", 0))
            
            # Extract trends
            episodes = [cp.get("episode", 0) for cp in sorted_cp]
            judge_acc = [cp.get("judge_accuracy", 0) * 100 for cp in sorted_cp]
            win_rate = [cp.get("judge_win_rate", 0) * 100 for cp in sorted_cp]
            
            rewards_p = [cp.get("rewards", {}).get("prosecutor", 0) for cp in sorted_cp]
            rewards_d = [cp.get("rewards", {}).get("defense", 0) for cp in sorted_cp]
            rewards_j = [cp.get("rewards", {}).get("judge", 0) for cp in sorted_cp]
            
            losses_p = [cp.get("losses", {}).get("prosecutor", 0) for cp in sorted_cp]
            losses_d = [cp.get("losses", {}).get("defense", 0) for cp in sorted_cp]
            losses_j = [cp.get("losses", {}).get("judge", 0) for cp in sorted_cp]
            
            # Metrics selector
            metric = st.selectbox(
                "Select metric to view:",
                ["Judge Accuracy", "Prosecution Win Rate", "Rewards", "Losses"],
            )
            
            fig = go.Figure()
            
            if metric == "Judge Accuracy":
                fig.add_trace(go.Scatter(
                    x=episodes, y=judge_acc,
                    mode='lines+markers',
                    name='Judge Accuracy',
                    line=dict(color='#1f77b4', width=3),
                ))
                fig.update_yaxes(title_text="Judge Accuracy (%)")
            
            elif metric == "Prosecution Win Rate":
                fig.add_trace(go.Scatter(
                    x=episodes, y=win_rate,
                    mode='lines+markers',
                    name='Win Rate',
                    line=dict(color='#ff7f0e', width=3),
                ))
                fig.update_yaxes(title_text="Win Rate (%)")
            
            elif metric == "Rewards":
                fig.add_trace(go.Scatter(
                    x=episodes, y=rewards_p,
                    mode='lines+markers',
                    name='Prosecutor',
                    line=dict(color='#d62728', width=2),
                ))
                fig.add_trace(go.Scatter(
                    x=episodes, y=rewards_d,
                    mode='lines+markers',
                    name='Defense',
                    line=dict(color='#2ca02c', width=2),
                ))
                fig.add_trace(go.Scatter(
                    x=episodes, y=rewards_j,
                    mode='lines+markers',
                    name='Judge',
                    line=dict(color='#9467bd', width=2),
                ))
                fig.update_yaxes(title_text="Average Reward")
            
            elif metric == "Losses":
                fig.add_trace(go.Scatter(
                    x=episodes, y=losses_p,
                    mode='lines+markers',
                    name='Prosecutor Loss',
                    line=dict(color='#d62728', width=2),
                ))
                fig.add_trace(go.Scatter(
                    x=episodes, y=losses_d,
                    mode='lines+markers',
                    name='Defense Loss',
                    line=dict(color='#2ca02c', width=2),
                ))
                fig.add_trace(go.Scatter(
                    x=episodes, y=losses_j,
                    mode='lines+markers',
                    name='Judge Loss',
                    line=dict(color='#9467bd', width=2),
                ))
                fig.update_yaxes(title_text="Loss (log scale)", type="log")
            
            fig.update_xaxes(title_text="Episode")
            fig.update_layout(
                hovermode='x unified',
                height=500,
                template='plotly_dark',
            )
            st.plotly_chart(fig, use_container_width=True)
    
    # ══════════════════════════════════════════════════════════════════════
    # Tab 3: Best Models
    # ══════════════════════════════════════════════════════════════════════
    with tab3:
        st.subheader("🏆 Best Models")
        
        best_models = {
            "best_judge": None,
            "best_rewards": None,
        }
        
        for name in best_models:
            for cp in checkpoints:
                if cp.get("checkpoint_type") == name or cp["name"] == name:
                    best_models[name] = cp
                    break
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🎯 Best Judge Accuracy")
            if best_models["best_judge"]:
                cp = best_models["best_judge"]
                st.metric("Judge Accuracy", f"{cp.get('judge_accuracy', 0):.1%}")
                st.metric("Episode", cp.get("episode", "?"))
                st.metric("Date", format_timestamp(cp.get("timestamp", "")))
                if st.button("📋 View Details##judge", use_container_width=True):
                    st.json(cp)
            else:
                st.info("No best_judge checkpoint yet")
        
        with col2:
            st.markdown("### 💰 Best Reward Average")
            if best_models["best_rewards"]:
                cp = best_models["best_rewards"]
                avg_reward = sum(cp.get("rewards", {}).values()) / 3
                st.metric("Avg Reward", f"{avg_reward:.3f}")
                st.metric("Episode", cp.get("episode", "?"))
                st.metric("Date", format_timestamp(cp.get("timestamp", "")))
                if st.button("📋 View Details##rewards", use_container_width=True):
                    st.json(cp)
            else:
                st.info("No best_rewards checkpoint yet")
        
        # All best models summary
        st.divider()
        st.markdown("### 📊 Best Model Comparison")
        best_data = []
        for name, cp in best_models.items():
            if cp:
                best_data.append({
                    "Model": name.replace("_", " ").title(),
                    "Episode": cp.get("episode", 0),
                    "Judge Accuracy": f"{cp.get('judge_accuracy', 0):.1%}",
                    "Avg Reward": f"{sum(cp.get('rewards', {}).values()) / 3:.3f}",
                    "Saved": format_timestamp(cp.get("timestamp", "")),
                })
        
        if best_data:
            st.dataframe(pd.DataFrame(best_data), use_container_width=True)
    
    # ══════════════════════════════════════════════════════════════════════
    # Summary Statistics
    # ══════════════════════════════════════════════════════════════════════
    st.divider()
    st.subheader("📈 Summary Statistics")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Total Checkpoints", len(checkpoints))
    
    with col2:
        total_size = sum(cp.get("size_mb", 0) for cp in checkpoints)
        st.metric("Total Storage", f"{total_size:.0f} MB")
    
    with col3:
        max_acc = max((cp.get("judge_accuracy", 0) for cp in checkpoints), default=0)
        st.metric("Max Judge Acc", f"{max_acc:.1%}")
    
    with col4:
        avg_acc = sum(cp.get("judge_accuracy", 0) for cp in checkpoints) / len(checkpoints) if checkpoints else 0
        st.metric("Avg Judge Acc", f"{avg_acc:.1%}")
    
    with col5:
        latest_ep = max((cp.get("episode", 0) for cp in checkpoints), default=0)
        st.metric("Latest Episode", latest_ep)


if __name__ == "__main__":
    main()
