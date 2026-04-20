"""Live inference interface for running agents on cases."""

import sys
from pathlib import Path

import streamlit as st

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from courtroom.config import Config, DB_PATH
from courtroom.data.case_db import CaseDatabase
from courtroom.data.schema import CaseRecord


@st.cache_resource
def load_database():
    """Load case database."""
    if not Path(DB_PATH).exists():
        return None
    return CaseDatabase(DB_PATH)


@st.cache_resource
def load_stub_agents():
    """Load stub agents for demo (no GPU required)."""
    class StubAgent:
        """Simple stub agent for testing without real LLM."""
        def __init__(self, name):
            self.name = name
        
        def act(self, observation: str) -> str:
            """Generate a response based on agent type."""
            if "prosecutor" in self.name.lower():
                return (
                    "The defendant engaged in clear criminal conduct that violated Section 42 USC § 1983. "
                    "The evidence demonstrates both mens rea and actus reus. "
                    "I request a conviction."
                )
            elif "defense" in self.name.lower():
                return (
                    "My client's actions were lawful and constitutional. "
                    "The burden of proof rests on the prosecution. "
                    "The evidence is insufficient to prove guilt beyond a reasonable doubt. "
                    "I urge acquittal."
                )
            else:  # judge
                return "guilty"  # Simplified ruling
    
    return {
        "prosecutor": StubAgent("Prosecutor"),
        "defense": StubAgent("Defense"),
        "judge": StubAgent("Judge"),
    }


def show_inference_page():
    """Display live inference interface."""
    st.title("🤖 Live Inference")
    st.markdown(
        "Run the three agents on a case and watch them debate in real-time. "
        "(Using stub agents for demo — load trained models to use actual LLMs)"
    )
    
    # Load database
    db = load_database()
    if db is None:
        st.error("❌ Database not found. Run `make data` to download cases.")
        return
    
    # Case selection
    st.markdown("### Select a Case")
    col1, col2 = st.columns([2, 1])
    
    with col1:
        search_query = st.text_input("🔍 Search cases by title or ID", "")
    
    # Get cases
    cases = db.sample(50)  # Get sample of 50 cases
    
    if search_query:
        cases = [c for c in cases if search_query.lower() in c.title.lower() or search_query.lower() in c.case_id]
    
    if not cases:
        st.warning("No cases found matching your search.")
        return
    
    case_options = {f"{c.title} ({c.case_id[:8]}...)": c for c in cases}
    selected_case_name = st.selectbox("Select a case:", list(case_options.keys()))
    case = case_options[selected_case_name]
    
    # Display case details
    st.markdown("### Case Details")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Title", case.title[:30] + "..." if len(case.title) > 30 else case.title)
    with col2:
        st.metric("Domain", case.domain.value if case.domain else "Unknown")
    with col3:
        st.metric("Outcome", case.actual_outcome.value if case.actual_outcome else "Unknown")
    with col4:
        st.metric("Year", case.year if hasattr(case, 'year') and case.year else "N/A")
    
    # Case facts
    with st.expander("📋 Case Facts", expanded=True):
        st.markdown(f"**Charges/Claims**: {case.charges_or_claims or 'N/A'}")
        st.text_area(
            "Facts Summary:",
            value=case.facts_summary or "No summary available",
            height=150,
            disabled=True,
            label_visibility="collapsed"
        )
    
    # Load agents
    agents = load_stub_agents()
    
    # Run debate button
    st.markdown("### Run Debate")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        max_turns = st.slider("Max turns:", 2, 20, 5)
    with col2:
        run_debate = st.button("▶️ Start Debate", use_container_width=True)
    with col3:
        st.info(f"🎭 {len(agents)} agents will debate this case")
    
    if run_debate:
        st.markdown("### Debate Transcript")
        
        # Initialize session state for debate
        if "debate_turns" not in st.session_state:
            st.session_state.debate_turns = []
        
        # Run simplified debate (for demo)
        # In real implementation, this would use the CourtRoomEnv
        prosecutor_argument = agents["prosecutor"].act(f"Case: {case.title}")
        defense_argument = agents["defense"].act(f"Case: {case.title}")
        judge_ruling = agents["judge"].act("Verdict needed")
        
        # Display debate
        st.markdown("#### Prosecutor")
        st.info(f"🏛️ **Prosecutor**: {prosecutor_argument}")
        
        st.markdown("#### Defense")
        st.success(f"⚖️ **Defense**: {defense_argument}")
        
        st.markdown("#### Judge's Ruling")
        ruling_color = "🟢 **GUILTY**" if judge_ruling == "guilty" else "🔵 **NOT GUILTY**"
        st.warning(f"⚖️ **Judge**: {ruling_color}")
        
        # Compare with actual outcome
        st.markdown("#### Verdict Analysis")
        actual = case.actual_outcome.value if case.actual_outcome else "Unknown"
        predicted = judge_ruling
        is_correct = (predicted == "guilty" and actual == "prosecution_wins") or \
                     (predicted == "not guilty" and actual == "defense_wins")
        
        if is_correct:
            st.success("✅ Judge predicted correctly!")
        else:
            st.error(f"❌ Judge was incorrect. Actual outcome: {actual}")
    
    # Model selection (for future: loaded trained models)
    with st.expander("🔧 Advanced Options"):
        st.markdown("**Model Selection**")
        model_col1, model_col2, model_col3 = st.columns(3)
        
        with model_col1:
            prosecutor_checkpoint = st.text_input(
                "Prosecutor checkpoint:",
                value="latest",
                help="Path to saved prosecutor adapter"
            )
        with model_col2:
            defense_checkpoint = st.text_input(
                "Defense checkpoint:",
                value="latest",
                help="Path to saved defense adapter"
            )
        with model_col3:
            judge_checkpoint = st.text_input(
                "Judge checkpoint:",
                value="latest",
                help="Path to saved judge adapter"
            )
        
        st.info(
            "💡 To use trained models instead of stubs:\n"
            "1. Train with `make train`\n"
            "2. Checkpoints saved to `checkpoints/`\n"
            "3. Specify checkpoint paths above (coming soon)"
        )
