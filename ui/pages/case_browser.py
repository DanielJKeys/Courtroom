"""Case browser for exploring the database."""

import sys
from pathlib import Path

import streamlit as st

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from courtroom.config import DB_PATH
from courtroom.data.case_db import CaseDatabase
from courtroom.data.schema import Domain, Outcome


@st.cache_resource
def load_database():
    """Load case database."""
    if not Path(DB_PATH).exists():
        return None
    return CaseDatabase(DB_PATH)


def show_case_browser():
    """Display case browser interface."""
    st.title("📁 Case Browser")
    st.markdown("Explore and analyze cases in the training database.")
    
    db = load_database()
    if db is None:
        st.error("❌ Database not found. Run `make data` to download cases.")
        return
    
    # Database stats
    st.markdown("### Database Overview")
    stats = db.stats()
    
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Total Cases", stats.get("total", 0))
    with col2:
        st.metric("Train Cases", stats.get("train", 0))
    with col3:
        st.metric("Eval Cases", stats.get("eval", 0))
    with col4:
        st.metric("Test Cases", stats.get("test", 0))
    with col5:
        # Calculate completion rate
        total = stats.get("total", 0)
        usable = stats.get("total", 0)  # Would need to count usable from DB
        pct = f"{(usable/total*100):.0f}%" if total > 0 else "0%"
        st.metric("Usable", pct)
    
    # Filters
    st.markdown("### Filters")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        domain_filter = st.multiselect(
            "Domain:",
            options=[d.value for d in Domain],
            default=None,
        )
    
    with col2:
        outcome_filter = st.multiselect(
            "Outcome:",
            options=[o.value for o in Outcome],
            default=None,
        )
    
    with col3:
        split_filter = st.radio(
            "Split:",
            options=["All", "Train", "Eval", "Test"],
            horizontal=True,
        )
    
    # Search
    search_query = st.text_input("🔍 Search by title or ID:")
    
    # Pagination
    col1, col2 = st.columns([2, 1])
    with col1:
        results_per_page = st.select_slider("Results per page:", options=[10, 25, 50, 100], value=25)
    with col2:
        page_num = st.number_input("Page:", min_value=1, value=1)
    
    # Load cases with filters
    try:
        cases = db.sample(results_per_page * page_num)
        
        # Apply filters
        filtered_cases = []
        for case in cases:
            # Domain filter
            if domain_filter and (not case.domain or case.domain.value not in domain_filter):
                continue
            
            # Outcome filter
            if outcome_filter and (not case.actual_outcome or case.actual_outcome.value not in outcome_filter):
                continue
            
            # Search filter
            if search_query and search_query.lower() not in case.title.lower() and search_query.lower() not in case.case_id:
                continue
            
            filtered_cases.append(case)
        
        # Pagination
        start_idx = (page_num - 1) * results_per_page
        end_idx = start_idx + results_per_page
        page_cases = filtered_cases[start_idx:end_idx]
        
        if not page_cases:
            st.warning("No cases match your filters.")
            return
        
        # Display cases
        st.markdown(f"### Results ({len(page_cases)} cases)")
        
        for idx, case in enumerate(page_cases, 1):
            with st.expander(f"{idx}. {case.title[:60]}... ({case.case_id[:8]})"):
                col1, col2, col3, col4, col5 = st.columns(5)
                
                with col1:
                    st.markdown(f"**Domain**\n{case.domain.value if case.domain else 'N/A'}")
                with col2:
                    st.markdown(f"**Outcome**\n{case.actual_outcome.value if case.actual_outcome else 'N/A'}")
                with col3:
                    st.markdown(f"**Court**\n{case.court or 'N/A'}")
                with col4:
                    st.markdown(f"**Usable**\n{'✅ Yes' if case.is_usable else '❌ No'}")
                with col5:
                    st.markdown(f"**Source**\n{case.source.value if case.source else 'N/A'}")
                
                st.markdown("---")
                
                st.markdown("**Case ID**")
                st.code(case.case_id)
                
                if case.charges_or_claims:
                    st.markdown("**Charges/Claims**")
                    st.write(case.charges_or_claims)
                
                if case.facts_summary:
                    st.markdown("**Facts Summary**")
                    st.write(case.facts_summary[:500])
                    if len(case.facts_summary) > 500:
                        with st.expander("Read full summary"):
                            st.write(case.facts_summary)
                
                # Case stats
                col1, col2 = st.columns(2)
                with col1:
                    if hasattr(case, 'opinion_text') and case.opinion_text:
                        word_count = len(case.opinion_text.split())
                        st.metric("Opinion Length", f"{word_count:,} words")
                with col2:
                    if hasattr(case, 'difficulty') and case.difficulty:
                        st.metric("Difficulty", f"{case.difficulty:.2f}")
        
        # Navigation
        st.markdown("---")
        col1, col2, col3 = st.columns([1, 2, 1])
        with col1:
            if page_num > 1:
                st.info(f"← Page {page_num - 1}")
        with col2:
            st.caption(f"Page {page_num} of {(len(filtered_cases) + results_per_page - 1) // results_per_page}")
        with col3:
            if end_idx < len(filtered_cases):
                st.info(f"Page {page_num + 1} →")
    
    except Exception as e:
        st.error(f"Error loading cases: {e}")
