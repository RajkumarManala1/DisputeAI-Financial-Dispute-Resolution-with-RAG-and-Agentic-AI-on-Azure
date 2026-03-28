"""
DisputeAI — Streamlit Demo Application
========================================
Interactive chat UI for financial dispute resolution.
Demonstrates RAG + Agentic AI workflow.

Run: streamlit run app.py
"""

import streamlit as st
import json
import time
from rag_engine import rag_query, run_agentic_workflow

# ─────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="DisputeAI — Dispute Resolution Assistant",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# Custom Styling
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2rem;
        font-weight: 700;
        color: #1a1a2e;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #6c757d;
        margin-bottom: 2rem;
    }
    .step-card {
        padding: 1rem;
        border-radius: 8px;
        margin-bottom: 0.5rem;
        border-left: 4px solid;
    }
    .step-classify { background: #e8f4f8; border-color: #17a2b8; }
    .step-retrieve { background: #e8f8f0; border-color: #28a745; }
    .step-validate { background: #f0e8f8; border-color: #6f42c1; }
    .step-respond  { background: #e8f0f8; border-color: #007bff; }
    .step-escalate { background: #f8e8e8; border-color: #dc3545; }
    .metric-card {
        padding: 0.75rem;
        border-radius: 8px;
        background: #f8f9fa;
        text-align: center;
        border: 1px solid #dee2e6;
    }
    .source-chip {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 16px;
        background: #e9ecef;
        font-size: 0.8rem;
        margin: 0.25rem;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/bank-building.png", width=64)
    st.title("DisputeAI")
    st.caption("Financial Dispute Resolution Assistant")

    st.divider()

    mode = st.radio(
        "Resolution Mode",
        ["Agentic Workflow", "Simple RAG"],
        index=0,
        help="Agentic: Multi-step classify → retrieve → validate → respond\nSimple RAG: Direct question → answer"
    )

    st.divider()

    st.markdown("**Sample Scenarios**")
    sample_scenarios = {
        "Duplicate charge": "Customer says they were charged twice for the same Netflix subscription of $15.99. They only see one charge on their Netflix account.",
        "Stolen card fraud": "Customer reports their debit card was stolen yesterday. They see 3 unauthorized transactions totaling $2,300 at electronics stores they've never visited. Card has been blocked.",
        "Subscription not cancelled": "Customer cancelled their gym membership 2 months ago but is still being charged $49.99 monthly. They have an email confirmation of cancellation from the gym.",
        "Item not received": "Customer ordered a laptop for $1,299 from an online retailer 3 weeks ago. Tracking shows delivered but customer says they never received it. No signature was required.",
        "High-value fraud ($15K)": "Customer's credit card was used for a $15,000 wire transfer to an overseas account they don't recognize. They suspect their account was compromised through a phishing email.",
    }

    for label, scenario in sample_scenarios.items():
        if st.button(label, use_container_width=True):
            st.session_state["selected_scenario"] = scenario

    st.divider()

    st.markdown("**Architecture**")
    st.markdown("""
    - 📄 12 policy documents
    - 🧩 52 indexed chunks
    - 🔍 Azure AI Search (vector)
    - 🤖 Azure OpenAI GPT-4o
    - 🛡️ Compliance validation
    """)

    st.divider()
    st.caption("Built with Azure OpenAI, Azure AI Search & Streamlit")

# ─────────────────────────────────────────────
# Main Content
# ─────────────────────────────────────────────
st.markdown('<div class="main-header">🏦 DisputeAI</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">AI-powered financial dispute resolution with RAG + Agentic workflow</div>', unsafe_allow_html=True)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Check for selected scenario from sidebar
if "selected_scenario" in st.session_state:
    scenario = st.session_state.pop("selected_scenario")
    st.session_state.messages.append({"role": "user", "content": scenario})
    st.rerun()

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.write(message["content"])
        else:
            st.write(message["content"])

            # Show audit trail if available
            if "audit_trail" in message:
                with st.expander("📋 View Agentic Workflow Details", expanded=False):
                    render_audit_trail(message["audit_trail"]) if callable(globals().get('render_audit_trail')) else None

# ─────────────────────────────────────────────
# Audit Trail Renderer
# ─────────────────────────────────────────────
def render_audit_trail(audit):
    """Render the agentic workflow audit trail."""

    # Classification
    classification = audit.get("classification", {})
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Category", classification.get("dispute_category", "—"))
    with col2:
        st.metric("Subcategory", classification.get("dispute_subcategory", "—"))
    with col3:
        st.metric("Regulation", classification.get("applicable_regulation", "—"))
    with col4:
        confidence = classification.get("classification_confidence", 0)
        st.metric("Confidence", f"{confidence:.0%}")

    st.divider()

    # Workflow Steps
    for step in audit.get("steps", []):
        step_name = step["name"]
        step_num = step["step"]

        if step_name == "Classify":
            st.markdown(f"**Step {step_num}: 🏷️ Classify**")
            result = step["result"]
            st.info(f"**{result.get('dispute_category', '—')} → {result.get('dispute_subcategory', '—')}**\n\n"
                    f"Regulation: {result.get('applicable_regulation', '—')}\n\n"
                    f"Reasoning: {result.get('reasoning', '—')}")

        elif step_name == "Retrieve":
            st.markdown(f"**Step {step_num}: 🔍 Retrieve**")
            result = step["result"]
            st.success(f"Retrieved **{result['chunks_retrieved']}** relevant policy sections")
            for src in result.get("sources", []):
                st.markdown(f"- `{src['title']}` (chunk {src['chunk']}, score: {src['score']})")

        elif step_name == "Validate":
            st.markdown(f"**Step {step_num}: ✅ Validate**")
            result = step["result"]
            if result.get("compliance_check") == "PASS":
                st.success(f"Compliance: **PASS** | Completeness: {result.get('completeness_score', 0):.0%} | "
                           f"Confidence: {result.get('confidence_score', 0):.0%}")
            elif result.get("compliance_check") == "WARNING":
                st.warning(f"Compliance: **WARNING** | {result.get('compliance_notes', '')}")
            else:
                st.error(f"Compliance: **FAIL** | {result.get('compliance_notes', '')}")

            if result.get("suggestions"):
                st.markdown("**Suggestions:**")
                for suggestion in result["suggestions"]:
                    st.markdown(f"- {suggestion}")

        elif step_name in ["Respond", "Escalate"]:
            st.markdown(f"**Step {step_num}: {'📤 Respond' if step_name == 'Respond' else '⚠️ Escalate'}**")
            result = step["result"]
            if result["action"] == "ESCALATE":
                st.error(f"**ESCALATED** to {result.get('escalation_tier', 'Supervisor')}")
                for reason in result.get("escalation_reasons", []):
                    st.markdown(f"- {reason}")
            else:
                st.success("Response generated successfully")

    # Sources
    st.divider()
    st.markdown("**📚 Sources Referenced**")
    sources = audit.get("sources", [])
    source_text = ""
    for s in sources:
        source_text += f"- `{s['filename']}` — {s['title']} (chunk {s['chunk']})\n"
    st.markdown(source_text)


# ─────────────────────────────────────────────
# Chat Input
# ─────────────────────────────────────────────
if prompt := st.chat_input("Describe the dispute scenario..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    # Generate response
    with st.chat_message("assistant"):
        if mode == "Agentic Workflow":
            with st.status("Running agentic workflow...", expanded=True) as status:
                st.write("🏷️ Step 1: Classifying dispute...")
                time.sleep(0.3)

                audit = run_agentic_workflow(prompt)

                st.write("🔍 Step 2: Retrieving relevant policies...")
                time.sleep(0.3)
                st.write("✅ Step 3: Validating compliance...")
                time.sleep(0.3)

                if audit["action"] == "RESPOND":
                    st.write("📤 Step 4: Generating response...")
                    status.update(label="Workflow complete!", state="complete")
                else:
                    st.write("⚠️ Step 4: Escalating to human review...")
                    status.update(label="Escalated to human review", state="error")

            # Display response
            if audit["action"] == "RESPOND" and audit.get("final_response"):
                st.write(audit["final_response"])
            elif audit["action"] == "ESCALATE":
                st.warning("⚠️ **This case has been escalated for human review.**")
                reasons = []
                for step in audit.get("steps", []):
                    if step["name"] == "Escalate":
                        reasons = step["result"].get("escalation_reasons", [])
                for reason in reasons:
                    st.write(f"- {reason}")
                st.info("A senior dispute analyst will review this case within the SLA timeframe.")

            # Show audit trail
            with st.expander("📋 View Full Audit Trail", expanded=False):
                render_audit_trail(audit)

            # Store in chat history
            response_text = audit.get("final_response", "Case escalated for human review.")
            st.session_state.messages.append({
                "role": "assistant",
                "content": response_text,
                "audit_trail": audit
            })

        else:
            # Simple RAG mode
            with st.spinner("Searching knowledge base and generating answer..."):
                result = rag_query(prompt)

            st.write(result["answer"])

            with st.expander("📚 Sources", expanded=False):
                for s in result["sources"]:
                    st.markdown(f"- **{s['title']}** (chunk {s['chunk_index']}, score: {s['score']:.4f})")
                    st.caption(s["content"][:200] + "...")

            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"]
            })

# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────
st.divider()
col1, col2, col3 = st.columns(3)
with col1:
    st.caption("🔧 Azure OpenAI GPT-4o")
with col2:
    st.caption("🔍 Azure AI Search (Vector + Semantic)")
with col3:
    st.caption("📄 12 Policy Documents | 52 Indexed Chunks")
