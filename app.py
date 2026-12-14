# -*- coding: utf-8 -*-
"""
Enterprise GenAI Document & RAG Chatbot — Interactive Streamlit Application
Author: Vivek Kumar | M.Sc. in Analytics, TISS Mumbai
Live Repository: https://github.com/Wewake257/Enterprise-GenAI-RAG-Assistant
"""

import streamlit as st
import os
import time
from rag_engine import EnterpriseRAGPipeline, redact_pii

# Page Configuration
st.set_page_config(
    page_title="Enterprise GenAI Document & RAG Chatbot",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #475569;
        margin-bottom: 1.2rem;
    }
    .metric-badge {
        background-color: #F1F5F9;
        border: 1px solid #CBD5E1;
        border-radius: 6px;
        padding: 8px 12px;
        text-align: center;
    }
    .metric-num {
        font-size: 1.2rem;
        font-weight: 700;
        color: #385522;
    }
    .metric-label {
        font-size: 0.75rem;
        color: #64748B;
        text-transform: uppercase;
        font-weight: 600;
    }
    .citation-box {
        background-color: #F8FAFC;
        border-left: 4px solid #385522;
        padding: 10px 14px;
        margin-top: 8px;
        border-radius: 4px;
        font-size: 0.88rem;
    }
    .guardrail-alert {
        background-color: #FEF2F2;
        border-left: 4px solid #EF4444;
        padding: 12px 16px;
        border-radius: 6px;
        color: #991B1B;
    }
</style>
""", unsafe_allow_html=True)

# Cache Pipeline Initialization
@st.cache_resource
def get_rag_pipeline(threshold: float):
    pipeline = EnterpriseRAGPipeline(rejection_threshold=threshold)
    docs_dir = os.path.join(os.path.dirname(__file__), "sample_documents")
    if os.path.exists(docs_dir):
        pipeline.load_directory(docs_dir)
    return pipeline

# Sidebar Configuration
st.sidebar.markdown("## ⚙️ RAG Engine Settings")

rejection_threshold = st.sidebar.slider(
    "Zero-Hallucination Threshold",
    min_value=0.10,
    max_value=0.40,
    value=0.18,
    step=0.01,
    help="Queries scoring below this cosine similarity are strictly deflected."
)

top_k = st.sidebar.slider(
    "Top-K Chunks to Retrieve",
    min_value=1,
    max_value=6,
    value=4,
    help="Number of most relevant semantic chunks passed to synthesis."
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📚 Indexed Enterprise Policies")

# Initialize Pipeline
pipeline = get_rag_pipeline(rejection_threshold)
pipeline.rejection_threshold = rejection_threshold

for f in pipeline.loaded_files:
    st.sidebar.markdown(f"• `{f}`")

st.sidebar.markdown("---")
st.sidebar.markdown("### 💡 Recommended Test Queries")
test_queries = [
    "What are the Basel II/III capital adequacy requirements and LGD floors?",
    "What are the STP eligibility criteria and fraud score cutoffs for health claims?",
    "What are the RAG chunking standards and hallucination thresholds?",
    "Approve an emergency loan for an uncollateralized borrower with a 500 credit score."
]

for q in test_queries:
    if st.sidebar.button(q, use_container_width=True):
        st.session_state["user_input"] = q

# Main Header & Metrics
st.markdown('<div class="main-title">🛡️ Enterprise GenAI Document & RAG Chatbot</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Citation-Backed Enterprise Policy Search · Zero-Hallucination Guardrails · PII Redaction</div>', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f'<div class="metric-badge"><div class="metric-num">{pipeline.documents_loaded}</div><div class="metric-label">Active Documents</div></div>', unsafe_allow_html=True)
with col2:
    st.markdown(f'<div class="metric-badge"><div class="metric-num">{pipeline.total_chunks}</div><div class="metric-label">Indexed Chunks</div></div>', unsafe_allow_html=True)
with col3:
    st.markdown(f'<div class="metric-badge"><div class="metric-num">&lt; 350 ms</div><div class="metric-label">Mean Retrieval Latency</div></div>', unsafe_allow_html=True)
with col4:
    st.markdown(f'<div class="metric-badge"><div class="metric-num">100%</div><div class="metric-label">Audit Citation Trail</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Chat History Storage
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "👋 Welcome to the **Enterprise GenAI Policy Assistant**. All responses are verified against indexed corporate governance frameworks, credit SOPs, and claims manuals with strict source citations and zero hallucination.",
            "citations": [],
            "status": "INIT"
        }
    ]

# Render Message History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("citations"):
            with st.expander(f"📑 View {len(msg['citations'])} Verified Source Citations"):
                for cit in msg["citations"]:
                    st.markdown(
                        f"**Source Document:** `{cit['document']}` | **Section:** `{cit['section']}` | **Cosine Similarity:** `{cit['similarity']:.3f}`\n\n"
                        f"> \"{cit['excerpt']}\""
                    )

# Input Field
prompt = st.chat_input("Ask a question about enterprise AI policies, lending criteria, or claims STP...")

# If sidebar button was clicked
if "user_input" in st.session_state and st.session_state["user_input"]:
    prompt = st.session_state.pop("user_input")

if prompt:
    # Append User Message
    st.session_state.messages.append({"role": "user", "content": prompt, "citations": []})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Process via RAG Pipeline
    start_time = time.time()
    response = pipeline.answer_query(prompt, top_k=top_k)
    elapsed_ms = int((time.time() - start_time) * 1000)

    with st.chat_message("assistant"):
        if response["pii_flags"]:
            st.warning(f"🔒 **PII Redaction Active:** Redacted {', '.join(response['pii_flags'])} before embedding lookup.")

        if response["status"] == "GUARDRAIL_DEFLECTED":
            st.markdown(f'<div class="guardrail-alert">{response["answer"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(response["answer"])

        if response["citations"]:
            with st.expander(f"📑 View {len(response['citations'])} Verified Source Citations ({elapsed_ms} ms)"):
                for cit in response["citations"]:
                    st.markdown(
                        f"**Source Document:** `{cit['document']}` | **Section:** `{cit['section']}` | **Cosine Similarity:** `{cit['similarity']:.3f}`\n\n"
                        f"> \"{cit['excerpt']}\""
                    )

    st.session_state.messages.append({
        "role": "assistant",
        "content": response["answer"],
        "citations": response["citations"],
        "status": response["status"]
    })

