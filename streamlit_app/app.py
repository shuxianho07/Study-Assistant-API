"""
📚 Smart Study Assistant — Streamlit Frontend

This is the main Streamlit application that ties together all UI components.
Run with: streamlit run streamlit_app/app.py
"""

import streamlit as st
import requests


# ─── Page Configuration ─────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Study Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS for Premium Look ────────────────────────────────────
st.markdown("""
<style>
    /* Main app styling */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a2e 50%, #16213e 100%);
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #0f0c29 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }

    /* Card-like containers */
    .stExpander {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
    }

    /* Header styling */
    h1 {
        background: linear-gradient(90deg, #e94560, #0f3460);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800 !important;
    }

    h3 {
        color: #e94560 !important;
    }

    /* Button styling */
    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #e94560, #0f3460);
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.2rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }

    .stButton > button[kind="primary"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(233, 69, 96, 0.4);
    }

    /* File uploader styling */
    .stFileUploader {
        border: 2px dashed rgba(233, 69, 96, 0.3);
        border-radius: 12px;
        padding: 1rem;
    }

    /* Chat message styling */
    .stChatMessage {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
    }

    /* Metrics styling */
    [data-testid="stMetricValue"] {
        color: #e94560;
        font-weight: 700;
    }

    /* Text area */
    .stTextArea textarea {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 8px;
        color: #ffffff;
    }

    /* Divider */
    hr {
        border-color: rgba(255, 255, 255, 0.1);
    }

    /* Info/Success/Error boxes */
    .stAlert {
        border-radius: 8px;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }

    .stTabs [data-baseweb="tab"] {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 8px;
        padding: 8px 16px;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, rgba(233, 69, 96, 0.2), rgba(15, 52, 96, 0.2));
        border-bottom: 2px solid #e94560;
    }
</style>
""", unsafe_allow_html=True)

# ─── Sidebar ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("# 📚 Study Assistant")
    st.markdown("---")

    # Navigation
    page = st.radio(
        "Navigate",
        ["📤 Upload", "📝 Extracted Text", "💬 Chat", "📁 Documents"],
        label_visibility="collapsed"
    )

    st.markdown("---")

    # API Status Check
    st.markdown("### ⚙️ System Status")
    try:
        health = requests.get("http://localhost:8000/health", timeout=3)
        if health.status_code == 200:
            st.success("🟢 API Connected")
        else:
            st.error("🔴 API Error")
    except requests.ConnectionError:
        st.error("🔴 API Offline")
        st.caption("Start with:\n`uvicorn app.main:app --reload`")

    st.markdown("---")
    st.markdown(
        "**Built with:**\n"
        "- 🐍 Python + FastAPI\n"
        "- 👁️ OpenCV + Tesseract\n"
        "- 🧠 LangChain + FAISS\n"
        "- ☁️ AWS S3\n"
        "- 🎨 Streamlit"
    )

# ─── Main Content ────────────────────────────────────────────────────
st.markdown("# 📚 Smart Study Assistant")
st.markdown(
    "*Upload your notes → Extract text with AI → Ask questions about them*"
)
st.markdown("---")

# ─── Page Routing ────────────────────────────────────────────────────
if page == "📤 Upload":
    from streamlit_app.components.upload import render_upload
    render_upload()

elif page == "📝 Extracted Text":
    from streamlit_app.components.viewer import render_viewer
    render_viewer()

elif page == "💬 Chat":
    from streamlit_app.components.chat import render_chat
    render_chat()

elif page == "📁 Documents":
    st.markdown("### 📁 Your Documents")

    try:
        response = requests.get("http://localhost:8000/api/documents", timeout=10)
        if response.status_code == 200:
            documents = response.json()
            if documents:
                for doc in documents:
                    with st.expander(f"📄 {doc['filename']}", expanded=False):
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.markdown(f"**ID:** `{doc['document_id']}`")
                        with col2:
                            st.markdown(f"**Pages:** {doc['page_count']}")
                        with col3:
                            indexed = "✅ Indexed" if doc['is_indexed'] else "⏳ Not indexed"
                            st.markdown(f"**Status:** {indexed}")
            else:
                st.info("No documents uploaded yet. Go to **📤 Upload** to get started!")
        else:
            st.error("Failed to fetch documents")

    except requests.ConnectionError:
        st.error("❌ Cannot connect to API server")

# ─── Footer ──────────────────────────────────────────────────────────
st.markdown("---")
st.caption("Smart Study Assistant v1.0 | Built with OpenCV, FastAPI, LangChain & Streamlit")
