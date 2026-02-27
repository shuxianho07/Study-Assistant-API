"""
Text Viewer Component — Display and edit extracted OCR text.
"""

import streamlit as st
import requests


API_URL = "http://localhost:8000/api"


def render_viewer():
    """Render the extracted text viewer with edit and index capabilities."""

    st.markdown("### 📝 Extracted Text")

    if "last_upload" not in st.session_state:
        st.info("👆 Upload a document first to see extracted text here.")
        return

    result = st.session_state["last_upload"]

    # Show metadata
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Document ID", result["document_id"])
    with col2:
        st.metric("Confidence", f"{result['confidence']:.1f}%")
    with col3:
        st.metric("Pages", result["page_count"])

    st.divider()

    # Editable text area — user can fix OCR mistakes before indexing
    st.markdown("**Review and edit the extracted text** (fix any OCR mistakes):")
    edited_text = st.text_area(
        "Extracted text",
        value=result["extracted_text"],
        height=400,
        label_visibility="collapsed"
    )

    # Index button — sends text to RAG pipeline
    if st.button("🧠 Index for Q&A", type="primary", use_container_width=True):
        if not edited_text.strip():
            st.warning("⚠️ No text to index. Please upload a document first.")
            return

        with st.spinner("🔄 Chunking text and generating embeddings..."):
            try:
                response = requests.post(
                    f"{API_URL}/index",
                    json={
                        "document_id": result["document_id"],
                        "text": edited_text,
                    },
                    timeout=300
                )

                if response.status_code == 200:
                    index_result = response.json()
                    st.success(
                        f"✅ Indexed! Created {index_result['chunks_created']} chunks. "
                        f"You can now ask questions about this document."
                    )

                    # Mark as indexed in session state
                    st.session_state["last_upload"]["is_indexed"] = True
                else:
                    error = response.json().get("detail", "Unknown error")
                    st.error(f"❌ Indexing failed: {error}")

            except requests.ConnectionError:
                st.error("❌ Cannot connect to API server.")
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
