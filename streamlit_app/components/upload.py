"""
Upload Component — Streamlit file upload widget with preview.
"""

import streamlit as st
import requests
from PIL import Image
import io


API_URL = "http://localhost:8000/api"


def render_upload():
    """Render the upload section with drag-and-drop and preview."""

    st.markdown("### 📤 Upload Your Notes")
    st.markdown(
        "Upload a photo of your handwritten notes or a PDF document. "
        "Our CV pipeline will preprocess and extract the text."
    )

    uploaded_file = st.file_uploader(
        "Choose an image or PDF",
        type=["png", "jpg", "jpeg", "bmp", "tiff", "webp", "pdf"],
        help="Supported: PNG, JPG, JPEG, BMP, TIFF, WEBP, PDF"
    )

    if uploaded_file is not None:
        # Show file info
        file_size_kb = len(uploaded_file.getvalue()) / 1024
        st.info(f"📄 **{uploaded_file.name}** ({file_size_kb:.1f} KB)")

        # Show image preview (not for PDFs)
        if not uploaded_file.name.lower().endswith('.pdf'):
            col1, col2 = st.columns([1, 1])
            with col1:
                st.markdown("**Original Image:**")
                image = Image.open(uploaded_file)
                st.image(image, use_container_width=True)

        # Process button
        if st.button("🔍 Extract Text", type="primary", use_container_width=True):
            with st.spinner("🔄 Running CV pipeline... (preprocessing → OCR)"):
                try:
                    # Send to API
                    uploaded_file.seek(0)  # Reset file pointer
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
                    response = requests.post(f"{API_URL}/upload", files=files, timeout=300)

                    if response.status_code == 200:
                        result = response.json()
                        st.session_state["last_upload"] = result
                        st.success(
                            f"✅ Text extracted! Confidence: {result['confidence']:.1f}% | "
                            f"Pages: {result['page_count']}"
                        )
                        st.rerun()
                    else:
                        error = response.json().get("detail", "Unknown error")
                        st.error(f"❌ Upload failed: {error}")

                except requests.ConnectionError:
                    st.error(
                        "❌ Cannot connect to API server. "
                        "Make sure the API is running:\n\n"
                        "```\nuvicorn app.main:app --reload --port 8000\n```"
                    )
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
