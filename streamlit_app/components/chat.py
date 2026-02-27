"""
Chat Component — Ask questions about your notes using RAG.
"""

import streamlit as st
import requests


API_URL = "http://localhost:8000/api"


def render_chat():
    """Render the chat interface for RAG Q&A."""

    st.markdown("### 💬 Ask About Your Notes")

    # Initialize chat history in session state
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    # Display chat history
    for msg in st.session_state["chat_history"]:
        if msg["role"] == "user":
            with st.chat_message("user", avatar="🧑‍🎓"):
                st.markdown(msg["content"])
        else:
            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(msg["content"])

                # Show sources if available
                if msg.get("sources"):
                    with st.expander("📚 View Sources", expanded=False):
                        for i, src in enumerate(msg["sources"], 1):
                            st.markdown(
                                f"**Source {i}** "
                                f"(Document: `{src['document_id']}`, "
                                f"Relevance: {src['similarity_score']:.0%})"
                            )
                            st.markdown(f"> {src['content'][:300]}...")
                            st.divider()

    # Chat input
    question = st.chat_input("Ask a question about your notes...")

    if question:
        # Add user message to history
        st.session_state["chat_history"].append({
            "role": "user",
            "content": question
        })

        # Display user message
        with st.chat_message("user", avatar="🧑‍🎓"):
            st.markdown(question)

        # Get AI response
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("🔍 Searching your notes..."):
                try:
                    response = requests.post(
                        f"{API_URL}/ask",
                        json={"question": question, "top_k": 4},
                        timeout=300
                    )

                    if response.status_code == 200:
                        result = response.json()

                        # Display answer
                        st.markdown(result["answer"])

                        # Display sources
                        if result["sources"]:
                            with st.expander("📚 View Sources", expanded=False):
                                for i, src in enumerate(result["sources"], 1):
                                    st.markdown(
                                        f"**Source {i}** "
                                        f"(Document: `{src['document_id']}`, "
                                        f"Relevance: {src['similarity_score']:.0%})"
                                    )
                                    st.markdown(f"> {src['content'][:300]}...")
                                    st.divider()

                        # Save to history
                        st.session_state["chat_history"].append({
                            "role": "assistant",
                            "content": result["answer"],
                            "sources": result["sources"]
                        })
                    else:
                        error = response.json().get("detail", "Unknown error")
                        st.error(f"❌ {error}")
                        st.session_state["chat_history"].append({
                            "role": "assistant",
                            "content": f"Error: {error}"
                        })

                except requests.ConnectionError:
                    st.error(
                        "❌ Cannot connect to API server. "
                        "Make sure it's running on port 8000."
                    )
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

    # Clear chat button
    if st.session_state["chat_history"]:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state["chat_history"] = []
            st.rerun()
