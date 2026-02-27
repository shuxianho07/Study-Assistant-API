"""
FAISS Vector Store Module

Stores text chunk embeddings and enables fast similarity search.
FAISS (Facebook AI Similarity Search) finds the most relevant chunks
when you ask a question.
"""

import os
import logging
from typing import List, Dict, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from app.config import settings
from app.rag.embeddings import get_embeddings_model

logger = logging.getLogger(__name__)

# Module-level cache for the vector store
_vectorstore: Optional[FAISS] = None


def get_vectorstore() -> Optional[FAISS]:
    """Get the current vector store instance (may be None if not initialized)."""
    global _vectorstore
    return _vectorstore


def create_vectorstore(chunks: List[Dict]) -> FAISS:
    """
    Create a new FAISS vector store from text chunks.

    HOW IT WORKS:
    1. Each chunk's text is converted to a numerical vector (embedding)
    2. All vectors are stored in a FAISS index
    3. When you search, your query is also converted to a vector
    4. FAISS finds the stored vectors closest to your query vector
    5. Close vectors = semantically similar text = relevant answers

    Args:
        chunks: List of dicts with 'content' and 'metadata' keys

    Returns:
        FAISS vector store instance
    """
    global _vectorstore

    if not chunks:
        raise ValueError("No chunks provided to create vector store")

    # Convert our chunk format to LangChain Document objects
    documents = [
        Document(
            page_content=chunk["content"],
            metadata=chunk["metadata"]
        )
        for chunk in chunks
    ]

    embeddings = get_embeddings_model()

    logger.info(f"Creating FAISS index with {len(documents)} chunks...")
    _vectorstore = FAISS.from_documents(documents, embeddings)

    # Save to disk for persistence
    save_vectorstore()

    logger.info("FAISS vector store created and saved ✓")
    return _vectorstore


def add_to_vectorstore(chunks: List[Dict]) -> FAISS:
    """
    Add new chunks to an existing vector store.

    This is used when uploading additional documents — we don't want
    to rebuild the entire index, just add the new chunks.

    Args:
        chunks: New chunks to add

    Returns:
        Updated FAISS vector store
    """
    global _vectorstore

    documents = [
        Document(
            page_content=chunk["content"],
            metadata=chunk["metadata"]
        )
        for chunk in chunks
    ]

    embeddings = get_embeddings_model()

    if _vectorstore is None:
        # No existing store — create a new one
        logger.info("No existing vector store — creating new one")
        _vectorstore = FAISS.from_documents(documents, embeddings)
    else:
        # Add to existing store
        logger.info(f"Adding {len(documents)} chunks to existing vector store")
        _vectorstore.add_documents(documents)

    save_vectorstore()
    return _vectorstore


def search(query: str, top_k: int = None) -> List[Dict]:
    """
    Search the vector store for chunks most relevant to the query.

    Args:
        query: The question or search text
        top_k: Number of results to return (default from config)

    Returns:
        List of dicts with 'content', 'metadata', and 'similarity_score'
    """
    global _vectorstore
    top_k = top_k or settings.retrieval_top_k

    if _vectorstore is None:
        load_vectorstore()

    if _vectorstore is None:
        logger.warning("No vector store available — have you indexed any documents?")
        return []

    # similarity_search_with_score returns (Document, score) tuples
    results = _vectorstore.similarity_search_with_score(query, k=top_k)

    search_results = []
    for doc, score in results:
        search_results.append({
            "content": doc.page_content,
            "metadata": doc.metadata,
            "similarity_score": round(1 - score, 4)  # Convert distance to similarity
        })

    logger.info(f"Search for '{query[:50]}...' returned {len(search_results)} results")
    return search_results


def save_vectorstore():
    """Save the vector store to disk for persistence."""
    global _vectorstore

    if _vectorstore is None:
        return

    os.makedirs(settings.vectorstore_dir, exist_ok=True)
    save_path = os.path.join(settings.vectorstore_dir, "index")
    _vectorstore.save_local(save_path)
    logger.info(f"Vector store saved to {save_path}")


def load_vectorstore() -> Optional[FAISS]:
    """Load a previously saved vector store from disk."""
    global _vectorstore

    save_path = os.path.join(settings.vectorstore_dir, "index")
    index_file = os.path.join(save_path, "index.faiss")

    if not os.path.exists(index_file):
        logger.info("No saved vector store found")
        return None

    try:
        embeddings = get_embeddings_model()
        _vectorstore = FAISS.load_local(
            save_path, embeddings, allow_dangerous_deserialization=True
        )
        logger.info(f"Loaded vector store from {save_path}")
        return _vectorstore
    except Exception as e:
        logger.error(f"Failed to load vector store: {e}")
        return None
