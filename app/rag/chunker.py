"""
Text Chunking Module

Splits extracted text into smaller, overlapping chunks for embedding.
Overlap ensures that context is not lost at chunk boundaries.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List, Dict
import logging

from app.config import settings

logger = logging.getLogger(__name__)


def chunk_text(
    text: str,
    document_id: str,
    chunk_size: int = None,
    chunk_overlap: int = None
) -> List[Dict]:
    """
    Split text into overlapping chunks suitable for embedding.

    WHY CHUNKING?
    - LLMs have token limits — we can't send all notes at once
    - Smaller chunks = more precise retrieval
    - Overlap ensures sentences at boundaries aren't split awkwardly

    Example with chunk_size=500, overlap=50:
        Chunk 1: characters 0-499
        Chunk 2: characters 450-949  (50 char overlap with chunk 1)
        Chunk 3: characters 900-1399 (50 char overlap with chunk 2)

    Args:
        text: The full extracted text to chunk
        document_id: ID to attach as metadata (so we know which doc a chunk came from)
        chunk_size: Max characters per chunk (default from config)
        chunk_overlap: Characters of overlap between chunks (default from config)

    Returns:
        List of dicts with 'content' and 'metadata' keys
    """
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = chunk_overlap or settings.chunk_overlap

    if not text or not text.strip():
        logger.warning("Empty text provided — no chunks created")
        return []

    # LangChain's RecursiveCharacterTextSplitter tries to split on:
    # 1. Paragraphs (\n\n)
    # 2. Sentences (\n)
    # 3. Words (" ")
    # 4. Characters (last resort)
    # This keeps sentences together when possible.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    # Split the text
    raw_chunks = splitter.split_text(text)

    # Wrap each chunk with metadata
    chunks = []
    for i, chunk_content in enumerate(raw_chunks):
        chunks.append({
            "content": chunk_content,
            "metadata": {
                "document_id": document_id,
                "chunk_index": i,
                "total_chunks": len(raw_chunks),
            }
        })

    logger.info(f"Created {len(chunks)} chunks from document '{document_id}' "
                f"(chunk_size={chunk_size}, overlap={chunk_overlap})")

    return chunks
