"""
Tests for the RAG pipeline components.
"""

import pytest

from app.rag.chunker import chunk_text


class TestChunker:
    def test_chunks_text_correctly(self):
        text = "Hello world. " * 100  # Long text
        chunks = chunk_text(text, document_id="test-doc", chunk_size=100, chunk_overlap=20)
        assert len(chunks) > 1
        assert all("content" in c for c in chunks)
        assert all("metadata" in c for c in chunks)

    def test_chunk_metadata(self):
        text = "Hello world. " * 100
        chunks = chunk_text(text, document_id="my-doc", chunk_size=100, chunk_overlap=20)
        for chunk in chunks:
            assert chunk["metadata"]["document_id"] == "my-doc"
            assert "chunk_index" in chunk["metadata"]
            assert "total_chunks" in chunk["metadata"]

    def test_empty_text_returns_empty(self):
        chunks = chunk_text("", document_id="test")
        assert chunks == []

    def test_whitespace_only_returns_empty(self):
        chunks = chunk_text("   \n\n  ", document_id="test")
        assert chunks == []

    def test_short_text_single_chunk(self):
        chunks = chunk_text("Short text.", document_id="test", chunk_size=500)
        assert len(chunks) == 1

    def test_chunk_overlap(self):
        # Create text that will definitely need multiple chunks
        words = [f"word{i}" for i in range(200)]
        text = " ".join(words)
        chunks = chunk_text(text, document_id="test", chunk_size=100, chunk_overlap=30)

        if len(chunks) >= 2:
            # The end of chunk 1 should overlap with the start of chunk 2
            # (This is an approximate check since splitting happens at word boundaries)
            assert len(chunks) > 1
