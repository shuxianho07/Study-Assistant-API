"""
Embedding Generation Module

Converts text chunks into numerical vectors (embeddings) that capture
semantic meaning. Similar text = similar vectors = found by search.

Uses Google Gemini (FREE) for embedding generation.
"""

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from app.config import settings
import logging

logger = logging.getLogger(__name__)

# Module-level cache for the embeddings model (expensive to create)
_embeddings_model = None


def get_embeddings_model() -> GoogleGenerativeAIEmbeddings:
    """
    Get or create the Google Gemini embeddings model.

    WHY EMBEDDINGS?
    - Text like "What is recursion?" and "Explain recursive functions"
      mean the same thing but have different words
    - Embeddings convert text to vectors where similar meanings
      are close together in vector space
    - This allows semantic search (finding by meaning, not keywords)

    Returns:
        GoogleGenerativeAIEmbeddings model instance
    """
    global _embeddings_model

    if _embeddings_model is None:
        if not settings.google_api_key:
            raise ValueError(
                "GOOGLE_API_KEY is not set. "
                "Please add it to your .env file. "
                "Get one FREE at: https://aistudio.google.com/apikey"
            )

        _embeddings_model = GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            google_api_key=settings.google_api_key,
        )
        logger.info(f"Initialized Gemini embeddings model: {settings.embedding_model}")

    return _embeddings_model
