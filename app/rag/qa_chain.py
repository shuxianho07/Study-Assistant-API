"""
RAG Question-Answering Chain

This is where the magic happens — given a question:
1. RETRIEVE: Find the most relevant chunks from the vector store
2. AUGMENT: Build a prompt with those chunks as context
3. GENERATE: Send to LLM to get a grounded answer

Uses Google Gemini (FREE) for answer generation.
"""

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from typing import Dict, List
import logging

from app.config import settings
from app.rag.vectorstore import search

logger = logging.getLogger(__name__)


# The system prompt tells the LLM how to behave
RAG_PROMPT_TEMPLATE = """You are a helpful study assistant. Your job is to answer
questions based ONLY on the student's notes provided below as context.

RULES:
1. Only use information from the provided context to answer
2. If the context doesn't contain enough information, say "I couldn't find this in your notes"
3. Quote relevant parts of the notes when helpful
4. Be concise but thorough
5. If the notes contain errors, mention them politely

CONTEXT FROM YOUR NOTES:
{context}

QUESTION: {question}

ANSWER (based on the notes above):"""


def build_context(search_results: List[Dict]) -> str:
    """
    Format search results into a context string for the LLM prompt.

    Each chunk is labeled with its source document and index
    so the LLM can reference them.
    """
    if not search_results:
        return "No relevant notes found."

    context_parts = []
    for i, result in enumerate(search_results, start=1):
        doc_id = result["metadata"].get("document_id", "unknown")
        chunk_idx = result["metadata"].get("chunk_index", "?")
        score = result.get("similarity_score", 0)

        context_parts.append(
            f"--- Source {i} (Document: {doc_id}, Chunk {chunk_idx}, "
            f"Relevance: {score:.0%}) ---\n"
            f"{result['content']}"
        )

    return "\n\n".join(context_parts)


def ask_question(question: str, top_k: int = None) -> Dict:
    """
    Answer a question using RAG over the indexed notes.

    THE RAG FLOW:
    1. Your question is converted to an embedding vector
    2. FAISS finds the chunks most similar to your question
    3. Those chunks become the 'context' in the prompt
    4. The LLM reads the context and generates an answer
    5. The answer is grounded in YOUR notes, not hallucinated

    Args:
        question: The student's question about their notes
        top_k: Number of chunks to retrieve (default from config)

    Returns:
        Dict with 'answer', 'sources', and 'question'
    """
    top_k = top_k or settings.retrieval_top_k

    logger.info(f"RAG query: '{question}'")

    # Step 1: RETRIEVE — find relevant chunks
    search_results = search(question, top_k=top_k)

    if not search_results:
        return {
            "answer": "I don't have any indexed notes yet. Please upload and index some notes first!",
            "sources": [],
            "question": question
        }

    # Step 2: AUGMENT — build the prompt with context
    context = build_context(search_results)

    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
    formatted_prompt = prompt.format_messages(
        context=context,
        question=question
    )

    # Step 3: GENERATE — send to Google Gemini (FREE!)
    llm = ChatGoogleGenerativeAI(
        model=settings.llm_model,
        google_api_key=settings.google_api_key,
        temperature=0.3,  # Low temperature = more factual, less creative
    )

    logger.info("Sending to Gemini for answer generation...")
    response = llm.invoke(formatted_prompt)
    answer = response.content

    # Format sources for the response
    sources = [
        {
            "content": result["content"],
            "document_id": result["metadata"].get("document_id", "unknown"),
            "similarity_score": result.get("similarity_score", 0)
        }
        for result in search_results
    ]

    logger.info(f"RAG answer generated ({len(answer)} chars, {len(sources)} sources)")

    return {
        "answer": answer,
        "sources": sources,
        "question": question
    }
