"""
API Routes — FastAPI Endpoint Definitions

All REST API endpoints are defined here. Each endpoint:
1. Validates input using Pydantic schemas
2. Calls the appropriate service module
3. Returns a structured response

API Docs are auto-generated at: http://localhost:8000/docs
"""

import uuid
import json
import os
import logging
from datetime import datetime
from fastapi import APIRouter, UploadFile, File, HTTPException

from app.models.schemas import (
    UploadResponse, IndexRequest, IndexResponse,
    AskRequest, AskResponse, SourceChunk, DocumentInfo
)
from app.cv.ocr import process_upload
from app.rag.chunker import chunk_text
from app.rag.vectorstore import add_to_vectorstore
from app.rag.qa_chain import ask_question
from app.storage.s3 import storage
from app.config import settings

logger = logging.getLogger(__name__)

# Create the API router with a prefix — all routes start with /api
router = APIRouter(prefix="/api", tags=["Smart Study Assistant"])

# In-memory document registry (in production, use a database)
_documents: dict = {}
DOCUMENTS_FILE = "data/documents.json"


def _load_documents():
    """Load document registry from disk."""
    global _documents
    if os.path.exists(DOCUMENTS_FILE):
        with open(DOCUMENTS_FILE, 'r') as f:
            _documents = json.load(f)


def _save_documents():
    """Persist document registry to disk."""
    os.makedirs(os.path.dirname(DOCUMENTS_FILE), exist_ok=True)
    with open(DOCUMENTS_FILE, 'w') as f:
        json.dump(_documents, f, indent=2, default=str)


# Load existing documents on module import
_load_documents()


@router.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Upload an image or PDF of your notes.

    This endpoint:
    1. Accepts the file upload
    2. Runs OpenCV preprocessing (denoise, deskew, binarize)
    3. Extracts text using Tesseract OCR
    4. Stores the original file (S3 or local)
    5. Returns the extracted text and metadata

    Supported formats: PNG, JPG, JPEG, BMP, TIFF, WEBP, PDF
    """
    # Validate file type
    allowed_types = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp', '.pdf'}
    file_ext = os.path.splitext(file.filename or "")[1].lower()

    if file_ext not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file_ext}'. Allowed: {', '.join(allowed_types)}"
        )

    try:
        # Read file bytes
        file_bytes = await file.read()
        document_id = str(uuid.uuid4())[:8]

        logger.info(f"Upload received: {file.filename} ({len(file_bytes)} bytes) → ID: {document_id}")

        # Run CV pipeline + OCR
        ocr_result = process_upload(file_bytes, file.filename)

        # Store original file
        storage_path = storage.upload(file_bytes, file.filename, document_id)

        # Register document
        _documents[document_id] = {
            "document_id": document_id,
            "filename": file.filename,
            "upload_date": datetime.utcnow().isoformat(),
            "page_count": ocr_result.page_count,
            "is_indexed": False,
            "storage_path": storage_path,
            "extracted_text": ocr_result.text,
        }
        _save_documents()

        return UploadResponse(
            document_id=document_id,
            filename=file.filename,
            extracted_text=ocr_result.text,
            confidence=ocr_result.confidence,
            page_count=ocr_result.page_count,
            storage_path=storage_path,
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Upload failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")


@router.post("/index", response_model=IndexResponse)
async def index_document(request: IndexRequest):
    """
    Index a document's text into the vector store for RAG.

    This endpoint:
    1. Splits the text into overlapping chunks
    2. Generates embeddings for each chunk
    3. Stores embeddings in the FAISS vector store

    After indexing, you can ask questions about this document.
    """
    try:
        # Chunk the text
        chunks = chunk_text(
            text=request.text,
            document_id=request.document_id,
        )

        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="No text content to index. The document might be empty."
            )

        # Add to vector store
        add_to_vectorstore(chunks)

        # Update document status
        if request.document_id in _documents:
            _documents[request.document_id]["is_indexed"] = True
            _save_documents()

        return IndexResponse(
            document_id=request.document_id,
            chunks_created=len(chunks),
            message=f"Successfully indexed {len(chunks)} chunks"
        )

    except Exception as e:
        logger.error(f"Indexing failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Indexing failed: {str(e)}")


@router.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    """
    Ask a question about your indexed notes using RAG.

    This endpoint:
    1. Converts your question to an embedding
    2. Searches the vector store for relevant chunks
    3. Sends context + question to the LLM
    4. Returns the AI-generated answer with source citations
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        result = ask_question(
            question=request.question,
            top_k=request.top_k
        )

        return AskResponse(
            answer=result["answer"],
            sources=[
                SourceChunk(
                    content=src["content"],
                    document_id=src["document_id"],
                    similarity_score=src["similarity_score"]
                )
                for src in result["sources"]
            ],
            question=result["question"]
        )

    except Exception as e:
        logger.error(f"RAG query failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@router.get("/documents", response_model=list[DocumentInfo])
async def list_documents():
    """
    List all uploaded documents and their indexing status.
    """
    docs = []
    for doc_data in _documents.values():
        docs.append(DocumentInfo(
            document_id=doc_data["document_id"],
            filename=doc_data["filename"],
            upload_date=datetime.fromisoformat(doc_data["upload_date"]),
            page_count=doc_data.get("page_count", 1),
            is_indexed=doc_data.get("is_indexed", False),
            storage_path=doc_data.get("storage_path", ""),
        ))

    return docs
