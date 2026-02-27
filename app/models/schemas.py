"""
Pydantic Schemas — Request/Response Models

These models define the exact shape of data our API accepts and returns.
FastAPI uses these for automatic validation and documentation.
"""

from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


# ─── Upload Endpoint ───────────────────────────────────────────────

class UploadResponse(BaseModel):
    """Response returned after uploading and processing a document."""
    document_id: str = Field(..., description="Unique ID for this document")
    filename: str = Field(..., description="Original filename")
    extracted_text: str = Field(..., description="Text extracted via OCR")
    confidence: float = Field(..., description="OCR confidence score (0-100)")
    page_count: int = Field(1, description="Number of pages processed")
    storage_path: str = Field(..., description="Where the file is stored (local path or S3 URL)")
    created_at: datetime = Field(default_factory=datetime.utcnow)


# ─── Index Endpoint ────────────────────────────────────────────────

class IndexRequest(BaseModel):
    """Request to index a document's text into the vector store."""
    document_id: str = Field(..., description="ID of the document to index")
    text: str = Field(..., description="Text content to chunk and embed")
    metadata: Optional[dict] = Field(default=None, description="Optional metadata")


class IndexResponse(BaseModel):
    """Response after indexing text into the vector store."""
    document_id: str
    chunks_created: int = Field(..., description="Number of text chunks created")
    message: str = Field(default="Successfully indexed")


# ─── Ask Endpoint (RAG) ────────────────────────────────────────────

class AskRequest(BaseModel):
    """Request to ask a question about your notes."""
    question: str = Field(..., description="Your question about the notes")
    document_id: Optional[str] = Field(
        default=None,
        description="Optional: limit search to a specific document"
    )
    top_k: int = Field(default=4, description="Number of relevant chunks to retrieve")


class SourceChunk(BaseModel):
    """A chunk of text that was used to answer the question."""
    content: str = Field(..., description="The text content of this chunk")
    document_id: str = Field(..., description="Which document this came from")
    similarity_score: float = Field(..., description="How relevant this chunk is (0-1)")


class AskResponse(BaseModel):
    """Response containing the AI-generated answer and its sources."""
    answer: str = Field(..., description="AI-generated answer based on your notes")
    sources: List[SourceChunk] = Field(..., description="Source chunks used to generate the answer")
    question: str = Field(..., description="The original question")


# ─── Document Listing ──────────────────────────────────────────────

class DocumentInfo(BaseModel):
    """Information about an uploaded document."""
    document_id: str
    filename: str
    upload_date: datetime
    page_count: int
    is_indexed: bool = Field(default=False, description="Whether text has been indexed for RAG")
    storage_path: str
