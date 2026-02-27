"""
Smart Study Assistant — FastAPI Application Entry Point

This is the main file that creates and configures the FastAPI application.
Run with: uvicorn app.main:app --reload --port 8000
"""

import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import settings
from app.rag.vectorstore import load_vectorstore

# ─── Configure Logging ──────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format="%(asctime)s │ %(levelname)-8s │ %(name)s │ %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)

# ─── Create FastAPI App ─────────────────────────────────────────────
app = FastAPI(
    title="📚 Smart Study Assistant API",
    description=(
        "Upload your handwritten or printed notes, extract text using "
        "Computer Vision (OpenCV + OCR), and ask AI-powered questions "
        "about your own notes using RAG."
    ),
    version="1.0.0",
    docs_url="/docs",      # Swagger UI at http://localhost:8000/docs
    redoc_url="/redoc",     # ReDoc at http://localhost:8000/redoc
)

# ─── CORS Middleware ─────────────────────────────────────────────────
# Allow Streamlit frontend (port 8501) to call our API (port 8000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",    # Streamlit default
        "http://localhost:3000",    # In case of other frontends
        "http://127.0.0.1:8501",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Include Routes ─────────────────────────────────────────────────
app.include_router(router)


# ─── Startup Event ──────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    """
    Runs when the server starts up.
    - Creates required directories
    - Loads existing vector store if available
    """
    logger.info("🚀 Starting Smart Study Assistant API...")

    # Ensure upload and data directories exist
    settings.ensure_directories()

    # Try to load existing vector store
    load_vectorstore()

    logger.info("✓ API ready at http://localhost:8000")
    logger.info("✓ Docs at http://localhost:8000/docs")


# ─── Health Check ────────────────────────────────────────────────────
@app.get("/health", tags=["System"])
async def health_check():
    """Simple health check endpoint."""
    return {
        "status": "healthy",
        "service": "Smart Study Assistant",
        "environment": settings.environment,
    }
