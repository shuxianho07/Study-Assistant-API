"""
Smart Study Assistant — Configuration Module

Loads settings from .env file using Pydantic BaseSettings.
This is the single source of truth for all app configuration.

Using Google Gemini API (FREE tier) for embeddings and LLM.
"""

from pydantic_settings import BaseSettings
from typing import Optional
import os


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # --- Google Gemini (FREE — Required for RAG) ---
    google_api_key: str = ""

    # --- AWS S3 (Optional) ---
    aws_access_key_id: Optional[str] = None
    aws_secret_access_key: Optional[str] = None
    aws_region: str = "us-east-1"
    s3_bucket_name: str = "smart-study-assistant"

    # --- App Settings ---
    environment: str = "development"
    log_level: str = "INFO"

    # --- Paths ---
    upload_dir: str = "uploads"
    vectorstore_dir: str = "data/vectorstore"

    # --- RAG Settings ---
    chunk_size: int = 500
    chunk_overlap: int = 50
    embedding_model: str = "models/embedding-001"
    llm_model: str = "gemini-2.0-flash"
    retrieval_top_k: int = 4

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

    @property
    def is_aws_configured(self) -> bool:
        """Check if AWS credentials are provided."""
        return bool(self.aws_access_key_id and self.aws_secret_access_key)

    def ensure_directories(self):
        """Create required directories if they don't exist."""
        os.makedirs(self.upload_dir, exist_ok=True)
        os.makedirs(self.vectorstore_dir, exist_ok=True)


# Global settings instance — import this everywhere
settings = Settings()
