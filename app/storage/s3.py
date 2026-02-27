"""
AWS S3 Storage Module

Handles uploading and downloading files to/from AWS S3.
Falls back to local file storage when AWS is not configured.
"""

import os
import logging
from typing import Optional
from datetime import datetime

from app.config import settings

logger = logging.getLogger(__name__)


class StorageBackend:
    """
    Unified storage interface — uses S3 if configured, otherwise local disk.

    WHY THIS PATTERN?
    Instead of checking "is AWS configured?" everywhere in the code,
    we use a single class that handles both cases. The rest of the app
    just calls storage.upload() and doesn't care where it goes.
    """

    def __init__(self):
        self._s3_client = None

        if settings.is_aws_configured:
            self._init_s3()
        else:
            logger.info("AWS not configured — using local file storage")
            os.makedirs(settings.upload_dir, exist_ok=True)

    def _init_s3(self):
        """Initialize the AWS S3 client."""
        try:
            import boto3

            self._s3_client = boto3.client(
                's3',
                aws_access_key_id=settings.aws_access_key_id,
                aws_secret_access_key=settings.aws_secret_access_key,
                region_name=settings.aws_region
            )
            logger.info(f"Connected to AWS S3 (bucket: {settings.s3_bucket_name})")
        except Exception as e:
            logger.warning(f"Failed to initialize S3: {e} — falling back to local storage")
            self._s3_client = None

    @property
    def is_s3(self) -> bool:
        return self._s3_client is not None

    def upload(self, file_bytes: bytes, filename: str, document_id: str) -> str:
        """
        Upload a file to storage.

        Args:
            file_bytes: Raw file content
            filename: Original filename
            document_id: Unique document ID (used as folder name)

        Returns:
            Storage path (S3 URL or local file path)
        """
        if self.is_s3:
            return self._upload_s3(file_bytes, filename, document_id)
        else:
            return self._upload_local(file_bytes, filename, document_id)

    def _upload_s3(self, file_bytes: bytes, filename: str, document_id: str) -> str:
        """Upload to AWS S3."""
        s3_key = f"uploads/{document_id}/{filename}"

        self._s3_client.put_object(
            Bucket=settings.s3_bucket_name,
            Key=s3_key,
            Body=file_bytes,
            ContentType=self._get_content_type(filename)
        )

        s3_url = f"https://{settings.s3_bucket_name}.s3.{settings.aws_region}.amazonaws.com/{s3_key}"
        logger.info(f"Uploaded to S3: {s3_url}")
        return s3_url

    def _upload_local(self, file_bytes: bytes, filename: str, document_id: str) -> str:
        """Upload to local filesystem."""
        doc_dir = os.path.join(settings.upload_dir, document_id)
        os.makedirs(doc_dir, exist_ok=True)

        file_path = os.path.join(doc_dir, filename)
        with open(file_path, 'wb') as f:
            f.write(file_bytes)

        logger.info(f"Saved locally: {file_path}")
        return file_path

    def download(self, document_id: str, filename: str) -> Optional[bytes]:
        """
        Download a file from storage.

        Returns:
            File bytes, or None if not found
        """
        if self.is_s3:
            return self._download_s3(document_id, filename)
        else:
            return self._download_local(document_id, filename)

    def _download_s3(self, document_id: str, filename: str) -> Optional[bytes]:
        """Download from AWS S3."""
        s3_key = f"uploads/{document_id}/{filename}"
        try:
            response = self._s3_client.get_object(
                Bucket=settings.s3_bucket_name,
                Key=s3_key
            )
            return response['Body'].read()
        except Exception as e:
            logger.error(f"S3 download failed: {e}")
            return None

    def _download_local(self, document_id: str, filename: str) -> Optional[bytes]:
        """Download from local filesystem."""
        file_path = os.path.join(settings.upload_dir, document_id, filename)
        if os.path.exists(file_path):
            with open(file_path, 'rb') as f:
                return f.read()
        return None

    @staticmethod
    def _get_content_type(filename: str) -> str:
        """Determine MIME type from filename."""
        ext = filename.lower().rsplit('.', 1)[-1]
        content_types = {
            'png': 'image/png',
            'jpg': 'image/jpeg',
            'jpeg': 'image/jpeg',
            'pdf': 'application/pdf',
            'bmp': 'image/bmp',
            'tiff': 'image/tiff',
            'webp': 'image/webp',
        }
        return content_types.get(ext, 'application/octet-stream')


# Global storage instance — import this everywhere
storage = StorageBackend()
