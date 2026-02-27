"""
Tests for the FastAPI endpoints.
"""

import pytest
from fastapi.testclient import TestClient
from app.main import app


client = TestClient(app)


class TestHealthCheck:
    def test_health_endpoint(self):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "service" in data


class TestUploadEndpoint:
    def test_rejects_unsupported_file_type(self):
        response = client.post(
            "/api/upload",
            files={"file": ("test.docx", b"content", "application/octet-stream")}
        )
        assert response.status_code == 400
        assert "Unsupported file type" in response.json()["detail"]

    def test_rejects_empty_filename(self):
        response = client.post(
            "/api/upload",
            files={"file": ("", b"content", "application/octet-stream")}
        )
        # Should fail because no extension
        assert response.status_code == 400


class TestAskEndpoint:
    def test_rejects_empty_question(self):
        response = client.post(
            "/api/ask",
            json={"question": "   ", "top_k": 4}
        )
        assert response.status_code == 400


class TestDocumentsEndpoint:
    def test_list_documents(self):
        response = client.get("/api/documents")
        assert response.status_code == 200
        assert isinstance(response.json(), list)
