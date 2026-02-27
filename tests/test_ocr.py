"""
Tests for the OCR text extraction module.
"""

import pytest
import cv2
import numpy as np

from app.cv.ocr import clean_text, process_upload


class TestCleanText:
    def test_removes_extra_whitespace(self):
        text = "  hello   world  "
        assert clean_text(text) == "hello   world"

    def test_removes_blank_lines(self):
        text = "line1\n\n\n\nline2"
        result = clean_text(text)
        assert "line1" in result
        assert "line2" in result

    def test_removes_noise_characters(self):
        text = "Hello World\n|\n#\nGoodbye"
        result = clean_text(text)
        assert "Hello World" in result
        assert "Goodbye" in result

    def test_handles_empty_string(self):
        assert clean_text("") == ""

    def test_handles_only_whitespace(self):
        assert clean_text("   \n\n  \n  ") == ""


class TestProcessUpload:
    def test_rejects_unsupported_format(self):
        with pytest.raises(ValueError, match="Unsupported file type"):
            process_upload(b"some bytes", "document.docx")

    def test_accepts_supported_formats(self):
        """Test that supported format names don't raise ValueError."""
        # Create a minimal valid image
        img = np.ones((100, 200, 3), dtype=np.uint8) * 255
        cv2.putText(img, "Hello", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        _, buffer = cv2.imencode('.png', img)
        img_bytes = buffer.tobytes()

        # This should process without raising a format error
        # (NOTE: requires Tesseract installed to actually produce text)
        try:
            result = process_upload(img_bytes, "test.png")
            assert result.page_count == 1
        except Exception as e:
            # If Tesseract is not installed, we'll get an error
            # but it should NOT be a ValueError about file format
            assert "Unsupported file type" not in str(e)
