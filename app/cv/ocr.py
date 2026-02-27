"""
OCR Text Extraction Module

This module wraps Tesseract OCR to extract text from preprocessed images.
It handles both single images and multi-page PDFs.
"""

import pytesseract
from PIL import Image
import numpy as np
import io
import logging
from typing import Dict, List
from dataclasses import dataclass, field

from app.cv.preprocessing import preprocess_pipeline

logger = logging.getLogger(__name__)


@dataclass
class OCRResult:
    """Structured result from OCR processing."""
    text: str
    confidence: float
    page_count: int
    pages: List[Dict[str, str]] = field(default_factory=list)


def extract_text_from_image(image_bytes: bytes) -> OCRResult:
    """
    Extract text from a single image using the full CV pipeline.

    Flow: raw bytes → OpenCV preprocessing → Tesseract OCR → cleaned text

    Args:
        image_bytes: Raw image file bytes (JPEG, PNG, etc.)

    Returns:
        OCRResult with extracted text, confidence, and page info
    """
    logger.info("Starting OCR on single image...")

    # Step 1: Run OpenCV preprocessing pipeline
    original, preprocessed = preprocess_pipeline(image_bytes)

    # Step 2: Convert OpenCV image (numpy) to PIL Image for Tesseract
    pil_image = Image.fromarray(preprocessed)

    # Step 3: Run Tesseract OCR
    # --oem 3: Use LSTM neural net engine (most accurate)
    # --psm 6: Assume a single uniform block of text
    custom_config = r'--oem 3 --psm 6'
    text = pytesseract.image_to_string(pil_image, config=custom_config)

    # Step 4: Get confidence data
    data = pytesseract.image_to_data(pil_image, config=custom_config, output_type=pytesseract.Output.DICT)
    confidences = [int(c) for c in data['conf'] if int(c) > 0]
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

    # Step 5: Clean up the extracted text
    cleaned_text = clean_text(text)

    logger.info(f"OCR complete. Confidence: {avg_confidence:.1f}%, Length: {len(cleaned_text)} chars")

    return OCRResult(
        text=cleaned_text,
        confidence=round(avg_confidence, 2),
        page_count=1,
        pages=[{"page": 1, "text": cleaned_text}]
    )


def extract_text_from_pdf(pdf_bytes: bytes) -> OCRResult:
    """
    Extract text from a multi-page PDF.

    Converts each PDF page to an image, then runs OCR on each page.

    Args:
        pdf_bytes: Raw PDF file bytes

    Returns:
        OCRResult with combined text from all pages
    """
    try:
        from pdf2image import convert_from_bytes
    except ImportError:
        logger.error("pdf2image not installed. Install with: pip install pdf2image")
        raise ImportError("pdf2image is required for PDF processing. Install with: pip install pdf2image")

    logger.info("Converting PDF pages to images...")

    # Convert PDF pages to PIL Images
    pages = convert_from_bytes(pdf_bytes, dpi=300)
    logger.info(f"PDF has {len(pages)} page(s)")

    all_text = []
    all_confidences = []
    page_results = []

    for i, page_image in enumerate(pages, start=1):
        logger.info(f"Processing page {i}/{len(pages)}...")

        # Convert PIL Image to bytes for our pipeline
        img_buffer = io.BytesIO()
        page_image.save(img_buffer, format='PNG')
        img_bytes = img_buffer.getvalue()

        # Run OCR on this page
        result = extract_text_from_image(img_bytes)

        all_text.append(result.text)
        all_confidences.append(result.confidence)
        page_results.append({"page": i, "text": result.text})

    # Combine all pages
    combined_text = "\n\n--- Page Break ---\n\n".join(all_text)
    avg_confidence = sum(all_confidences) / len(all_confidences) if all_confidences else 0.0

    logger.info(f"PDF OCR complete. {len(pages)} pages, avg confidence: {avg_confidence:.1f}%")

    return OCRResult(
        text=combined_text,
        confidence=round(avg_confidence, 2),
        page_count=len(pages),
        pages=page_results
    )


def clean_text(text: str) -> str:
    """
    Clean OCR output text.

    Common OCR issues:
    - Extra whitespace and blank lines
    - Random special characters from noise
    - Inconsistent line breaks
    """
    if not text:
        return ""

    lines = text.split('\n')
    cleaned_lines = []

    for line in lines:
        # Strip leading/trailing whitespace
        stripped = line.strip()

        # Skip empty lines (but keep single empty lines for paragraph breaks)
        if not stripped:
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            continue

        # Skip lines that are just special characters (OCR noise)
        if len(stripped) <= 2 and not stripped.isalnum():
            continue

        cleaned_lines.append(stripped)

    # Join and remove trailing whitespace
    result = '\n'.join(cleaned_lines).strip()

    return result


def process_upload(file_bytes: bytes, filename: str) -> OCRResult:
    """
    Main entry point — process any uploaded file (image or PDF).

    Automatically detects file type and routes to the right handler.

    Args:
        file_bytes: Raw file bytes
        filename: Original filename (used to detect type)

    Returns:
        OCRResult with extracted text
    """
    filename_lower = filename.lower()

    if filename_lower.endswith('.pdf'):
        logger.info(f"Processing PDF: {filename}")
        return extract_text_from_pdf(file_bytes)
    elif filename_lower.endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp')):
        logger.info(f"Processing image: {filename}")
        return extract_text_from_image(file_bytes)
    else:
        raise ValueError(
            f"Unsupported file type: {filename}. "
            f"Supported formats: PNG, JPG, JPEG, BMP, TIFF, WEBP, PDF"
        )
