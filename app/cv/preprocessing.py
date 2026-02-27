"""
OpenCV Image Preprocessing Pipeline

This module handles all image processing steps needed BEFORE OCR.
The goal is to transform messy, real-world photos of notes into clean,
high-contrast images that OCR can read accurately.

Pipeline: Load → Grayscale → Denoise → Deskew → Binarize → Ready for OCR
"""

import cv2
import numpy as np
from typing import Tuple
import logging

logger = logging.getLogger(__name__)


def load_image_from_bytes(image_bytes: bytes) -> np.ndarray:
    """
    Load an image from raw bytes (e.g., from a file upload).

    Args:
        image_bytes: Raw image file bytes

    Returns:
        OpenCV image as numpy array (BGR format)

    Raises:
        ValueError: If the bytes cannot be decoded as an image
    """
    # Convert bytes to numpy array, then decode to OpenCV image
    np_array = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(np_array, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Could not decode image from the provided bytes")

    logger.info(f"Loaded image: {image.shape[1]}x{image.shape[0]} pixels")
    return image


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Convert a color image to grayscale.

    WHY: OCR works on text contrast, not color. Grayscale reduces
    complexity from 3 channels (BGR) to 1 channel, making subsequent
    processing faster and more effective.
    """
    if len(image.shape) == 2:
        # Already grayscale
        return image

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    logger.debug("Converted to grayscale")
    return gray


def remove_noise(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """
    Remove noise using Gaussian blur + morphological operations.

    WHY: Photos taken with phones often have noise (graininess).
    Gaussian blur smooths out small noise while preserving edges.
    Morphological opening removes small white spots on dark areas.

    Args:
        image: Grayscale image
        kernel_size: Size of the Gaussian kernel (must be odd)
    """
    # Step 1: Gaussian blur to reduce high-frequency noise
    denoised = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)

    # Step 2: Morphological opening to clean small artifacts
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    denoised = cv2.morphologyEx(denoised, cv2.MORPH_OPEN, kernel)

    logger.debug("Noise removal complete")
    return denoised


def deskew(image: np.ndarray) -> np.ndarray:
    """
    Detect and correct rotation/skew in the image.

    WHY: When you photograph notes at an angle, the text is rotated.
    OCR accuracy drops significantly with skewed text. This function
    detects the dominant angle and rotates the image to straighten it.

    METHOD: Uses cv2.minAreaRect on detected contours to find the
    dominant text angle, then applies an affine rotation.
    """
    # Threshold to find text regions
    _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Find all contours (text blobs)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        logger.debug("No contours found — skipping deskew")
        return image

    # Collect all angles from minimum area rectangles
    angles = []
    for contour in contours:
        if cv2.contourArea(contour) > 100:  # Ignore tiny contours
            rect = cv2.minAreaRect(contour)
            angle = rect[-1]

            # Normalize angle to [-45, 45] range
            if angle < -45:
                angle += 90
            elif angle > 45:
                angle -= 90

            angles.append(angle)

    if not angles:
        logger.debug("No significant contours — skipping deskew")
        return image

    # Use the median angle (robust to outliers)
    median_angle = float(np.median(angles))

    # Only correct if skew is significant (> 0.5 degrees)
    if abs(median_angle) < 0.5:
        logger.debug(f"Skew angle {median_angle:.2f}° is negligible — skipping")
        return image

    logger.info(f"Correcting skew: {median_angle:.2f}°")

    # Rotate the image to correct the skew
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    corrected = cv2.warpAffine(
        image, rotation_matrix, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )

    return corrected


def binarize(image: np.ndarray, method: str = "adaptive") -> np.ndarray:
    """
    Convert grayscale image to pure black and white.

    WHY: OCR expects clean black text on white background. Binarization
    eliminates gray areas, shadows, and uneven lighting.

    Args:
        image: Grayscale image
        method: "adaptive" (better for uneven lighting) or "otsu" (faster)
    """
    if method == "adaptive":
        # Adaptive thresholding handles uneven lighting (e.g., shadows from phone camera)
        binary = cv2.adaptiveThreshold(
            image,
            255,                             # Max value (white)
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,  # Use Gaussian-weighted local mean
            cv2.THRESH_BINARY,               # Binary output
            11,                              # Block size (local neighborhood)
            2                                # Constant subtracted from mean
        )
    elif method == "otsu":
        # Otsu's method automatically finds optimal global threshold
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        raise ValueError(f"Unknown binarization method: {method}. Use 'adaptive' or 'otsu'.")

    logger.debug(f"Binarized using {method} method")
    return binary


def resize_for_ocr(image: np.ndarray, target_dpi: int = 300) -> np.ndarray:
    """
    Resize image to optimal dimensions for OCR.

    WHY: Tesseract works best at ~300 DPI. If the image is too small,
    characters are hard to recognize. If too large, processing is slow.

    We assume most phone photos are ~72-96 DPI and scale up accordingly.
    """
    h, w = image.shape[:2]

    # If image is very small, scale up
    if w < 1000:
        scale = 2.0
        resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        logger.debug(f"Scaled up image by {scale}x for better OCR")
        return resized

    # If image is very large, scale down to save processing time
    if w > 4000:
        scale = 2000 / w
        resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        logger.debug(f"Scaled down image by {scale:.2f}x")
        return resized

    return image


def preprocess_pipeline(image_bytes: bytes) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run the full preprocessing pipeline on an uploaded image.

    This chains all processing steps in the optimal order:
    1. Load from bytes
    2. Resize for OCR
    3. Convert to grayscale
    4. Remove noise
    5. Deskew (straighten)
    6. Binarize (black & white)

    Args:
        image_bytes: Raw image file bytes

    Returns:
        Tuple of (original_image, preprocessed_image)
    """
    logger.info("Starting preprocessing pipeline...")

    # Step 1: Load
    original = load_image_from_bytes(image_bytes)

    # Step 2: Resize
    resized = resize_for_ocr(original)

    # Step 3: Grayscale
    gray = convert_to_grayscale(resized)

    # Step 4: Denoise
    denoised = remove_noise(gray)

    # Step 5: Deskew
    straightened = deskew(denoised)

    # Step 6: Binarize
    binary = binarize(straightened)

    logger.info("Preprocessing pipeline complete ✓")
    return original, binary
