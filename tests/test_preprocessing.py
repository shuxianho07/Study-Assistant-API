"""
Tests for the OpenCV preprocessing pipeline.
"""

import cv2
import numpy as np
import pytest

from app.cv.preprocessing import (
    load_image_from_bytes,
    convert_to_grayscale,
    remove_noise,
    deskew,
    binarize,
    resize_for_ocr,
    preprocess_pipeline,
)


def _create_test_image(width=800, height=600, channels=3) -> bytes:
    """Create a simple test image with some text-like shapes."""
    if channels == 3:
        img = np.ones((height, width, channels), dtype=np.uint8) * 255
        # Draw some black rectangles to simulate text
        cv2.rectangle(img, (50, 50), (300, 80), (0, 0, 0), -1)
        cv2.rectangle(img, (50, 100), (400, 130), (0, 0, 0), -1)
        cv2.rectangle(img, (50, 150), (350, 180), (0, 0, 0), -1)
    else:
        img = np.ones((height, width), dtype=np.uint8) * 255
        cv2.rectangle(img, (50, 50), (300, 80), 0, -1)

    # Encode to bytes
    _, buffer = cv2.imencode('.png', img)
    return buffer.tobytes()


class TestLoadImage:
    def test_loads_valid_image(self):
        img_bytes = _create_test_image()
        result = load_image_from_bytes(img_bytes)
        assert result is not None
        assert isinstance(result, np.ndarray)
        assert len(result.shape) == 3  # Color image has 3 dimensions

    def test_raises_on_invalid_bytes(self):
        with pytest.raises(ValueError, match="Could not decode"):
            load_image_from_bytes(b"not an image")


class TestGrayscale:
    def test_converts_color_to_gray(self):
        img_bytes = _create_test_image()
        color_img = load_image_from_bytes(img_bytes)
        gray = convert_to_grayscale(color_img)
        assert len(gray.shape) == 2  # Grayscale has 2 dimensions

    def test_handles_already_grayscale(self):
        gray_img = np.ones((100, 100), dtype=np.uint8) * 128
        result = convert_to_grayscale(gray_img)
        assert np.array_equal(result, gray_img)


class TestDenoising:
    def test_removes_noise(self):
        img_bytes = _create_test_image()
        color_img = load_image_from_bytes(img_bytes)
        gray = convert_to_grayscale(color_img)
        denoised = remove_noise(gray)
        assert denoised.shape == gray.shape


class TestDeskew:
    def test_handles_straight_image(self):
        """Straight image should not be modified significantly."""
        img_bytes = _create_test_image()
        color_img = load_image_from_bytes(img_bytes)
        gray = convert_to_grayscale(color_img)
        result = deskew(gray)
        assert result.shape == gray.shape


class TestBinarize:
    def test_adaptive_binarization(self):
        img_bytes = _create_test_image()
        color_img = load_image_from_bytes(img_bytes)
        gray = convert_to_grayscale(color_img)
        binary = binarize(gray, method="adaptive")
        # Binary image should only have 0 and 255 values
        unique_values = np.unique(binary)
        assert all(v in [0, 255] for v in unique_values)

    def test_otsu_binarization(self):
        img_bytes = _create_test_image()
        color_img = load_image_from_bytes(img_bytes)
        gray = convert_to_grayscale(color_img)
        binary = binarize(gray, method="otsu")
        unique_values = np.unique(binary)
        assert all(v in [0, 255] for v in unique_values)

    def test_invalid_method_raises(self):
        gray = np.ones((100, 100), dtype=np.uint8) * 128
        with pytest.raises(ValueError, match="Unknown binarization"):
            binarize(gray, method="invalid")


class TestResize:
    def test_scales_up_small_image(self):
        small_img = np.ones((200, 500), dtype=np.uint8)
        resized = resize_for_ocr(small_img)
        assert resized.shape[1] > small_img.shape[1]

    def test_scales_down_large_image(self):
        large_img = np.ones((3000, 5000), dtype=np.uint8)
        resized = resize_for_ocr(large_img)
        assert resized.shape[1] < large_img.shape[1]


class TestPipeline:
    def test_full_pipeline(self):
        img_bytes = _create_test_image()
        original, preprocessed = preprocess_pipeline(img_bytes)
        assert original is not None
        assert preprocessed is not None
        assert len(preprocessed.shape) == 2  # Should be grayscale/binary
