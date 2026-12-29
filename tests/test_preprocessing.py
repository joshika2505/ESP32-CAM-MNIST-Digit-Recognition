"""Unit tests for MNIST-style image preprocessing."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from src.preprocessing import get_roi_bounds, preprocess_digit


class TestPreprocessing(unittest.TestCase):
    def test_get_roi_bounds_centered(self) -> None:
        x1, y1, x2, y2 = get_roi_bounds((240, 320, 3), width_ratio=0.70, height_ratio=0.75)
        self.assertEqual((x1, y1, x2, y2), (48, 30, 272, 210))

    def test_blank_white_frame_returns_none(self) -> None:
        frame = np.full((240, 320, 3), 255, dtype=np.uint8)
        result = preprocess_digit(frame)
        self.assertIsNone(result.model_input)
        self.assertIsNone(result.processed_image)
        self.assertIsNone(result.digit_bbox)

    def test_synthetic_digit_shape_and_normalization(self) -> None:
        frame = np.full((240, 320, 3), 255, dtype=np.uint8)
        cv2.putText(frame, "7", (125, 165), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 0, 0), 10)

        result = preprocess_digit(frame)
        self.assertIsNotNone(result.model_input)
        self.assertIsNotNone(result.processed_image)
        self.assertIsNotNone(result.digit_bbox)

        assert result.model_input is not None
        assert result.processed_image is not None
        self.assertEqual(result.model_input.shape, (1, 28, 28, 1))
        self.assertEqual(result.model_input.dtype, np.float32)
        self.assertEqual(result.processed_image.shape, (28, 28))
        self.assertGreaterEqual(float(result.model_input.min()), 0.0)
        self.assertLessEqual(float(result.model_input.max()), 1.0)
        self.assertGreater(float(result.model_input.sum()), 0.0)

    def test_invalid_empty_frame_raises(self) -> None:
        with self.assertRaises(ValueError):
            preprocess_digit(np.array([], dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
