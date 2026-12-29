"""MNIST-compatible image preprocessing for live camera frames."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

ROIBounds = Tuple[int, int, int, int]


@dataclass(frozen=True)
class PreprocessResult:
    """Result of preprocessing a single BGR camera frame."""

    model_input: Optional[np.ndarray]
    processed_image: Optional[np.ndarray]
    roi_bounds: ROIBounds
    digit_bbox: Optional[ROIBounds] = None


def get_roi_bounds(
    frame_shape: Tuple[int, ...],
    width_ratio: float = 0.70,
    height_ratio: float = 0.75,
) -> ROIBounds:
    """Return centred ROI coordinates (x1, y1, x2, y2) for a frame shape."""
    height, width = frame_shape[:2]
    roi_width = max(1, int(width * width_ratio))
    roi_height = max(1, int(height * height_ratio))

    x1 = (width - roi_width) // 2
    y1 = (height - roi_height) // 2
    x2 = x1 + roi_width
    y2 = y1 + roi_height
    return x1, y1, x2, y2


def preprocess_digit(
    frame: np.ndarray,
    roi_width_ratio: float = 0.70,
    roi_height_ratio: float = 0.75,
    min_contour_area: float = 30.0,
) -> PreprocessResult:
    """Extract and normalise a handwritten digit from a BGR camera frame.

    Preserves the original project preprocessing pipeline:
      1. Crop central ROI.
      2. Convert to grayscale.
      3. Apply 5x5 Gaussian blur.
      4. Apply inverse Otsu thresholding (white paper -> black, dark ink -> white).
      5. Find external contours and select the largest contour.
      6. Crop digit bounding box.
      7. Resize to fit within 20x20 pixels preserving aspect ratio.
      8. Place centred on a 28x28 black canvas.
      9. Shift to align centre of mass with (13.5, 13.5).
     10. Normalise pixel values to [0.0, 1.0] and reshape to (1, 28, 28, 1).
    """
    if frame is None or frame.size == 0:
        raise ValueError("Input frame must be a non-empty numpy array.")

    roi_bounds = get_roi_bounds(frame.shape, roi_width_ratio, roi_height_ratio)
    x1, y1, x2, y2 = roi_bounds
    roi = frame[y1:y2, x1:x2]

    # Convert to grayscale
    if roi.ndim == 3:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    else:
        gray = roi

    # Reduce camera noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # White paper becomes black background; dark handwriting becomes white foreground.
    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    # Find external contours
    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contours:
        return PreprocessResult(None, None, roi_bounds, None)

    largest_contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest_contour) < min_contour_area:
        return PreprocessResult(None, None, roi_bounds, None)

    # Crop digit
    x, y, w, h = cv2.boundingRect(largest_contour)
    digit_crop = binary[y : y + h, x : x + w]

    # Resize while preserving aspect ratio to fit within 20x20
    scale = 20.0 / max(w, h)
    new_width = max(1, int(w * scale))
    new_height = max(1, int(h * scale))

    resized = cv2.resize(
        digit_crop,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA,
    )

    # Place digit on a 28x28 black canvas
    canvas = np.zeros((28, 28), dtype=np.uint8)
    x_offset = (28 - new_width) // 2
    y_offset = (28 - new_height) // 2
    canvas[y_offset : y_offset + new_height, x_offset : x_offset + new_width] = resized

    # Centre the digit using its centre of mass
    moments = cv2.moments(canvas)
    if moments["m00"] > 0:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]

        shift_x = int(round(13.5 - cx))
        shift_y = int(round(13.5 - cy))

        transform = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        canvas = cv2.warpAffine(canvas, transform, (28, 28), borderValue=0)

    # Normalise between 0 and 1 and reshape for CNN input: (1, 28, 28, 1)
    normalized = canvas.astype(np.float32) / 255.0
    model_input = normalized.reshape(1, 28, 28, 1)

    digit_bbox = (x1 + x, y1 + y, x1 + x + w, y1 + y + h)
    return PreprocessResult(model_input, canvas, roi_bounds, digit_bbox)
