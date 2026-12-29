"""CNN inference wrapper and multi-frame prediction stabiliser."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class Prediction:
    """Single-frame digit prediction output."""

    digit: int
    confidence: float
    probabilities: np.ndarray


class DigitRecognizer:
    """Loads a Keras digit classifier and runs inference on (1, 28, 28, 1) tensors."""

    def __init__(self, model_path: Path | str, model: Optional[object] = None) -> None:
        self.model_path = Path(model_path)
        if model is not None:
            self.model = model
        else:
            self.model = self._load_model(self.model_path)

    @staticmethod
    def _load_model(model_path: Path):
        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at: {model_path}\n"
                "Place digit_cnn.keras in models/ or train it with: python training/train_cnn.py"
            )
        import tensorflow as tf

        return tf.keras.models.load_model(str(model_path), compile=False)

    @property
    def input_shape(self) -> Tuple:
        return tuple(self.model.input_shape)

    @property
    def output_shape(self) -> Tuple:
        return tuple(self.model.output_shape)

    def predict(self, model_input: np.ndarray) -> Prediction:
        """Run inference on a normalised batch tensor of shape (1, 28, 28, 1)."""
        if model_input.shape != (1, 28, 28, 1):
            raise ValueError(
                f"Expected model_input shape (1, 28, 28, 1), got {model_input.shape}."
            )
        raw_output = self.model.predict(model_input, verbose=0)
        probabilities = np.asarray(raw_output[0], dtype=np.float32)
        if probabilities.shape != (10,):
            raise ValueError(f"Expected 10 class probabilities, got shape {probabilities.shape}.")

        digit = int(np.argmax(probabilities))
        confidence = float(np.max(probabilities))
        return Prediction(digit=digit, confidence=confidence, probabilities=probabilities)


class PredictionStabilizer:
    """Rolling majority-vote filter to prevent noisy predictions on the OLED.

    Default logic matches the original project:
      - Confidence must be at least 0.60.
      - At least 4 of the last 5 predictions must agree.
      - Only emits a digit when it changes from the last sent digit.
    """

    def __init__(
        self,
        window_size: int = 5,
        required_matches: int = 4,
        confidence_threshold: float = 0.60,
    ) -> None:
        if required_matches < 1 or required_matches > window_size:
            raise ValueError("required_matches must be between 1 and window_size.")
        self.window_size = window_size
        self.required_matches = required_matches
        self.confidence_threshold = confidence_threshold
        self.history: Deque[int] = deque(maxlen=window_size)
        self.last_sent_digit: Optional[int] = None
        self.current_stable_digit: Optional[int] = None

    def clear(self) -> None:
        """Reset recent prediction history."""
        self.history.clear()
        self.current_stable_digit = None

    def update(self, digit: Optional[int], confidence: float = 0.0) -> Optional[int]:
        """Update rolling history and return a digit only when a new stable value is reached."""
        if digit is None or confidence < self.confidence_threshold:
            self.clear()
            return None

        self.history.append(int(digit))

        if len(self.history) < self.window_size:
            return None

        stable_digit, count = Counter(self.history).most_common(1)[0]
        if count < self.required_matches:
            return None

        self.current_stable_digit = stable_digit
        if stable_digit != self.last_sent_digit:
            self.last_sent_digit = stable_digit
            return stable_digit

        return None
