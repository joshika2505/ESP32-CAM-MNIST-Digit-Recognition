"""Unit tests for DigitRecognizer and PredictionStabilizer."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from src.inference import DigitRecognizer, PredictionStabilizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CNN_MODEL_PATH = PROJECT_ROOT / "models" / "digit_cnn.keras"


class TestPredictionStabilizer(unittest.TestCase):
    def test_four_of_five_emits_once_and_suppresses_duplicates(self) -> None:
        stab = PredictionStabilizer(window_size=5, required_matches=4, confidence_threshold=0.60)
        self.assertIsNone(stab.update(3, 0.90))
        self.assertIsNone(stab.update(3, 0.85))
        self.assertIsNone(stab.update(8, 0.70))
        self.assertIsNone(stab.update(3, 0.92))
        self.assertEqual(stab.update(3, 0.88), 3)
        # Same digit should not be resent
        self.assertIsNone(stab.update(3, 0.95))

    def test_low_confidence_clears_history(self) -> None:
        stab = PredictionStabilizer(window_size=5, required_matches=4, confidence_threshold=0.60)
        for _ in range(4):
            self.assertIsNone(stab.update(5, 0.90))
        self.assertIsNone(stab.update(5, 0.40))
        self.assertEqual(len(stab.history), 0)

    def test_invalid_arguments_raise(self) -> None:
        with self.assertRaises(ValueError):
            PredictionStabilizer(window_size=5, required_matches=6)


class TestDigitRecognizer(unittest.TestCase):
    def test_predict_with_mock_model(self) -> None:
        probs = np.zeros((1, 10), dtype=np.float32)
        probs[0, 4] = 0.87
        probs[0, 9] = 0.13
        fake_model = MagicMock()
        fake_model.input_shape = (None, 28, 28, 1)
        fake_model.output_shape = (None, 10)
        fake_model.predict.return_value = probs

        rec = DigitRecognizer(model_path="unused.keras", model=fake_model)
        pred = rec.predict(np.zeros((1, 28, 28, 1), dtype=np.float32))
        self.assertEqual(pred.digit, 4)
        self.assertAlmostEqual(pred.confidence, 0.87, places=5)

    def test_bad_input_shape_raises(self) -> None:
        fake_model = MagicMock()
        rec = DigitRecognizer(model_path="unused.keras", model=fake_model)
        with self.assertRaises(ValueError):
            rec.predict(np.zeros((28, 28), dtype=np.float32))

    @unittest.skipUnless(CNN_MODEL_PATH.exists(), "models/digit_cnn.keras not present")
    def test_real_cnn_model_loads_and_predicts(self) -> None:
        rec = DigitRecognizer(CNN_MODEL_PATH)
        self.assertEqual(rec.input_shape, (None, 28, 28, 1))
        self.assertEqual(rec.output_shape, (None, 10))
        sample = np.zeros((1, 28, 28, 1), dtype=np.float32)
        pred = rec.predict(sample)
        self.assertIn(pred.digit, range(10))
        self.assertAlmostEqual(float(pred.probabilities.sum()), 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
