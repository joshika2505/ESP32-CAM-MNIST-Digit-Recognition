"""Evaluate saved CNN (and optionally ViT) models on the MNIST test set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import tensorflow as tf
from tensorflow import keras

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_CNN = PROJECT_ROOT / "models" / "digit_cnn.keras"
DEFAULT_VIT = PROJECT_ROOT / "models" / "digit_vit.keras"


def load_mnist_test():
    """Load and normalise the MNIST test split to float32 [0, 1], shape (N, 28, 28, 1)."""
    (_, _), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_test = np.expand_dims(x_test.astype("float32") / 255.0, axis=-1)
    return x_test, y_test


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 10) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        matrix[int(t), int(p)] += 1
    return matrix


def evaluate_model(model_path: Path, x_test: np.ndarray, y_test: np.ndarray, custom_objects: dict | None = None) -> Dict:
    """Load a saved Keras model and evaluate it on the provided MNIST test set."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = keras.models.load_model(
        str(model_path),
        custom_objects=custom_objects,
        compile=False,
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    conf_matrix = compute_confusion_matrix(y_test, y_pred)

    per_class_accuracy = {}
    for digit in range(10):
        total = int(conf_matrix[digit].sum())
        correct = int(conf_matrix[digit, digit])
        per_class_accuracy[str(digit)] = round(correct / total, 4) if total else 0.0

    return {
        "model_path": str(model_path),
        "input_shape": list(model.input_shape),
        "output_shape": list(model.output_shape),
        "num_parameters": int(model.count_params()),
        "test_samples": int(len(y_test)),
        "test_loss": round(float(test_loss), 6),
        "test_accuracy": round(float(test_acc), 6),
        "per_class_accuracy": per_class_accuracy,
        "confusion_matrix": conf_matrix.tolist(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved MNIST models.")
    parser.add_argument("--cnn", type=Path, default=DEFAULT_CNN, help="Path to digit_cnn.keras.")
    parser.add_argument("--vit", type=Path, default=None, help="Optional path to digit_vit.keras.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save JSON report.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print("Loading MNIST test set...")
    x_test, y_test = load_mnist_test()

    results = {}

    if args.cnn.exists():
        print(f"\nEvaluating CNN: {args.cnn}")
        cnn_result = evaluate_model(args.cnn, x_test, y_test)
        results["cnn"] = cnn_result
        print(f"  Parameters   : {cnn_result['num_parameters']:,}")
        print(f"  Test loss    : {cnn_result['test_loss']:.4f}")
        print(f"  Test accuracy: {cnn_result['test_accuracy'] * 100:.2f}%")
    else:
        print(f"CNN model not found at {args.cnn}; skipping.")

    if args.vit is not None:
        from training.train_vit import PatchEmbedding, TransformerBlock

        custom_objects = {
            "PatchEmbedding": PatchEmbedding,
            "TransformerBlock": TransformerBlock,
        }
        print(f"\nEvaluating ViT: {args.vit}")
        vit_result = evaluate_model(args.vit, x_test, y_test, custom_objects=custom_objects)
        results["vit"] = vit_result
        print(f"  Parameters   : {vit_result['num_parameters']:,}")
        print(f"  Test loss    : {vit_result['test_loss']:.4f}")
        print(f"  Test accuracy: {vit_result['test_accuracy'] * 100:.2f}%")

    if args.json_out and results:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved evaluation report to: {args.json_out}")

    return 0 if results else 1


if __name__ == "__main__":
    raise SystemExit(main())
