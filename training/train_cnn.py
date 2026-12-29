"""Train the MNIST CNN digit classifier and save it as `models/digit_cnn.keras`.

NOTE: The original training notebook/script was not found on disk when this
repository was audited. This script reconstructs the exact architecture
verified inside the saved `models/digit_cnn.keras` file:
  Input (28, 28, 1) -> Conv2D(32, 3x3, relu) -> MaxPool2D(2x2)
  -> Conv2D(64, 3x3, relu) -> MaxPool2D(2x2)
  -> Flatten -> Dense(64, relu) -> Dropout(0.3) -> Dense(10, softmax)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "models" / "digit_cnn.keras"


def load_mnist() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load and normalise the MNIST dataset to float32 [0, 1] with shape (N, 28, 28, 1)."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    return x_train, y_train, x_test, y_test


def build_cnn(input_shape: Tuple[int, int, int] = (28, 28, 1), num_classes: int = 10) -> keras.Model:
    """Build the CNN architecture matching `models/digit_cnn.keras`."""
    model = keras.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="mnist_cnn",
    )
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MNIST CNN model.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size.")
    parser.add_argument(
        "--validation-split",
        type=float,
        default=0.1,
        help="Fraction of training data reserved for validation.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output .keras path.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tf.keras.utils.set_random_seed(args.seed)

    print("Loading MNIST dataset...")
    x_train, y_train, x_test, y_test = load_mnist()
    print(f"Training set: {x_train.shape}, labels: {y_train.shape}")
    print(f"Test set    : {x_test.shape}, labels: {y_test.shape}")
    unique, counts = np.unique(y_train, return_counts=True)
    print("Class distribution (train):", dict(zip(unique.tolist(), counts.tolist())))

    model = build_cnn()
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    print("\nTraining CNN model...")
    model.fit(
        x_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=args.validation_split,
        verbose=1,
    )

    print("\nEvaluating on MNIST test set...")
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test loss    : {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f} ({test_acc * 100:.2f}%)")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(args.output))
    print(f"\nSaved trained CNN model to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
