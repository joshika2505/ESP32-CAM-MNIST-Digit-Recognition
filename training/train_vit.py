"""Experimental Vision Transformer (ViT) training script for MNIST.

STATUS: Experimental / reconstructed.
The original ViT training script was not found on disk during the repository
audit. The custom layers (`PatchEmbedding` and `TransformerBlock`) and overall
architecture below were reconstructed from the inspected `config.json` and
`model.weights.h5` inside the saved `models/digit_vit.keras` file:
  - Input: (28, 28, 1)
  - PatchEmbedding(patch_size=7, embed_dim=64) -> 16 patches x 64
  - TransformerBlock(embed_dim=64, num_heads=4, mlp=[128, 64])
  - GlobalAveragePooling1D()
  - Dense(64, activation="relu")
  - Dense(10, activation="softmax")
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
DEFAULT_OUTPUT = PROJECT_ROOT / "models" / "digit_vit.keras"


@keras.utils.register_keras_serializable(package="Custom", name="PatchEmbedding")
class PatchEmbedding(layers.Layer):
    """Splits a 28x28 image into 7x7 patches and adds learnable positional embeddings."""

    def __init__(self, patch_size: int = 7, embed_dim: int = 64, **kwargs) -> None:
        super().__init__(**kwargs)
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.projection = layers.Conv2D(
            filters=embed_dim,
            kernel_size=patch_size,
            strides=patch_size,
            padding="valid",
            name="projection",
        )
        self.position_embedding: layers.Embedding | None = None

    def build(self, input_shape) -> None:
        height, width = input_shape[1], input_shape[2]
        num_patches = (height // self.patch_size) * (width // self.patch_size)
        self.position_embedding = layers.Embedding(
            input_dim=num_patches,
            output_dim=self.embed_dim,
            name="position_embedding",
        )
        super().build(input_shape)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        patches = self.projection(inputs)
        batch_size = tf.shape(patches)[0]
        patches = tf.reshape(patches, [batch_size, -1, self.embed_dim])
        num_patches = tf.shape(patches)[1]
        positions = tf.range(start=0, limit=num_patches, delta=1)
        assert self.position_embedding is not None
        return patches + self.position_embedding(positions)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({"patch_size": self.patch_size, "embed_dim": self.embed_dim})
        return config


@keras.utils.register_keras_serializable(package="Custom", name="TransformerBlock")
class TransformerBlock(layers.Layer):
    """Single Transformer encoder block with multi-head self-attention and MLP."""

    def __init__(self, embed_dim: int = 64, num_heads: int = 4, **kwargs) -> None:
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
            name="attention",
        )
        self.mlp = keras.Sequential(
            [
                layers.Dense(embed_dim * 2, activation="relu"),
                layers.Dense(embed_dim),
            ],
            name="mlp",
        )
        self.norm1 = layers.LayerNormalization(epsilon=1e-6, name="norm1")
        self.norm2 = layers.LayerNormalization(epsilon=1e-6, name="norm2")

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        attn_output = self.attention(inputs, inputs)
        out1 = self.norm1(inputs + attn_output)
        mlp_output = self.mlp(out1)
        return self.norm2(out1 + mlp_output)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({"embed_dim": self.embed_dim, "num_heads": self.num_heads})
        return config


def load_mnist() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load and normalise MNIST to float32 [0, 1] with shape (N, 28, 28, 1)."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train = np.expand_dims(x_train.astype("float32") / 255.0, axis=-1)
    x_test = np.expand_dims(x_test.astype("float32") / 255.0, axis=-1)
    return x_train, y_train, x_test, y_test


def build_vit(
    input_shape: Tuple[int, int, int] = (28, 28, 1),
    patch_size: int = 7,
    embed_dim: int = 64,
    num_heads: int = 4,
    num_classes: int = 10,
) -> keras.Model:
    """Build the experimental ViT model matching `models/digit_vit.keras`."""
    inputs = layers.Input(shape=input_shape)
    x = PatchEmbedding(patch_size=patch_size, embed_dim=embed_dim)(inputs)
    x = TransformerBlock(embed_dim=embed_dim, num_heads=num_heads)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="mnist_vit_experimental")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train experimental MNIST ViT model.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size.")
    parser.add_argument("--validation-split", type=float, default=0.1, help="Validation split.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output .keras path.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tf.keras.utils.set_random_seed(args.seed)

    print("Loading MNIST dataset...")
    x_train, y_train, x_test, y_test = load_mnist()

    model = build_vit()
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    print("\nTraining experimental ViT model...")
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
    print(f"\nSaved experimental ViT model to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
