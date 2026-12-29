# Trained Models

This directory stores the trained Keras model files used by the project.

| File | Architecture | Input Shape | Output Shape | Size | Status |
|---|---|---|---|---|---|
| `digit_cnn.keras` | 2-block CNN (`Conv2D(32)` -> `MaxPool` -> `Conv2D(64)` -> `MaxPool` -> `Flatten` -> `Dense(64)` -> `Dropout(0.3)` -> `Dense(10)`) | `(None, 28, 28, 1)` | `(None, 10)` | ~1.43 MB | Primary model used for live recognition |
| `digit_vit.keras` | Experimental Vision Transformer (`PatchEmbedding(7, 64)` -> `TransformerBlock(64, 4 heads)` -> `GAP1D` -> `Dense(64)` -> `Dense(10)`) | `(None, 28, 28, 1)` | `(None, 10)` | ~0.56 MB | Experimental comparison model |

Both files are well below GitHub's 100 MB file size limit.

## Re-training

```cmd
python training/train_cnn.py --epochs 10 --output models/digit_cnn.keras
python training/train_vit.py --epochs 10 --output models/digit_vit.keras
```

## Evaluation

```cmd
python training/evaluate.py --cnn models/digit_cnn.keras --json-out outputs/evaluation.json
```
