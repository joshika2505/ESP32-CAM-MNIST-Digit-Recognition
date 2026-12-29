# System Architecture

## Component Breakdown

### 1. ESP32-CAM Firmware (`firmware/esp32_cam/esp32_cam.ino`)

- **Camera:** AI Thinker OV2640 pinout, `PIXFORMAT_JPEG`, `FRAMESIZE_QVGA` (320×240), `jpeg_quality = 12`.
- **PSRAM handling:** Uses 2 frame buffers in PSRAM with `CAMERA_GRAB_LATEST` when PSRAM is detected, falling back to 1 DRAM buffer with `CAMERA_GRAB_WHEN_EMPTY`.
- **Control server (port 80):** Handles `POST /predict`, `GET /capture`, and `GET /health`.
- **Stream server (port 81):** Handles `GET /stream` using `multipart/x-mixed-replace;boundary=frame`.
- **OLED output:** `Adafruit_SSD1306` on I2C bus 0 (`SDA = GPIO 15`, `SCL = GPIO 14`, address `0x3C`, `128×64`).

### Why Two HTTP Servers?

In ESP-IDF's `esp_http_server`, each server instance processes requests on a single task. The `/stream` handler runs an infinite loop sending MJPEG chunks. When `/stream` and `/predict` shared **port 80**, any incoming `POST /predict` or `GET /capture` request was starved until the stream disconnected, causing:

- `ConnectionResetError: [WinError 10054]`
- HTTP read/connect timeouts
- Failed `/capture` requests

Running `/stream` on **port 81** and `/predict`, `/capture`, `/health` on **port 80** gives each role its own FreeRTOS task and socket pool.

### 2. Python Live Recognition (`src/`)

| Module | Responsibility |
|---|---|
| `src/config.py` | Environment (`.env`) and default configuration dataclass |
| `src/camera_stream.py` | Persistent MJPEG reader, JPEG SOI/EOI extraction, exponential backoff reconnection |
| `src/preprocessing.py` | ROI crop, grayscale, Gaussian blur, Otsu threshold, contour crop, 20×20 resize, 28×28 canvas, CoM alignment, `[0, 1]` normalisation |
| `src/inference.py` | Keras model wrapper (`DigitRecognizer`) and 4-of-5 `PredictionStabilizer` |
| `src/esp32_client.py` | Session-backed HTTP POST to `/predict` and optional `/capture` fallback |
| `src/main.py` | CLI entry point, live OpenCV display windows, clean shutdown |

### 3. Preprocessing Pipeline

1. Crop central ROI (`70%` width × `75%` height).
2. Convert BGR to grayscale.
3. Apply `5×5` Gaussian blur to suppress camera noise.
4. Apply inverse Otsu thresholding (`THRESH_BINARY_INV + THRESH_OTSU`) so dark ink on white paper becomes a white digit on a black background (matching MNIST).
5. Find external contours and pick the largest with area `>= 30`.
6. Crop bounding rectangle of the digit.
7. Scale proportionally so the longer side is `20` pixels (`cv2.INTER_AREA`).
8. Centre on a `28×28` black canvas.
9. Shift by centre of mass (`cv2.moments`) to `(13.5, 13.5)`.
10. Convert to `float32`, divide by `255.0`, reshape to `(1, 28, 28, 1)`.
