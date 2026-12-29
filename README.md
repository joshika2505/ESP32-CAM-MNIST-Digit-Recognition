# ESP32-CAM Based Handwritten Digit Recognition (CNN & MNIST)

A real-time handwritten digit recognition system using an **AI Thinker ESP32-CAM** to capture live video, a **Windows PC running Python and TensorFlow** for CNN inference, and a **128×64 SSD1306 OLED display** to show the recognised digit.

> **Note:** CNN inference runs on the **computer**, not on the ESP32-CAM. The ESP32-CAM handles video streaming over Wi-Fi and displays the stabilised prediction received over HTTP.

---

## 1. Project Overview

This project combines embedded hardware with deep learning to recognise single handwritten digits (0–9) in real time. The ESP32-CAM streams MJPEG video over Wi-Fi to a computer, where OpenCV prepares each frame to match the MNIST format and a trained CNN predicts the digit. Stable predictions are sent back to the ESP32-CAM and displayed on an attached OLED screen.

---

## 2. Key Features

- Real-time MJPEG video streaming from the AI Thinker ESP32-CAM (port `81`, `/stream`).
- Separate control HTTP server (port `80`, `/predict`, `/capture`, `/health`) so streaming does not block OLED updates.
- MNIST-compatible OpenCV preprocessing pipeline.
- CNN-based handwritten digit classification (`models/digit_cnn.keras`).
- Prediction stabilisation using a **4-out-of-5** rolling vote with a `0.60` confidence threshold.
- Automatic MJPEG stream reconnection with exponential backoff.
- Modular Python codebase with `.env` and CLI configuration.
- Experimental Vision Transformer model (`models/digit_vit.keras`) included for comparison.

---

## 3. System Architecture

```mermaid
flowchart LR
    A["Handwritten Digit"] --> B["ESP32-CAM\n(OV2640)"]
    B -->|"Wi-Fi MJPEG Stream\nGET :81/stream"| C["Windows PC"]
    C --> D["OpenCV Preprocessing\n(28×28×1)"]
    D --> E["CNN Model\n(digit_cnn.keras)"]
    E --> F["Prediction Stabilisation\n(4 of 5, conf >= 0.60)"]
    F -->|"HTTP POST\n:80/predict"| G["ESP32-CAM\nControl Server"]
    G -->|"I2C (0x3C)"| H["SSD1306 OLED\n128×64"]
```

Using two separate `esp_http_server` instances prevents the continuous `/stream` loop from blocking `/predict` and `/capture` requests. See [docs/system_architecture.md](docs/system_architecture.md) for details.

---

## 4. Hardware Requirements

| Component | Purpose |
|---|---|
| AI Thinker ESP32-CAM | Image capture and video streaming |
| OV2640 camera | Image acquisition |
| SSD1306 OLED 128×64 | Prediction display |
| USB-to-TTL programmer | Firmware uploading |
| 5V power supply | ESP32-CAM power |
| Jumper wires | Connections |

---

## 5. Hardware Connections

| OLED | ESP32-CAM |
|---|---|
| VCC | 3.3V |
| GND | GND |
| SDA | GPIO 15 |
| SCL | GPIO 14 |

The OLED uses I2C address `0x3C` on bus `0` (`I2Cbus`). Full wiring and upload steps are available in [docs/hardware_setup.md](docs/hardware_setup.md).

---

## 6. Software Requirements

**Computer (Python):**
- Python 3.10+
- TensorFlow (`>=2.16.0`)
- OpenCV (`opencv-python>=4.9.0`)
- NumPy (`>=1.26.0`)
- Requests (`>=2.31.0`)
- python-dotenv (`>=1.0.0`)

**Firmware (Arduino IDE):**
- Arduino IDE 2.x with the **esp32** board package (Espressif Systems)
- Adafruit GFX Library
- Adafruit SSD1306 Library

---

## 7. Machine Learning Model

- **Dataset:** MNIST handwritten digits (0–9).
- **Input dimensions:** `28×28×1` (`float32`, normalised to `[0.0, 1.0]`).
- **Primary CNN (`models/digit_cnn.keras`):** `Conv2D(32, 3×3, ReLU)` → `MaxPooling2D(2×2)` → `Conv2D(64, 3×3, ReLU)` → `MaxPooling2D(2×2)` → `Flatten` → `Dense(64, ReLU)` → `Dropout(0.3)` → `Dense(10, Softmax)`.
- **Training:** `training/train_cnn.py` trains the matching architecture using Adam and sparse categorical cross-entropy with a validation split.
- **Experimental ViT (`models/digit_vit.keras`):** Compact Vision Transformer (`PatchEmbedding(7, 64)` → `TransformerBlock(64, 4 heads)` → `GlobalAveragePooling1D` → `Dense(64, ReLU)` → `Dense(10, Softmax)`). Its training script in `training/train_vit.py` is reconstructed from the saved model config and marked experimental.

No accuracy figures are hard-coded here; run `training/evaluate.py` to measure performance on the MNIST test set.

---

## 8. Repository Structure

```text
ESP32-CAM-MNIST-Digit-Recognition/
├── README.md
├── LICENSE
├── .gitignore
├── .env.example
├── requirements.txt
├── archive/
│   └── original_working_code/
│       ├── Collect_Images_for_EdgeImpulse.ino
│       └── recognize_digit.py
├── docs/
│   ├── project_overview.md
│   ├── system_architecture.md
│   ├── hardware_setup.md
│   ├── software_setup.md
│   ├── troubleshooting.md
│   └── final_code_inventory.md
├── firmware/
│   └── esp32_cam/
│       └── esp32_cam.ino
├── models/
│   ├── README.md
│   ├── digit_cnn.keras
│   └── digit_vit.keras
├── outputs/
│   └── README.md
├── reports/
│   └── project_report.docx
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── camera_stream.py
│   ├── preprocessing.py
│   ├── inference.py
│   ├── esp32_client.py
│   └── main.py
├── tests/
│   ├── test_camera_stream.py
│   ├── test_esp32_client.py
│   ├── test_inference.py
│   └── test_preprocessing.py
└── training/
    ├── train_cnn.py
    ├── train_vit.py
    └── evaluate.py
```

---

## 9. Installation and Setup

### A. ESP32-CAM Firmware Setup

1. Open [firmware/esp32_cam/esp32_cam.ino](firmware/esp32_cam/esp32_cam.ino) in **Arduino IDE**.
2. Install **Adafruit GFX Library** and **Adafruit SSD1306** via Library Manager.
3. Replace the Wi-Fi placeholders with your local 2.4 GHz network credentials (do not commit real credentials):
   ```cpp
   const char* ssid = "YOUR_WIFI_SSID";
   const char* password = "YOUR_WIFI_PASSWORD";
   ```
4. Select **Tools → Board → ESP32 Arduino → AI Thinker ESP32-CAM**.
5. Upload the sketch to the board.
6. Open **Serial Monitor** at **115200 baud** and note the printed IP address (also shown on the OLED).

### B. Python Environment Setup

Run in **Windows Command Prompt**:

```cmd
git clone https://github.com/joshika2505/ESP32-CAM-MNIST-Digit-Recognition.git
cd ESP32-CAM-MNIST-Digit-Recognition

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
copy .env.example .env
```

Open `.env` and set `ESP32_IP` to the IP address shown on the Serial Monitor or OLED.

---

## 10. Running the Project

```cmd
python src/main.py
```

You can also override the IP address directly:

```cmd
python src/main.py --ip 192.168.1.100
```

Hold a single dark handwritten digit on white paper inside the green ROI box. Press **`Q`** in the OpenCV window (or `Ctrl+C` in the terminal) to stop cleanly.

---

## 11. Image Processing and Recognition

1. Capture the latest BGR frame from the MJPEG stream.
2. Extract the centred region of interest (70% width × 75% height).
3. Convert to grayscale.
4. Apply a `5×5` Gaussian blur.
5. Perform inverse Otsu thresholding (`THRESH_BINARY_INV + THRESH_OTSU`).
6. Extract the largest external contour (minimum area `30`).
7. Resize while preserving aspect ratio to fit within `20×20` pixels.
8. Place the digit centred on a `28×28` black canvas.
9. Centre using centre-of-mass alignment (`cv2.moments`).
10. Normalise pixel values to `[0.0, 1.0]` and reshape to `(1, 28, 28, 1)`.
11. Run CNN inference to obtain the predicted digit and confidence.
12. Stabilise using a 4-out-of-5 rolling vote (`confidence >= 0.60`), sending only when the stable digit changes.

---

## 12. ESP32-CAM API Endpoints

| Port | Method | Endpoint | Purpose |
|---|---|---|---|
| 81 | GET | `/stream` | Live MJPEG stream |
| 80 | POST | `/predict` | Send recognised digit to OLED |
| 80 | GET | `/capture` | Capture a single frame |
| 80 | GET | `/health` | Device health information |

---

## 13. Training and Evaluation

```cmd
python training/train_cnn.py --epochs 10 --output models/digit_cnn.keras
python training/train_vit.py --epochs 10 --output models/digit_vit.keras
python training/evaluate.py --cnn models/digit_cnn.keras --json-out outputs/evaluation.json
```

Optional ViT evaluation:

```cmd
python training/evaluate.py --cnn models/digit_cnn.keras --vit models/digit_vit.keras --json-out outputs/evaluation.json
```

Performance metrics must be obtained by running `training/evaluate.py` on the MNIST test set.

---

## 14. Testing

```cmd
python -m unittest discover -s tests -v
```

Unit tests cover preprocessing, inference (including loading `models/digit_cnn.keras`), prediction stabilisation, MJPEG frame extraction, and mocked HTTP communication. Last executed run passed 20/20 unit tests; hardware end-to-end streaming and Arduino compilation still require physical device verification.

---

## 15. Results and Screenshots

No screenshots are committed yet. Once captured, add genuine images under `docs/images/` for:

- Hardware setup photograph
- ESP32-CAM live feed
- Python CNN prediction window (with `MNIST Preprocessed Image`)
- OLED displaying the recognised digit

---

## 16. Limitations

- CNN inference requires a connected computer running Python.
- Both devices must share a 2.4 GHz Wi-Fi network.
- Recognition accuracy depends on lighting, contrast, focus, and digit placement inside the ROI.

---

## 17. Future Improvements

- Explore lightweight on-device inference (e.g., TensorFlow Lite Micro).
- Improve digit segmentation under uneven lighting and shadows.
- Support multi-digit or symbol/gesture recognition.
- Add automated firmware compilation checks in CI.

---

## 18. Documentation

- [Project Overview](docs/project_overview.md)
- [System Architecture](docs/system_architecture.md)
- [Hardware Setup](docs/hardware_setup.md)
- [Software Setup](docs/software_setup.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Final Code Inventory](docs/final_code_inventory.md)

---

## 19. License and Acknowledgements

Released under the [MIT License](LICENSE).

Acknowledgements: MNIST dataset, TensorFlow/Keras, OpenCV, Espressif `esp32-camera`, and the Adafruit GFX / SSD1306 libraries.
