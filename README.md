# ESP32-CAM Based Handwritten Digit Recognition (CNN & MNIST)

A real-time handwritten digit recognition system combining an **AI Thinker ESP32-CAM**, a **128×64 I2C OLED display (SSD1306)**, and a **Python/TensorFlow CNN inference pipeline** running on a Windows PC.

> **Important:** CNN inference runs on the **computer**, not on the ESP32-CAM. The ESP32-CAM streams live MJPEG video over Wi-Fi and displays the stabilized predicted digit sent back from the PC on its OLED screen.

---

## Features

- **Dual-server ESP32-CAM firmware** preventing `/stream` from blocking `/predict` requests:
  - **Stream server (port 81):** `GET /stream` for continuous MJPEG video.
  - **Control server (port 80):** `POST /predict`, `GET /capture`, and `GET /health`.
- **Persistent MJPEG stream reader** with JPEG SOI/EOI extraction and automatic reconnection.
- **MNIST-compatible OpenCV preprocessing:** ROI crop, grayscale conversion, Gaussian blur, inverse Otsu thresholding, largest-contour extraction, aspect-ratio-preserving 20×20 resize, 28×28 canvas placement, centre-of-mass alignment, and `[0, 1]` normalisation.
- **Majority-vote prediction stabilisation:** requires at least **4 matching predictions out of the last 5 frames** with confidence `>= 0.60`, and avoids sending duplicate digits to the OLED.
- **Clean modular Python codebase** with CLI flags and `.env` configuration.
- **Included trained models:** `models/digit_cnn.keras` (primary) and `models/digit_vit.keras` (experimental comparison).
- **Automated unit test suite** covering preprocessing, inference, MJPEG extraction, and HTTP communication.

---

## System Architecture

```mermaid
flowchart LR
    A["Handwritten Digit\n(White Paper, Dark Ink)"] --> B["AI Thinker ESP32-CAM\n(OV2640 Camera)"]
    B -->|"MJPEG Video\nGET :81/stream"| C["Python Live App\n(OpenCV + Requests)"]
    C --> D["Preprocessing\nROI → Blur → Otsu → 28×28"]
    D --> E["CNN Inference\n(digit_cnn.keras)"]
    E --> F["Prediction Stabiliser\n(4 of 5, conf >= 0.60)"]
    F -->|"HTTP POST :80/predict\n(Digit 0-9)"| G["ESP32-CAM\nControl Server"]
    G -->|"I2C (SDA 15, SCL 14, 0x3C)"| H["SSD1306 OLED\n128×64 Display"]
```

For deeper details see [docs/system_architecture.md](docs/system_architecture.md).

---

## Hardware Requirements

- **AI Thinker ESP32-CAM** (with OV2640 camera module)
- **0.96" SSD1306 I2C OLED display** (128×64, address `0x3C`)
- **USB-to-TTL programmer (FTDI / ESP32-CAM-MB)** for flashing firmware
- **Stable 5V power supply** (brownouts are common on weak USB ports)
- Jumper wires and a 2.4 GHz Wi-Fi network (or phone hotspot)

### Hardware Connections (OLED → ESP32-CAM)

| OLED Pin | ESP32-CAM Pin | Notes |
|---|---|---|
| VCC | 3.3V | Power for SSD1306 OLED |
| GND | GND | Common ground |
| SDA | GPIO 15 | Hardware I2C bus 0 (`I2Cbus`) |
| SCL | GPIO 14 | Hardware I2C bus 0 (`I2Cbus`) |

Full wiring and Arduino IDE upload instructions: [docs/hardware_setup.md](docs/hardware_setup.md).

---

## Repository Structure

```text
ESP32-CAM-MNIST-Digit-Recognition/
├── README.md
├── LICENSE
├── .gitignore
├── .env.example
├── requirements.txt
├── archive/
│   └── original_working_code/   # Original .py and sanitized .ino backups
├── docs/
│   ├── project_overview.md
│   ├── system_architecture.md
│   ├── hardware_setup.md
│   ├── software_setup.md
│   ├── troubleshooting.md
│   └── final_code_inventory.md
├── firmware/
│   └── esp32_cam/
│       └── esp32_cam.ino        # Dual-server ESP32-CAM firmware (ports 80 & 81)
├── models/
│   ├── README.md
│   ├── digit_cnn.keras          # Primary trained CNN model (~1.43 MB)
│   └── digit_vit.keras          # Experimental ViT model (~0.56 MB)
├── src/
│   ├── config.py
│   ├── camera_stream.py
│   ├── preprocessing.py
│   ├── inference.py
│   ├── esp32_client.py
│   └── main.py
├── training/
│   ├── train_cnn.py
│   ├── train_vit.py
│   └── evaluate.py
├── tests/
│   ├── test_preprocessing.py
│   ├── test_inference.py
│   ├── test_camera_stream.py
│   └── test_esp32_client.py
├── outputs/
│   └── README.md
└── reports/
    └── project_report.docx
```

---

## Quick Start (Windows)

### 1. Upload ESP32-CAM Firmware

1. Open `firmware/esp32_cam/esp32_cam.ino` in **Arduino IDE**.
2. Install required libraries via Library Manager:
   - `Adafruit GFX Library`
   - `Adafruit SSD1306`
3. Replace the placeholders with your 2.4 GHz Wi-Fi credentials:
   ```cpp
   const char* ssid = "YOUR_WIFI_SSID";
   const char* password = "YOUR_WIFI_PASSWORD";
   ```
4. Select board **AI Thinker ESP32-CAM** and upload the sketch.
5. Open Serial Monitor at **115200 baud** and note the printed IP address.

### 2. Set Up Python Environment

**Command Prompt (cmd):**
```cmd
git clone YOUR_REPOSITORY_URL
cd ESP32-CAM-MNIST-Digit-Recognition

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` and set `ESP32_IP` to the IP shown on the OLED / Serial Monitor.

### 3. Run Live Digit Recognition

```cmd
python src/main.py
```

Or override the IP directly from the command line:

```cmd
python src/main.py --ip 192.168.1.100
```

Press **`Q`** in the OpenCV window to quit cleanly.

---

## API Endpoints (ESP32-CAM)

| Server | Port | Method | Endpoint | Purpose |
|---|---|---|---|---|
| Stream | `81` | `GET` | `/stream` | Continuous MJPEG video stream |
| Control | `80` | `POST` | `/predict` | Body: ASCII digit `0`–`9`; updates OLED |
| Control | `80` | `GET` | `/capture` | Single JPEG frame snapshot (fallback/debug) |
| Control | `80` | `GET` | `/health` | JSON device status (IP, ports, PSRAM, OLED) |

---

## Training & Evaluation

The trained models are already included in `models/`. To retrain or evaluate:

```cmd
python training/train_cnn.py --epochs 10 --output models/digit_cnn.keras
python training/train_vit.py --epochs 10 --output models/digit_vit.keras
python training/evaluate.py --cnn models/digit_cnn.keras --json-out outputs/evaluation.json
```

> **Note:** Performance metrics are only produced by actually running `training/evaluate.py` against the MNIST dataset; no fabricated numbers are reported here.

---

## Running Tests

```cmd
python -m unittest discover -s tests -v
```

---

## Documentation Index

- [Project Overview](docs/project_overview.md)
- [System Architecture](docs/system_architecture.md)
- [Hardware Setup](docs/hardware_setup.md)
- [Software Setup](docs/software_setup.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Final Code Inventory](docs/final_code_inventory.md)

---

## License

This project is released under the [MIT License](LICENSE).
