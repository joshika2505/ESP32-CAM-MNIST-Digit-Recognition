# Software Setup (Windows)

## Prerequisites

- Windows 10 or 11
- Python 3.10–3.13 (verify with `python --version`)
- Arduino IDE 2.x (for flashing ESP32-CAM firmware)
- Git (optional, for cloning)

## Step-by-Step Setup

### Command Prompt (`cmd`)

```cmd
git clone YOUR_REPOSITORY_URL
cd ESP32-CAM-MNIST-Digit-Recognition

python -m venv .venv
.venv\Scripts\activate

python -m pip install --upgrade pip
pip install -r requirements.txt

copy .env.example .env
```

### PowerShell

```powershell
git clone YOUR_REPOSITORY_URL
cd ESP32-CAM-MNIST-Digit-Recognition

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt

Copy-Item .env.example .env
```

## Configuration

Open `.env` and set `ESP32_IP` to the IP address printed on your OLED display / Arduino Serial Monitor:

```ini
ESP32_IP=192.168.1.100
ESP32_CONTROL_PORT=80
ESP32_STREAM_PORT=81
MODEL_PATH=models/digit_cnn.keras
```

## Running the Live Recognition App

```cmd
python src/main.py
```

Useful optional flags:

```cmd
python src/main.py --ip 192.168.1.100
python src/main.py --no-flip
python src/main.py --confidence 0.70
python src/main.py --capture-mode   # legacy /capture polling fallback
```

Press **`Q`** in the video window (or `Ctrl+C` in the terminal) to stop cleanly.

## Verifying Model Evaluation & Tests

```cmd
python -m unittest discover -s tests -v
python training/evaluate.py --cnn models/digit_cnn.keras --json-out outputs/evaluation.json
```
