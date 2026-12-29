# Troubleshooting

## 1. `ConnectionResetError 10054` / HTTP Timeouts

- **Cause (original single-server firmware):** `/stream`, `/capture`, and `/predict` all shared port 80 on a single-threaded `esp_http_server`.
- **Fix:** Flash the updated `firmware/esp32_cam/esp32_cam.ino`, which serves `/stream` on **port 81** and `/predict`, `/capture`, `/health` on **port 80**.
- **Check:** Open `http://<ESP32_IP>/health` in a browser while the stream is running. It should respond immediately with JSON status.

## 2. Wrong IP Address / Cannot Reach ESP32-CAM

- Confirm the PC and ESP32-CAM are connected to the **same 2.4 GHz Wi-Fi network** (ESP32 does not support 5 GHz Wi-Fi).
- Check the current IP printed on the OLED screen or Serial Monitor (115200 baud).
- Update `ESP32_IP` in `.env` or pass `--ip <IP>` to `src/main.py`.
- Temporarily check Windows Firewall if port 80/81 traffic is blocked on a public network profile.

## 3. Camera Init Error (`0x105`, `0x20001`, etc.)

- Reseat the OV2640 ribbon cable carefully.
- Ensure a stable 5V power supply; brownouts frequently cause camera init failures.
- Verify the board selected in Arduino IDE is **AI Thinker ESP32-CAM**.

## 4. OLED Not Detected / Blank Screen

- Confirm wiring: `SDA -> GPIO 15`, `SCL -> GPIO 14`, `VCC -> 3.3V`, `GND -> GND`.
- Verify the I2C address is `0x3C` (most 0.96" SSD1306 modules use `0x3C`).
- Check Serial Monitor for `WARNING: OLED not detected at 0x3C`.

## 5. Poor Recognition Accuracy

- Use a **thick dark marker** on **plain white paper** inside the green ROI box.
- Avoid strong shadows or glare on the paper, which confuse Otsu thresholding.
- Inspect the `MNIST Preprocessed Image` window—it should look like a crisp, centred white digit on a solid black background.
- If the digit appears mirrored, run with `--no-flip`.

## 6. TensorFlow / Model Loading Errors

- Confirm `models/digit_cnn.keras` exists.
- Make sure your virtual environment is activated and dependencies are installed (`pip install -r requirements.txt`).
- Re-evaluate the model with `python training/evaluate.py --cnn models/digit_cnn.keras`.
