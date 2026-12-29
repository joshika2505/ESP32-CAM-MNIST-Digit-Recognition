# Final Code Inventory

Honest audit of every source file, its original location (if found), its final repository location, and its verification status.

| Code | Original source found | Final location | Verification |
|---|---|---|---|
| Arduino ESP32-CAM firmware | `C:\Users\DELL\Desktop\DigitRecognition\Collect_Images_for_EdgeImpulse\Collect_Images_for_EdgeImpulse.ino` (archived with Wi-Fi credentials redacted in `archive/original_working_code/Collect_Images_for_EdgeImpulse.ino`) | `firmware/esp32_cam/esp32_cam.ino` | Updated with dual HTTP servers (port 80 control, port 81 stream), PSRAM auto-detection, and redacted Wi-Fi placeholders. **Requires Arduino IDE compile + physical ESP32-CAM hardware verification** (`arduino-cli` not installed in this environment). |
| Python live recognition | `C:\Users\DELL\Desktop\DigitRecognition\recognize_digit.py` (identical to attached copy; archived verbatim in `archive/original_working_code/recognize_digit.py`) | `src/main.py` (with reusable modules `config.py`, `camera_stream.py`, `preprocessing.py`, `inference.py`, `esp32_client.py`) | Syntax checked, modularised, and unit tested with mocked HTTP/MJPEG responses. Live end-to-end streaming against physical ESP32-CAM still requires hardware verification. |
| Primary CNN model | `C:\Users\DELL\Desktop\DigitRecognition\digit_cnn.keras` (SHA256 `33BB22A8...`, identical to Downloads & attached copy) | `models/digit_cnn.keras` | Architecture inspected (`Sequential`, 9 layers, input `(None, 28, 28, 1)`, output `(None, 10)`) and loaded/tested with TensorFlow/Keras. |
| Experimental ViT model | `C:\Users\DELL\Downloads\digit_vit.keras` (SHA256 `800CCE09...`) | `models/digit_vit.keras` | Architecture and weight shapes inspected (`PatchEmbedding(7, 64)`, `TransformerBlock(64, 4)`). Marked experimental. |
| CNN training script | Not found on disk | `training/train_cnn.py` | Reconstructed to match the exact architecture of `models/digit_cnn.keras`. Syntax checked. |
| ViT training script | Not found on disk | `training/train_vit.py` | Reconstructed from `config.json` and `model.weights.h5` inside `models/digit_vit.keras`. Marked experimental/reconstructed. |
| Model evaluation script | Not found on disk | `training/evaluate.py` | Newly created to evaluate saved `.keras` models on the MNIST test set. |
| Project report | User-provided PDF report (page 2 Wi-Fi credentials permanently blurred) | `reports/project_report.pdf` | Verified redacted image on page 2 (`0.69 MB`). |
