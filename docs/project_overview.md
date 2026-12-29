# Project Overview

## Goal

Build an end-to-end embedded + computer vision system that recognises a single handwritten digit held in front of an **AI Thinker ESP32-CAM** and displays the stabilised prediction on a **128×64 I2C OLED (SSD1306)** display.

## How It Works

1. The ESP32-CAM captures JPEG frames from its OV2640 sensor and serves them over Wi-Fi as a continuous MJPEG stream (`http://<ESP32_IP>:81/stream`).
2. A Python application running on a Windows computer reads the MJPEG stream, extracts a centred region of interest (ROI), and preprocesses the digit into an MNIST-style `28×28` grayscale image.
3. A Keras/TensorFlow **Convolutional Neural Network (`digit_cnn.keras`)** classifies the image into digits `0`–`9` with a softmax confidence score.
4. A rolling majority-vote stabiliser (`4` matching predictions out of the last `5`, confidence `>= 0.60`) filters noisy frame-to-frame predictions.
5. Whenever the stable digit changes, Python sends an HTTP `POST` request to `http://<ESP32_IP>:80/predict`.
6. The ESP32-CAM updates the attached 128×64 SSD1306 OLED display with the recognised digit.

## Key Design Decisions

- **Offloaded inference:** Running TensorFlow/Keras on the PC avoids the memory and compute limitations of the ESP32-CAM while keeping model iteration fast.
- **Dual HTTP servers (ports 80 and 81):** The original single-server firmware blocked `/predict` and `/capture` whenever `/stream` was open. Separating the servers lets streaming and OLED updates run concurrently.
- **Experimental ViT model:** A compact Vision Transformer (`models/digit_vit.keras`) was also explored for comparison alongside the primary CNN model.
