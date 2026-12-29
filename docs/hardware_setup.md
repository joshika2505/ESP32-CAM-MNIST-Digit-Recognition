# Hardware Setup

## Required Hardware

- AI Thinker ESP32-CAM module (OV2640 camera)
- 0.96" SSD1306 I2C OLED display (128×64, address `0x3C`)
- USB-to-TTL serial programmer (FTDI232 or ESP32-CAM-MB shield)
- Jumper wires (female-to-female)
- Stable 5V power supply (at least 500 mA–1 A recommended)

## Wiring: OLED → ESP32-CAM

| SSD1306 OLED Pin | ESP32-CAM Pin | Function |
|---|---|---|
| VCC | 3.3V | Power |
| GND | GND | Ground |
| SDA | GPIO 15 | I2C Data |
| SCL | GPIO 14 | I2C Clock |

## Flashing Connections (if using an FTDI adapter)

| FTDI Pin | ESP32-CAM Pin |
|---|---|
| 5V | 5V |
| GND | GND |
| TX | U0R (RX) |
| RX | U0T (TX) |

Tie **GPIO 0 to GND** during upload, then disconnect **GPIO 0** and press **RESET** to boot normally.

## Arduino IDE Configuration

1. Install the **esp32** board package by Espressif Systems via Boards Manager.
2. Install libraries via Library Manager:
   - **Adafruit GFX Library**
   - **Adafruit SSD1306**
3. Open `firmware/esp32_cam/esp32_cam.ino`.
4. Set your Wi-Fi credentials:
   ```cpp
   const char* ssid = "YOUR_WIFI_SSID";
   const char* password = "YOUR_WIFI_PASSWORD";
   ```
5. Select **Tools → Board → ESP32 Arduino → AI Thinker ESP32-CAM**.
6. Select the correct COM port and click **Upload**.
7. Open **Serial Monitor** at **115200 baud** to confirm:
   - PSRAM detection status
   - Camera initialisation
   - Assigned IP address and endpoint URLs
