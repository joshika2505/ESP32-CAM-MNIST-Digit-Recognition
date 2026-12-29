#include "esp_camera.h"
#include <WiFi.h>
#include "esp_http_server.h"

#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <string.h>

// ==========================================
// 1. WIFI CONFIGURATION
// Replace placeholders with your local Wi-Fi credentials before uploading.
// DO NOT commit real Wi-Fi passwords to GitHub.
// ==========================================

const char* ssid = "YOUR_WIFI_SSID";
const char* password = "YOUR_WIFI_PASSWORD";

// ==========================================
// 2. OLED CONFIGURATION (128x64 I2C SSD1306)
// ==========================================

#define I2C_SDA 15
#define I2C_SCL 14
#define OLED_ADDRESS 0x3C

#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64

TwoWire I2Cbus = TwoWire(0);

Adafruit_SSD1306 display(
  SCREEN_WIDTH,
  SCREEN_HEIGHT,
  &I2Cbus,
  -1
);

bool oledReady = false;

// ==========================================
// 3. AI THINKER ESP32-CAM PIN CONFIGURATION
// ==========================================

#define PWDN_GPIO_NUM  32
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM   0
#define SIOD_GPIO_NUM  26
#define SIOC_GPIO_NUM  27

#define Y9_GPIO_NUM    35
#define Y8_GPIO_NUM    34
#define Y7_GPIO_NUM    39
#define Y6_GPIO_NUM    36
#define Y5_GPIO_NUM    21
#define Y4_GPIO_NUM    19
#define Y3_GPIO_NUM    18
#define Y2_GPIO_NUM     5

#define VSYNC_GPIO_NUM 25
#define HREF_GPIO_NUM  23
#define PCLK_GPIO_NUM  22

// Separate HTTP server instances prevent the long-lived /stream loop from
// blocking /predict and /capture requests (root cause of ConnectionResetError 10054).
#define CONTROL_SERVER_PORT 80
#define STREAM_SERVER_PORT  81

httpd_handle_t control_server = NULL;
httpd_handle_t stream_server  = NULL;

// ==========================================
// 4. OLED DISPLAY FUNCTIONS
// ==========================================

void showMessage(const String& line1, const String& line2) {
  if (!oledReady) return;

  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setTextSize(1);

  display.setCursor(0, 10);
  display.println(line1);

  display.setCursor(0, 30);
  display.println(line2);

  display.display();
}

void showPrediction(char digit) {
  if (!oledReady) return;

  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);

  display.setTextSize(1);
  display.setCursor(0, 0);
  display.println("CNN RECOGNITION");

  display.setTextSize(4);
  display.setCursor(52, 22);
  display.print(digit);

  display.display();
}

// ==========================================
// 5. HEALTH CHECK ENDPOINT (Port 80)
// URL: GET /health
// ==========================================

esp_err_t health_handler(httpd_req_t *req) {
  String ip = WiFi.localIP().toString();
  char payload[192];
  snprintf(
    payload,
    sizeof(payload),
    "{\"status\":\"ok\",\"ip\":\"%s\",\"control_port\":%d,\"stream_port\":%d,\"psram\":%s,\"oled\":%s}",
    ip.c_str(),
    CONTROL_SERVER_PORT,
    STREAM_SERVER_PORT,
    psramFound() ? "true" : "false",
    oledReady ? "true" : "false"
  );

  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_sendstr(req, payload);
}

// ==========================================
// 6. SINGLE IMAGE CAPTURE ENDPOINT (Port 80)
// URL: GET /capture
// ==========================================

esp_err_t capture_handler(httpd_req_t *req) {
  camera_fb_t *fb = esp_camera_fb_get();

  if (!fb) {
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }

  httpd_resp_set_type(req, "image/jpeg");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store, no-cache, must-revalidate");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

  esp_err_t result = httpd_resp_send(
    req,
    (const char*)fb->buf,
    fb->len
  );

  esp_camera_fb_return(fb);
  return result;
}

// ==========================================
// 7. LIVE MJPEG VIDEO STREAM ENDPOINT (Port 81)
// URL: GET http://<IP>:81/stream
// ==========================================

esp_err_t stream_handler(httpd_req_t *req) {
  static const char* CONTENT_TYPE = "multipart/x-mixed-replace;boundary=frame";
  static const char* BOUNDARY     = "\r\n--frame\r\n";
  static const char* PART_HEADER  = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

  esp_err_t result = httpd_resp_set_type(req, CONTENT_TYPE);
  if (result != ESP_OK) return result;

  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Cache-Control", "no-cache");

  char part_buffer[64];

  while (true) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
      Serial.println("[Stream] Camera frame capture failed");
      result = ESP_FAIL;
      break;
    }

    result = httpd_resp_send_chunk(req, BOUNDARY, strlen(BOUNDARY));

    if (result == ESP_OK) {
      int header_length = snprintf(
        part_buffer,
        sizeof(part_buffer),
        PART_HEADER,
        fb->len
      );
      result = httpd_resp_send_chunk(req, part_buffer, header_length);
    }

    if (result == ESP_OK) {
      result = httpd_resp_send_chunk(req, (const char*)fb->buf, fb->len);
    }

    esp_camera_fb_return(fb);

    if (result != ESP_OK) {
      break;
    }

    vTaskDelay(pdMS_TO_TICKS(50));
  }

  return result;
}

// ==========================================
// 8. CNN PREDICTION RECEIVER ENDPOINT (Port 80)
// URL: POST http://<IP>/predict
// Body: ASCII digit '0'..'9'
// ==========================================

esp_err_t predict_handler(httpd_req_t *req) {
  char buffer[16] = {0};

  if (req->content_len < 1 || req->content_len >= sizeof(buffer)) {
    httpd_resp_send_err(
      req,
      HTTPD_400_BAD_REQUEST,
      "Invalid prediction length"
    );
    return ESP_FAIL;
  }

  int received = httpd_req_recv(req, buffer, req->content_len);
  if (received <= 0) {
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }

  char digit = '\0';
  for (int i = 0; i < received; i++) {
    if (buffer[i] >= '0' && buffer[i] <= '9') {
      digit = buffer[i];
      break;
    }
  }

  if (digit == '\0') {
    httpd_resp_send_err(
      req,
      HTTPD_400_BAD_REQUEST,
      "Send a digit between 0 and 9"
    );
    return ESP_FAIL;
  }

  showPrediction(digit);

  Serial.print("CNN predicted digit: ");
  Serial.println(digit);

  httpd_resp_set_type(req, "text/plain");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_sendstr(req, "Prediction displayed on OLED");
}

// ==========================================
// 9. START DUAL HTTP SERVERS
//   - Port 80: /predict, /capture, /health
//   - Port 81: /stream (continuous MJPEG)
// ==========================================

void startServers() {
  // Control server (port 80)
  httpd_config_t control_config = HTTPD_DEFAULT_CONFIG();
  control_config.server_port = CONTROL_SERVER_PORT;
  control_config.ctrl_port = 32768;
  control_config.max_open_sockets = 4;
  control_config.lru_purge_enable = true;

  httpd_uri_t health_uri = {
    .uri = "/health",
    .method = HTTP_GET,
    .handler = health_handler,
    .user_ctx = NULL
  };

  httpd_uri_t capture_uri = {
    .uri = "/capture",
    .method = HTTP_GET,
    .handler = capture_handler,
    .user_ctx = NULL
  };

  httpd_uri_t predict_uri = {
    .uri = "/predict",
    .method = HTTP_POST,
    .handler = predict_handler,
    .user_ctx = NULL
  };

  if (httpd_start(&control_server, &control_config) == ESP_OK) {
    httpd_register_uri_handler(control_server, &health_uri);
    httpd_register_uri_handler(control_server, &capture_uri);
    httpd_register_uri_handler(control_server, &predict_uri);
    Serial.printf("Control server started on port %d\n", CONTROL_SERVER_PORT);
  } else {
    Serial.println("ERROR: Failed to start control server on port 80");
  }

  // Stream server (port 81)
  httpd_config_t stream_config = HTTPD_DEFAULT_CONFIG();
  stream_config.server_port = STREAM_SERVER_PORT;
  stream_config.ctrl_port = 32769;
  stream_config.max_open_sockets = 2;
  stream_config.lru_purge_enable = true;

  httpd_uri_t stream_uri = {
    .uri = "/stream",
    .method = HTTP_GET,
    .handler = stream_handler,
    .user_ctx = NULL
  };

  if (httpd_start(&stream_server, &stream_config) == ESP_OK) {
    httpd_register_uri_handler(stream_server, &stream_uri);
    Serial.printf("Stream server started on port %d\n", STREAM_SERVER_PORT);
  } else {
    Serial.println("ERROR: Failed to start stream server on port 81");
  }
}

// ==========================================
// 10. SETUP
// ==========================================

void setup() {
  Serial.begin(115200);
  Serial.println("\nStarting ESP32-CAM MNIST Digit Recognition...");

  // Initialize OLED
  I2Cbus.begin(I2C_SDA, I2C_SCL, 100000);
  if (display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDRESS)) {
    oledReady = true;
    showMessage("DIGIT AI", "Starting camera...");
  } else {
    Serial.println("WARNING: OLED not detected at 0x3C. Continuing without OLED.");
  }

  // Camera configuration (AI Thinker ESP32-CAM)
  camera_config_t config = {};

  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;

  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;

  config.pin_xclk  = XCLK_GPIO_NUM;
  config.pin_pclk  = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href  = HREF_GPIO_NUM;

  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;

  config.pin_pwdn  = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;

  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size   = FRAMESIZE_QVGA;
  config.jpeg_quality = 12;

  if (psramFound()) {
    config.fb_count    = 2;
    config.fb_location = CAMERA_FB_IN_PSRAM;
    config.grab_mode   = CAMERA_GRAB_LATEST;
    Serial.println("PSRAM detected: using 2 frame buffers in PSRAM.");
  } else {
    config.fb_count    = 1;
    config.fb_location = CAMERA_FB_IN_DRAM;
    config.grab_mode   = CAMERA_GRAB_WHEN_EMPTY;
    Serial.println("No PSRAM detected: using 1 frame buffer in DRAM.");
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("Camera init error: 0x%x\n", err);
    showMessage("Camera ERROR", "Check camera");
    return;
  }

  showMessage("Camera OK", "Connecting WiFi...");

  // Connect Wi-Fi with power-saving disabled for lower stream latency
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(ssid, password);

  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 40) {
    delay(500);
    Serial.print(".");
    attempts++;
  }

  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("\nWiFi connection failed");
    showMessage("Camera OK", "WiFi failed");
    return;
  }

  Serial.println("\nWiFi connected!");

  // Start separate control (80) and stream (81) servers
  startServers();

  String ip = WiFi.localIP().toString();
  Serial.println("==========================================");
  Serial.println("DIGIT AI READY");
  Serial.printf("Health check : http://%s:%d/health\n", ip.c_str(), CONTROL_SERVER_PORT);
  Serial.printf("Capture      : http://%s:%d/capture\n", ip.c_str(), CONTROL_SERVER_PORT);
  Serial.printf("Live stream  : http://%s:%d/stream\n", ip.c_str(), STREAM_SERVER_PORT);
  Serial.printf("Prediction   : http://%s:%d/predict (POST)\n", ip.c_str(), CONTROL_SERVER_PORT);
  Serial.println("==========================================");

  showMessage("CAMERA READY", ip);
}

// ==========================================
// 11. MAIN LOOP
// ==========================================

void loop() {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("WiFi disconnected. Reconnecting...");
    WiFi.reconnect();
  }
  delay(5000);
}
