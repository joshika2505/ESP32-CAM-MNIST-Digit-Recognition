#include "esp_camera.h"
#include <WiFi.h>
#include "esp_http_server.h"

#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <string.h>

// ==========================================
// 1. WIFI CONFIGURATION
// ==========================================


const char* ssid = "YOUR_WIFI_SSID"; // [REDACTED for GitHub security]

const char* password = "YOUR_WIFI_PASSWORD"; // [REDACTED for GitHub security]

// ==========================================
// 2. OLED CONFIGURATION
// ==========================================

#define I2C_SDA 15
#define I2C_SCL 14

#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64

TwoWire I2Cbus = TwoWire(0);

Adafruit_SSD1306 display(
  SCREEN_WIDTH,
  SCREEN_HEIGHT,
  &I2Cbus,
  -1
);

// ==========================================
// 3. AI THINKER ESP32-CAM PIN CONFIGURATION
// ==========================================

#define PWDN_GPIO_NUM 32
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM 0
#define SIOD_GPIO_NUM 26
#define SIOC_GPIO_NUM 27

#define Y9_GPIO_NUM 35
#define Y8_GPIO_NUM 34
#define Y7_GPIO_NUM 39
#define Y6_GPIO_NUM 36
#define Y5_GPIO_NUM 21
#define Y4_GPIO_NUM 19
#define Y3_GPIO_NUM 18
#define Y2_GPIO_NUM 5

#define VSYNC_GPIO_NUM 25
#define HREF_GPIO_NUM 23
#define PCLK_GPIO_NUM 22

httpd_handle_t camera_server = NULL;

// ==========================================
// 4. OLED DISPLAY FUNCTIONS
// ==========================================

void showMessage(String line1, String line2) {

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
// 5. SINGLE IMAGE CAPTURE ENDPOINT
// URL: /capture
// ==========================================

esp_err_t capture_handler(httpd_req_t *req) {

  camera_fb_t *fb = esp_camera_fb_get();

  if (!fb) {
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }

  httpd_resp_set_type(req, "image/jpeg");

  esp_err_t result = httpd_resp_send(
    req,
    (const char*)fb->buf,
    fb->len
  );

  esp_camera_fb_return(fb);

  return result;
}

// ==========================================
// 6. LIVE VIDEO STREAM ENDPOINT
// URL: /stream
// ==========================================

esp_err_t stream_handler(httpd_req_t *req) {

  static const char* CONTENT_TYPE =
    "multipart/x-mixed-replace;boundary=frame";

  static const char* BOUNDARY =
    "\r\n--frame\r\n";

  static const char* PART =
    "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

  esp_err_t result = httpd_resp_set_type(
    req, CONTENT_TYPE
  );

  if (result != ESP_OK) return result;

  while (true) {

    camera_fb_t *fb = esp_camera_fb_get();

    if (!fb) {
      result = ESP_FAIL;
      break;
    }

    char part_buffer[64];

    result = httpd_resp_send_chunk(
      req,
      BOUNDARY,
      strlen(BOUNDARY)
    );

    if (result == ESP_OK) {

      int header_length = snprintf(
        part_buffer,
        sizeof(part_buffer),
        PART,
        fb->len
      );

      result = httpd_resp_send_chunk(
        req,
        part_buffer,
        header_length
      );
    }

    if (result == ESP_OK) {

      result = httpd_resp_send_chunk(
        req,
        (const char*)fb->buf,
        fb->len
      );
    }

    esp_camera_fb_return(fb);

    if (result != ESP_OK) break;

    delay(50);
  }

  return result;
}

// ==========================================
// 7. CNN PREDICTION RECEIVER
// URL: /predict
// METHOD: HTTP POST
// ==========================================

esp_err_t predict_handler(httpd_req_t *req) {

  char buffer[16] = {0};

  if (req->content_len < 1 ||
      req->content_len >= sizeof(buffer)) {

    httpd_resp_send_err(
      req,
      HTTPD_400_BAD_REQUEST,
      "Invalid prediction length"
    );

    return ESP_FAIL;
  }

  int received = httpd_req_recv(
    req,
    buffer,
    req->content_len
  );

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

  httpd_resp_sendstr(
    req,
   "Prediction displayed on OLED"
);

  return ESP_OK;
}

// ==========================================
// 8. START HTTP SERVER
// ==========================================

void startCameraServer() {

  httpd_config_t config = HTTPD_DEFAULT_CONFIG();

  httpd_uri_t capture_uri = {
    .uri = "/capture",
    .method = HTTP_GET,
    .handler = capture_handler,
    .user_ctx = NULL
  };

  httpd_uri_t stream_uri = {
    .uri = "/stream",
    .method = HTTP_GET,
    .handler = stream_handler,
    .user_ctx = NULL
  };

  httpd_uri_t predict_uri = {
    .uri = "/predict",
    .method = HTTP_POST,
    .handler = predict_handler,
    .user_ctx = NULL
  };

  if (httpd_start(&camera_server, &config) == ESP_OK) {

    httpd_register_uri_handler(
      camera_server,
      &capture_uri
    );

    httpd_register_uri_handler(
      camera_server,
      &stream_uri
    );

    httpd_register_uri_handler(
      camera_server,
      &predict_uri
    );
  }
}

// ==========================================
// 9. SETUP
// ==========================================

void setup() {

  Serial.begin(115200);

  // Initialize OLED
  I2Cbus.begin(I2C_SDA, I2C_SCL, 100000);

  if (!display.begin(
    SSD1306_SWITCHCAPVCC,
    0x3C
  )) {

    Serial.println("OLED not detected");

    while (true) {
      delay(1000);
    }
  }

  showMessage(
    "DIGIT AI",
    "Starting camera..."
  );

  // Camera configuration
  camera_config_t config = {};

  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;

  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;

  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;

  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;

  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;

  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;

  config.frame_size = FRAMESIZE_QVGA;
  config.jpeg_quality = 12;

  config.fb_count = 1;
  config.fb_location = CAMERA_FB_IN_PSRAM;
  config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;

  // Initialize camera
  esp_err_t err = esp_camera_init(&config);

  if (err != ESP_OK) {

    Serial.printf(
      "Camera error: 0x%x\n",
      err
    );

    showMessage(
      "Camera ERROR",
      "Check camera"
    );

    return;
  }

  showMessage(
    "Camera OK",
    "Connecting WiFi..."
  );

  // Connect WiFi
  WiFi.begin(ssid, password);

  int attempts = 0;

  while (
    WiFi.status() != WL_CONNECTED &&
    attempts < 40
  ) {

    delay(500);

    Serial.print(".");

    attempts++;
  }

  if (WiFi.status() != WL_CONNECTED) {

    Serial.println("\nWiFi connection failed");

    showMessage(
      "Camera OK",
      "WiFi failed"
    );

    return;
  }

  Serial.println("\nWiFi connected!");

  // Start server
  startCameraServer();

  String ip = WiFi.localIP().toString();

  Serial.println("DIGIT AI READY");

  Serial.print("Capture: http://");
  Serial.print(ip);
  Serial.println("/capture");

  Serial.print("Live video: http://");
  Serial.print(ip);
  Serial.println("/stream");

  Serial.print("Prediction: http://");
  Serial.print(ip);
  Serial.println("/predict");

  showMessage(
    "CAMERA READY",
    ip
  );
}

// ==========================================
// 10. MAIN LOOP
// ==========================================

void loop() {

  delay(1000);
}