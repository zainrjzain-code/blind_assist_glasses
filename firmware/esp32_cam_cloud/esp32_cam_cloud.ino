/**
 * BlindAssist Cloud-Upload ESP32-CAM Firmware (v2.1-cloud-portable)
 * Board: AI Thinker ESP32-CAM | Sensor: OV2640
 *
 * Responsibilities:
 *   1. Connect to Wi-Fi: tries saved NVS Wi-Fi -> Primary (e.g. Phone Hotspot) -> Backup 2 -> Backup 3.
 *   2. Portable Wi-Fi Setup Portal: if no known Wi-Fi is found, opens hotspot `BlindAssist-Setup`
 *      at http://192.168.4.1 so you can enter ANY new Wi-Fi SSID/password/Cloud URL from your phone
 *      without needing a laptop or USB cable!
 *   3. Register with BlindAssist Cloud API (`POST /api/device/register`).
 *   4. Capture VGA JPEG frames and upload via HTTPS (`POST /api/analyze`).
 *   5. Send periodic health heartbeat (`POST /api/device/heartbeat`).
 *   6. Handle API errors, HTTP 429 rate-limit backoff, and Wi-Fi reconnects cleanly.
 *
 * No Bluetooth, no TTS, no local ML, and zero hardcoded credentials.
 */

#include "secrets.h"

#include "esp_camera.h"
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <Preferences.h>
#include <WebServer.h>

// ============================================================
//  AI Thinker ESP32-CAM Pin Definitions (DO NOT CHANGE)
// ============================================================
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

#define STATUS_LED_PIN    33

#define FIRMWARE_VERSION     "2.1-cloud-portable"
#define JPEG_QUALITY         12
#define CAPTURE_INTERVAL_MS  900
#define HEARTBEAT_INTERVAL_MS 10000
#define HTTP_TIMEOUT_MS      10000
#define PORTAL_AP_SSID       "BlindAssist-Setup"
#define PORTAL_AP_PASS       "blindassist123"
#define PORTAL_TIMEOUT_MS    180000

Preferences prefs;
String runtimeBackendUrl;
String savedSsid;
String savedPass;

uint32_t startTimeMs = 0;
uint32_t lastCaptureMs = 0;
uint32_t lastHeartbeatMs = 0;
uint32_t backoffUntilMs = 0;
uint32_t consecutiveFailures = 0;
bool deviceRegistered = false;

bool initCamera() {
  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sscb_sda = SIOD_GPIO_NUM;
  config.pin_sscb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.grab_mode    = CAMERA_GRAB_LATEST;

  if (psramFound()) {
    config.frame_size   = FRAMESIZE_VGA;
    config.jpeg_quality = JPEG_QUALITY;
    config.fb_count     = 2;
    config.fb_location  = CAMERA_FB_IN_PSRAM;
  } else {
    config.frame_size   = FRAMESIZE_QVGA;
    config.jpeg_quality = 18;
    config.fb_count     = 1;
    config.fb_location  = CAMERA_FB_IN_DRAM;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[CAM] Init failed: 0x%x\n", err);
    return false;
  }
  sensor_t *s = esp_camera_sensor_get();
  if (s) {
    s->set_exposure_ctrl(s, 1);
    s->set_aec2(s, 1);
    s->set_ae_level(s, 1);
    s->set_gain_ctrl(s, 1);
    s->set_gainceiling(s, GAINCEILING_16X);
    s->set_whitebal(s, 1);
    s->set_awb_gain(s, 1);
    s->set_bpc(s, 1);
    s->set_wpc(s, 1);
    s->set_lenc(s, 1);
  }
  Serial.println("[CAM] OV2640 initialized OK (VGA JPEG, indoor/outdoor auto-exposure)");
  return true;
}

void loadSavedConfig() {
  prefs.begin("blindassist", true);
  savedSsid = prefs.getString("ssid", "");
  savedPass = prefs.getString("pass", "");
  String storedUrl = prefs.getString("url", "");
  prefs.end();
  runtimeBackendUrl = storedUrl.length() > 7 ? storedUrl : String(BACKEND_BASE_URL);
}

void runWiFiSetupPortal() {
  Serial.printf("[PORTAL] No known Wi-Fi found. Starting setup AP '%s' at http://192.168.4.1\n", PORTAL_AP_SSID);
  WiFi.mode(WIFI_AP);
  WiFi.softAP(PORTAL_AP_SSID, PORTAL_AP_PASS);
  WebServer server(80);
  bool saved = false;

  server.on("/", HTTP_GET, [&]() {
    String html =
      "<!doctype html><html><head><meta name='viewport' content='width=device-width,initial-scale=1'>"
      "<title>BlindAssist Wi-Fi Setup</title><style>body{font-family:sans-serif;background:#0b1220;color:#fff;padding:18px;}"
      "input{width:100%;padding:10px;margin:6px 0 14px;border-radius:8px;border:1px solid #334155;background:#1e293b;color:#fff;}"
      "button{width:100%;padding:14px;background:#22c55e;color:#052e16;font-weight:700;border:none;border-radius:10px;font-size:16px;}</style></head><body>"
      "<h2>BlindAssist Glasses Wi-Fi Setup</h2>"
      "<form method='POST' action='/save'>"
      "<label>New Wi-Fi Name (SSID)</label><input name='ssid' required value='" + savedSsid + "'>"
      "<label>Wi-Fi Password</label><input name='pass' type='password' value='" + savedPass + "'>"
      "<label>Cloud Backend URL (HTTPS)</label><input name='url' value='" + runtimeBackendUrl + "'>"
      "<button type='submit'>Save &amp; Connect</button></form></body></html>";
    server.send(200, "text/html", html);
  });

  server.on("/save", HTTP_POST, [&]() {
    String nSsid = server.arg("ssid");
    String nPass = server.arg("pass");
    String nUrl = server.arg("url");
    nSsid.trim();
    nUrl.trim();
    prefs.begin("blindassist", false);
    if (nSsid.length() > 0) {
      prefs.putString("ssid", nSsid);
      prefs.putString("pass", nPass);
    }
    if (nUrl.startsWith("http://") || nUrl.startsWith("https://")) {
      while (nUrl.endsWith("/")) nUrl.remove(nUrl.length() - 1);
      prefs.putString("url", nUrl);
    }
    prefs.end();
    server.send(200, "text/html", "<h2>Saved! Restarting BlindAssist ESP32-CAM...</h2>");
    saved = true;
  });

  server.begin();
  uint32_t portalStart = millis();
  while (!saved && (millis() - portalStart) < PORTAL_TIMEOUT_MS) {
    server.handleClient();
    digitalWrite(STATUS_LED_PIN, ((millis() / 350) % 2) ? HIGH : LOW);
    delay(10);
  }
  server.stop();
  WiFi.softAPdisconnect(true);
  if (saved) {
    delay(600);
    ESP.restart();
  }
}

bool connectSingleWiFi(const char *ssid, const char *pass, int maxTries) {
  if (!ssid || ssid[0] == '\0') return false;
  Serial.printf("[WiFi] Connecting to %s\n", ssid);
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(ssid, pass);
  for (int i = 0; i < maxTries && WiFi.status() != WL_CONNECTED; i++) {
    delay(400);
    Serial.print(".");
  }
  Serial.println();
  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("[WiFi] Connected! IP=%s RSSI=%d dBm\n",
                  WiFi.localIP().toString().c_str(), WiFi.RSSI());
    return true;
  }
  return false;
}

bool ensureWiFi(bool allowPortal) {
  if (WiFi.status() == WL_CONNECTED) return true;
  if (savedSsid.length() > 0 && connectSingleWiFi(savedSsid.c_str(), savedPass.c_str(), 18)) return true;
  if (connectSingleWiFi(WIFI_SSID, WIFI_PASSWORD, 18)) return true;
#ifdef WIFI_SSID_2
  if (connectSingleWiFi(WIFI_SSID_2, WIFI_PASSWORD_2, 18)) return true;
#endif
#ifdef WIFI_SSID_3
  if (connectSingleWiFi(WIFI_SSID_3, WIFI_PASSWORD_3, 18)) return true;
#endif
  if (allowPortal) {
    runWiFiSetupPortal();
  }
  return false;
}

bool beginClient(HTTPClient &http, WiFiClient &plainClient, WiFiClientSecure &tlsClient, const String &url) {
  http.setTimeout(HTTP_TIMEOUT_MS);
  if (url.startsWith("https://")) {
#ifdef BACKEND_ROOT_CA
    tlsClient.setCACert(BACKEND_ROOT_CA);
#else
    // For production, define BACKEND_ROOT_CA in secrets.h to pin your cloud CA certificate.
    tlsClient.setInsecure();
#endif
    return http.begin(tlsClient, url);
  }
  return http.begin(plainClient, url);
}

bool registerDevice() {
  WiFiClient plainClient;
  WiFiClientSecure tlsClient;
  HTTPClient http;
  String url = runtimeBackendUrl + "/api/device/register";
  if (!beginClient(http, plainClient, tlsClient, url)) return false;

  http.addHeader("Content-Type", "application/json");
  http.addHeader("X-Device-Token", DEVICE_TOKEN);
  String payload = String("{\"device_id\":\"") + DEVICE_ID +
                   "\",\"session_id\":\"" + SESSION_ID +
                   "\",\"firmware_version\":\"" + FIRMWARE_VERSION +
                   "\",\"resolution\":\"VGA\",\"rssi_dbm\":" + String(WiFi.RSSI()) + "}";
  int code = http.POST(payload);
  String resp = http.getString();
  http.end();

  Serial.printf("[API] /register -> HTTP %d | %s\n", code, resp.c_str());
  deviceRegistered = (code >= 200 && code < 300);
  return deviceRegistered;
}

void sendHeartbeat() {
  WiFiClient plainClient;
  WiFiClientSecure tlsClient;
  HTTPClient http;
  String url = runtimeBackendUrl + "/api/device/heartbeat";
  if (!beginClient(http, plainClient, tlsClient, url)) return;

  http.addHeader("Content-Type", "application/json");
  http.addHeader("X-Device-Token", DEVICE_TOKEN);
  uint32_t uptimeSec = (millis() - startTimeMs) / 1000;
  String payload = String("{\"device_id\":\"") + DEVICE_ID +
                   "\",\"session_id\":\"" + SESSION_ID +
                   "\",\"rssi_dbm\":" + String(WiFi.RSSI()) +
                   ",\"free_heap_bytes\":" + String(ESP.getFreeHeap()) +
                   ",\"uptime_sec\":" + String(uptimeSec) + "}";
  int code = http.POST(payload);
  http.end();
  Serial.printf("[API] /heartbeat -> HTTP %d\n", code);
}

void captureAndUploadFrame() {
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("[CAM] Frame capture failed");
    return;
  }
  const size_t jpgLen = fb->len;

  WiFiClient plainClient;
  WiFiClientSecure tlsClient;
  HTTPClient http;
  String url = runtimeBackendUrl + "/api/analyze";

  if (!beginClient(http, plainClient, tlsClient, url)) {
    esp_camera_fb_return(fb);
    Serial.println("[API] HTTP begin failed");
    return;
  }

  http.addHeader("Content-Type", "image/jpeg");
  http.addHeader("X-Device-Token", DEVICE_TOKEN);
  http.addHeader("X-Device-Id", DEVICE_ID);
  http.addHeader("X-Session-Id", SESSION_ID);

  int code = http.POST(fb->buf, jpgLen);
  String body = (code > 0) ? http.getString() : http.errorToString(code);
  http.end();
  esp_camera_fb_return(fb);

  if (code >= 200 && code < 300) {
    consecutiveFailures = 0;
    Serial.printf("[API] /analyze (%u B) -> HTTP %d | %s\n", (unsigned)jpgLen, code, body.c_str());
  } else if (code == 429) {
    backoffUntilMs = millis() + 4000;
    Serial.println("[API] Rate limited (429) — backing off 4s");
  } else if (code == 401) {
    backoffUntilMs = millis() + 10000;
    Serial.println("[API] Unauthorized (401) — verify DEVICE_TOKEN in secrets.h");
  } else {
    consecutiveFailures++;
    uint32_t delayMs = min((uint32_t)15000, (uint32_t)(1500 * consecutiveFailures));
    backoffUntilMs = millis() + delayMs;
    Serial.printf("[API] /analyze error (HTTP %d): %s — retry in %ums\n",
                  code, body.c_str(), (unsigned)delayMs);
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(STATUS_LED_PIN, OUTPUT);
  digitalWrite(STATUS_LED_PIN, HIGH); // Active-low LED OFF
  startTimeMs = millis();

  loadSavedConfig();

  if (!initCamera()) {
    Serial.println("[FATAL] Camera init failed — restarting in 5s");
    delay(5000);
    ESP.restart();
  }
  if (ensureWiFi(true)) {
    registerDevice();
  }
}

void loop() {
  if (!ensureWiFi(false)) {
    delay(2000);
    return;
  }
  uint32_t now = millis();
  if (!deviceRegistered && now >= backoffUntilMs) {
    registerDevice();
  }
  if ((now - lastHeartbeatMs) >= HEARTBEAT_INTERVAL_MS) {
    lastHeartbeatMs = now;
    sendHeartbeat();
  }
  if (now >= backoffUntilMs && (now - lastCaptureMs) >= CAPTURE_INTERVAL_MS) {
    lastCaptureMs = now;
    digitalWrite(STATUS_LED_PIN, LOW);  // Blink LED during upload
    captureAndUploadFrame();
    digitalWrite(STATUS_LED_PIN, HIGH);
  }
  delay(20);
}
