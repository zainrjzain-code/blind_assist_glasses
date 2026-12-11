/**
 * BlindAssist ESP32-CAM Universal Self-Healing Firmware (v2.0-universal-selfhealing)
 * Board: AI Thinker ESP32-CAM | Sensor: OV2640
 *
 * Flash ONCE via USB — NEVER need USB again for Wi-Fi changes or recovery:
 * 1. Hardware Watchdog Timer (25s) + Self-Healing Auto-Reboot:
 *      - Physically impossible to stay frozen on Wi-Fi drop, TCP stall, or camera glitch.
 *      - Survives router restarts & power cuts automatically (re-scans Wi-Fi continuously).
 * 2. Smart Multi-WiFi (5 Permanent NVS Slots + secrets.h Defaults + Live Air Scan):
 *      - Scans visible Wi-Fi networks FIRST and connects to the strongest known network in ~2s
 *        (never wastes time trying dead SSIDs).
 * 3. Zero-USB Captive Setup Portal (`BlindAssist-Glasses` / pass: `12345678` / http://192.168.4.1):
 *      - At ANY brand-new location/hotspot, opens a phone-friendly setup portal with a live
 *        dropdown of nearby Wi-Fi networks. Saves new Wi-Fi permanently in NVS without erasing
 *        your home/hotspot networks!
 *      - Also accessible anytime while connected at `http://<esp32-ip>/config` or
 *        `http://blindassist-esp32cam.local/config`.
 * 4. Dual Mode — Smooth Non-Blocking LAN Stream + Optional Direct Cloud HTTPS Upload:
 *      - Default HVGA (480x320) @ quality 15 matches BlindAssist YOLO11s @ 480px 1:1
 *        for smooth 10-15 FPS streaming, lower heat, and fewer brownouts.
 *      - Optional Cloud HTTPS URL + Device Token configurable via `/config` (no re-flash!).
 *      - Password-protected Wi-Fi OTA (`ArduinoOTA`) for wireless future firmware updates.
 */

#include "secrets.h"

#define DEFAULT_RESOLUTION    FRAMESIZE_HVGA
#define JPEG_QUALITY          15
#define FRAME_DELAY_MS        8
#define FIRMWARE_VERSION      "2.2-cloud-keepalive"
#define WDT_TIMEOUT_SEC       25
#define PORTAL_AP_SSID        "BlindAssist-Glasses"
#define PORTAL_AP_PASS        "12345678"
#define PORTAL_TIMEOUT_MS     90000
#define MAX_SAVED_WIFI        5
#define CLOUD_INTERVAL_MS     450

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

#define FLASH_LED_PIN      4
#define STATUS_LED_PIN    33

#include "esp_camera.h"
#include "esp_idf_version.h"
#include <esp_task_wdt.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <WebServer.h>
#include <DNSServer.h>
#include <ESPmDNS.h>
#include <Preferences.h>
#include <ArduinoOTA.h>

// ============================================================
//  Globals & Runtime Config
// ============================================================
WebServer server(80);
WiFiClient streamClient;
WiFiClient cloudPlainClient;
WiFiClientSecure cloudTlsClient;
HTTPClient cloudHttp;
bool cloudTlsPrepared = false;
Preferences prefs;

bool streamActive = false;
uint32_t lastStreamFrameMs = 0;
uint32_t lastCloudUploadMs = 0;
uint32_t lastCloudHeartbeatMs = 0;
uint32_t cloudBackoffUntilMs = 0;

bool cameraReady = false;
uint32_t frameCount = 0;
uint32_t writeFailCount = 0;
uint32_t camFailStreak = 0;
uint32_t wifiFailStreak = 0;
uint32_t startTimeMs = 0;
uint32_t lastHeartbeatMs = 0;

struct SavedCred {
  String ssid;
  String pass;
};
SavedCred savedNets[MAX_SAVED_WIFI];
String cloudBaseUrl = "";
String cloudDeviceToken = "";
String cloudSessionId = "default-session";
String cloudDeviceId = "esp32-glasses-01";

void feedWatchdog() {
  esp_task_wdt_reset();
}

void initWatchdog() {
#if ESP_IDF_VERSION_MAJOR >= 5
  esp_task_wdt_config_t twdt_cfg = {};
  twdt_cfg.timeout_ms = WDT_TIMEOUT_SEC * 1000;
  twdt_cfg.idle_core_mask = 0;
  twdt_cfg.trigger_panic = true;
  if (esp_task_wdt_reconfigure(&twdt_cfg) != ESP_OK) {
    esp_task_wdt_init(&twdt_cfg);
  }
#else
  esp_task_wdt_init(WDT_TIMEOUT_SEC, true);
#endif
  esp_task_wdt_add(NULL);
}

// ============================================================
//  NVS Permanent Wi-Fi & Cloud Storage
// ============================================================
void loadConfigFromNVS() {
  prefs.begin("blindassist", true);
  for (int i = 0; i < MAX_SAVED_WIFI; i++) {
    savedNets[i].ssid = prefs.getString((String("s") + i).c_str(), "");
    savedNets[i].pass = prefs.getString((String("p") + i).c_str(), "");
  }
  cloudBaseUrl     = prefs.getString("cloud_url", "");
  cloudDeviceToken = prefs.getString("cloud_tok", "");
  cloudSessionId   = prefs.getString("cloud_sid", "default-session");
  cloudDeviceId    = prefs.getString("cloud_did", "esp32-glasses-01");
  prefs.end();

#ifdef DEFAULT_CLOUD_URL
  if (cloudBaseUrl.length() < 8) {
    cloudBaseUrl = String(DEFAULT_CLOUD_URL);
  }
#endif
#ifdef DEFAULT_DEVICE_TOKEN
  if (cloudDeviceToken.length() < 4) {
    cloudDeviceToken = String(DEFAULT_DEVICE_TOKEN);
  }
#endif
}

void saveWifiToNVS(const String &ssid, const String &pass) {
  if (ssid.length() == 0) return;
  // Update existing slot if SSID already saved, else shift ring buffer so newest is slot 0
  int existing = -1;
  for (int i = 0; i < MAX_SAVED_WIFI; i++) {
    if (savedNets[i].ssid == ssid) { existing = i; break; }
  }
  if (existing >= 0) {
    savedNets[existing].pass = pass;
  } else {
    for (int i = MAX_SAVED_WIFI - 1; i > 0; i--) {
      savedNets[i] = savedNets[i - 1];
    }
    savedNets[0].ssid = ssid;
    savedNets[0].pass = pass;
  }
  prefs.begin("blindassist", false);
  for (int i = 0; i < MAX_SAVED_WIFI; i++) {
    prefs.putString((String("s") + i).c_str(), savedNets[i].ssid);
    prefs.putString((String("p") + i).c_str(), savedNets[i].pass);
  }
  prefs.end();
}

void saveCloudToNVS(const String &url, const String &tok, const String &sid) {
  String cleanUrl = url;
  cleanUrl.trim();
  while (cleanUrl.endsWith("/")) cleanUrl.remove(cleanUrl.length() - 1);
  String cleanTok = tok;
  cleanTok.trim();
  String cleanSid = sid;
  cleanSid.trim();
  if (cleanSid.length() == 0) cleanSid = "default-session";

  cloudBaseUrl = cleanUrl;
  if (cleanTok.length() > 0) cloudDeviceToken = cleanTok;
  cloudSessionId = cleanSid;

  prefs.begin("blindassist", false);
  prefs.putString("cloud_url", cloudBaseUrl);
  prefs.putString("cloud_tok", cloudDeviceToken);
  prefs.putString("cloud_sid", cloudSessionId);
  prefs.end();
}

// ============================================================
//  Camera Init
// ============================================================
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
    config.frame_size   = FRAMESIZE_SVGA;
    config.jpeg_quality = JPEG_QUALITY;
    config.fb_count     = 2;
    config.fb_location  = CAMERA_FB_IN_PSRAM;
  } else {
    config.frame_size   = FRAMESIZE_QVGA;
    config.jpeg_quality = 20;
    config.fb_count     = 1;
    config.fb_location  = CAMERA_FB_IN_DRAM;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[CAM] INIT FAILED: 0x%x\n", err);
    return false;
  }

  sensor_t *s = esp_camera_sensor_get();
  if (s) {
    if (psramFound()) {
      s->set_framesize(s, DEFAULT_RESOLUTION); // Smooth HVGA 480x320 matching YOLO11s@480
    }
    s->set_brightness(s, 0);
    s->set_contrast(s, 1);
    s->set_saturation(s, 0);
    s->set_sharpness(s, 1);
    s->set_whitebal(s, 1);
    s->set_awb_gain(s, 1);
    s->set_wb_mode(s, 0);
    s->set_exposure_ctrl(s, 1);
    s->set_aec2(s, 1);
    s->set_ae_level(s, 1);
    s->set_gain_ctrl(s, 1);
    s->set_gainceiling(s, GAINCEILING_16X);
    s->set_bpc(s, 1);
    s->set_wpc(s, 1);
    s->set_raw_gma(s, 1);
    s->set_lenc(s, 1);
    s->set_dcw(s, 1);
    s->set_hmirror(s, 0);
    s->set_vflip(s, 0);
  }
  Serial.println("[CAM] OV2640 initialized OK (HVGA 480x320 smooth mode)");
  return true;
}

// ============================================================
//  Smart Air-Scan Multi-WiFi Connector
// ============================================================
bool connectSingleWiFi(const String &ssid, const String &password, int maxAttempts) {
  if (ssid.length() == 0) return false;
  Serial.printf("[WiFi] Connecting to: %s (%s)\n", ssid.c_str(), password.length() == 0 ? "OPEN" : "WPA");
  WiFi.mode(WIFI_STA);
  WiFi.disconnect(false, false);
  delay(80);
  WiFi.setMinSecurity(password.length() == 0 ? WIFI_AUTH_OPEN : WIFI_AUTH_WPA_PSK);
  WiFi.setSleep(false);
  WiFi.setAutoReconnect(true);
  if (password.length() == 0) {
    WiFi.begin(ssid.c_str());
  } else {
    WiFi.begin(ssid.c_str(), password.c_str());
  }

  for (int i = 0; i < maxAttempts && WiFi.status() != WL_CONNECTED; i++) {
    delay(350);
    feedWatchdog();
    Serial.print(".");
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("[WiFi] Connected to %s! IP=%s RSSI=%d dBm\n",
                  ssid.c_str(), WiFi.localIP().toString().c_str(), WiFi.RSSI());
    return true;
  }
  return false;
}

bool findKnownPassword(const String &ssid, String &outPass) {
  for (int i = 0; i < MAX_SAVED_WIFI; i++) {
    if (savedNets[i].ssid.length() > 0 && savedNets[i].ssid.equalsIgnoreCase(ssid)) {
      outPass = savedNets[i].pass;
      return true;
    }
  }
#ifdef WIFI_SSID_3
  if (ssid.equalsIgnoreCase(String(WIFI_SSID_3))) { outPass = String(WIFI_PASSWORD_3); return true; }
#endif
#ifdef WIFI_SSID_2
  if (ssid.equalsIgnoreCase(String(WIFI_SSID_2))) { outPass = String(WIFI_PASSWORD_2); return true; }
#endif
#ifdef WIFI_SSID
  if (ssid.equalsIgnoreCase(String(WIFI_SSID)))   { outPass = String(WIFI_PASSWORD);   return true; }
#endif
  return false;
}

bool connectBestKnownWiFi() {
  if (WiFi.status() == WL_CONNECTED) return true;
  WiFi.mode(WIFI_STA);
  WiFi.disconnect(false, false);
  delay(80);
  feedWatchdog();

  Serial.println("[WiFi] Scanning nearby networks...");
  int n = WiFi.scanNetworks(false, false);
  feedWatchdog();

  if (n > 0) {
    // Pick the strongest visible known SSID (up to 3 attempts in descending RSSI order)
    bool tried[32] = {false};
    int limit = min(n, 32);
    for (int round = 0; round < 3; round++) {
      int bestIdx = -1;
      int bestRssi = -999;
      String bestPass;
      for (int i = 0; i < limit; i++) {
        if (tried[i]) continue;
        String candPass;
        if (findKnownPassword(WiFi.SSID(i), candPass)) {
          if (WiFi.RSSI(i) > bestRssi) {
            bestRssi = WiFi.RSSI(i);
            bestIdx = i;
            bestPass = candPass;
          }
        }
      }
      if (bestIdx < 0) break;
      tried[bestIdx] = true;
      String targetSsid = WiFi.SSID(bestIdx);
      Serial.printf("[WiFi] Found known SSID '%s' (RSSI %d dBm)\n", targetSsid.c_str(), bestRssi);
      if (connectSingleWiFi(targetSsid, bestPass, 22)) {
        WiFi.scanDelete();
        return true;
      }
    }
  }
  WiFi.scanDelete();

  // Direct fallback for hidden hotspots
  for (int i = 0; i < MAX_SAVED_WIFI; i++) {
    if (savedNets[i].ssid.length() > 0 && connectSingleWiFi(savedNets[i].ssid, savedNets[i].pass, 14)) {
      return true;
    }
  }
#ifdef WIFI_SSID_3
  if (connectSingleWiFi(String(WIFI_SSID_3), String(WIFI_PASSWORD_3), 16)) return true;
#endif
#ifdef WIFI_SSID_2
  if (connectSingleWiFi(String(WIFI_SSID_2), String(WIFI_PASSWORD_2), 16)) return true;
#endif
#ifdef WIFI_SSID
  if (connectSingleWiFi(String(WIFI_SSID), String(WIFI_PASSWORD), 16)) return true;
#endif
  return false;
}

// ============================================================
//  Shared HTML Config Page (Used in Captive Portal + /config)
// ============================================================
String buildConfigHtml(const String &scanOptions, const String &banner) {
  String html =
    "<!doctype html><html><head><meta name='viewport' content='width=device-width,initial-scale=1'>"
    "<title>BlindAssist Glasses Wi-Fi Setup</title>"
    "<style>body{font-family:system-ui,sans-serif;background:#0b1220;color:#f1f5f9;padding:18px;max-width:480px;margin:auto;}"
    ".card{background:#131c2e;border:1px solid #24334d;border-radius:14px;padding:16px;margin-bottom:14px;}"
    "h2{margin:0 0 8px;color:#4ade80;}label{display:block;font-size:13px;color:#94a3b8;margin-top:10px;}"
    "input,select{width:100%;box-sizing:border-box;padding:11px;margin-top:4px;border-radius:8px;border:1px solid #334155;background:#0f172a;color:#fff;font-size:14px;}"
    "button{width:100%;margin-top:14px;padding:14px;background:#22c55e;color:#052e16;font-weight:700;border:none;border-radius:10px;font-size:16px;cursor:pointer;}"
    ".note{font-size:12px;color:#94a3b8;margin-top:6px;line-height:1.45;}</style></head><body>"
    "<div class='card'><h2>BlindAssist Glasses Setup</h2>"
    "<div class='note'>" + banner + "</div>"
    "<form method='POST' action='/save_config'>"
    "<label>Select Nearby Wi-Fi (or type below)</label>"
    "<select onchange=\"if(this.value)document.getElementById('ssid').value=this.value;\">"
    "<option value=''>-- Choose scanned Wi-Fi --</option>" + scanOptions + "</select>"
    "<label>Wi-Fi Name (SSID)</label><input id='ssid' name='ssid' placeholder='Home Wi-Fi or Phone Hotspot' />"
    "<label>Wi-Fi Password</label><input name='pass' type='password' placeholder='Wi-Fi password' />"
    "<label>Optional Cloud Backend URL (leave blank for LAN mode)</label>"
    "<input name='cloud_url' value='" + cloudBaseUrl + "' placeholder='https://your-blindassist-url' />"
    "<label>Optional Device Token (only if Cloud URL set)</label>"
    "<input name='cloud_tok' type='password' placeholder='Leave blank to keep existing token' />"
    "<label>Session ID</label><input name='cloud_sid' value='" + cloudSessionId + "' />"
    "<button type='submit'>Save &amp; Connect</button></form>"
    "<div class='note'>Firmware: " FIRMWARE_VERSION " | Saved Wi-Fi slots: 5 (zero USB needed!)</div></div></body></html>";
  return html;
}

String buildScanOptionsHtml() {
  int n = WiFi.scanNetworks(false, false);
  feedWatchdog();
  String opts = "";
  for (int i = 0; i < min(n, 15); i++) {
    String s = WiFi.SSID(i);
    if (s.length() == 0) continue;
    opts += "<option value='" + s + "'>" + s + " (" + String(WiFi.RSSI(i)) + " dBm)</option>";
  }
  WiFi.scanDelete();
  return opts;
}

void runCaptiveSetupPortal() {
  Serial.printf("[PORTAL] No known Wi-Fi found. Opening '%s' (pass: %s) at http://192.168.4.1\n",
                PORTAL_AP_SSID, PORTAL_AP_PASS);
  String scanOpts = buildScanOptionsHtml();

  WiFi.mode(WIFI_AP);
  WiFi.softAP(PORTAL_AP_SSID, PORTAL_AP_PASS);
  DNSServer dns;
  dns.start(53, "*", WiFi.softAPIP());

  WebServer portal(80);
  bool saved = false;

  auto sendPage = [&]() {
    portal.send(200, "text/html",
                buildConfigHtml(scanOpts, "Connect to ANY new Wi-Fi or mobile hotspot — saved permanently in glasses memory."));
  };

  portal.on("/", HTTP_GET, sendPage);
  portal.on("/generate_204", HTTP_GET, sendPage);
  portal.on("/hotspot-detect.html", HTTP_GET, sendPage);
  portal.onNotFound(sendPage);

  portal.on("/save_config", HTTP_POST, [&]() {
    String nSsid = portal.arg("ssid"); nSsid.trim();
    String nPass = portal.arg("pass");
    if (nSsid.length() > 0) saveWifiToNVS(nSsid, nPass);
    saveCloudToNVS(portal.arg("cloud_url"), portal.arg("cloud_tok"), portal.arg("cloud_sid"));
    portal.send(200, "text/html",
                "<h2 style='font-family:sans-serif'>Saved! Restarting BlindAssist Glasses and connecting...</h2>");
    saved = true;
  });

  portal.begin();
  uint32_t tStart = millis();
  while (!saved && (millis() - tStart) < PORTAL_TIMEOUT_MS) {
    dns.processNextRequest();
    portal.handleClient();
    feedWatchdog();
    digitalWrite(STATUS_LED_PIN, ((millis() / 300) % 2) ? HIGH : LOW);
    delay(10);
  }
  digitalWrite(STATUS_LED_PIN, HIGH);
  portal.stop();
  dns.stop();
  WiFi.softAPdisconnect(true);
  if (saved) {
    delay(600);
    ESP.restart();
  }
}

// ============================================================
//  Non-Blocking Stream & HTTP Handlers
// ============================================================
void closeActiveStream(const char *reason) {
  if (streamActive) {
    Serial.printf("[STREAM] Closing stream: %s\n", reason);
    streamClient.stop();
    streamActive = false;
  }
}

void handleRoot() {
  const char *html =
      "<!DOCTYPE html><html><head><title>BlindAssist ESP32-CAM</title>"
      "<style>body{background:#0b1220;color:#4ade80;font-family:sans-serif;text-align:center;padding:14px}"
      "img{max-width:100%;border:2px solid #22c55e;border-radius:10px}a{color:#38bdf8;margin:0 8px}</style></head><body>"
      "<h2>BlindAssist ESP32-CAM (" FIRMWARE_VERSION ")</h2>"
      "<img src='/stream'/><p><a href='/config'>Wi-Fi &amp; Cloud Setup</a> | "
      "<a href='/capture'>/capture</a> | <a href='/status'>/status</a></p></body></html>";
  server.send(200, "text/html", html);
}

void handleConfigGet() {
  closeActiveStream("opening config page");
  String opts = buildScanOptionsHtml();
  server.send(200, "text/html",
              buildConfigHtml(opts, "Connected to <b>" + WiFi.SSID() + "</b> (" + WiFi.localIP().toString() + "). Add a new Wi-Fi or set Cloud URL below."));
}

void handleConfigSave() {
  String nSsid = server.arg("ssid"); nSsid.trim();
  String nPass = server.arg("pass");
  if (nSsid.length() > 0) saveWifiToNVS(nSsid, nPass);
  saveCloudToNVS(server.arg("cloud_url"), server.arg("cloud_tok"), server.arg("cloud_sid"));
  server.send(200, "text/html", "<h2>Saved! Restarting BlindAssist Glasses...</h2>");
  delay(600);
  ESP.restart();
}

void handleStream() {
  closeActiveStream("replaced by new client");
  streamClient = server.client();
  streamClient.setNoDelay(true);
  streamClient.setTimeout(2);
  streamClient.print(
      "HTTP/1.1 200 OK\r\n"
      "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n"
      "Cache-Control: no-cache, no-store, must-revalidate\r\n"
      "Pragma: no-cache\r\n"
      "Connection: keep-alive\r\n\r\n");
  streamActive = true;
  lastStreamFrameMs = 0;
}

void serviceStreamFrame() {
  if (!streamActive) return;
  if (!streamClient.connected() || WiFi.status() != WL_CONNECTED) {
    closeActiveStream("client or Wi-Fi disconnected");
    return;
  }
  uint32_t now = millis();
  if (FRAME_DELAY_MS > 0 && lastStreamFrameMs != 0 && (now - lastStreamFrameMs) < FRAME_DELAY_MS) return;
  lastStreamFrameMs = now;

  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    camFailStreak++;
    if (camFailStreak >= 15) {
      Serial.println("[RECOVERY] Camera stalled — restarting");
      delay(200);
      ESP.restart();
    }
    return;
  }
  camFailStreak = 0;

  if (fb->format != PIXFORMAT_JPEG) {
    esp_camera_fb_return(fb);
    return;
  }

  const size_t jpgLen = fb->len;
  char hdrBuf[96];
  int hdrLen = snprintf(hdrBuf, sizeof(hdrBuf),
                        "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n",
                        (unsigned int)jpgLen);

  size_t w1 = streamClient.write((const uint8_t *)hdrBuf, hdrLen);
  size_t w2 = streamClient.write(fb->buf, jpgLen);
  size_t w3 = streamClient.write((const uint8_t *)"\r\n", 2);
  esp_camera_fb_return(fb);

  if (w1 != (size_t)hdrLen || w2 != jpgLen || w3 != 2) {
    writeFailCount++;
    closeActiveStream("socket write failed");
    return;
  }
  frameCount++;
}

void serviceOptionalCloudUpload() {
  if (streamActive) return; // Don't compete with LAN MJPEG stream if laptop is pulling directly
  if (cloudBaseUrl.length() < 8 || cloudDeviceToken.length() < 4) return;
  uint32_t now = millis();
  if (now < cloudBackoffUntilMs || (now - lastCloudUploadMs) < CLOUD_INTERVAL_MS) return;
  lastCloudUploadMs = now;

  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    camFailStreak++;
    if (camFailStreak >= 15) ESP.restart();
    return;
  }
  camFailStreak = 0;
  const size_t jpgLen = fb->len;

  String url = cloudBaseUrl + "/api/analyze";
  cloudHttp.setReuse(true);
  cloudHttp.setTimeout(5000);
  bool ok = false;
  if (url.startsWith("https://")) {
    if (!cloudTlsPrepared) {
      cloudTlsClient.setInsecure();
      cloudTlsClient.setTimeout(5);
      cloudTlsPrepared = true;
    }
    ok = cloudHttp.begin(cloudTlsClient, url);
  } else {
    cloudPlainClient.setTimeout(5);
    ok = cloudHttp.begin(cloudPlainClient, url);
  }
  if (!ok) {
    esp_camera_fb_return(fb);
    cloudBackoffUntilMs = millis() + 2000;
    return;
  }

  cloudHttp.addHeader("Content-Type", "image/jpeg");
  cloudHttp.addHeader("Connection", "keep-alive");
  cloudHttp.addHeader("X-Device-Token", cloudDeviceToken);
  cloudHttp.addHeader("X-Device-Id", cloudDeviceId);
  cloudHttp.addHeader("X-Session-Id", cloudSessionId);
  int code = cloudHttp.POST(fb->buf, jpgLen);
  if (code <= 0) {
    // Reset stale keep-alive socket cleanly on transport error
    cloudHttp.end();
    if (url.startsWith("https://")) cloudTlsClient.stop();
    else cloudPlainClient.stop();
  }
  esp_camera_fb_return(fb);
  feedWatchdog();

  if (code >= 200 && code < 300) {
    frameCount++;
  } else if (code == 429) {
    cloudBackoffUntilMs = millis() + 2500;
  } else {
    cloudBackoffUntilMs = millis() + 2500;
  }
}

void handleCapture() {
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) { server.send(503, "text/plain", "Camera capture failed"); return; }
  const size_t jpgLen = fb->len;
  server.sendHeader("Content-Disposition", "inline; filename=capture.jpg");
  server.send_P(200, "image/jpeg", (const char *)fb->buf, jpgLen);
  esp_camera_fb_return(fb);
}

void handleStatus() {
  uint32_t uptimeSec = (millis() - startTimeMs) / 1000;
  float fps = (uptimeSec > 0) ? (float)frameCount / uptimeSec : 0.0f;
  sensor_t *s = esp_camera_sensor_get();
  String res = "unknown";
  if (s) {
    switch (s->status.framesize) {
      case FRAMESIZE_QQVGA: res = "QQVGA(160x120)"; break;
      case FRAMESIZE_QVGA:  res = "QVGA(320x240)";  break;
      case FRAMESIZE_HVGA:  res = "HVGA(480x320)";  break;
      case FRAMESIZE_VGA:   res = "VGA(640x480)";   break;
      case FRAMESIZE_SVGA:  res = "SVGA(800x600)";  break;
      default: res = "other";
    }
  }
  String json = "{";
  json += "\"status\":\"ok\",";
  json += "\"firmware\":\"" FIRMWARE_VERSION "\",";
  json += "\"ssid\":\"" + WiFi.SSID() + "\",";
  json += "\"ip\":\"" + WiFi.localIP().toString() + "\",";
  json += "\"rssi_dbm\":" + String(WiFi.RSSI()) + ",";
  json += "\"resolution\":\"" + res + "\",";
  json += "\"jpeg_quality\":" + String(JPEG_QUALITY) + ",";
  json += "\"stream_active\":" + String(streamActive ? "true" : "false") + ",";
  json += "\"cloud_enabled\":" + String(cloudBaseUrl.length() > 7 ? "true" : "false") + ",";
  json += "\"frames_sent\":" + String(frameCount) + ",";
  json += "\"write_failures\":" + String(writeFailCount) + ",";
  json += "\"uptime_sec\":" + String(uptimeSec) + ",";
  json += "\"avg_fps\":" + String(fps, 2) + ",";
  json += "\"free_heap_bytes\":" + String(ESP.getFreeHeap()) + ",";
  json += "\"psram_found\":" + String(psramFound() ? "true" : "false");
  json += "}";
  server.send(200, "application/json", json);
}

void handleSetResolution() {
  if (!server.hasArg("res")) {
    server.send(400, "text/plain", "Use: QQVGA, QVGA, HVGA, VGA, SVGA");
    return;
  }
  String res = server.arg("res");
  sensor_t *s = esp_camera_sensor_get();
  if (!s) { server.send(500, "text/plain", "Sensor unavailable"); return; }
  framesize_t fs = FRAMESIZE_HVGA;
  if      (res == "QQVGA") fs = FRAMESIZE_QQVGA;
  else if (res == "QVGA")  fs = FRAMESIZE_QVGA;
  else if (res == "HVGA")  fs = FRAMESIZE_HVGA;
  else if (res == "VGA")   fs = FRAMESIZE_VGA;
  else if (res == "SVGA")  fs = FRAMESIZE_SVGA;
  else { server.send(400, "text/plain", "Unknown res"); return; }
  s->set_framesize(s, fs);
  server.send(200, "text/plain", "Resolution set to: " + res);
}

void handleSensor() {
  sensor_t *s = esp_camera_sensor_get();
  if (!s) { server.send(500, "text/plain", "Sensor unavailable"); return; }
  if (server.hasArg("brightness")) s->set_brightness(s, server.arg("brightness").toInt());
  if (server.hasArg("contrast"))   s->set_contrast(s, server.arg("contrast").toInt());
  if (server.hasArg("quality"))    s->set_quality(s, server.arg("quality").toInt());
  if (server.hasArg("hmirror"))    s->set_hmirror(s, server.arg("hmirror").toInt());
  if (server.hasArg("vflip"))      s->set_vflip(s, server.arg("vflip").toInt());
  server.send(200, "text/plain", "OK");
}

void handleFlash() {
  int val = server.hasArg("on") ? server.arg("on").toInt() : 0;
  digitalWrite(FLASH_LED_PIN, val ? HIGH : LOW);
  server.send(200, "text/plain", val ? "Flash ON" : "Flash OFF");
}

// ============================================================
//  Setup & Self-Healing Loop
// ============================================================
void setup() {
  Serial.begin(115200);
  pinMode(FLASH_LED_PIN, OUTPUT);
  digitalWrite(FLASH_LED_PIN, LOW);
  pinMode(STATUS_LED_PIN, OUTPUT);
  digitalWrite(STATUS_LED_PIN, HIGH);

  initWatchdog();
  loadConfigFromNVS();

  cameraReady = initCamera();
  if (!cameraReady) {
    Serial.println("[ERROR] Camera init failed — restarting in 3s");
    for (int i = 0; i < 6; i++) {
      digitalWrite(STATUS_LED_PIN, i % 2);
      feedWatchdog();
      delay(400);
    }
    ESP.restart();
  }

  // Loop until connected: try best known Wi-Fi -> if none visible, open zero-USB setup portal -> repeat!
  while (!connectBestKnownWiFi()) {
    runCaptiveSetupPortal();
    feedWatchdog();
  }

  MDNS.begin("blindassist-esp32cam");
  MDNS.addService("http", "tcp", 80);

  server.on("/",               handleRoot);
  server.on("/config",         HTTP_GET, handleConfigGet);
  server.on("/save_config",    HTTP_POST, handleConfigSave);
  server.on("/stream",         handleStream);
  server.on("/capture",        handleCapture);
  server.on("/status",         handleStatus);
  server.on("/set_resolution", handleSetResolution);
  server.on("/sensor",         handleSensor);
  server.on("/flash",          handleFlash);

  ArduinoOTA.setHostname("blindassist-esp32cam");
  ArduinoOTA.setPassword(OTA_PASSWORD);
  ArduinoOTA.onStart([]() { closeActiveStream("OTA update starting"); });
  ArduinoOTA.begin();

  server.begin();
  startTimeMs = millis();
  lastHeartbeatMs = startTimeMs;

  Serial.printf("[READY] %s | http://%s/stream | http://blindassist-esp32cam.local/config\n",
                FIRMWARE_VERSION, WiFi.localIP().toString().c_str());

  for (int i = 0; i < 3; i++) {
    digitalWrite(STATUS_LED_PIN, LOW);  delay(90);
    digitalWrite(STATUS_LED_PIN, HIGH); delay(90);
  }
}

void loop() {
  feedWatchdog();
  server.handleClient();
  ArduinoOTA.handle();
  serviceStreamFrame();
  serviceOptionalCloudUpload();

  if (WiFi.status() != WL_CONNECTED) {
    closeActiveStream("Wi-Fi lost");
    wifiFailStreak++;
    Serial.printf("[WiFi] Lost (%u/3) — rescanning best known Wi-Fi...\n", wifiFailStreak);
    if (connectBestKnownWiFi()) {
      wifiFailStreak = 0;
    } else if (wifiFailStreak >= 3) {
      Serial.println("[RECOVERY] Wi-Fi lost 3x — opening setup portal / restarting");
      runCaptiveSetupPortal();
      ESP.restart();
    }
  } else {
    wifiFailStreak = 0;
    if (millis() - lastHeartbeatMs >= 8000) {
      lastHeartbeatMs = millis();
      Serial.printf("[OK] SSID=%s IP=%s RSSI=%d Heap=%u Frames=%u Stream=%d\n",
                    WiFi.SSID().c_str(), WiFi.localIP().toString().c_str(),
                    WiFi.RSSI(), ESP.getFreeHeap(), frameCount, streamActive ? 1 : 0);
    }
  }
  delay(2);
}
