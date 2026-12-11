# BlindAssist Cloud API Documentation

Base URL: `https://<your-backend-host>` (or `http://127.0.0.1:8000` locally)

## Authentication

- **ESP32-CAM endpoints (`POST /api/device/register`, `POST /api/device/heartbeat`, `POST /api/analyze`):**
  - Header: `X-Device-Token: <value from BLINDASSIST_DEVICE_TOKENS>`
- **Android Companion endpoints (`GET /api/session/status`, `GET /api/device/status`, `WS /ws/session/{session_id}`):**
  - REST Header: `Authorization: Bearer <value from BLINDASSIST_CLIENT_TOKENS>`
  - WebSocket Query Param: `?token=<value from BLINDASSIST_CLIENT_TOKENS>`
- **Audio downloads (`GET /api/audio/{audio_id}`):**
  - Protected by expiring HMAC-SHA256 signature query parameters (`?exp=<unix_ts>&sig=<hex>&session_id=<sid>`).

---

## REST Endpoints

### 1. `GET /health`
Public health check for Render / Docker / uptime monitors.
- **Response (`200 OK`):**
  ```json
  {
    "status": "ok",
    "ai_runtime": "auto",
    "model_id": "yolov8s-worldv2.pt",
    "tts_backend": "piper-offline (ur_PK-fasih-medium-model)",
    "connected_mobile_clients": 1,
    "server_time": 1765180000.0
  }
  ```

### 2. `POST /api/device/register`
Called by ESP32-CAM on startup after Wi-Fi connects.
- **Headers:** `X-Device-Token`
- **Body:**
  ```json
  {
    "device_id": "esp32-glasses-01",
    "session_id": "default-session",
    "firmware_version": "2.0-cloud",
    "resolution": "VGA",
    "rssi_dbm": -52
  }
  ```
- **Response (`200 OK`):** `{"status":"registered","device_id":"esp32-glasses-01","session_id":"default-session","recommended_interval_ms":1500}`

### 3. `POST /api/device/heartbeat`
Sent every ~10 seconds by ESP32-CAM so the Android app displays live Online/Offline status.
- **Headers:** `X-Device-Token`
- **Body:** `{"device_id":"esp32-glasses-01","session_id":"default-session","rssi_dbm":-50,"free_heap_bytes":185000,"uptime_sec":320}`

### 4. `POST /api/analyze`
Uploads a captured JPEG/PNG frame from ESP32-CAM (`<= 2 MB`), runs BlindAssist's existing enhancer + YOLO + tracker + SceneGraphPlanner + Piper Urdu TTS, stores the mastered `.wav`, and pushes a real-time `audio_ready` event over WebSocket.
- **Headers:** `X-Device-Token`, `X-Device-Id`, `X-Session-Id`
- **Body:** Either raw `Content-Type: image/jpeg` bytes (recommended for ESP32-CAM low RAM) OR `multipart/form-data` with field `image`.
- **Rate Limit:** Default `30` requests / `10s` per `device_id` (`429 Too Many Requests` + `Retry-After`).
- **Response (`200 OK` when alert spoken):**
  ```json
  {
    "status": "ok",
    "event_id": "evt_7f4a91bc...",
    "session_id": "default-session",
    "device_id": "esp32-glasses-01",
    "spoken": true,
    "priority": 0,
    "interrupt": true,
    "roman_urdu": "Ruk jayein, bilkul samne banda hai.",
    "urdu_tts": "رک جائیں، بالکل سامنے بندہ ہے۔",
    "audio_id": "aud_9a31c...",
    "audio_url": "https://<host>/api/audio/aud_9a31c...?exp=1765180180&sig=...&session_id=default-session",
    "audio_duration_s": 1.75,
    "delivered_mobile_clients": 1,
    "ai_ms": 148.2,
    "tts_ms": 212.0
  }
  ```
- **Error Codes:** `400` (invalid/oversized image), `401` (bad token), `429` (rate limit), `503` (AI or TTS failure).

### 5. `GET /api/device/status?device_id=<id>`
Returns online status, `last_seen_ago_s`, RSSI, heap, and frame counter.

### 6. `GET /api/session/status?session_id=<sid>&since_event_id=<optional_evt>`
Used by the Android app on startup and right after reconnecting from an internet drop to catch missed events without duplicate playback.

### 7. `GET /api/audio/{audio_id}?exp=<unix>&sig=<hmac>&session_id=<sid>`
Streams the mastered `audio/wav` clip (`22050 Hz`, 16-bit mono, `-10 dBFS` loud RMS, `-0.7 dBFS` peak cap). Returns `403` on expired/tampered signature and `404` after TTL cleanup.

---

## Real-Time WebSocket Channel

### `WSS /ws/session/{session_id}?token=<client_token>`
- **Important:** Audio bytes are **never** embedded inside WebSocket messages; only small JSON notifications with a signed `audio_url` are pushed.
- **Server → Mobile messages:**
  - `{"type":"connected","session_id":"...","devices":[...]}`
  - `{"type":"device_status","device_id":"...","online":true,"last_seen":...,"rssi_dbm":-48}`
  - `{"type":"audio_ready","event_id":"evt_...","priority":0,"interrupt":true,"risk_score":100,"roman_urdu":"...","urdu_tts":"...","audio_id":"aud_...","audio_url":"https://...","audio_duration_s":1.75,"created_at":...}`
  - `{"type":"pong","server_time":...}`
- **Mobile → Server messages:**
  - `{"type":"ping"}` (every 20s keepalive)
  - `{"type":"ack","event_id":"evt_..."}`
