# BlindAssist — Cloud-to-Mobile System Architecture

## 1. End-to-End Architecture Diagram

```mermaid
flowchart LR
    subgraph Glasses["Smart Glasses (AI Thinker ESP32-CAM OV2640)"]
        CAM["OV2640 Camera (VGA JPEG)"]
        FW["Cloud Upload Firmware (Wi-Fi + HTTPS)"]
        CAM --> FW
    end

    subgraph Cloud["Cloud Backend (FastAPI + Existing BlindAssist AI & Piper TTS)"]
        API["REST API + Auth + Rate Limiter"]
        AI["Existing Enhancer v6 + YOLO + Tracker + SceneGraph"]
        TTS["Existing Piper Urdu TTS + Loud Master (-10 dBFS)"]
        STORE["Signed Audio Store (WAV + TTL Cleanup) + SQLite / Optional Supabase"]
        WS["WebSocket Hub (/ws/session/{session_id})"]

        API --> AI
        AI --> TTS
        TTS --> STORE
        TTS --> WS
    end

    subgraph Phone["Android Companion App (React Native Expo + Foreground Service)"]
        WSCLIENT["WebSocket Listener + Auto-Reconnect"]
        QUEUE["Priority Queue + Deduplication (event_id)"]
        PLAYER["expo-audio Background Player (Android Media Focus)"]
        BT["Android Audio Router -> Bluetooth Headphones"]

        WSCLIENT --> QUEUE
        QUEUE --> PLAYER
        PLAYER --> BT
    end

    FW -->|"POST /api/device/register\nPOST /api/device/heartbeat\nPOST /api/analyze (JPEG + X-Device-Token)"| API
    WS -->|"WSS JSON event (event_id, priority, signed audio_url)"| WSCLIENT
    PLAYER -->|"GET /api/audio/{audio_id}?exp=&sig="| STORE
```

## 2. Detailed Frame-to-Headphone Data Flow

```mermaid
sequenceDiagram
    participant ESP as ESP32-CAM
    participant API as FastAPI Cloud Backend
    participant AI as Existing AI + SceneGraph
    participant TTS as Existing Piper Urdu TTS
    participant WS as WebSocket Hub
    participant APP as Android App (Screen Locked OK)
    participant BT as Bluetooth Headphones

    ESP->>API: POST /api/device/register (X-Device-Token)
    API-->>ESP: 200 OK {device_id, session_id}

    loop Every capture interval (~1.2s–2.0s)
        ESP->>API: POST /api/analyze (image/jpeg, X-Device-Token)
        API->>AI: enhance_esp32_frame -> YOLO -> ObjectTracker -> SceneGraphPlanner
        alt Actionable safety/navigation alert generated
            AI->>TTS: roman_urdu + urdu_tts + priority (P0..P3)
            TTS->>TTS: Piper ONNX synth + master_speech_pcm (-10 dBFS, -0.7 dBFS cap)
            TTS-->>API: audio_id + signed URL (/api/audio/{id}?exp=&sig=)
            API-->>ESP: 200 OK {event_id, spoken: true, priority, latency_ms}
            API->>WS: Broadcast lightweight JSON event (NO audio bytes inside WS!)
            WS->>APP: {type: "audio_ready", event_id, priority, interrupt, audio_url, roman_urdu}
            APP->>APP: Deduplicate event_id + enqueue (interrupt if P0 CRITICAL)
            APP->>API: GET /api/audio/{audio_id}?exp=&sig=
            API-->>APP: 200 OK audio/wav
            APP->>BT: Play via Android Media Playback Foreground Service
        else No alert needed (scene unchanged / cooldown)
            API-->>ESP: 200 OK {spoken: false, reason}
        end
    end
```

## 3. Core Design Rules & Responsibility Split

- **ESP32-CAM:** Minimal embedded client. Only joins Wi-Fi, captures VGA JPEG, sends HTTPS `POST /api/analyze` + `POST /api/device/heartbeat`, and backs off safely on errors. **No TTS, no Bluetooth, no ML.**
- **Cloud Backend (`backend/`):** Owns all intelligence and speech synthesis by **reusing existing verified modules**:
  - `camera/image_enhancer.py` (`enhance_esp32_frame`)
  - `detection/yolo_detector.py` & `detection/combined_detector.py` (or lightweight ONNX mode on 512 MB hosts)
  - `detection/object_tracker.py` + `intelligence/scene_graph.py` (stateful per `device_id`!)
  - `audio/urdu_navigator_tts.py` + `audio/priority_speaker.py` (`tune_urdu_for_piper`, `master_speech_pcm`, Piper ONNX `ur_PK-fasih-medium-model.onnx`)
- **Android Companion App (`mobile/android_app/`):** Lightweight audio receiver & playback controller. **No local AI or TTS.**
  - Keeps WebSocket alive while screen is locked using an **Android Media Playback Foreground Service** (`FOREGROUND_SERVICE_MEDIA_PLAYBACK` + `WAKE_LOCK`) and prompts user to disable aggressive OEM battery optimization.
  - Android OS automatically routes media audio to connected **Bluetooth headphones** (`playThroughEarpieceAndroid: false`, `shouldDuckAndroid: true`).
  - Handles network drops with exponential backoff + `GET /api/session/status` missed-event catch-up and strict `event_id` deduplication.

## 4. Security Architecture

- **Device & Mobile Auth Tokens:** Configured via environment variables (`BLINDASSIST_DEVICE_TOKENS`, `BLINDASSIST_CLIENT_TOKENS`, `BLINDASSIST_SIGNING_SECRET`) — never hardcoded in firmware or mobile source.
- **Signed Temporary Audio URLs:** Every audio URL carries `?exp=<unix_ts>&sig=<hmac_sha256>` valid for `120 seconds` (configurable), bound to `audio_id` and `session_id`.
- **Rate Limiting & Input Validation:** Per-device sliding-window rate limiter (`429 Too Many Requests`), strict JPEG/PNG magic-byte check, max upload size `2 MB`, automatic audio file TTL cleanup.
- **HTTPS Everywhere:** TLS termination provided by Render / Cloudflare Tunnel / reverse proxy (Caddy/Nginx on OCI).
