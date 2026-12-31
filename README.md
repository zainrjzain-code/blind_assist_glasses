# BlindAssist | ESP32 CAM Assistive Vision & Offline Urdu Guidance (v7.2)

![ESP32 CAM](https://img.shields.io/badge/Hardware-ESP32_CAM_OV2640-E7352C?style=flat-square&logo=espressif&logoColor=white)
![YOLOv8 Worldv2](https://img.shields.io/badge/Vision-YOLOv8s_Worldv2-00D8FF?style=flat-square&logo=opencv&logoColor=040B16)
![Offline Urdu TTS](https://img.shields.io/badge/Audio-Piper_Offline_Urdu_TTS-10B981?style=flat-square)
![FastAPI & Mobile](https://img.shields.io/badge/Cloud_%26_Mobile-FastAPI_%2B_Expo_Android-009688?style=flat-square&logo=fastapi&logoColor=white)

![BlindAssist Scene Graph Detection and Roman Urdu Guidance](screenshots/scene_graph_detection.jpg)

**Verified Demo Video (With Offline Piper Urdu Voice):** [Watch `media/blind_assist_demo.mp4`](media/blind_assist_demo.mp4)

> [!CAUTION]
> **Experimental Assistive Prototype | Safety Notice:**
> BlindAssist is **NOT** a certified medical or mobility device and must **NEVER** replace a white cane, guide dog, or trained orientation & mobility (O&M) skills. All real-world walking tests must be performed **only in controlled areas with a sighted supervisor**.

## Architecture Split (Hardware Reality)

| Component | Runs On | What It Does |
|---|---|---|
| **ESP32-CAM (AI Thinker + OV2640)** | Embedded ESP32 (`firmware/esp32_camera/esp32_camera.ino`) | Captures OV2640 VGA JPEG frames and serves `/stream`, `/capture`, `/status`, `/set_resolution`, `/sensor` over local Wi-Fi. **Does NOT run YOLO or neural TTS on-chip.** |
| **Host Companion Pipeline** | Windows 11 Host (Python 3.14, CPU-only) | Image enhancement (`v5 Pro`), YOLO object detection (`yolov8s-worldv2.pt @ 448px`), velocity-predicted tracking, Temporal Scene Graph safety planning, and **100% offline Piper Urdu TTS** (`ur_PK-fasih-medium`). |

## Platform & Dependency Notes

- **Tested Host OS:** Windows 11 (`10.0.26200`), Python `3.14.10`, CPU-only (`torch 2.15.0+cpu`).
- **Windows-Only Components:**
  - `audio/priority_speaker.py` uses Windows `winmm.dll` MCI (`waveaudio` / `mpegvideo`) for non-overlapping, zero-cutoff interruptible playback.
  - `run_blindassist.ps1` uses Windows PowerShell.
- **Required Offline Voice Files (fail-fast if missing when `--backend piper`):**
  - `models/piper/ur_PK-fasih-medium-model.onnx`
  - `models/piper/ur_PK-fasih-medium-model.onnx.json`
- **TTS Backend Policy:**
  - `--backend piper` (default): 100% offline, **zero silent online fallback**.
  - `--backend edge`: Optional online proprietary Microsoft Edge TTS (explicit opt-in only).
- **Mute Policy:** Manual mute (`--start-muted` or UI button) silences **ALL** audio including `CRITICAL` alerts until unmuted.

## Safe Defaults & Calibration

- **Direction (`--direction-calibrated`):** Defaults to `False` (uses cautious `"aagay"` until left/right camera orientation is verified on video).
- **Distance (`--calibrated-steps`):** Defaults to `False` (speaks qualitative `"qareeb"` / `"darmiyani faaslay par"` / `"door"` rather than uncalibrated `qadam` counts). Single RGB cameras cannot measure true physical depth.
- **Unverified Landmarks & Path Clear:** Landmarks (`footpath`, `curb`, `stairs`, `pothole`, `crossing`, `door`, `wall`) are gated as unverified by default (emitting generic caution instead of factual claims). Absence of detection never claims a physically safe/clear path.

## Quick Start

1. **First-run verification (muted, video-only | recommended):**
   ```powershell
   .\run_blindassist.ps1 -Ip <ESP32_IP> -StartMuted
   ```
   Open `http://127.0.0.1:8765/`, confirm video orientation, boxes, frame age, and zones, then unmute and enable `Direction Calibrated` only after verifying Left/Right match reality.
2. **Run Offline Human-in-the-Loop Video Review UI:**
   ```powershell
   & "C:\Users\Hp\BlindAssist\.venv\Scripts\python.exe" interface\review_app.py --port 8780
   ```
3. **Run Unit Test Suite:**
   ```powershell
   & "C:\Users\Hp\BlindAssist\.venv\Scripts\python.exe" -m unittest discover -s tests -v
   ```

## ESP32-CAM Firmware Setup (`firmware/esp32_camera/`)

1. Copy `firmware/esp32_camera/secrets.h.example` to `firmware/esp32_camera/secrets.h` (gitignored) and set `WIFI_SSID`, `WIFI_PASSWORD`, and `OTA_PASSWORD`.
2. Flash `esp32_camera.ino` (v1.3 | non-blocking `/stream`, fixed `fb->len` copy before return, password-protected OTA, no wildcard CORS) via USB once; future updates can run over Wi-Fi OTA.
3. **Network Security Note:** The ESP32 HTTP endpoints (`/stream`, `/capture`, `/status`, `/set_resolution`, `/sensor`) are unauthenticated on the local LAN. Use only on a trusted private Wi-Fi network/hotspot, never on public Wi-Fi.

---

## Cloud-to-Mobile Audio System (ESP32-CAM -> Cloud AI + Piper Urdu TTS -> Android Bluetooth)

In addition to the local LAN dashboard above, BlindAssist now includes a complete **Cloud-to-Mobile** communication stack built around genuinely free services and reusing the existing AI + offline Piper Urdu TTS pipeline (`audio/priority_speaker.py`, `camera/image_enhancer.py`, `detection/`, `intelligence/scene_graph.py`):

```text
ESP32-CAM (Wi-Fi / HTTPS)
   -> FastAPI Cloud Backend (backend/)
   -> Existing AI Vision + Piper Urdu TTS (WAV)
   -> Signed WAV Audio URL + Real-Time WebSocket Event
   -> Android Companion App (mobile/android_app/ | React Native Expo)
   -> Phone's Connected Bluetooth Headphones
```

### New Modules & Structure

| Directory / File | Purpose |
|---|---|
| `backend/` | FastAPI HTTPS + WebSocket cloud backend (`POST /api/analyze`, `/api/device/*`, `/api/session/status`, signed `GET /api/audio/{audio_id}`, `WS /ws/session/{session_id}`, plus built-in installable PWA test client at `/mobile`) |
| `mobile/android_app/` | Native React Native (Expo + TypeScript) Android companion app with `expo-audio` background playback, `FOREGROUND_SERVICE_MEDIA_PLAYBACK`, priority audio queue, deduplication, reconnect catch-up, and Bluetooth headphone routing |
| `firmware/esp32_cam_cloud/` | Minimal cloud-upload ESP32-CAM firmware (`v2.0-cloud`: Wi-Fi + OV2640 JPEG capture + HTTPS upload + heartbeat, zero Bluetooth/TTS/hardcoded secrets) |
| `shared/api_contracts/contracts.json` | Canonical REST & WebSocket JSON contract shared by backend, ESP32-CAM, and mobile app |
| `Dockerfile`, `render.yaml`, `.env.example` | Zero-secret deployment configuration for Cloudflare Tunnel, Render Free, or Oracle Cloud Always Free |
| `tests/test_cloud_e2e.py` | End-to-end + fault-injection test suite (real Piper Urdu WAV synthesis, WebSocket delivery, auth, rate limiting, offline catch-up, AI/TTS failure recovery, duplicate suppression) |

### Documentation (`docs/`)

- [Free Services Comparison & Technical Assessment](docs/free_services_comparison.md)
- [System Architecture & Diagrams](docs/architecture.md)
- [REST & WebSocket API Reference](docs/api_documentation.md)
- [Cloud Deployment Guide](docs/deployment_guide.md)
- [Android Companion App Setup & Background Audio Guide](docs/mobile_setup.md)
- [ESP32-CAM Cloud Firmware Integration Guide](docs/esp32_integration.md)
- [Testing Report](docs/testing_report.md)
- [Troubleshooting Guide](docs/troubleshooting.md)

### Start Cloud Backend Locally

```powershell
Copy-Item .env.example .env
# Edit .env and set strong random BLINDASSIST_DEVICE_TOKEN, BLINDASSIST_MOBILE_TOKEN, BLINDASSIST_SIGNING_SECRET
& "C:\Users\Hp\BlindAssist\.venv\Scripts\python.exe" -m uvicorn backend.api.app:app --host 0.0.0.0 --port 8000
```
Then open `http://127.0.0.1:8000/mobile` for instant browser/PWA testing, or connect the native Android app in `mobile/android_app/`.

