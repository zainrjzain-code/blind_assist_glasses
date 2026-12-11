# BlindAssist Cloud-to-Mobile Testing Report

**Date:** 2026-12-08  
**Environment:** Windows 11 (`10.0.26200`), Python `3.14.10` (`C:\Users\Hp\BlindAssist\.venv`), FastAPI `0.165.2`, Piper TTS `1.8.0` (`ur_PK-fasih-medium-model.onnx`), Arduino CLI (`esp32:esp32:esp32cam`).

---

## 1. Automated Verification Summary

| Suite / Check | Command | Result | Details |
|---|---|---|---|
| **Full Python Unit + Cloud E2E Suite** | `python -m unittest discover -s tests -v` | **PASS (`53/53`, `9.603s`)** | 50 pre-existing AI/TTS/scene-graph/combined-detector tests + 3 comprehensive Cloud E2E, security & fault-injection tests. Zero errors, zero warnings. |
| **ESP32-CAM Cloud Firmware v2.0 Compile** | `arduino-cli compile --fqbn esp32:esp32:esp32cam firmware/esp32_cam_cloud` | **PASS (Exit `0`)** | Flash: `990,513 bytes` (`31%` of `3,145,728` max). Dynamic RAM: `51,332 bytes` (`15%` of `327,680` max). Temporary `secrets.h` deleted cleanly after compile (`Test-Path == False`). |

---

## 2. End-to-End & Fault-Injection Scenarios Verified (`tests/test_cloud_e2e.py`)

### A. Full Cloud Pipeline (`test_full_end_to_end_esp32_to_real_piper_to_websocket_to_mobile_wav`)
1. `GET /health` returns `200 OK` (`status: "ok"`).
2. ESP32-CAM calls `POST /api/device/register` and `POST /api/device/heartbeat` with `X-Device-Token` → `200 OK`.
3. Mobile client opens WebSocket `/ws/session/sess-1?token=...` → connected (`total=1`).
4. ESP32-CAM uploads a JPEG frame to `POST /api/analyze` → backend runs AI analysis + **real offline Piper Urdu TTS** (`ur_PK-fasih-medium-model.onnx`, mastered PCM WAV) → `200 OK` with unique `event_id` and HMAC-signed `audio_url`.
5. Mobile receives a small JSON `audio_ready` message over WebSocket (**verified: zero raw audio bytes embedded inside WebSocket message**).
6. Mobile downloads `GET /api/audio/{audio_id}?exp=...&sig=...&session_id=...` → `200 OK`, `Content-Type: audio/wav`, valid WAV header with `> 1000` PCM frames.
7. `GET /api/device/status` reports `online: true` with last-seen timestamp and RSSI.

### B. Security, Auth, Signed URLs & Rate Limiting (`test_security_auth_signed_urls_validation_and_rate_limit`)
- Missing / wrong `X-Device-Token` on `POST /api/analyze` → `401 Unauthorized`.
- Missing / wrong `Authorization: Bearer` on `GET /api/session/status` → `401 Unauthorized`.
- Tampered HMAC signature or expired `exp` timestamp on `GET /api/audio/{audio_id}` → `403 Forbidden`.
- Corrupt (non-JPEG/PNG magic bytes) image upload → `400 Bad Request`.
- Request burst exceeding sliding-window limit → `429 Too Many Requests`.

### C. Failure Modes & Recovery (`test_failure_modes_offline_reconnect_ai_fail_tts_fail_and_priority`)
- **Cloud AI temporary failure:** Returns `503 Service Unavailable` with clear server error log (`AI analysis failed for esp32-02: Simulated cloud AI analysis failure`) and recovers cleanly on the next upload.
- **TTS synthesis failure:** Returns `503 Service Unavailable` with clear error log (`TTS synthesis failed for esp32-02: Simulated TTS synthesis failure`) and recovers cleanly on the next upload.
- **Mobile temporarily loses internet:** Events emitted while mobile WebSocket is disconnected are persisted in SQLite and recovered cleanly via `GET /api/session/status?session_id=...&since_event_id=...` upon reconnect.
- **ESP32-CAM disconnects from Wi-Fi:** Once heartbeat exceeds `BLINDASSIST_DEVICE_OFFLINE_S`, `GET /api/device/status` accurately flips to `online: false`.
- **Duplicate events:** Simulated Android audio queue (`SimulatedAndroidAudioClient`, mirroring `mobile/android_app/src/services/audioQueue.ts`) drops duplicate `event_id` messages so the same clip is never spoken twice.
- **Priority ordering:** `CRITICAL` (`priority=1`) alerts preempt `NAVIGATION` (`priority=3`) items in the playback queue.
- **Missing / expired audio download:** Returns `403` / `404` cleanly without crashing the backend or queue.

---

## 3. Existing Local Stack Regression Check (`50/50 PASS`)

All pre-existing BlindAssist unit tests remain untouched and passing:
- `test_audio.py` (9 tests) — tracking, zones, cooldowns, natural Urdu phrasing
- `test_camera.py` (3 tests) — MJPEG extraction, latest-frame buffer, ARP lookup
- `test_combined_detector.py` (3 tests) — South Asian class canonicalization, rickshaw/rehri Urdu, deduplication
- `test_detection.py` — base64 decoding, enhancement, YOLO detection helpers
- `test_hardening.py` (12+ tests) — Piper fail-fast, speech mastering peak cap, deterministic priority+risk sequence, mute policy, unverified landmark gating
- `test_navigation.py` (8 tests) — `qadam` honesty, Piper pronunciation tuning, critical interrupt
- `test_notebook.py` (1 test) — Colab notebook JSON & no-secrets check
- `test_scene_graph.py` (8 tests) — temporal scene graph edges, crossing vehicle feminine Urdu, simultaneous hazards

---

## 4. Manual / Physical Tests Still Pending (Requires User Hardware & Accounts)

The following items **cannot** be completed automatically from this workstation because no cloud accounts, Node.js toolchain, or physical Android phone/Bluetooth headset are connected here. They are explicitly marked **PENDING** (never fabricated):

| Test | Status | Prerequisite |
|---|---|---|
| Live HTTPS Cloud Deployment (`Cloudflare Tunnel` / `Render Free` / `Oracle Always Free`) | **PENDING** | User selects hosting option and sets `.env` secrets (see `docs/deployment_guide.md`). |
| Native Android APK Build (`mobile/android_app`) | **PENDING** | Install Node.js LTS + sign in to free Expo account + run `eas build -p android --profile preview` (15 free cloud builds/month, no credit card). |
| Physical ESP32-CAM USB Flash & Live HTTPS Upload | **PENDING** | Create `firmware/esp32_cam_cloud/secrets.h` from `.example`, connect ESP32-CAM over USB, flash via Arduino IDE / `arduino-cli`. |
| Physical Android + Bluetooth Headphones Audio Routing | **PENDING** | Pair Bluetooth headphones to Android phone, install APK (or open `/mobile` PWA for initial foreground check), verify audio plays in headphones. |
| Android Screen-Locked & Background Playback (5–10 min walk test) | **PENDING** | Disable OEM Battery Optimization for BlindAssist APK on physical Android device, lock screen, trigger ESP32 upload, verify Urdu speech plays while locked. |
