# BlindAssist — Initial Technical Assessment & Free Services Comparison (2026)

## 1. Initial Technical Assessment of Existing BlindAssist Project

Before writing any cloud or mobile code, we inspected the entire repository at `C:\Users\Hp\.gemini\antigravity\scratch\BlindAssist`:

| Subsystem | Current Files | Current Implementation & Status | Reuse Plan in Cloud-to-Mobile System |
|---|---|---|---|
| **ESP32-CAM Firmware** | `firmware/esp32_camera/esp32_camera.ino` (v1.4) | Local LAN MJPEG HTTP server (`/stream`, `/capture`, `/status`) on OV2640 VGA (`640x480`). Does **not** yet push images over HTTPS to a cloud API. | Keep local LAN firmware intact; add a clean cloud-upload firmware in `firmware/esp32_cam_cloud/` (`POST /api/device/register`, `POST /api/device/heartbeat`, `POST /api/analyze`). |
| **Image Enhancement** | `camera/image_enhancer.py` (`enhance_esp32_frame`, v6 Crisp) | Working, verified `11–22 ms` light bilateral + CLAHE + unsharp, zero ghosting. | **Reuse directly** inside backend image analysis service. |
| **AI Object Detection** | `detection/yolo_detector.py`, `detection/combined_detector.py`, `yolov8s-worldv2.pt`, `models/pakistan_street/UVH-26-MV-YOLOv11-S.pt` | Working PyTorch/Ultralytics YOLO (`worldv2@320` + optional South Asian `UVH-26` specialist). Requires ~1.2–2.0 GB RAM with PyTorch. | **Reuse directly** on full-RAM hosts (Docker / Cloudflare Tunnel / OCI Always Free) AND support a lightweight **ONNX Runtime** mode (`onnxruntime` already installed, no PyTorch) so it fits inside 512 MB card-free cloud tiers like Render Free. |
| **Tracking & Safety Planner** | `detection/object_tracker.py`, `intelligence/position_estimator.py`, `intelligence/distance_estimator.py`, `intelligence/scene_graph.py` | Working per-session `ObjectTracker` + `TemporalSceneGraph` + `SceneGraphPlanner` (`P0 CRITICAL` → `P3 INFO`, everyday Pakistani Urdu, unverified landmark gating, wide-box corridor overlap). | **Reuse directly**, managed per `device_id` / `session_id` in the cloud backend. |
| **Text-to-Speech (TTS)** | `audio/urdu_navigator_tts.py`, `audio/priority_speaker.py`, `models/piper/ur_PK-fasih-medium-model.onnx` (+ `.json`) | Working offline open-source **Piper** Urdu TTS (`ur_PK-fasih-medium`, MIT voice / GPLv3 runtime) + `tune_urdu_for_piper()` + `master_speech_pcm()` (`-10 dBFS` loud RMS, `-0.7 dBFS` soft-limiter cap, `22050 Hz` 16-bit mono WAV). Currently plays on Windows speakers via `winmm.dll` MCI. | **Reuse exact Piper synthesis + `master_speech_pcm()`** on Linux/Windows cloud backend to generate mastered `.wav` files, then deliver via expiring HMAC-signed HTTPS URL (`GET /api/audio/{audio_id}`) instead of local Windows `winmm.dll`! |
| **Cloud Backend / Mobile App** | `interface/live_dashboard.py` (local localhost web dashboard only) | **Incomplete / Missing** for cloud-to-mobile: no cloud REST API, no device tokens, no WebSocket push channel to Android, no Android app. | Build `backend/` (FastAPI + WebSocket + signed WAV audio delivery + optional Supabase bridge) and `mobile/android_app/` (React Native Expo Android app + built-in PWA fallback). |
| **Local Machine Tools Checked** | Host Windows 11 | Python 3.14 `.venv` + `docker` installed; `node`, `npm`, `git`, `java`, `adb`, `flutter` are currently not installed locally. | Backend can run & test locally immediately in Python + Docker; Android APK can be built via **Expo EAS Free cloud builds** (15 free Android APK builds/month, zero credit card, zero local Android Studio required!) once Node.js is installed, plus an installable PWA companion works immediately on any Android browser. |

---

## 2. Genuinely Free Cloud, Realtime, Storage & Mobile Services Comparison (Verified Current Policies)

### A. Backend / API Hosting

| Service | Genuinely Free? | Credit Card Required? | Free Tier Limits | Supports YOLO + Piper TTS + WebSockets? | Interruptions / When Limits Exceeded | Verdict |
|---|---|---|---|---|---|---|
| **Render (Free Web Service)** | Yes | **No** | `512 MB RAM`, `0.1 CPU`, `750 hrs/mo`, native HTTPS & WebSockets, custom Docker | **Only with lightweight ONNX mode** (`~280–380 MB RAM`); full PyTorch (`>1.2 GB`) will OOM-crash. | Spins down after **15 min** inactivity (~50–60s cold start); service paused if 750 hrs/mo exhausted. | **Best zero-card cloud host** (when running lightweight ONNX mode) |
| **Cloudflare Tunnel (`cloudflared`) + Your PC/Laptop** | Yes | **No** | Unlimited RAM/CPU (uses your PC), native HTTPS + WebSockets, zero sleep while PC is on | **Yes — full PyTorch + `worldv2` + `UVH-26` + Piper TTS** at full speed! | Stops only when your host PC turns off or sleeps. | **Best zero-card full-PyTorch dev & demo host** |
| **Oracle Cloud (OCI) Always Free** | Yes (Always Free) | **Yes** (identity verification only; $0 if Always Free shapes used) | Up to **4 ARM Ampere OCPU, 24 GB RAM**, 200 GB storage, 10 TB egress/mo | **Yes — full PyTorch + Combined UVH-26 + Piper + WebSockets 24/7** with zero spin-down! | Never sleeps; strict Always Free quota (do not click Upgrade to Paid). | **Best 24/7 production free cloud host** (if user has a verification card) |
| **Vercel (Hobby)** | Yes | No | `2 GB RAM`, `500 MB` Python bundle limit, `60s` max function duration | **No** — PyTorch/OpenCV/Piper exceeds 500 MB bundle, and 60s stateless functions do not hold long-lived mobile WebSockets natively. | Hard timeout at 60s; deployment rejected >500 MB. | **Not suitable** for Python ML + persistent WebSockets |
| **Cloudflare Workers** | Yes | No | `128 MB RAM`, `10 ms` CPU/request, JS/WASM only, `100k req/day` | **No** for Python YOLO + Piper ONNX (cannot run heavy ML in 10ms/128MB). Great for WebSocket edge proxy only. | Hard 10ms CPU kill. | **Not suitable** for ML/TTS backend |
| **Hugging Face Spaces (Docker)** | Hardware free, **but Docker SDK requires PRO ($9/mo)** on current accounts | Yes for PRO | `2 vCPU / 16 GB RAM`, sleeps after 48h | Technically fits RAM, **but Docker Spaces are no longer free for personal Free accounts**. | Paid subscription required for Docker SDK. | **Rejected** (not genuinely free for Docker) |
| **Koyeb / Railway / Cloud Run** | Limited / Usage-based | **Yes** | Koyeb `512 MB` (sleeps 1h); Railway trial only; Cloud Run requires GCP billing card | Card required on all three. | Billing or sleep limits. | **Secondary** (OCI Always Free beats them if card is used) |

### B. Real-Time Communication (Cloud → Android)

| Service | Genuinely Free? | Credit Card? | Free Limits | Continuous Mobile Connection? | Verdict |
|---|---|---|---|---|---|
| **Built-in FastAPI WebSocket (`wss://.../ws/session/{id}`)** | **Yes (included in backend)** | **No** | Bounded only by host RAM/bandwidth; zero vendor message caps | **Yes** — native persistent WebSocket with ping/pong keepalive + reconnect + missed-event catch-up via REST! | **SELECTED (Primary)** — simplest, zero extra accounts, zero vendor quota lock-in |
| **Supabase Realtime** | Yes | **No** | `200` peak concurrent connections, `2M` messages/mo, `256 KB` max payload; pauses after **7 days** of zero activity | Yes (Broadcast / Postgres Changes), good optional bridge if scaling beyond 1 backend instance. | **SELECTED (Optional Cloud Bridge)** via `.env` |
| **Cloudflare Durable Objects** | Paid Workers feature for full usage | Yes for paid overage | Limited free preview quotas | Overkill when FastAPI WebSocket runs natively on the backend. | Not needed |

### C. Database & Audio File Storage

| Service | Genuinely Free? | Credit Card? | Free Limits | Audio Delivery Suitability | Verdict |
|---|---|---|---|---|---|
| **Backend Ephemeral Audio Store + HMAC-Signed URLs (`GET /api/audio/{id}`)** + **SQLite** | **Yes** | **No** | Automatic TTL cleanup (`120s`), WAV clips are ~60–150 KB each (<20 MB total active) | **Excellent** — lowest latency (zero extra S3 upload hop!), signed expiring URLs, works offline/LAN/cloud identically! | **SELECTED (Primary)** — fast, zero card, zero extra network hop |
| **Supabase Free (Postgres + Storage)** | Yes | **No** | `500 MB` Postgres, `1 GB` Storage, `5 GB` egress/mo; pauses after 7 days idle | Good for persistent device registry + optional cloud storage signed URLs. | **SELECTED (Optional Persistence Adapter)** |
| **Cloudflare R2** | Free tier (`10 GB`, $0 egress) | **YES (Credit Card Mandatory)** | `10 GB` storage, `1M` Class A, `10M` Class B; auto-bills overages | Good if card is available, **violates no-credit-card preference**. | **Rejected** (mandatory credit card) |

### D. Android Companion App Framework

| Option | Genuinely Free? | Background Audio (Screen Locked)? | Bluetooth Headphone Routing? | Local Build Needed? | Verdict |
|---|---|---|---|---|---|
| **React Native + Expo (`expo-audio` + Android Foreground Service)** | **Yes** (Expo EAS Free = **15 free Android APK builds/mo, NO credit card!**) | **Yes** (via native dev/APK build with `FOREGROUND_SERVICE_MEDIA_PLAYBACK` + `WAKE_LOCK`, **not** Expo Go) | **Yes** — Android automatically routes media playback to connected Bluetooth headphones | **No!** EAS cloud builds APK without local Android Studio | **SELECTED (Primary Native Android App)** |
| **Installable PWA (`/mobile` served by backend)** | **Yes** | **Limited** (Android Chrome suspends JS timers/WebSockets minutes after screen lock) | Yes while screen is awake | None (open URL in Chrome) | **SELECTED (Instant Zero-Install Test Companion)** alongside the real Expo Android app |
| **Flutter** | Yes | Yes (`audio_service`) | Yes | Requires local Flutter + Android SDK (~8 GB) | Heavier setup; Expo EAS cloud APK is much easier on this machine |

---

## 3. Final Selected Architecture & Why

1. **Unified Cloud Backend (`backend/` — FastAPI + Uvicorn + Native WebSocket + SQLite + Signed Audio Store):**
   - **Reuses 100% of your working BlindAssist AI (`camera/image_enhancer.py`, `detection/`, `intelligence/scene_graph.py`) and existing loud everyday Urdu Piper TTS (`audio/urdu_navigator_tts.py`, `audio/priority_speaker.py` + `ur_PK-fasih-medium-model.onnx`)** with zero unnecessary rewrites.
   - **Dual deployment fit:**
     - Runs with **full PyTorch + `worldv2` + `UVH-26` + Piper** via **Cloudflare Tunnel (`$0`, no card, zero sleep)** or **Oracle Cloud Always Free (`24 GB RAM`, `$0`)**.
     - Also supports **lightweight ONNX mode** (`AI_RUNTIME=onnx`, `< 400 MB RAM`) for **Render Free (`512 MB RAM`, `$0`, no card)**.
   - **No audio blobs in WebSocket messages:** WebSocket sends a tiny JSON event (`event_id`, `priority`, `interrupt`, `roman_urdu`, `urdu_tts`, `audio_url` signed with HMAC-SHA256 + expiry); mobile downloads the `.wav` from `GET /api/audio/{audio_id}` and plays it.
   - **Optional Supabase Adapter:** Plug in `SUPABASE_URL` + `SUPABASE_SERVICE_KEY` in `.env` whenever you want cloud Postgres/Realtime/Storage mirroring.
2. **Native Android Companion App (`mobile/android_app/` — React Native + Expo + TypeScript):**
   - Uses `expo-audio` with `enableBackgroundPlayback: true`, Android `FOREGROUND_SERVICE_MEDIA_PLAYBACK`, `WAKE_LOCK`, `POST_NOTIFICATIONS`, and `BLUETOOTH_CONNECT`.
   - Implements priority audio queue (CRITICAL interrupts lower priority cleanly), duplicate `event_id` suppression, automatic WebSocket reconnect + REST catch-up, failed download retry, and Bluetooth output routing.
   - Builds installable `.apk` via **Expo EAS Free** (no credit card, no local Android Studio needed).
3. **Minimal Cloud-Upload ESP32-CAM Firmware (`firmware/esp32_cam_cloud/esp32_cam_cloud.ino`):**
   - Captures VGA JPEG → uploads over HTTPS (`POST /api/analyze`) with `X-Device-Token` → sends periodic `POST /api/device/heartbeat` → zero Bluetooth, zero TTS, zero hardcoded secrets.
