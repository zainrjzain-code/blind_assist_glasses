# BlindAssist Cloud-to-Mobile Troubleshooting Guide

| Symptom | Most Likely Cause | Exact Fix |
|---|---|---|
| ESP32 serial prints `HTTP 401` | `DEVICE_TOKEN` in `firmware/esp32_cam_cloud/secrets.h` does not match `BLINDASSIST_DEVICE_TOKENS` in `.env` | Copy the exact token into both places; remove extra quotes/spaces. |
| ESP32 serial prints `HTTP 429` | Capture rate exceeds `BLINDASSIST_RATE_LIMIT_MAX_REQ` | Increase `CAPTURE_INTERVAL_MS` to `1500–2000` ms or raise `BLINDASSIST_RATE_LIMIT_MAX_REQ` in `.env`. |
| Android app shows `4401 Unauthorized` | Wrong `Mobile Client Token` | Match `BLINDASSIST_CLIENT_TOKENS` on the backend. |
| Mobile receives event but audio fails (`403`) | Signed audio URL expired (`BLINDASSIST_SIGNED_URL_TTL_S`) or phone clock skewed | Increase `BLINDASSIST_SIGNED_URL_TTL_S=300` and confirm automatic network time is enabled on Android. |
| Mobile audio stops 1–2 minutes after screen locks | Running in Expo Go / Chrome PWA, or Android OEM battery killer | Build native `.apk` via `eas build -p android --profile preview` AND set **Settings → Apps → BlindAssist → Battery → Unrestricted**. |
| Audio plays from phone speaker instead of Bluetooth headphones | Headphones connected only for Calls (HFP), not Media Audio (A2DP) | Open Android Bluetooth settings for your headset and ensure **Media audio** toggle is ON. |
| Render Free container crashes with OOM (`512 MB`) | Both PyTorch models loaded simultaneously | Keep `BLINDASSIST_SPECIALIST_MODEL` empty on Render Free, or host full combined PyTorch stack on Cloudflare Tunnel / Oracle Cloud Always Free (24 GB RAM). |
| Cloud returns `503 TTS synthesis error` | Missing `models/piper/ur_PK-fasih-medium-model.onnx` or `.onnx.json` | Ensure both files exist at `BLINDASSIST_PIPER_MODEL` (and `.json` alongside it). |
