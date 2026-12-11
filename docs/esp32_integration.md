# BlindAssist ESP32-CAM Cloud Integration Guide

## What Changed vs Local LAN Firmware

- Your existing local LAN streaming firmware (`firmware/esp32_camera/esp32_camera.ino`) is **unchanged**.
- New minimal cloud-upload firmware is located at:
  - `firmware/esp32_cam_cloud/esp32_cam_cloud.ino`
  - `firmware/esp32_cam_cloud/secrets.h.example`

## Configuration Values You Need to Set

1. Copy `firmware/esp32_cam_cloud/secrets.h.example` to `firmware/esp32_cam_cloud/secrets.h` (this file is gitignored — never push it to GitHub).
2. Fill in these exact fields in `secrets.h`:
   - `WIFI_SSID` / `WIFI_PASSWORD`: Your Android phone hotspot (for outdoor walking) or Wi-Fi router.
   - `WIFI_SSID_2` / `WIFI_PASSWORD_2` *(optional)*: Backup Wi-Fi (e.g., home router).
   - `BACKEND_BASE_URL`: Your deployed HTTPS backend URL (e.g. `https://blindassist-cloud-api.onrender.com` or Cloudflare Tunnel URL, no trailing slash).
   - `DEVICE_ID`: Unique ID for your glasses (e.g. `esp32-glasses-01`).
   - `SESSION_ID`: Must match the `Session ID` entered in your Android Companion App (e.g. `default-session`).
   - `DEVICE_TOKEN`: Must match one of the tokens in `BLINDASSIST_DEVICE_TOKENS` on your cloud backend.
   - `BACKEND_ROOT_CA` *(recommended for production)*: Paste your HTTPS server's Root CA PEM to enable strict TLS certificate pinning instead of `setInsecure()`.

## Flashing to AI Thinker ESP32-CAM

Connect the ESP32-CAM via USB (MB board or FTDI with `IO0` bridged to `GND` during upload) and run:

```powershell
& "C:\Users\Hp\AppData\Local\Programs\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe" compile --fqbn esp32:esp32:esp32cam "C:\Users\Hp\.gemini\antigravity\scratch\BlindAssist\firmware\esp32_cam_cloud"
& "C:\Users\Hp\AppData\Local\Programs\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe" upload -p COM3 --fqbn esp32:esp32:esp32cam "C:\Users\Hp\.gemini\antigravity\scratch\BlindAssist\firmware\esp32_cam_cloud"
```
*(Replace `COM3` with your detected USB port; remove the `IO0-GND` jumper after upload and press `RST`.)*
