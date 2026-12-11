# BlindAssist Cloud Backend — Deployment & Environment Guide

## 1. Environment Variables (`.env`)

Copy `.env.example` to `.env` (never commit `.env` to GitHub) and generate strong secrets:

```powershell
& "C:\Users\Hp\BlindAssist\.venv\Scripts\python.exe" -c "import secrets; print('DEVICE:', secrets.token_urlsafe(24)); print('CLIENT:', secrets.token_urlsafe(24)); print('SIGN:', secrets.token_hex(32))"
```

| Variable | Required | Purpose |
|---|---|---|
| `BLINDASSIST_DEVICE_TOKENS` | Yes | Comma-separated secret tokens for ESP32-CAM (`X-Device-Token`) |
| `BLINDASSIST_CLIENT_TOKENS` | Yes | Comma-separated secret tokens for Android app (`Authorization: Bearer`) |
| `BLINDASSIST_SIGNING_SECRET` | Yes | HMAC-SHA256 secret signing temporary `/api/audio/{id}` URLs |
| `BLINDASSIST_PUBLIC_BASE_URL` | Recommended in cloud | Public HTTPS URL (e.g. `https://blindassist-cloud-api.onrender.com`) so signed `audio_url` uses HTTPS |
| `BLINDASSIST_MODEL_ID` | Optional | Default `yolov8s-worldv2.pt` |
| `BLINDASSIST_SPECIALIST_MODEL` | Optional | Optional `models/pakistan_street/UVH-26-MV-YOLOv11-S.pt` (needs ~2 GB RAM; leave empty on 512 MB Render Free) |
| `BLINDASSIST_PIPER_MODEL` | Optional | Default `models/piper/ur_PK-fasih-medium-model.onnx` |
| `SUPABASE_URL` / `SUPABASE_SERVICE_KEY` | Optional | Plug in free Supabase project to mirror audio clips into Supabase Storage |

---

## 2. Run Locally First (Instant Verification)

```powershell
Set-Location "C:\Users\Hp\.gemini\antigravity\scratch\BlindAssist"
& "C:\Users\Hp\BlindAssist\.venv\Scripts\python.exe" -m uvicorn backend.api.app:app --host 0.0.0.0 --port 8000
```

Verify in browser:
- Health check: `http://127.0.0.1:8000/health`
- Built-in Mobile PWA tester: `http://127.0.0.1:8000/mobile`

---

## 3. Free HTTPS Deployment Options (Choose One)

### Option A — Free Instant HTTPS with ZERO Credit Card & Full PyTorch (`Cloudflare Tunnel`)
Best for live testing with full `yolov8s-worldv2.pt + UVH-26 + Piper` and zero 15-minute sleep:
1. Run the FastAPI server locally on port `8000` (command above).
2. Download official `cloudflared` from Cloudflare (free, no account needed for quick tunnel):
   ```powershell
   winget install Cloudflare.cloudflared
   cloudflared tunnel --url http://127.0.0.1:8000
   ```
3. Cloudflare prints a free public HTTPS URL (`https://<random>.trycloudflare.com`) with native WebSockets (`wss://`).
4. Set `BLINDASSIST_PUBLIC_BASE_URL=https://<random>.trycloudflare.com` in `.env`, paste the same URL in ESP32 `secrets.h` and the Android app!

### Option B — Free Cloud Hosting with ZERO Credit Card (`Render Free`)
1. Push your BlindAssist repository to GitHub (confirm `.env` and `secrets.h` are gitignored).
2. Sign in to https://render.com (free account, no credit card).
3. Click **New → Blueprint** and select your repo (`render.yaml` is already configured).
4. Set `BLINDASSIST_DEVICE_TOKENS`, `BLINDASSIST_CLIENT_TOKENS`, and `BLINDASSIST_PUBLIC_BASE_URL` (`https://<your-service>.onrender.com`) in Render's Environment tab.
5. **Important Free-Tier Caveats:**
   - Render Free provides **512 MB RAM** and sleeps after **15 minutes of inactivity** (~50s cold start).
   - Keep `BLINDASSIST_SPECIALIST_MODEL` blank on Render Free so RAM stays within limit.

### Option C — Always-On 24/7 Free Cloud with 24 GB RAM (`Oracle Cloud Always Free`)
Best for 24/7 uninterrupted smart-glasses use with full PyTorch + Combined South Asian UVH-26 model:
1. Create an Oracle Cloud Free Tier VM (`VM.Standard.A1.Flex`, Always Free: up to 4 ARM OCPUs / 24 GB RAM; note: OCI requires a credit card for identity verification only — stay on Always Free shapes so cost stays `$0`).
2. Install Docker + Caddy (automatic Let's Encrypt HTTPS):
   ```bash
   docker build -t blindassist-cloud .
   docker run -d --restart unless-stopped --env-file .env -p 127.0.0.1:8000:8000 blindassist-cloud
   ```
3. Point Caddy to reverse-proxy `https://your-domain` -> `127.0.0.1:8000` (handles HTTPS + WSS automatically).
