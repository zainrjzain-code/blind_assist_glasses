"""BlindAssist Cloud Backend — FastAPI REST + WebSocket Server.

Connects:
  ESP32-CAM (Wi-Fi / HTTPS)
    -> POST /api/device/register
    -> POST /api/device/heartbeat
    -> POST /api/analyze (multipart/form-data OR raw image/jpeg)
    -> Existing BlindAssist AI (Enhancer v6 + YOLO + Tracker + SceneGraph)
    -> Existing Piper Offline Urdu TTS (mastered loud WAV)
    -> Temporary HMAC-Signed WAV Delivery (GET /api/audio/{audio_id}?exp=&sig=)
    -> Real-Time WebSocket Push (WS /ws/session/{session_id}?token=)
    -> Android Companion App (React Native Expo + built-in /mobile PWA fallback)
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import sys
import time
import urllib.request
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import (
    FastAPI,
    Header,
    HTTPException,
    Query,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ai.vision_service import CloudVisionService
from backend.config import CloudConfig, load_cloud_config
from backend.services.esp32_bridge import DecoupledESP32Bridge, SessionFrameStream, resolve_esp32_ip
from backend.services.realtime import SessionRealtimeHub
from backend.services.security import (
    SlidingWindowRateLimiter,
    extract_bearer_token,
    sign_audio_access,
    validate_image_bytes,
    validate_safe_id,
    verify_audio_signature,
    verify_token,
)
from backend.services.store import CloudStateStore
from backend.tts.piper_cloud_service import CloudPiperTTSService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("BlindAssistCloudAPI")


class DeviceRegisterRequest(BaseModel):
    device_id: str = Field(..., min_length=2, max_length=64)
    session_id: str = Field(default="default-session", min_length=2, max_length=64)
    firmware_version: str = Field(default="2.0-cloud", max_length=64)
    resolution: str = Field(default="VGA", max_length=16)
    rssi_dbm: Optional[int] = None


class DeviceHeartbeatRequest(BaseModel):
    device_id: str = Field(..., min_length=2, max_length=64)
    session_id: str = Field(default="default-session", min_length=2, max_length=64)
    rssi_dbm: Optional[int] = None
    free_heap_bytes: Optional[int] = None
    uptime_sec: Optional[int] = None
    battery_pct: Optional[float] = None


PWA_MANIFEST = {
    "name": "BlindAssist Audio Companion",
    "short_name": "BlindAssist",
    "start_url": "/mobile",
    "display": "standalone",
    "background_color": "#0b1220",
    "theme_color": "#22c55e",
    "description": "Cloud-to-Mobile Urdu audio receiver for BlindAssist ESP32-CAM glasses",
}


PWA_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, user-scalable=no" />
<link rel="manifest" href="/mobile/manifest.json" />
<meta name="theme-color" content="#0b1220" />
<title>BlindAssist Companion</title>
<style>
  * { box-sizing: border-box; }
  body { margin:0; padding:14px; background:#0b1220; color:#f1f5f9; font-family:system-ui,-apple-system,sans-serif; max-width:860px; margin-left:auto; margin-right:auto; }
  .card { background:#131c2e; border:1px solid #24334d; border-radius:14px; padding:15px; margin-bottom:14px; }
  h1 { margin:0 0 6px; font-size:21px; color:#4ade80; }
  label { display:block; font-size:12px; color:#94a3b8; margin:8px 0 4px; }
  input[type=text], input[type=password] { width:100%; padding:10px 12px; border-radius:8px; border:1px solid #334155; background:#0f172a; color:#fff; font-size:14px; }
  .row { display:flex; gap:10px; margin-top:10px; flex-wrap:wrap; align-items:center; }
  button { flex:1; min-width:120px; padding:12px 14px; border:none; border-radius:10px; font-size:14px; font-weight:700; cursor:pointer; transition:opacity .15s; }
  button:active { opacity:0.85; }
  .start { background:#22c55e; color:#052e16; }
  .stop { background:#ef4444; color:#fff; }
  .mute { background:#334155; color:#f8fafc; }
  .test { background:#38bdf8; color:#082f49; }
  .photo { background:#a855f7; color:#fff; }
  .cam { background:#f59e0b; color:#1c1917; }
  .esp { background:#14b8a6; color:#042f2e; }
  .pill { display:inline-block; padding:5px 11px; border-radius:999px; font-size:12px; font-weight:600; background:#1e293b; margin:4px 4px 0 0; }
  .ok { color:#4ade80; border:1px solid #166534; }
  .warn { color:#fbbf24; border:1px solid #854d0e; }
  .bad { color:#f87171; border:1px solid #991b1b; }
  .ready-banner { margin-top:10px; padding:10px 12px; border-radius:10px; background:#0f172a; border:1px solid #1e293b; font-size:13px; color:#cbd5e1; }
  .cam-box { position:relative; width:100%; background:#070d18; border:1px solid #1e293b; border-radius:12px; overflow:hidden; min-height:260px; display:flex; align-items:center; justify-content:center; }
  .cam-box img, .cam-box video { width:100%; max-height:420px; object-fit:contain; display:block; }
  .cam-overlay { position:absolute; top:0; left:0; width:100%; height:100%; pointer-events:none; display:none; }
  .cam-placeholder { padding:26px; text-align:center; color:#94a3b8; font-size:14px; line-height:1.6; }
  .cam-badge { position:absolute; top:10px; left:10px; background:rgba(11,18,32,0.85); color:#86efac; padding:5px 10px; border-radius:8px; font-size:12px; font-weight:600; border:1px solid #24334d; }
  .transcript { font-size:21px; font-weight:700; color:#86efac; margin-top:8px; min-height:28px; }
  .urdu { font-size:22px; direction:rtl; text-align:right; color:#e2e8f0; margin-top:6px; min-height:30px; }
  .meta { font-size:12px; color:#94a3b8; margin-top:6px; }
  .note { font-size:12px; color:#94a3b8; line-height:1.45; }
  .history { margin-top:10px; max-height:160px; overflow-y:auto; font-size:12px; border-top:1px solid #1e293b; padding-top:8px; }
  .hist-item { padding:6px 0; border-bottom:1px solid #1e293b; color:#cbd5e1; }
  .hist-time { color:#64748b; margin-right:6px; }
</style>
</head>
<body>
  <div class="card">
    <h1>BlindAssist — Live Camera &amp; Urdu Audio Companion</h1>
    <div class="note">Cloud AI (<span id="modelLabel">YOLO11s @ 480px + Pakistani UVH-26</span>) + Offline Pakistani Urdu Piper TTS -&gt; Real-Time Audio.</div>
    <div style="margin-top:8px;">
      <span class="pill warn" id="cloudPill">Cloud: Connecting...</span>
      <span class="pill" id="camPill">Camera: Off</span>
      <span class="pill" id="espPill">ESP32-CAM: No device yet</span>
      <span class="pill" id="audioPill">Audio: Idle</span>
    </div>
    <div class="ready-banner" id="readyBanner">Tap <b>Start Laptop Webcam</b> or <b>Connect ESP32 IP</b> below to see live camera + AI detection boxes and hear Urdu audio.</div>
  </div>

  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
      <div style="font-size:12px;color:#94a3b8;letter-spacing:.05em;font-weight:700;">LIVE CAMERA &amp; AI DETECTION VIEW</div>
      <div style="font-size:12px;color:#4ade80;" id="fpsMeta">Idle</div>
    </div>
    <div class="cam-box">
      <div class="cam-badge" id="camBadge">No camera feed yet</div>
      <img id="aiFrameImg" alt="Live AI Camera Feed" style="display:none;" />
      <video id="localVideo" autoplay playsinline muted style="display:none;"></video>
      <canvas id="boxOverlay" class="cam-overlay"></canvas>
      <div class="cam-placeholder" id="camPlaceholder">
        <b>Camera screen is ready!</b><br/>
        Click <b>Start Laptop Webcam</b> to test live on your laptop right now,<br/>
        or click <b>Connect ESP32 IP</b> if your ESP32-CAM is powered on,<br/>
        or click <b>Analyze Photo</b> to test any image.
      </div>
    </div>
    <canvas id="captureCanvas" width="640" height="480" style="display:none;"></canvas>

    <div class="row">
      <button class="cam" id="webcamBtn" onclick="toggleWebcam()">Start Laptop Webcam (Live)</button>
      <button class="test" onclick="sendTestAudio()">Test Urdu Voice</button>
      <button class="photo" onclick="document.getElementById('imgPicker').click()">Analyze Photo</button>
      <input id="imgPicker" type="file" accept="image/*" capture="environment" style="display:none" onchange="uploadTestImage(this)" />
    </div>

    <div class="row">
      <input id="espIpInput" type="text" value="auto" placeholder="auto (or IP e.g. 192.168.0.110)" style="flex:1.6;min-width:150px;" />
      <button class="esp" id="espConnectBtn" onclick="startEsp32Bridge()">Auto-Connect ESP32</button>
      <button class="stop" style="flex:0.6;min-width:95px;" onclick="stopEsp32Bridge()">Stop ESP32</button>
    </div>

    <div class="row">
      <select id="modelSelect" style="flex:2;min-width:190px;padding:10px 12px;border-radius:8px;border:1px solid #334155;background:#0f172a;color:#fff;font-size:13px;">
        <option value="yolo11s.pt|480|0.26|1">YOLO11s @ 480px + Pakistani UVH-26 (Best Accuracy)</option>
        <option value="yolo11n.pt|480|0.26|1">YOLO11n @ 480px + Pakistani UVH-26 (Fastest CPU)</option>
        <option value="yolo11s.pt|480|0.26|0">YOLO11s @ 480px Only (Cleanest Indoor)</option>
        <option value="yolov8s-worldv2.pt|416|0.26|1">YOLOv8s-Worldv2 @ 416px + UVH-26</option>
      </select>
      <button class="mute" style="flex:0.8;min-width:120px;background:#0ea5e9;color:#082f49;" onclick="switchModel()">Switch Model</button>
    </div>
  </div>

  <div class="card">
    <div style="font-size:12px;color:#94a3b8;letter-spacing:.04em;font-weight:700;">LATEST URDU GUIDANCE</div>
    <div class="transcript" id="romanText">Waiting for camera or test trigger...</div>
    <div class="urdu" id="urduText"></div>
    <div class="meta" id="metaLine">No audio events yet.</div>
    <audio id="baPlayer" controls playsinline style="width:100%;margin-top:10px;height:36px;"></audio>
    <div class="row" style="margin-top:8px;">
      <label style="display:flex;align-items:center;gap:8px;margin:0;color:#cbd5e1;font-size:13px;cursor:pointer;">
        <input id="localSpeakerChk" type="checkbox" checked style="width:auto;" />
        Also play loud on Windows Laptop Speaker (fixes muted IDE browser tabs)
      </label>
    </div>
    <div class="row">
      <button class="start" id="startBtn" onclick="startSession()">Start / Unlock Audio</button>
      <button class="mute" id="muteBtn" onclick="toggleMute()">Mute: OFF</button>
      <button class="stop" id="stopBtn" onclick="stopSession()">Stop All</button>
    </div>
    <div class="history" id="historyBox"></div>
  </div>

  <div class="card">
    <div style="font-size:12px;color:#94a3b8;letter-spacing:.04em;font-weight:700;">SESSION &amp; AUTH SETTINGS</div>
    <label for="sessionId">Session ID</label>
    <input id="sessionId" type="text" value="default-session" />
    <label for="clientToken">Mobile Client Token</label>
    <input id="clientToken" type="password" placeholder="Enter BLINDASSIST_CLIENT_TOKENS value" />
    <div class="note" style="margin-top:8px;">Mobile app name: <b>BlindAssist</b> (Installable web app here via Chrome "Add to Home screen", or native Android APK in <code>mobile/android_app/</code> for screen-locked background audio).</div>
  </div>

<script>
  let ws = null, active = false, muted = false, queue = [], playing = false, currentAudio = null, currentPrio = 99;
  let lastEventId = '', pingTimer = null;
  let webcamStream = null, webcamTimer = null, webcamBusy = false;
  const seen = new Set();

  function setPill(id, text, cls) {
    const el = document.getElementById(id);
    el.textContent = text;
    el.className = 'pill ' + (cls || '');
  }
  function addLog(msg) {
    const box = document.getElementById('historyBox');
    const div = document.createElement('div');
    div.className = 'hist-item';
    const t = new Date().toLocaleTimeString();
    div.innerHTML = '<span class="hist-time">[' + t + ']</span>' + msg;
    box.prepend(div);
    while (box.children.length > 25) box.removeChild(box.lastChild);
  }
  function savePrefs() {
    localStorage.setItem('ba_session', document.getElementById('sessionId').value.trim());
    localStorage.setItem('ba_token', document.getElementById('clientToken').value.trim());
    localStorage.setItem('ba_espip', document.getElementById('espIpInput').value.trim());
  }
  function unlockAudio() {
    try {
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      ctx.resume();
    } catch (e) {}
  }

  function updateReadyBanner() {
    const b = document.getElementById('readyBanner');
    if (!active) {
      b.textContent = 'Stopped. Click Start Laptop Webcam, Connect ESP32 IP, or Start / Unlock Audio.';
      b.style.borderColor = '#1e293b';
    } else if (ws && ws.readyState === WebSocket.OPEN) {
      b.textContent = muted
        ? 'Connected to Cloud (MUTED — audio playback paused).'
        : 'SYSTEM READY — Cloud connected. Start Laptop Webcam or Connect ESP32 IP to see live AI boxes and hear Urdu audio.';
      b.style.borderColor = muted ? '#854d0e' : '#166534';
    } else {
      b.textContent = 'Connecting to Cloud WebSocket...';
      b.style.borderColor = '#854d0e';
    }
  }

  let streamMode = false;

  function startSmoothStream(label) {
    if (webcamStream) stopWebcam();
    const sid = encodeURIComponent(document.getElementById('sessionId').value.trim() || 'default-session');
    const tok = encodeURIComponent(document.getElementById('clientToken').value.trim());
    if (!tok) return;
    streamMode = true;
    const img = document.getElementById('aiFrameImg');
    img.src = '/api/session/stream?session_id=' + sid + '&token=' + tok + '&t=' + Date.now();
    img.style.display = 'block';
    document.getElementById('localVideo').style.display = 'none';
    document.getElementById('camPlaceholder').style.display = 'none';
    document.getElementById('camBadge').textContent = label || 'ESP32 Smooth Stream (LIVE)';
  }

  function drawWebcamBoxes(detections) {
    const video = document.getElementById('localVideo');
    const ov = document.getElementById('boxOverlay');
    if (!webcamStream || !video.videoWidth) { ov.style.display = 'none'; return; }
    ov.style.display = 'block';
    const rect = video.getBoundingClientRect();
    ov.width = Math.max(1, Math.round(rect.width));
    ov.height = Math.max(1, Math.round(rect.height));
    const ctx = ov.getContext('2d');
    ctx.clearRect(0, 0, ov.width, ov.height);
    // Subtle center corridor guides
    ctx.strokeStyle = 'rgba(100,150,210,0.45)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(ov.width * 0.30, 0); ctx.lineTo(ov.width * 0.30, ov.height);
    ctx.moveTo(ov.width * 0.70, 0); ctx.lineTo(ov.width * 0.70, ov.height);
    ctx.stroke();
    (detections || []).forEach((d) => {
      const [x1, y1, x2, y2] = d.box_norm || [0,0,0,0];
      const px = x1 * ov.width, py = y1 * ov.height;
      const pw = (x2 - x1) * ov.width, ph = (y2 - y1) * ov.height;
      ctx.strokeStyle = '#4ade80';
      ctx.lineWidth = 2.5;
      ctx.strokeRect(px, py, pw, ph);
      const tag = d.label + ' ' + Math.round((d.confidence || 0) * 100) + '%';
      ctx.font = 'bold 13px system-ui,sans-serif';
      const tw = ctx.measureText(tag).width + 10;
      const ty = Math.max(20, py);
      ctx.fillStyle = '#4ade80';
      ctx.fillRect(px, ty - 20, tw, 20);
      ctx.fillStyle = '#052e16';
      ctx.fillText(tag, px + 5, ty - 5);
    });
  }

  function refreshAiFrame(meta) {
    if (webcamStream) {
      if (meta) {
        const dets = meta.detections_count !== undefined ? meta.detections_count : '?';
        const ms = meta.ai_ms !== undefined ? meta.ai_ms : '?';
        document.getElementById('camBadge').textContent = 'Laptop Webcam (30 FPS) | Objects: ' + dets + ' | AI: ' + ms + ' ms';
        document.getElementById('fpsMeta').textContent = '30 FPS Live | AI ' + ms + ' ms';
      }
      return;
    }
    if (streamMode) {
      if (meta && meta.vid_fps) {
        document.getElementById('fpsMeta').textContent =
          'Vid ' + meta.vid_fps + ' FPS | AI ' + (meta.ai_fps || 0) + ' FPS (' + (meta.ai_ms || 0) + 'ms)';
      }
      return;
    }
    const sid = encodeURIComponent(document.getElementById('sessionId').value.trim() || 'default-session');
    const tok = encodeURIComponent(document.getElementById('clientToken').value.trim());
    if (!tok) return;
    if (!window._frameBusy) {
      window._frameBusy = true;
      const url = '/api/session/frame?session_id=' + sid + '&token=' + tok + '&t=' + Date.now();
      const pre = new Image();
      pre.onload = () => {
        const img = document.getElementById('aiFrameImg');
        img.src = url;
        img.style.display = 'block';
        document.getElementById('localVideo').style.display = 'none';
        document.getElementById('boxOverlay').style.display = 'none';
        document.getElementById('camPlaceholder').style.display = 'none';
        window._frameBusy = false;
      };
      pre.onerror = () => { window._frameBusy = false; };
      pre.src = url;
    }
    if (meta) {
      const dets = meta.detections_count !== undefined ? meta.detections_count : '?';
      const ms = meta.ai_ms !== undefined ? meta.ai_ms : '?';
      const src = meta.source || 'AI';
      if (src.startsWith('ESP32')) setPill('camPill', 'Camera: ESP32 Cloud LIVE', 'ok');
      document.getElementById('camBadge').textContent = src + ' | Objects: ' + dets + ' | AI: ' + ms + ' ms';
      document.getElementById('fpsMeta').textContent = 'LIVE (' + ms + ' ms)';
    }
  }

  function updateDevices(devices) {
    if (!Array.isArray(devices) || devices.length === 0) {
      setPill('espPill', 'ESP32-CAM: No device yet', 'warn');
      return;
    }
    const online = devices.find((d) => d.online);
    if (online) {
      const rssi = online.rssi_dbm ? (' (' + online.rssi_dbm + ' dBm)') : '';
      setPill('espPill', 'ESP32-CAM: Online' + rssi, 'ok');
    } else {
      setPill('espPill', 'ESP32-CAM: Offline', 'warn');
    }
  }

  async function playNext() {
    if (playing || queue.length === 0) return;
    queue.sort((a, b) => (a.priority - b.priority) || ((b.risk_score || 0) - (a.risk_score || 0)));
    const job = queue.shift();
    document.getElementById('romanText').textContent = job.roman_urdu || '';
    document.getElementById('urduText').textContent = job.urdu_tts || '';
    document.getElementById('metaLine').textContent =
      'Event ' + job.event_id + ' | Priority P' + job.priority + ' | Audio ' + (job.audio_duration_s || 0) + 's';
    if (muted) {
      setPill('audioPill', 'Audio: Muted', 'warn');
      addLog('[Muted] ' + (job.roman_urdu || job.urdu_tts));
      if (queue.length > 0) playNext();
      return;
    }
    playing = true; currentPrio = job.priority;
    setPill('audioPill', 'Audio: Playing P' + job.priority, 'ok');
    addLog('Speaking (P' + job.priority + '): ' + (job.roman_urdu || job.urdu_tts));
    try {
      const audioSrc = (job.audio_url && job.audio_url.includes('/api/audio/'))
        ? ('/api/audio/' + job.audio_url.split('/api/audio/')[1])
        : job.audio_url;
      // Optional guaranteed Windows Laptop Speaker fallback (for muted IDE webview tabs)
      const isLocal = (location.hostname === '127.0.0.1' || location.hostname === 'localhost');
      const useWinSpk = isLocal && document.getElementById('localSpeakerChk') && document.getElementById('localSpeakerChk').checked;
      if (useWinSpk && job.audio_id) {
        const tok = document.getElementById('clientToken').value.trim();
        fetch('/api/client/play-local?audio_id=' + encodeURIComponent(job.audio_id), {
          method: 'POST',
          headers: { 'Authorization': 'Bearer ' + tok }
        }).catch(() => {});
      }
      const a = document.getElementById('baPlayer');
      currentAudio = a;
      a.src = audioSrc;
      a.volume = 1.0;
      await new Promise((res) => {
        const done = () => { a.onended = null; a.onerror = null; res(); };
        a.onended = done;
        a.onerror = () => { addLog('Audio play error for ' + job.event_id); done(); };
        a.play().catch((err) => {
          addLog('Browser audio muted/blocked — using Laptop Speaker or click Play on audio bar: ' + err.message);
          setTimeout(done, Math.max(1200, Math.round((job.audio_duration_s || 1.5) * 1000)));
        });
      });
    } finally {
      currentAudio = null; playing = false; currentPrio = 99;
      setPill('audioPill', 'Audio: Ready', 'ok');
      if (queue.length > 0) playNext();
    }
  }

  function handleAudioEvent(evt) {
    if (!evt.event_id || seen.has(evt.event_id)) return;
    seen.add(evt.event_id);
    lastEventId = evt.event_id;
    if (seen.size > 200) { const first = seen.values().next().value; seen.delete(first); }
    if (playing && evt.interrupt && evt.priority < currentPrio && currentAudio) {
      currentAudio.pause(); currentAudio.currentTime = 0; currentAudio = null; playing = false;
    }
    queue.push(evt);
    playNext();
  }

  async function catchUpMissed() {
    const sid = encodeURIComponent(document.getElementById('sessionId').value.trim() || 'default-session');
    const tok = document.getElementById('clientToken').value.trim();
    if (!tok) return;
    try {
      const q = lastEventId ? ('&since_event_id=' + encodeURIComponent(lastEventId)) : '';
      const r = await fetch('/api/session/status?session_id=' + sid + q, {
        headers: { 'Authorization': 'Bearer ' + tok }
      });
      if (!r.ok) return;
      const data = await r.json();
      updateDevices(data.devices || []);
      if (lastEventId && Array.isArray(data.recent_events)) {
        data.recent_events.forEach(handleAudioEvent);
      }
    } catch (e) {}
  }

  let wsFailStreak = 0;
  let pollTimer = null;
  let lastFrameTs = 0;

  async function pollCloudOnce() {
    if (!active) return;
    const sid = encodeURIComponent(document.getElementById('sessionId').value.trim() || 'default-session');
    const tok = document.getElementById('clientToken').value.trim();
    if (!tok) return;
    try {
      const q = lastEventId ? ('&since_event_id=' + encodeURIComponent(lastEventId)) : '';
      const r = await fetch('/api/session/status?session_id=' + sid + q, {
        headers: { 'Authorization': 'Bearer ' + tok }
      });
      if (r.status === 401) {
        setPill('cloudPill', 'Cloud: Invalid Token', 'bad');
        return;
      }
      if (!r.ok) return;
      const data = await r.json();
      setPill('cloudPill', 'Cloud: Connected (24/7 Live)', 'ok');
      setPill('audioPill', muted ? 'Audio: Muted' : (playing ? 'Audio: Playing' : 'Audio: Ready'), muted ? 'warn' : 'ok');
      const b = document.getElementById('readyBanner');
      b.textContent = muted
        ? 'Connected to 24/7 Cloud (MUTED).'
        : 'SYSTEM READY — 24/7 Cloud Connected! Live ESP32-CAM frames & Urdu audio sync automatically.';
      b.style.borderColor = muted ? '#854d0e' : '#166534';
      updateDevices(data.devices || []);
      if (data.latest_frame_ts && data.latest_frame_ts !== lastFrameTs && !webcamStream) {
        lastFrameTs = data.latest_frame_ts;
        const m = data.latest_frame_meta || {};
        refreshAiFrame({
          source: data.latest_frame_source || 'ESP32 Cloud',
          detections_count: m.detections_count !== undefined ? m.detections_count : '?',
          ai_ms: m.ai_ms !== undefined ? m.ai_ms : '?',
        });
      }
      if (Array.isArray(data.recent_events) && data.recent_events.length > 0) {
        if (!lastEventId) {
          // On initial page load, mark older history seen and only play newest if < 15s old
          const newest = data.recent_events[data.recent_events.length - 1];
          data.recent_events.forEach((e) => { if (e.event_id) seen.add(e.event_id); });
          lastEventId = newest.event_id || lastEventId;
          if (newest.created_at && (Date.now() / 1000 - newest.created_at) < 15) {
            seen.delete(newest.event_id);
            handleAudioEvent(newest);
          }
        } else {
          data.recent_events.forEach(handleAudioEvent);
        }
      }
    } catch (e) {}
  }

  function startCloudPolling() {
    if (pollTimer) return;
    addLog('Switched to 24/7 Serverless Cloud Live Sync (auto-polling).');
    pollCloudOnce();
    pollTimer = setInterval(pollCloudOnce, 1000);
  }

  function stopCloudPolling() {
    if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
  }

  function connectWS() {
    if (!active) return;
    const sid = encodeURIComponent(document.getElementById('sessionId').value.trim() || 'default-session');
    const tok = encodeURIComponent(document.getElementById('clientToken').value.trim());
    if (!tok) {
      setPill('cloudPill', 'Cloud: Missing Token', 'bad');
      addLog('Please paste your Mobile Client Token first.');
      return;
    }
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    ws = new WebSocket(`${proto}//${location.host}/ws/session/${sid}?token=${tok}`);
    ws.onopen = () => {
      wsFailStreak = 0;
      stopCloudPolling();
      setPill('cloudPill', 'Cloud: Connected', 'ok');
      setPill('audioPill', muted ? 'Audio: Muted' : 'Audio: Ready', muted ? 'warn' : 'ok');
      updateReadyBanner();
      addLog('Connected to real-time WebSocket session.');
      catchUpMissed();
      clearInterval(pingTimer);
      pingTimer = setInterval(() => {
        if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'ping' }));
      }, 15000);
    };
    ws.onmessage = (m) => {
      const msg = JSON.parse(m.data);
      if (msg.type === 'connected') {
        updateDevices(msg.devices || []);
        if (msg.bridge_active) {
          setPill('camPill', 'Camera: ESP32 Smooth', 'ok');
          startSmoothStream('ESP32 (' + (msg.bridge_ip || 'LIVE') + ') Smooth Stream');
        }
      }
      if (msg.type === 'frame_ready') refreshAiFrame(msg);
      if (msg.type === 'audio_ready') handleAudioEvent(msg);
      if (msg.type === 'device_status') {
        const rssi = msg.rssi_dbm ? (' (' + msg.rssi_dbm + ' dBm)') : '';
        setPill('espPill', 'ESP32-CAM: ' + (msg.online ? ('Online' + rssi) : 'Offline'), msg.online ? 'ok' : 'warn');
        if (msg.vid_fps !== undefined) {
          if (msg.online && !streamMode) {
            setPill('camPill', 'Camera: ESP32 Smooth', 'ok');
            startSmoothStream('ESP32 Smooth Stream (LIVE)');
          }
          document.getElementById('fpsMeta').textContent =
            'Vid ' + msg.vid_fps + ' FPS | AI ' + (msg.ai_fps || 0) + ' FPS (' + (msg.ai_ms || 0) + 'ms)';
          document.getElementById('camBadge').textContent =
            'ESP32 LIVE | Objects: ' + (msg.detections_count || 0) + ' | AI: ' + (msg.ai_ms || 0) + 'ms';
        }
      }
    };
    ws.onclose = (ev) => {
      clearInterval(pingTimer);
      if (ev.code === 4401) {
        active = false;
        stopCloudPolling();
        setPill('cloudPill', 'Cloud: Invalid Token (4401)', 'bad');
        addLog('Authentication rejected — check Mobile Client Token.');
        updateReadyBanner();
        return;
      }
      wsFailStreak += 1;
      if (active && wsFailStreak >= 2) {
        startCloudPolling();
        return;
      }
      setPill('cloudPill', active ? 'Cloud: Reconnecting...' : 'Cloud: Stopped', active ? 'warn' : 'bad');
      updateReadyBanner();
      if (active) setTimeout(connectWS, 2500);
    };
  }

  function startSession() {
    savePrefs();
    unlockAudio();
    active = true;
    if (ws) { try { ws.close(); } catch (e) {} }
    connectWS();
    updateReadyBanner();
  }

  function stopWebcam() {
    if (webcamTimer) { clearInterval(webcamTimer); webcamTimer = null; }
    if (webcamStream) {
      webcamStream.getTracks().forEach((t) => t.stop());
      webcamStream = null;
    }
    webcamBusy = false;
    document.getElementById('boxOverlay').style.display = 'none';
    document.getElementById('webcamBtn').textContent = 'Start Laptop Webcam (Live)';
    setPill('camPill', 'Camera: Off', '');
  }

  function stopSession() {
    stopWebcam();
    stopEsp32Bridge();
    stopCloudPolling();
    active = false;
    clearInterval(pingTimer);
    if (ws) { try { ws.close(); } catch (e) {} ws = null; }
    queue = [];
    if (currentAudio) { currentAudio.pause(); currentAudio = null; }
    playing = false;
    setPill('cloudPill', 'Cloud: Stopped', 'bad');
    setPill('audioPill', 'Audio: Idle', '');
    document.getElementById('fpsMeta').textContent = 'Stopped';
    updateReadyBanner();
  }

  function toggleMute() {
    muted = !muted;
    document.getElementById('muteBtn').textContent = muted ? 'Mute: ON' : 'Mute: OFF';
    if (muted && currentAudio) { currentAudio.pause(); currentAudio = null; playing = false; }
    setPill('audioPill', muted ? 'Audio: Muted' : 'Audio: Ready', muted ? 'warn' : 'ok');
    updateReadyBanner();
  }

  async function toggleWebcam() {
    unlockAudio();
    if (webcamStream) {
      stopWebcam();
      addLog('Laptop webcam stopped.');
      return;
    }
    streamMode = false;
    stopEsp32Bridge();
    if (!active) startSession();
    const tok = document.getElementById('clientToken').value.trim();
    if (!tok) { addLog('Paste your Mobile Client Token first.'); return; }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      addLog('Browser camera access unavailable (use http://127.0.0.1:8000 on laptop or HTTPS on mobile).');
      return;
    }
    try {
      webcamStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment', width: 640, height: 480 }, audio: false });
      const video = document.getElementById('localVideo');
      video.srcObject = webcamStream;
      await video.play();
      document.getElementById('aiFrameImg').style.display = 'none';
      video.style.display = 'block';
      document.getElementById('boxOverlay').style.display = 'block';
      document.getElementById('camPlaceholder').style.display = 'none';
      document.getElementById('webcamBtn').textContent = 'Stop Laptop Webcam';
      setPill('camPill', 'Camera: Laptop LIVE (30 FPS)', 'ok');
      document.getElementById('camBadge').textContent = 'Laptop Webcam LIVE — starting AI...';
      addLog('Laptop webcam started (30 FPS live preview + YOLO11s boxes)! If image looks dark/covered, check laptop webcam shutter switch.');
      captureAndSendWebcamFrame();
      webcamTimer = setInterval(captureAndSendWebcamFrame, 900);
    } catch (err) {
      addLog('Webcam error: ' + err.message);
      setPill('camPill', 'Camera: Permission/Error', 'bad');
    }
  }

  async function captureAndSendWebcamFrame() {
    if (!webcamStream || webcamBusy) return;
    const video = document.getElementById('localVideo');
    if (!video.videoWidth || !video.videoHeight) return;
    webcamBusy = true;
    try {
      const canvas = document.getElementById('captureCanvas');
      canvas.width = 640;
      canvas.height = Math.round((video.videoHeight / video.videoWidth) * 640) || 480;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise((res) => canvas.toBlob(res, 'image/jpeg', 0.78));
      if (!blob) return;
      const sid = document.getElementById('sessionId').value.trim() || 'default-session';
      const tok = document.getElementById('clientToken').value.trim();
      const fd = new FormData();
      fd.append('image', blob, 'webcam.jpg');
      fd.append('session_id', sid);
      const r = await fetch('/api/client/test-image?live=true', {
        method: 'POST',
        headers: { 'Authorization': 'Bearer ' + tok },
        body: fd
      });
      if (r.ok) {
        const data = await r.json();
        drawWebcamBoxes(data.detections || []);
        refreshAiFrame({ source: 'Laptop Webcam', detections_count: data.detections_count, ai_ms: data.ai_ms });
        if (data.event && data.delivered_mobile_clients === 0) handleAudioEvent(data.event);
      }
    } catch (e) {
      addLog('Webcam frame upload error: ' + e.message);
    } finally {
      webcamBusy = false;
    }
  }

  async function startEsp32Bridge() {
    savePrefs();
    unlockAudio();
    if (!active) startSession();
    const sid = document.getElementById('sessionId').value.trim() || 'default-session';
    const tok = document.getElementById('clientToken').value.trim();
    const ip = document.getElementById('espIpInput').value.trim() || 'auto';
    if (!tok) { addLog('Enter Mobile Client Token first.'); return; }
    stopWebcam();
    addLog('Connecting smooth MJPEG stream to ESP32-CAM (' + ip + ')...');
    try {
      const r = await fetch('/api/client/esp32-bridge/start?session_id=' + encodeURIComponent(sid) + '&esp32_ip=' + encodeURIComponent(ip), {
        method: 'POST',
        headers: { 'Authorization': 'Bearer ' + tok }
      });
      const data = await r.json();
      if (!r.ok) { addLog('ESP32 connect failed: ' + (data.detail || r.status)); return; }
      if (data.esp32_ip) document.getElementById('espIpInput').value = data.esp32_ip;
      setPill('camPill', 'Camera: ESP32 Smooth', 'ok');
      startSmoothStream('ESP32 (' + (data.esp32_ip || ip) + ') Smooth Stream');
      addLog('ESP32-CAM smooth stream started at ' + (data.esp32_ip || ip) + '!');
    } catch (e) {
      addLog('ESP32 bridge error: ' + e.message);
    }
  }

  async function stopEsp32Bridge() {
    streamMode = false;
    const sid = document.getElementById('sessionId').value.trim() || 'default-session';
    const tok = document.getElementById('clientToken').value.trim();
    if (!tok) return;
    try {
      await fetch('/api/client/esp32-bridge/stop?session_id=' + encodeURIComponent(sid), {
        method: 'POST',
        headers: { 'Authorization': 'Bearer ' + tok }
      });
      setPill('camPill', webcamStream ? 'Camera: Laptop LIVE' : 'Camera: Off', webcamStream ? 'ok' : '');
    } catch (e) {}
  }

  async function switchModel() {
    const tok = document.getElementById('clientToken').value.trim();
    if (!tok) { addLog('Paste Mobile Client Token first.'); return; }
    const val = document.getElementById('modelSelect').value;
    const [mid, sz, conf, spec] = val.split('|');
    addLog('Switching AI model to ' + mid + ' @ ' + sz + 'px...');
    try {
      const r = await fetch(
        '/api/client/switch-model?model_id=' + encodeURIComponent(mid) +
        '&imgsz=' + encodeURIComponent(sz) +
        '&conf=' + encodeURIComponent(conf) +
        '&use_specialist=' + (spec === '1' ? 'true' : 'false'),
        { method: 'POST', headers: { 'Authorization': 'Bearer ' + tok } }
      );
      const data = await r.json();
      if (!r.ok) { addLog('Model switch failed: ' + (data.detail || r.status)); return; }
      const label = mid + ' @ ' + sz + 'px' + (spec === '1' ? ' + Pakistani UVH-26' : '');
      document.getElementById('modelLabel').textContent = label;
      addLog('Active AI model switched -> ' + label);
    } catch (e) {
      addLog('Model switch error: ' + e.message);
    }
  }

  async function sendTestAudio() {
    savePrefs();
    unlockAudio();
    const sid = document.getElementById('sessionId').value.trim() || 'default-session';
    const tok = document.getElementById('clientToken').value.trim();
    if (!tok) { addLog('Paste your Mobile Client Token first.'); return; }
    if (!active) startSession();
    addLog('Requesting real Piper Urdu TTS test audio...');
    try {
      const r = await fetch('/api/client/test-audio?session_id=' + encodeURIComponent(sid), {
        method: 'POST',
        headers: { 'Authorization': 'Bearer ' + tok }
      });
      const data = await r.json();
      if (!r.ok) { addLog('Test audio failed (' + r.status + '): ' + (data.detail || 'error')); return; }
      addLog('Cloud generated WAV (' + data.tts_ms + ' ms) -> delivered to ' + data.delivered_mobile_clients + ' client(s).');
      if (data.delivered_mobile_clients === 0 && data.event) handleAudioEvent(data.event);
    } catch (e) {
      addLog('Test audio request error: ' + e.message);
    }
  }

  async function uploadTestImage(input) {
    const file = input.files && input.files[0];
    input.value = '';
    if (!file) return;
    savePrefs();
    unlockAudio();
    const sid = document.getElementById('sessionId').value.trim() || 'default-session';
    const tok = document.getElementById('clientToken').value.trim();
    if (!tok) { addLog('Paste your Mobile Client Token first.'); return; }
    if (!active) startSession();
    addLog('Uploading photo (' + Math.round(file.size / 1024) + ' KB) for Cloud AI + Urdu TTS...');
    const fd = new FormData();
    fd.append('image', file, file.name || 'frame.jpg');
    fd.append('session_id', sid);
    try {
      const r = await fetch('/api/client/test-image?live=false', {
        method: 'POST',
        headers: { 'Authorization': 'Bearer ' + tok },
        body: fd
      });
      const data = await r.json();
      if (!r.ok) { addLog('Photo analysis failed (' + r.status + '): ' + (data.detail || 'error')); return; }
      refreshAiFrame({ source: 'Photo', detections_count: data.detections_count, ai_ms: data.ai_ms });
      addLog('AI found ' + data.detections_count + ' object(s) in ' + data.ai_ms + ' ms' + (data.spoken ? (' | TTS ' + data.tts_ms + ' ms') : ' (silent)'));
      if (data.event && data.delivered_mobile_clients === 0) handleAudioEvent(data.event);
    } catch (e) {
      addLog('Photo upload error: ' + e.message);
    }
  }

  (function initPrefs() {
    const params = new URLSearchParams(location.search);
    const s = params.get('session') || localStorage.getItem('ba_session') || 'default-session';
    const t = params.get('token') || localStorage.getItem('ba_token') || '';
    const ip = localStorage.getItem('ba_espip') || 'auto';
    document.getElementById('sessionId').value = s;
    document.getElementById('clientToken').value = t;
    document.getElementById('espIpInput').value = ip;
    if (params.get('token')) {
      savePrefs();
      history.replaceState({}, '', location.pathname);
    }
    if (t) {
      active = true;
      connectWS();
      updateReadyBanner();
    } else {
      setPill('cloudPill', 'Cloud: Enter Token', 'warn');
      updateReadyBanner();
    }
    // Instant auto-recovery on mobile screen wake or Wi-Fi/4G switch
    document.addEventListener('visibilitychange', () => {
      if (!document.hidden && active) {
        if (!ws || ws.readyState !== WebSocket.OPEN) connectWS();
        else catchUpMissed();
      }
    });
    window.addEventListener('online', () => {
      if (active && (!ws || ws.readyState !== WebSocket.OPEN)) connectWS();
    });
  })();
</script>
</body>
</html>
"""


def create_app(config: Optional[CloudConfig] = None) -> FastAPI:
    cfg = config or load_cloud_config()
    store = CloudStateStore(
        data_dir=cfg.data_dir,
        audio_ttl_s=cfg.audio_ttl_s,
        device_offline_s=cfg.device_offline_s,
        supabase_url=cfg.supabase_url,
        supabase_service_key=cfg.supabase_service_key,
        supabase_bucket=cfg.supabase_storage_bucket,
    )
    hub = SessionRealtimeHub()
    rate_limiter = SlidingWindowRateLimiter(
        max_requests=cfg.rate_limit_max_req,
        window_s=cfg.rate_limit_window_s,
    )
    vision = CloudVisionService(
        runtime=cfg.ai_runtime,
        model_id=cfg.model_id,
        specialist_model=cfg.specialist_model,
        imgsz=cfg.imgsz,
        conf_threshold=cfg.conf_threshold,
        direction_calibrated=cfg.direction_calibrated,
        calibrated_steps=cfg.calibrated_steps,
        min_confirmed_hits=1,
    )
    tts = CloudPiperTTSService(
        piper_model_path=cfg.piper_model_path,
        cache_dir=cfg.data_dir / "tts_cache",
        mock_mode=(cfg.ai_runtime == "mock"),
    )

    latest_frames: Dict[str, Dict[str, Any]] = {}
    session_streams: Dict[str, SessionFrameStream] = {}
    esp32_bridges: Dict[str, DecoupledESP32Bridge] = {}

    def _get_session_stream(sid: str) -> SessionFrameStream:
        s = session_streams.get(sid)
        if s is None:
            s = SessionFrameStream()
            session_streams[sid] = s
        return s

    async def _start_bridge_for_session(sid: str, resolved_ip: str, base_url: str) -> Dict[str, Any]:
        ip_obj = ipaddress.ip_address(resolved_ip)
        if not (ip_obj.is_private or ip_obj.is_loopback):
            raise ValueError("Only private/LAN IPv4 addresses are allowed for ESP32 bridge")

        old = esp32_bridges.pop(sid, None)
        if old:
            await asyncio.to_thread(old.stop)

        loop = asyncio.get_running_loop()
        stream = _get_session_stream(sid)
        ip_str = str(ip_obj)
        device_id = f"esp32-{ip_str.replace('.', '-')}"
        store.register_device(device_id=device_id, session_id=sid, firmware_version="1.5-smooth-mjpeg-bridge")

        def _handle_status(online: bool, rssi_dbm: Optional[int], metrics: Dict[str, Any]) -> None:
            if online:
                store.touch_device_frame(device_id, sid)
            payload = {
                "type": "device_status",
                "device_id": device_id,
                "session_id": sid,
                "online": online,
                "last_seen": round(time.time(), 2),
                "rssi_dbm": rssi_dbm,
                **metrics,
            }
            asyncio.run_coroutine_threadsafe(hub.broadcast(sid, payload), loop)

        def _handle_alert(v_res, dev_id: str) -> None:
            alert = v_res.alert
            try:
                clip = tts.synthesize(alert.urdu_tts or alert.roman_urdu, int(alert.priority))
            except Exception as exc:
                log.error("ESP32 bridge TTS failed: %s", exc)
                return
            rec = store.store_audio_wav(session_id=sid, wav_bytes=clip.wav_bytes, duration_s=clip.duration_s)
            signed_url = _build_signed_audio_url_from_base(base_url, rec.audio_id, sid, rec.external_url)
            evt = {
                "type": "audio_ready",
                "event_id": f"evt_{uuid.uuid4().hex[:16]}",
                "session_id": sid,
                "device_id": dev_id,
                "priority": int(alert.priority),
                "interrupt": bool(alert.interrupt),
                "risk_score": float(getattr(alert, "risk_score", 0.0)),
                "roman_urdu": alert.roman_urdu,
                "urdu_tts": alert.urdu_tts,
                "audio_id": rec.audio_id,
                "audio_url": signed_url,
                "audio_duration_s": rec.duration_s,
                "reason": alert.reason,
                "created_at": round(time.time(), 3),
            }
            store.record_event(evt)
            asyncio.run_coroutine_threadsafe(hub.broadcast(sid, evt), loop)

        bridge = DecoupledESP32Bridge(
            esp32_ip=ip_str,
            session_id=sid,
            vision=vision,
            frame_stream=stream,
            on_alert=_handle_alert,
            on_status=_handle_status,
        )
        esp32_bridges[sid] = bridge
        esp_status = await asyncio.to_thread(bridge.start)
        return {
            "status": "started",
            "session_id": sid,
            "esp32_ip": ip_str,
            "esp32_url": f"http://{ip_str}/stream",
            "esp32_status": esp_status,
        }

    auto_watcher_task: Optional[asyncio.Task] = None

    async def _esp32_auto_watcher() -> None:
        """Continuously watches ANY Wi-Fi (mDNS + ARP + periodic subnet scan) and auto-connects ESP32-CAM."""
        if cfg.ai_runtime == "mock" or os.environ.get("BLINDASSIST_CLOUD_MODE") == "1" or os.environ.get("SPACE_ID"):
            return
        cycle = 0
        while True:
            try:
                await asyncio.sleep(4.0)
                if "default-session" in esp32_bridges:
                    continue
                cycle += 1
                do_active = (cycle % 3 == 1)
                found_ip = await asyncio.to_thread(resolve_esp32_ip, "auto", do_active)
                if found_ip:
                    log.info("Auto-Watcher detected ESP32-CAM at %s — connecting smooth stream!", found_ip)
                    base_url = cfg.public_base_url or f"http://127.0.0.1:{cfg.port}"
                    await _start_bridge_for_session("default-session", found_ip, base_url)
            except asyncio.CancelledError:
                break
            except Exception:
                pass

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        nonlocal auto_watcher_task
        try:
            vision.load()
        except Exception as exc:
            log.error("Vision startup warning: %s", exc)
        try:
            tts.load()
        except Exception as exc:
            log.error("TTS startup warning: %s", exc)
        auto_watcher_task = asyncio.create_task(_esp32_auto_watcher())
        yield
        if auto_watcher_task:
            auto_watcher_task.cancel()
        for bridge in list(esp32_bridges.values()):
            bridge.stop()
        esp32_bridges.clear()
        store.cleanup_expired_audio()

    app = FastAPI(
        title="BlindAssist Cloud API",
        version="1.0.0",
        description="ESP32-CAM -> Cloud AI + Piper Urdu TTS -> Real-Time Android Companion Audio",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    # Expose services on app.state for clean integration/fault-injection testing
    app.state.config = cfg
    app.state.store = store
    app.state.hub = hub
    app.state.vision = vision
    app.state.tts = tts
    app.state.rate_limiter = rate_limiter

    def _require_device_auth(x_device_token: Optional[str]) -> None:
        if not verify_token(x_device_token, cfg.device_tokens):
            raise HTTPException(status_code=401, detail="Invalid or missing X-Device-Token")

    def _require_client_auth(authorization: Optional[str], query_token: Optional[str] = None) -> None:
        tok = extract_bearer_token(authorization) or (query_token or "").strip()
        if not verify_token(tok, cfg.client_tokens):
            raise HTTPException(status_code=401, detail="Invalid or missing mobile client token")

    def _build_signed_audio_url(request: Request, audio_id: str, session_id: str, external_url: Optional[str]) -> str:
        if external_url:
            return external_url
        exp = int(time.time()) + cfg.signed_url_ttl_s
        sig = sign_audio_access(audio_id, session_id, exp, cfg.signing_secret)
        rel = f"/api/audio/{audio_id}?exp={exp}&sig={sig}&session_id={session_id}"
        if cfg.public_base_url:
            return f"{cfg.public_base_url}{rel}"
        base = str(request.base_url).rstrip("/")
        return f"{base}{rel}"

    @app.get("/")
    async def root_redirect() -> RedirectResponse:
        return RedirectResponse(url="/mobile", status_code=307)

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "ai_runtime": cfg.ai_runtime,
            "model_id": cfg.model_id,
            "specialist_model": cfg.specialist_model or None,
            "tts_backend": tts.active_backend,
            "connected_mobile_clients": hub.total_clients(),
            "server_time": round(time.time(), 2),
        }

    @app.post("/api/device/register")
    async def register_device(
        body: DeviceRegisterRequest,
        x_device_token: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        _require_device_auth(x_device_token)
        try:
            device_id = validate_safe_id(body.device_id, "device_id")
            session_id = validate_safe_id(body.session_id, "session_id")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        status = store.register_device(
            device_id=device_id,
            session_id=session_id,
            firmware_version=body.firmware_version,
            resolution=body.resolution,
            rssi_dbm=body.rssi_dbm,
        )
        await hub.broadcast(
            session_id,
            {
                "type": "device_status",
                "device_id": device_id,
                "session_id": session_id,
                "online": True,
                "last_seen": status.get("last_seen", time.time()),
                "rssi_dbm": body.rssi_dbm,
            },
        )
        return {
            "status": "registered",
            "device_id": device_id,
            "session_id": session_id,
            "server_time": round(time.time(), 2),
            "recommended_interval_ms": 1500,
        }

    @app.post("/api/device/heartbeat")
    async def device_heartbeat(
        body: DeviceHeartbeatRequest,
        x_device_token: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        _require_device_auth(x_device_token)
        try:
            device_id = validate_safe_id(body.device_id, "device_id")
            session_id = validate_safe_id(body.session_id, "session_id")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        status = store.record_heartbeat(
            device_id=device_id,
            session_id=session_id,
            rssi_dbm=body.rssi_dbm,
            free_heap_bytes=body.free_heap_bytes,
            uptime_sec=body.uptime_sec,
            battery_pct=body.battery_pct,
        )
        await hub.broadcast(
            session_id,
            {
                "type": "device_status",
                "device_id": device_id,
                "session_id": session_id,
                "online": True,
                "last_seen": status.get("last_seen", time.time()),
                "rssi_dbm": body.rssi_dbm,
                "free_heap_bytes": body.free_heap_bytes,
            },
        )
        return {"status": "ok", "device": status}

    @app.post("/api/analyze")
    async def analyze_image(
        request: Request,
        x_device_token: Optional[str] = Header(default=None),
        x_device_id: Optional[str] = Header(default="esp32-glasses-01"),
        x_session_id: Optional[str] = Header(default="default-session"),
        force_announce: bool = Query(default=False),
    ) -> Dict[str, Any]:
        _require_device_auth(x_device_token)
        try:
            device_id = validate_safe_id(x_device_id or "esp32-glasses-01", "device_id")
            session_id = validate_safe_id(x_session_id or "default-session", "session_id")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        allowed, retry_after = rate_limiter.allow(f"analyze:{device_id}")
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded for {device_id}; retry in {retry_after}s",
                headers={"Retry-After": str(int(retry_after) + 1)},
            )

        content_type = (request.headers.get("content-type") or "").lower()
        image_bytes = b""
        if "multipart/form-data" in content_type:
            form = await request.form()
            upload = form.get("image")
            if upload is None or not hasattr(upload, "read"):
                raise HTTPException(status_code=400, detail="Missing 'image' file field in multipart body")
            image_bytes = await upload.read()
            if form.get("device_id"):
                device_id = validate_safe_id(str(form.get("device_id")), "device_id")
            if form.get("session_id"):
                session_id = validate_safe_id(str(form.get("session_id")), "session_id")
        else:
            image_bytes = await request.body()

        ok_img, img_err = validate_image_bytes(image_bytes, cfg.max_image_bytes)
        if not ok_img:
            raise HTTPException(status_code=400, detail=img_err)

        store.touch_device_frame(device_id, session_id)

        try:
            v_res = await asyncio.to_thread(
                vision.analyze_image_bytes,
                device_id,
                image_bytes,
                True,
                force_announce,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            log.error("AI analysis failed for %s: %s", device_id, exc)
            raise HTTPException(status_code=503, detail=f"AI analysis error: {exc}")

        frame_meta = None
        if v_res.annotated_jpeg:
            ts = round(time.time(), 3)
            src = f"ESP32 ({device_id})"
            latest_frames[session_id] = {"jpeg": v_res.annotated_jpeg, "ts": ts, "source": src}
            _get_session_stream(session_id).publish(
                v_res.annotated_jpeg,
                source=src,
                meta={"detections_count": v_res.detections_count, "ai_ms": v_res.ai_ms},
            )
            frame_meta = {
                "type": "frame_ready",
                "session_id": session_id,
                "ts": ts,
                "source": src,
                "detections_count": v_res.detections_count,
                "ai_ms": v_res.ai_ms,
            }

        alert = v_res.alert
        dev_status_evt = {
            "type": "device_status",
            "device_id": device_id,
            "session_id": session_id,
            "online": True,
            "last_seen": round(time.time(), 2),
            "ai_ms": v_res.ai_ms,
            "detections_count": v_res.detections_count,
        }
        if not (alert.should_speak and (alert.urdu_tts or alert.roman_urdu)):
            await hub.broadcast(session_id, dev_status_evt)
            if frame_meta:
                await hub.broadcast(session_id, frame_meta)
            return {
                "status": "ok",
                "event_id": None,
                "session_id": session_id,
                "device_id": device_id,
                "spoken": False,
                "reason": alert.reason,
                "detections_count": v_res.detections_count,
                "detections": v_res.detections_summary,
                "ai_ms": v_res.ai_ms,
            }

        try:
            clip = await asyncio.to_thread(
                tts.synthesize,
                alert.urdu_tts or alert.roman_urdu,
                int(alert.priority),
            )
        except Exception as exc:
            log.error("TTS synthesis failed for %s: %s", device_id, exc)
            raise HTTPException(status_code=503, detail=f"TTS synthesis error: {exc}")

        rec = store.store_audio_wav(
            session_id=session_id,
            wav_bytes=clip.wav_bytes,
            duration_s=clip.duration_s,
        )
        signed_url = _build_signed_audio_url(request, rec.audio_id, session_id, rec.external_url)
        event_id = f"evt_{uuid.uuid4().hex[:16]}"
        created_at = round(time.time(), 3)

        event_payload = {
            "type": "audio_ready",
            "event_id": event_id,
            "session_id": session_id,
            "device_id": device_id,
            "priority": int(alert.priority),
            "interrupt": bool(alert.interrupt),
            "risk_score": float(getattr(alert, "risk_score", 0.0)),
            "roman_urdu": alert.roman_urdu,
            "urdu_tts": alert.urdu_tts,
            "audio_id": rec.audio_id,
            "audio_url": signed_url,
            "audio_duration_s": rec.duration_s,
            "reason": alert.reason,
            "created_at": created_at,
        }
        store.record_event(event_payload)
        delivered_clients = await hub.broadcast(session_id, event_payload)
        await hub.broadcast(session_id, dev_status_evt)
        if frame_meta:
            await hub.broadcast(session_id, frame_meta)

        return {
            "status": "ok",
            "event_id": event_id,
            "session_id": session_id,
            "device_id": device_id,
            "spoken": True,
            "priority": int(alert.priority),
            "interrupt": bool(alert.interrupt),
            "roman_urdu": alert.roman_urdu,
            "urdu_tts": alert.urdu_tts,
            "audio_id": rec.audio_id,
            "audio_url": signed_url,
            "audio_duration_s": rec.duration_s,
            "delivered_mobile_clients": delivered_clients,
            "detections_count": v_res.detections_count,
            "detections": v_res.detections_summary,
            "ai_ms": v_res.ai_ms,
            "tts_ms": clip.synth_ms,
        }

    @app.get("/api/device/status")
    async def get_device_status(
        device_id: str = Query(...),
        authorization: Optional[str] = Header(default=None),
        x_device_token: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        # Allow either authenticated mobile client or authenticated device
        if not (
            verify_token(extract_bearer_token(authorization), cfg.client_tokens)
            or verify_token(x_device_token, cfg.device_tokens)
        ):
            raise HTTPException(status_code=401, detail="Unauthorized")
        device = store.get_device_status(validate_safe_id(device_id, "device_id"))
        if device is None:
            raise HTTPException(status_code=404, detail=f"Device '{device_id}' not found")
        return {"status": "ok", "device": device}

    @app.get("/api/session/status")
    async def get_session_status(
        session_id: str = Query(default="default-session"),
        since_event_id: str = Query(default=""),
        authorization: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        _require_client_auth(authorization, token)
        sid = validate_safe_id(session_id, "session_id")
        devices = store.get_session_devices(sid)
        events = store.get_recent_events(sid, limit=10, since_event_id=since_event_id)
        lf = latest_frames.get(sid) or {}
        st = session_streams.get(sid)
        _, _, st_meta = st.get_latest() if st is not None else (None, 0, {})
        return {
            "status": "ok",
            "session_id": sid,
            "connected_mobile_clients": hub.client_count(sid),
            "any_device_online": any(d["online"] for d in devices),
            "devices": devices,
            "recent_events": events,
            "latest_frame_ts": lf.get("ts", 0),
            "latest_frame_source": lf.get("source", ""),
            "latest_frame_meta": st_meta,
            "server_time": round(time.time(), 2),
        }

    @app.get("/api/audio/{audio_id}")
    async def download_audio(
        audio_id: str,
        exp: int = Query(...),
        sig: str = Query(...),
        session_id: str = Query(...),
    ):
        aid = validate_safe_id(audio_id, "audio_id")
        sid = validate_safe_id(session_id, "session_id")
        ok_sig, err_msg = verify_audio_signature(aid, sid, exp, sig, cfg.signing_secret)
        if not ok_sig:
            raise HTTPException(status_code=403, detail=err_msg)
        rec = store.get_audio_record(aid)
        if rec is None or rec.session_id != sid:
            raise HTTPException(status_code=404, detail="Audio clip expired or not found")
        head = b""
        try:
            with open(rec.file_path, "rb") as fp:
                head = fp.read(4)
        except Exception:
            pass
        is_wav = (head == b"RIFF")
        return FileResponse(
            path=str(rec.file_path),
            media_type="audio/wav" if is_wav else "audio/mpeg",
            filename=f"{aid}.{'wav' if is_wav else 'mp3'}",
            headers={"Cache-Control": f"private, max-age={cfg.audio_ttl_s}"},
        )

    @app.websocket("/ws/session/{session_id}")
    async def session_websocket(
        ws: WebSocket,
        session_id: str,
        token: Optional[str] = Query(default=None),
    ) -> None:
        auth_tok = token or extract_bearer_token(ws.headers.get("authorization"))
        if not verify_token(auth_tok, cfg.client_tokens):
            await ws.close(code=4401, reason="Unauthorized mobile token")
            return
        try:
            sid = validate_safe_id(session_id, "session_id")
        except ValueError:
            await ws.close(code=4400, reason="Invalid session_id")
            return

        await hub.connect(sid, ws)
        try:
            devices = store.get_session_devices(sid)
            br = esp32_bridges.get(sid)
            await ws.send_json(
                {
                    "type": "connected",
                    "session_id": sid,
                    "server_time": round(time.time(), 2),
                    "devices": devices,
                    "bridge_active": br is not None,
                    "bridge_ip": br.esp32_ip if br is not None else None,
                }
            )
            while True:
                raw_msg = await ws.receive_json()
                mtype = str(raw_msg.get("type", "")).lower()
                if mtype == "ping":
                    await ws.send_json({"type": "pong", "server_time": round(time.time(), 2)})
                elif mtype == "ack":
                    pass
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            log.debug("WebSocket session '%s' closed: %s", sid, exc)
        finally:
            await hub.disconnect(sid, ws)

    @app.get("/")
    async def root_redirect() -> RedirectResponse:
        return RedirectResponse(url="/mobile", status_code=302)

    ALLOWED_MODELS = {
        "yolo11s.pt",
        "yolo11n.pt",
        "yolov8s-worldv2.pt",
    }

    @app.post("/api/client/switch-model")
    async def client_switch_model(
        model_id: str = Query(default="yolo11s.pt"),
        imgsz: int = Query(default=480, ge=256, le=640),
        conf: float = Query(default=0.26, ge=0.15, le=0.75),
        use_specialist: bool = Query(default=True),
        authorization: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        _require_client_auth(authorization, token)
        mid = model_id.strip()
        if mid not in ALLOWED_MODELS:
            raise HTTPException(status_code=400, detail=f"Unsupported model_id. Allowed: {sorted(ALLOWED_MODELS)}")
        info = await asyncio.to_thread(vision.switch_model, mid, imgsz, conf, use_specialist)
        return {
            "status": "ok",
            "model_id": vision.model_id,
            "imgsz": vision.imgsz,
            "conf_threshold": vision.conf_threshold,
            "specialist_model": vision.specialist_model or None,
            "device_info": info,
        }

    @app.post("/api/client/play-local")
    async def client_play_local(
        request: Request,
        audio_id: str = Query(...),
        authorization: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        """Play synthesized WAV directly through Windows Laptop Speaker (localhost requests only)."""
        _require_client_auth(authorization, token)
        client_host = request.client.host if request.client else ""
        if client_host not in ("127.0.0.1", "::1", "localhost"):
            raise HTTPException(status_code=403, detail="Local speaker playback allowed from localhost only")
        aid = validate_safe_id(audio_id, "audio_id")
        rec = store.get_audio_record(aid)
        if rec is None or not rec.file_path.is_file():
            raise HTTPException(status_code=404, detail="Audio clip not found")
        try:
            import winsound

            winsound.PlaySound(str(rec.file_path), winsound.SND_FILENAME | winsound.SND_ASYNC)
            return {"status": "playing_local", "audio_id": aid}
        except Exception as exc:
            return {"status": "skipped", "detail": str(exc)}

    @app.post("/api/client/test-audio")
    async def client_test_audio(
        request: Request,
        session_id: str = Query(default="default-session"),
        authorization: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        _require_client_auth(authorization, token)
        sid = validate_safe_id(session_id, "session_id")
        allowed, retry_after = rate_limiter.allow(f"test_audio:{sid}")
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded; retry in {retry_after}s",
            )
        roman = "BlindAssist tayar hai, awaz bilkul saaf aa rahi hai"
        urdu = "بلائنڈ اسسٹ تیار ہے، آواز بالکل صاف آ رہی ہے"
        try:
            clip = await asyncio.to_thread(tts.synthesize, urdu, 3)
        except Exception as exc:
            log.error("Test TTS synthesis failed: %s", exc)
            raise HTTPException(status_code=503, detail=f"TTS synthesis error: {exc}")

        rec = store.store_audio_wav(
            session_id=sid,
            wav_bytes=clip.wav_bytes,
            duration_s=clip.duration_s,
        )
        signed_url = _build_signed_audio_url(request, rec.audio_id, sid, rec.external_url)
        event_id = f"evt_{uuid.uuid4().hex[:16]}"
        event_payload = {
            "type": "audio_ready",
            "event_id": event_id,
            "session_id": sid,
            "device_id": "mobile-test",
            "priority": 3,
            "interrupt": False,
            "risk_score": 0.0,
            "roman_urdu": roman,
            "urdu_tts": urdu,
            "audio_id": rec.audio_id,
            "audio_url": signed_url,
            "audio_duration_s": rec.duration_s,
            "reason": "client_test_audio",
            "created_at": round(time.time(), 3),
        }
        store.record_event(event_payload)
        delivered = await hub.broadcast(sid, event_payload)
        return {
            "status": "ok",
            "event": event_payload,
            "tts_ms": clip.synth_ms,
            "delivered_mobile_clients": delivered,
        }

    @app.get("/api/session/frame")
    async def get_session_frame(
        session_id: str = Query(default="default-session"),
        authorization: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ):
        _require_client_auth(authorization, token)
        sid = validate_safe_id(session_id, "session_id")
        st = session_streams.get(sid)
        if st is not None:
            jpg, _, _ = st.get_latest()
            if jpg:
                return Response(
                    content=jpg,
                    media_type="image/jpeg",
                    headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
                )
        entry = latest_frames.get(sid)
        if not entry or not entry.get("jpeg"):
            raise HTTPException(status_code=404, detail="No camera frame yet for this session")
        return Response(
            content=entry["jpeg"],
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @app.get("/api/session/stream")
    async def stream_session_mjpeg(
        session_id: str = Query(default="default-session"),
        authorization: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ):
        """Smooth decoupled 12-16 FPS MJPEG stream with overlaid AI boxes (zero browser polling stutter)."""
        _require_client_auth(authorization, token)
        sid = validate_safe_id(session_id, "session_id")
        stream = _get_session_stream(sid)

        async def _mjpeg_gen():
            last_seq = -1
            while True:
                jpg, last_seq = await asyncio.to_thread(stream.wait_next, last_seq, 1.5)
                if jpg:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Cache-Control: no-store\r\n\r\n"
                        + jpg
                        + b"\r\n"
                    )
                else:
                    await asyncio.sleep(0.1)

        return StreamingResponse(
            _mjpeg_gen(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate", "X-Accel-Buffering": "no"},
        )

    def _build_signed_audio_url_from_base(base_url: str, audio_id: str, session_id: str, external_url: Optional[str]) -> str:
        if external_url:
            return external_url
        exp = int(time.time()) + cfg.signed_url_ttl_s
        sig = sign_audio_access(audio_id, session_id, exp, cfg.signing_secret)
        rel = f"/api/audio/{audio_id}?exp={exp}&sig={sig}&session_id={session_id}"
        if cfg.public_base_url:
            return f"{cfg.public_base_url}{rel}"
        return f"{base_url.rstrip('/')}{rel}"

    @app.post("/api/client/esp32-bridge/start")
    async def start_esp32_bridge(
        request: Request,
        session_id: str = Query(default="default-session"),
        esp32_ip: str = Query(default="auto"),
        authorization: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        _require_client_auth(authorization, token)
        sid = validate_safe_id(session_id, "session_id")
        try:
            resolved_ip = await asyncio.to_thread(resolve_esp32_ip, esp32_ip)
            base_url = str(request.base_url).rstrip("/")
            return await _start_bridge_for_session(sid, resolved_ip, base_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"ESP32 IP error: {exc}")

    @app.post("/api/client/esp32-bridge/stop")
    async def stop_esp32_bridge(
        session_id: str = Query(default="default-session"),
        authorization: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        _require_client_auth(authorization, token)
        sid = validate_safe_id(session_id, "session_id")
        old = esp32_bridges.pop(sid, None)
        if old:
            await asyncio.to_thread(old.stop)
        return {"status": "stopped", "session_id": sid}

    @app.post("/api/client/test-image")
    async def client_test_image(
        request: Request,
        live: bool = Query(default=False),
        authorization: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        _require_client_auth(authorization, token)
        form = await request.form()
        upload = form.get("image")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail="Missing 'image' file field")
        sid = validate_safe_id(str(form.get("session_id") or "default-session"), "session_id")
        allowed, retry_after = rate_limiter.allow(f"test_image:{sid}")
        if not allowed:
            raise HTTPException(status_code=429, detail=f"Rate limit exceeded; retry in {retry_after}s")
        image_bytes = await upload.read()
        ok_img, img_err = validate_image_bytes(image_bytes, cfg.max_image_bytes)
        if not ok_img:
            raise HTTPException(status_code=400, detail=img_err)

        dev_id = f"webcam-{sid}" if live else f"photo-{sid}"
        try:
            v_res = await asyncio.to_thread(
                vision.analyze_image_bytes,
                dev_id,
                image_bytes,
                (not live),
                (not live),
            )
        except Exception as exc:
            log.error("Test image AI analysis failed: %s", exc)
            raise HTTPException(status_code=503, detail=f"AI analysis error: {exc}")

        if v_res.annotated_jpeg:
            ts = round(time.time(), 3)
            src = "Laptop Webcam" if live else "Photo"
            latest_frames[sid] = {"jpeg": v_res.annotated_jpeg, "ts": ts, "source": src}
            await hub.broadcast(
                sid,
                {
                    "type": "frame_ready",
                    "session_id": sid,
                    "ts": ts,
                    "source": src,
                    "detections_count": v_res.detections_count,
                    "ai_ms": v_res.ai_ms,
                },
            )

        alert = v_res.alert
        if not (alert.should_speak and (alert.urdu_tts or alert.roman_urdu)):
            if live:
                return {
                    "status": "ok",
                    "spoken": False,
                    "event": None,
                    "detections_count": v_res.detections_count,
                    "detections": v_res.detections_summary,
                    "ai_ms": v_res.ai_ms,
                    "tts_ms": 0.0,
                    "delivered_mobile_clients": 0,
                }
            roman = "Koi khaas rukawat nazar nahi aayi, dhyan se chalen"
            urdu = "کوئی خاص رکاوٹ نظر نہیں آئی، دھیان سے چلیں"
            prio, interrupt, risk, reason = 4, False, 0.0, "no_hazard_detected"
        else:
            roman = alert.roman_urdu
            urdu = alert.urdu_tts or alert.roman_urdu
            prio = int(alert.priority)
            interrupt = bool(alert.interrupt)
            risk = float(getattr(alert, "risk_score", 0.0))
            reason = alert.reason

        try:
            clip = await asyncio.to_thread(tts.synthesize, urdu, prio)
        except Exception as exc:
            log.error("Test image TTS failed: %s", exc)
            raise HTTPException(status_code=503, detail=f"TTS synthesis error: {exc}")

        rec = store.store_audio_wav(session_id=sid, wav_bytes=clip.wav_bytes, duration_s=clip.duration_s)
        signed_url = _build_signed_audio_url(request, rec.audio_id, sid, rec.external_url)
        event_id = f"evt_{uuid.uuid4().hex[:16]}"
        event_payload = {
            "type": "audio_ready",
            "event_id": event_id,
            "session_id": sid,
            "device_id": dev_id,
            "priority": prio,
            "interrupt": interrupt,
            "risk_score": risk,
            "roman_urdu": roman,
            "urdu_tts": urdu,
            "audio_id": rec.audio_id,
            "audio_url": signed_url,
            "audio_duration_s": rec.duration_s,
            "reason": reason,
            "created_at": round(time.time(), 3),
        }
        store.record_event(event_payload)
        delivered = await hub.broadcast(sid, event_payload)
        return {
            "status": "ok",
            "spoken": True,
            "event": event_payload,
            "detections_count": v_res.detections_count,
            "detections": v_res.detections_summary,
            "ai_ms": v_res.ai_ms,
            "tts_ms": clip.synth_ms,
            "delivered_mobile_clients": delivered,
        }

    @app.get("/mobile", response_class=HTMLResponse)
    async def mobile_pwa(request: Request) -> HTMLResponse:
        html = PWA_HTML
        client_host = request.client.host if request.client else ""
        # Convenience for the user's own laptop (127.0.0.1 / ::1 ONLY — never injected for remote/public clients!)
        if client_host in ("127.0.0.1", "::1", "localhost") and cfg.client_tokens:
            local_tok = cfg.client_tokens[0]
            html = html.replace(
                "const t = params.get('token') || localStorage.getItem('ba_token') || '';",
                f"const t = params.get('token') || localStorage.getItem('ba_token') || '{local_tok}';",
            )
        return HTMLResponse(html)

    @app.get("/mobile/manifest.json")
    async def mobile_pwa_manifest() -> JSONResponse:
        return JSONResponse(PWA_MANIFEST)

    return app


# Module-level ASGI app for `uvicorn backend.api.app:app --host 0.0.0.0 --port 8000`
app = create_app()
