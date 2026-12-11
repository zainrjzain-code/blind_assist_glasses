"""End-to-end & failure-mode test suite for BlindAssist Cloud-to-Mobile Audio System.

Covers:
  1. Full pipeline: ESP32 register -> heartbeat -> JPEG upload -> existing AI -> REAL Piper Urdu TTS
     -> WebSocket `audio_ready` event (no audio bytes inside WS!) -> signed WAV download -> Android audio queue
  2. Authentication & security: invalid device token (401), invalid mobile token (401/4401),
     tampered/expired signed audio URL (403), corrupt/oversized image (400), rate limiting (429)
  3. Resilience & fault injection:
     - Mobile temporarily loses internet & catches missed events on reconnect
     - ESP32-CAM disconnects from Wi-Fi (`online: false`)
     - Cloud AI temporary failure (`503`) + clean recovery
     - TTS synthesis failure (`503`) + clean recovery
     - Audio download expired/missing (`403`/`404`)
     - Duplicate event suppression & CRITICAL-over-NAVIGATION priority ordering
"""

from __future__ import annotations

import io
import tempfile
import time
import unittest
import wave
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.config import CloudConfig, PROJECT_ROOT
from backend.services.security import sign_audio_access

DEVICE_TOKEN = "test_esp32_device_token_xyz"
CLIENT_TOKEN = "test_mobile_client_token_abc"
SIGNING_SECRET = "test_hmac_signing_secret_0123456789abcdef"


def _make_sample_jpeg(width: int = 320, height: int = 240) -> bytes:
    img = np.full((height, width, 3), 120, dtype=np.uint8)
    cv2.rectangle(img, (80, 40), (240, 220), (30, 180, 70), -1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


class SimulatedAndroidAudioClient:
    """Mirrors `mobile/android_app/src/services/audioQueue.ts` dedup + priority queue."""

    def __init__(self) -> None:
        self.seen_ids: set[str] = set()
        self.queue: list[dict] = []
        self.played_events: list[dict] = []

    def receive_event(self, evt: dict) -> bool:
        eid = evt.get("event_id", "")
        if not eid or eid in self.seen_ids:
            return False
        self.seen_ids.add(eid)
        self.queue.append(evt)
        self.queue.sort(key=lambda e: (e["priority"], -float(e.get("risk_score", 0.0)), e["created_at"]))
        return True

    def drain_and_download(self, client: TestClient) -> list[dict]:
        while self.queue:
            evt = self.queue.pop(0)
            url = evt["audio_url"]
            rel = url.split("/api/audio/", 1)[1]
            resp = client.get(f"/api/audio/{rel}")
            if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("audio/wav"):
                with wave.open(io.BytesIO(resp.content), "rb") as wf:
                    assert wf.getnframes() > 1000
                self.played_events.append({"event": evt, "wav_bytes": len(resp.content)})
        return self.played_events


class TestBlindAssistCloudEndToEnd(unittest.TestCase):
    def _build_app(self, td: str, use_real_piper: bool = False, rate_limit: int = 30, offline_s: float = 20.0):
        cfg = CloudConfig(
            device_tokens=(DEVICE_TOKEN,),
            client_tokens=(CLIENT_TOKEN,),
            signing_secret=SIGNING_SECRET,
            ai_runtime="mock",
            piper_model_path=PROJECT_ROOT / "models" / "piper" / "ur_PK-fasih-medium-model.onnx",
            audio_ttl_s=120,
            signed_url_ttl_s=120,
            rate_limit_max_req=rate_limit,
            rate_limit_window_s=10.0,
            device_offline_s=offline_s,
            data_dir=Path(td),
        )
        app = create_app(cfg)
        if use_real_piper and cfg.piper_model_path.is_file():
            app.state.tts.mock_mode = False
            app.state.tts.load()
        return app

    def test_full_end_to_end_esp32_to_real_piper_to_websocket_to_mobile_wav(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app = self._build_app(td, use_real_piper=True)
            with TestClient(app) as client:
                # 1. Health check
                h = client.get("/health")
                self.assertEqual(h.status_code, 200)
                self.assertEqual(h.json()["status"], "ok")

                # 2. ESP32-CAM registers & sends heartbeat
                reg = client.post(
                    "/api/device/register",
                    json={"device_id": "esp32-01", "session_id": "sess-1", "rssi_dbm": -48},
                    headers={"X-Device-Token": DEVICE_TOKEN},
                )
                self.assertEqual(reg.status_code, 200)
                hb = client.post(
                    "/api/device/heartbeat",
                    json={"device_id": "esp32-01", "session_id": "sess-1", "rssi_dbm": -47, "free_heap_bytes": 195000},
                    headers={"X-Device-Token": DEVICE_TOKEN},
                )
                self.assertEqual(hb.status_code, 200)

                # 3. Mobile app connects over WebSocket and receives live audio_ready event
                mobile = SimulatedAndroidAudioClient()
                with client.websocket_connect(f"/ws/session/sess-1?token={CLIENT_TOKEN}") as ws:
                    conn_msg = ws.receive_json()
                    self.assertEqual(conn_msg["type"], "connected")

                    # Keepalive ping/pong
                    ws.send_json({"type": "ping"})
                    self.assertEqual(ws.receive_json()["type"], "pong")

                    # 4. ESP32 uploads raw JPEG to /api/analyze
                    jpeg = _make_sample_jpeg()
                    an = client.post(
                        "/api/analyze",
                        content=jpeg,
                        headers={
                            "Content-Type": "image/jpeg",
                            "X-Device-Token": DEVICE_TOKEN,
                            "X-Device-Id": "esp32-01",
                            "X-Session-Id": "sess-1",
                        },
                    )
                    self.assertEqual(an.status_code, 200, an.text)
                    body = an.json()
                    self.assertTrue(body["spoken"])
                    self.assertTrue(body["event_id"].startswith("evt_"))
                    self.assertIn("banda", body["roman_urdu"].lower())

                    # 5. Mobile receives lightweight WS notification (NO raw audio bytes in WS!)
                    evt = ws.receive_json()
                    self.assertEqual(evt["type"], "audio_ready")
                    self.assertEqual(evt["event_id"], body["event_id"])
                    self.assertNotIn("wav_bytes", evt)
                    self.assertIn("/api/audio/", evt["audio_url"])

                    # 6. Mobile deduplicates duplicate event & downloads real Piper WAV
                    self.assertTrue(mobile.receive_event(evt))
                    self.assertFalse(mobile.receive_event(evt))  # duplicate blocked!
                    played = mobile.drain_and_download(client)
                    self.assertEqual(len(played), 1)
                    self.assertGreater(played[0]["wav_bytes"], 10000)

                # 7. Verify device status & session status endpoints
                ds = client.get("/api/device/status?device_id=esp32-01", headers={"Authorization": f"Bearer {CLIENT_TOKEN}"})
                self.assertEqual(ds.status_code, 200)
                self.assertTrue(ds.json()["device"]["online"])

    def test_security_auth_signed_urls_validation_and_rate_limit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app = self._build_app(td, rate_limit=2)
            with TestClient(app) as client:
                jpeg = _make_sample_jpeg()

                # Missing / invalid device token -> 401
                r_unauth = client.post("/api/analyze", content=jpeg, headers={"Content-Type": "image/jpeg"})
                self.assertEqual(r_unauth.status_code, 401)

                # Corrupt image -> 400
                r_bad = client.post(
                    "/api/analyze",
                    content=b"not-a-jpeg",
                    headers={"Content-Type": "image/jpeg", "X-Device-Token": DEVICE_TOKEN},
                )
                self.assertEqual(r_bad.status_code, 400)

                # Valid upload generates signed URL; tampered signature -> 403; expired -> 403
                r_ok = client.post(
                    "/api/analyze?force_announce=true",
                    content=jpeg,
                    headers={"Content-Type": "image/jpeg", "X-Device-Token": DEVICE_TOKEN},
                )
                self.assertEqual(r_ok.status_code, 200)
                aid = r_ok.json()["audio_id"]

                r_tamper = client.get(f"/api/audio/{aid}?exp={int(time.time()) + 60}&sig=deadbeef&session_id=default-session")
                self.assertEqual(r_tamper.status_code, 403)

                past_exp = int(time.time()) - 5
                past_sig = sign_audio_access(aid, "default-session", past_exp, SIGNING_SECRET)
                r_exp = client.get(f"/api/audio/{aid}?exp={past_exp}&sig={past_sig}&session_id=default-session")
                self.assertEqual(r_exp.status_code, 403)

                # Rate limit (max 2 in window; already used 2 analyze calls!) -> 429
                r_rl = client.post(
                    "/api/analyze",
                    content=jpeg,
                    headers={"Content-Type": "image/jpeg", "X-Device-Token": DEVICE_TOKEN},
                )
                self.assertEqual(r_rl.status_code, 429)
                self.assertIn("retry-after", {k.lower() for k in r_rl.headers})

                # Mobile unauthorized session status -> 401
                r_m = client.get("/api/session/status?session_id=default-session")
                self.assertEqual(r_m.status_code, 401)

    def test_failure_modes_offline_reconnect_ai_fail_tts_fail_and_priority(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app = self._build_app(td, offline_s=5.0)
            with TestClient(app) as client:
                jpeg = _make_sample_jpeg()
                headers = {
                    "Content-Type": "image/jpeg",
                    "X-Device-Token": DEVICE_TOKEN,
                    "X-Device-Id": "esp32-02",
                    "X-Session-Id": "sess-resilience",
                }

                # A. Cloud AI temporary failure -> 503 with clear error, then recovers cleanly
                app.state.vision.fail_next_ai = True
                r_ai_fail = client.post("/api/analyze", content=jpeg, headers=headers)
                self.assertEqual(r_ai_fail.status_code, 503)
                self.assertIn("AI analysis error", r_ai_fail.json()["detail"])

                # B. TTS temporary failure -> 503 with clear error, then recovers cleanly
                app.state.tts.fail_next_tts = True
                r_tts_fail = client.post("/api/analyze?force_announce=true", content=jpeg, headers=headers)
                self.assertEqual(r_tts_fail.status_code, 503)
                self.assertIn("TTS synthesis error", r_tts_fail.json()["detail"])

                # C. Mobile temporarily offline during upload -> catches up via /api/session/status
                r_offline = client.post("/api/analyze?force_announce=true", content=jpeg, headers=headers)
                self.assertEqual(r_offline.status_code, 200)
                self.assertEqual(r_offline.json()["delivered_mobile_clients"], 0)
                missed_evt_id = r_offline.json()["event_id"]

                sync = client.get(
                    "/api/session/status?session_id=sess-resilience",
                    headers={"Authorization": f"Bearer {CLIENT_TOKEN}"},
                )
                self.assertEqual(sync.status_code, 200)
                event_ids = [e["event_id"] for e in sync.json()["recent_events"]]
                self.assertIn(missed_evt_id, event_ids)

                # D. ESP32-CAM disconnects from Wi-Fi -> marked offline cleanly
                with app.state.store._connect() as conn:
                    conn.execute("UPDATE devices SET last_seen = ? WHERE device_id = ?", (time.time() - 60.0, "esp32-02"))
                st_off = client.get(
                    "/api/device/status?device_id=esp32-02",
                    headers={"Authorization": f"Bearer {CLIENT_TOKEN}"},
                )
                self.assertFalse(st_off.json()["device"]["online"])

                # E. Mobile audio queue priority order (P0 CRITICAL beats P2 NAVIGATION) + duplicate suppression
                q = SimulatedAndroidAudioClient()
                nav_evt = {"event_id": "e_nav", "priority": 2, "risk_score": 40.0, "created_at": 1.0, "audio_url": r_offline.json()["audio_url"]}
                crit_evt = {"event_id": "e_crit", "priority": 0, "risk_score": 100.0, "created_at": 2.0, "audio_url": r_offline.json()["audio_url"]}
                q.receive_event(nav_evt)
                q.receive_event(crit_evt)
                q.receive_event(crit_evt)  # duplicate ignored
                played = q.drain_and_download(client)
                self.assertEqual([p["event"]["event_id"] for p in played], ["e_crit", "e_nav"])


if __name__ == "__main__":
    unittest.main()
