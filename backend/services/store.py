"""SQLite device/session/event store + ephemeral WAV audio manager + optional Supabase bridge."""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

log = logging.getLogger("BlindAssistCloudStore")


@dataclass
class AudioRecord:
    audio_id: str
    session_id: str
    file_path: Path
    created_at: float
    expires_at: float
    duration_s: float
    content_type: str = "audio/wav"
    external_url: Optional[str] = None


class CloudStateStore:
    """Thread-safe SQLite metadata store + TTL-managed audio file store."""

    def __init__(
        self,
        data_dir: Path,
        audio_ttl_s: int = 180,
        device_offline_s: float = 20.0,
        supabase_url: str = "",
        supabase_service_key: str = "",
        supabase_bucket: str = "blindassist-audio",
    ) -> None:
        self.data_dir = Path(data_dir)
        self.audio_dir = self.data_dir / "audio"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "blindassist_cloud.db"

        self.audio_ttl_s = max(30, int(audio_ttl_s))
        self.device_offline_s = max(5.0, float(device_offline_s))
        self.supabase_url = supabase_url.rstrip("/")
        self.supabase_service_key = supabase_service_key
        self.supabase_bucket = supabase_bucket

        self._lock = threading.Lock()
        self._audio_records: Dict[str, AudioRecord] = {}
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS devices (
                    device_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    firmware_version TEXT DEFAULT '',
                    resolution TEXT DEFAULT 'VGA',
                    rssi_dbm INTEGER,
                    free_heap_bytes INTEGER,
                    uptime_sec INTEGER,
                    battery_pct REAL,
                    registered_at REAL NOT NULL,
                    last_seen REAL NOT NULL,
                    frames_analyzed INTEGER DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    priority INTEGER NOT NULL,
                    interrupt INTEGER NOT NULL,
                    risk_score REAL DEFAULT 0.0,
                    roman_urdu TEXT NOT NULL,
                    urdu_tts TEXT NOT NULL,
                    audio_id TEXT NOT NULL,
                    audio_url TEXT NOT NULL,
                    audio_duration_s REAL DEFAULT 0.0,
                    reason TEXT DEFAULT '',
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_events_session_time
                    ON events(session_id, created_at DESC);
                """
            )

    def register_device(
        self,
        device_id: str,
        session_id: str,
        firmware_version: str = "",
        resolution: str = "VGA",
        rssi_dbm: Optional[int] = None,
    ) -> Dict[str, Any]:
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO devices (
                    device_id, session_id, firmware_version, resolution, rssi_dbm,
                    registered_at, last_seen, frames_analyzed
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(device_id) DO UPDATE SET
                    session_id=excluded.session_id,
                    firmware_version=excluded.firmware_version,
                    resolution=excluded.resolution,
                    rssi_dbm=COALESCE(excluded.rssi_dbm, devices.rssi_dbm),
                    last_seen=excluded.last_seen
                """,
                (device_id, session_id, firmware_version, resolution, rssi_dbm, now, now),
            )
        return self.get_device_status(device_id) or {}

    def record_heartbeat(
        self,
        device_id: str,
        session_id: str,
        rssi_dbm: Optional[int] = None,
        free_heap_bytes: Optional[int] = None,
        uptime_sec: Optional[int] = None,
        battery_pct: Optional[float] = None,
    ) -> Dict[str, Any]:
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO devices (
                    device_id, session_id, rssi_dbm, free_heap_bytes, uptime_sec, battery_pct,
                    registered_at, last_seen, frames_analyzed
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(device_id) DO UPDATE SET
                    session_id=excluded.session_id,
                    rssi_dbm=COALESCE(excluded.rssi_dbm, devices.rssi_dbm),
                    free_heap_bytes=COALESCE(excluded.free_heap_bytes, devices.free_heap_bytes),
                    uptime_sec=COALESCE(excluded.uptime_sec, devices.uptime_sec),
                    battery_pct=COALESCE(excluded.battery_pct, devices.battery_pct),
                    last_seen=excluded.last_seen
                """,
                (device_id, session_id, rssi_dbm, free_heap_bytes, uptime_sec, battery_pct, now, now),
            )
        return self.get_device_status(device_id) or {}

    def touch_device_frame(self, device_id: str, session_id: str) -> None:
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO devices (device_id, session_id, registered_at, last_seen, frames_analyzed)
                VALUES (?, ?, ?, ?, 1)
                ON CONFLICT(device_id) DO UPDATE SET
                    session_id=excluded.session_id,
                    last_seen=excluded.last_seen,
                    frames_analyzed=devices.frames_analyzed + 1
                """,
                (device_id, session_id, now, now),
            )

    def get_device_status(self, device_id: str) -> Optional[Dict[str, Any]]:
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM devices WHERE device_id = ?", (device_id,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        age = max(0.0, now - float(d["last_seen"]))
        d["last_seen_ago_s"] = round(age, 1)
        d["online"] = age <= self.device_offline_s
        return d

    def get_session_devices(self, session_id: str) -> List[Dict[str, Any]]:
        now = time.time()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM devices WHERE session_id = ? ORDER BY last_seen DESC",
                (session_id,),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for row in rows:
            d = dict(row)
            age = max(0.0, now - float(d["last_seen"]))
            d["last_seen_ago_s"] = round(age, 1)
            d["online"] = age <= self.device_offline_s
            out.append(d)
        return out

    def store_audio_wav(
        self,
        session_id: str,
        wav_bytes: bytes,
        duration_s: float,
    ) -> AudioRecord:
        """Persist synthesized WAV bytes with TTL and optional Supabase Storage mirror."""
        self.cleanup_expired_audio()
        audio_id = f"aud_{uuid.uuid4().hex[:16]}"
        file_path = self.audio_dir / f"{audio_id}.wav"
        file_path.write_bytes(wav_bytes)
        now = time.time()
        external_url = self._maybe_upload_supabase(audio_id, wav_bytes)
        rec = AudioRecord(
            audio_id=audio_id,
            session_id=session_id,
            file_path=file_path,
            created_at=now,
            expires_at=now + self.audio_ttl_s,
            duration_s=round(float(duration_s), 3),
            external_url=external_url,
        )
        with self._lock:
            self._audio_records[audio_id] = rec
        return rec

    def _maybe_upload_supabase(self, audio_id: str, wav_bytes: bytes) -> Optional[str]:
        """Optional Supabase Storage signed URL upload when SUPABASE_URL & KEY are set."""
        if not (self.supabase_url and self.supabase_service_key):
            return None
        try:
            import requests

            obj_path = f"{audio_id}.wav"
            headers = {
                "Authorization": f"Bearer {self.supabase_service_key}",
                "apikey": self.supabase_service_key,
                "Content-Type": "audio/wav",
            }
            up_url = f"{self.supabase_url}/storage/v1/object/{self.supabase_bucket}/{obj_path}"
            r = requests.post(up_url, data=wav_bytes, headers=headers, timeout=5.0)
            if r.status_code not in (200, 201):
                log.warning("Supabase Storage upload failed (%d): %s", r.status_code, r.text[:160])
                return None
            sign_url = f"{self.supabase_url}/storage/v1/object/sign/{self.supabase_bucket}/{obj_path}"
            sr = requests.post(
                sign_url,
                json={"expiresIn": self.audio_ttl_s},
                headers={
                    "Authorization": f"Bearer {self.supabase_service_key}",
                    "apikey": self.supabase_service_key,
                },
                timeout=5.0,
            )
            if sr.status_code == 200:
                signed_path = sr.json().get("signedURL", "")
                if signed_path:
                    return f"{self.supabase_url}/storage/v1{signed_path}"
        except Exception as exc:
            log.warning("Optional Supabase audio upload skipped: %s", exc)
        return None

    def get_audio_record(self, audio_id: str) -> Optional[AudioRecord]:
        with self._lock:
            rec = self._audio_records.get(audio_id)
        if rec is None:
            return None
        if time.time() > rec.expires_at or not rec.file_path.is_file():
            return None
        return rec

    def cleanup_expired_audio(self) -> int:
        now = time.time()
        removed = 0
        with self._lock:
            expired_ids = [aid for aid, rec in self._audio_records.items() if now > rec.expires_at]
            for aid in expired_ids:
                rec = self._audio_records.pop(aid, None)
                if rec and rec.file_path.is_file():
                    try:
                        rec.file_path.unlink(missing_ok=True)
                        removed += 1
                    except Exception:
                        pass
        return removed

    def record_event(self, event: Dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO events (
                    event_id, session_id, device_id, priority, interrupt, risk_score,
                    roman_urdu, urdu_tts, audio_id, audio_url, audio_duration_s, reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event["event_id"],
                    event["session_id"],
                    event["device_id"],
                    int(event["priority"]),
                    1 if event.get("interrupt") else 0,
                    float(event.get("risk_score", 0.0)),
                    event["roman_urdu"],
                    event["urdu_tts"],
                    event["audio_id"],
                    event["audio_url"],
                    float(event.get("audio_duration_s", 0.0)),
                    event.get("reason", ""),
                    float(event["created_at"]),
                ),
            )
            # Keep last 50 events per session
            conn.execute(
                """
                DELETE FROM events WHERE session_id = ? AND event_id NOT IN (
                    SELECT event_id FROM events WHERE session_id = ? ORDER BY created_at DESC LIMIT 50
                )
                """,
                (event["session_id"], event["session_id"]),
            )

    def get_recent_events(
        self,
        session_id: str,
        limit: int = 10,
        since_event_id: str = "",
    ) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM events WHERE session_id = ? ORDER BY created_at DESC LIMIT ?",
                (session_id, max(1, min(50, int(limit)))),
            ).fetchall()
        items = [dict(r) for r in rows]
        for it in items:
            it["interrupt"] = bool(it["interrupt"])
            it["type"] = "audio_ready"
        if since_event_id:
            newer: List[Dict[str, Any]] = []
            for it in items:
                if it["event_id"] == since_event_id:
                    break
                newer.append(it)
            return list(reversed(newer))
        return list(reversed(items))
