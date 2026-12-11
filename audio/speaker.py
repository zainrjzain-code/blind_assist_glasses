"""Broadcast-grade Natural Pakistani Urdu & English speaker engine for Windows.

Primary TTS engine: Microsoft Edge Neural voices via `edge-tts`:
- `ur-PK-UzmaNeural`   (Pakistani Natural Urdu — Female, default)
- `ur-IN-SalmanNeural` (Natural Urdu — Male)
- `ur-IN-GulNeural`    (Natural Urdu — Female)
- `en-US-AriaNeural`   (Natural English — Female)

Automatically normalizes Urdu punctuation (`،` -> `,`, strips `۔`) so
`ur-PK-UzmaNeural` succeeds reliably on every multi-object sentence, caches
synthesized MP3s on disk for 0ms repeat playback, falls back automatically to
`gTTS` if Edge TTS is ever unreachable, and plays directly on laptop speakers
via Microsoft-signed `winmm.dll` (`mciSendStringW`).

Strict sequential playback: a speaking sentence is NEVER interrupted mid-way.
"""

from __future__ import annotations

import asyncio
import ctypes
import hashlib
import logging
import queue
import threading
import time
from pathlib import Path
from typing import Callable, Optional, Tuple

import edge_tts
from gtts import gTTS

log = logging.getLogger("BlindAssistSpeaker")

DEFAULT_URDU_VOICE = "ur-IN-SalmanNeural"
DEFAULT_ENGLISH_VOICE = "en-US-AriaNeural"

AVAILABLE_VOICES = {
    "ur-IN-SalmanNeural": "Natural Urdu — Salman (Male, Neural)",
    "ur-PK-UzmaNeural": "Pakistani Urdu — Uzma (Female, Neural)",
    "ur-IN-GulNeural": "Natural Urdu — Gul (Female, Neural)",
    "en-US-AriaNeural": "Natural English — Aria (Female, Neural)",
}


def sanitize_for_edge_tts(text: str) -> str:
    """Normalize punctuation that causes ur-PK-UzmaNeural to return NoAudioReceived."""
    # ur-PK-UzmaNeural fails on commas (، and ,) and Urdu full stop (۔); spaces preserve smooth cadence
    cleaned = text.replace("،", " ").replace(",", " ").replace("۔", " ").strip()
    return " ".join(cleaned.split())


def _mci_send(command: str) -> None:
    winmm = ctypes.windll.winmm
    buf = ctypes.create_unicode_buffer(255)
    err = winmm.mciSendStringW(command, buf, 254, 0)
    if err != 0:
        err_buf = ctypes.create_unicode_buffer(255)
        winmm.mciGetErrorStringW(err, err_buf, 254)
        raise RuntimeError(f"MCI error {err} on '{command}': {err_buf.value}")


def play_mp3_blocking(mp3_path: Path, alias: str = "blindassist_clip") -> None:
    """Play an MP3 file to completion on Windows speakers using native winmm.dll."""
    resolved = str(mp3_path.resolve())
    try:
        _mci_send(f"close {alias}")
    except Exception:
        pass
    _mci_send(f'open "{resolved}" type mpegvideo alias {alias}')
    try:
        _mci_send(f"play {alias} wait")
    finally:
        try:
            _mci_send(f"close {alias}")
        except Exception:
            pass


async def _edge_tts_save(text: str, voice: str, out_path: Path) -> None:
    comm = edge_tts.Communicate(text, voice)
    await comm.save(str(out_path))


class NaturalUrduSpeaker:
    """Sequential, non-blocking laptop speaker engine using Edge Neural voices + gTTS fallback."""

    def __init__(
        self,
        cache_dir: Path,
        voice: str = DEFAULT_URDU_VOICE,
        on_state_change: Optional[Callable[[bool, str], None]] = None,
    ) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._on_state_change = on_state_change

        self._lock = threading.Lock()
        self.voice: str = voice
        self.muted: bool = False
        self._busy = threading.Event()
        self._stop = threading.Event()
        self._queue: queue.Queue[Optional[Tuple[str, str, str]]] = queue.Queue(maxsize=1)
        self.last_finished_at: float = 0.0
        self.errors: int = 0
        self.utterances_played: int = 0
        self.last_engine: str = "edge-tts"

        self._thread = threading.Thread(target=self._run, name="urdu-speaker", daemon=True)
        self._thread.start()

    @property
    def is_busy(self) -> bool:
        return self._busy.is_set() or not self._queue.empty()

    def set_muted(self, muted: bool) -> bool:
        with self._lock:
            self.muted = bool(muted)
            return self.muted

    def set_voice(self, voice: str) -> str:
        with self._lock:
            if voice in AVAILABLE_VOICES:
                self.voice = voice
            return self.voice

    def synthesize_to_cache(self, text: str, tts_lang: str = "ur", voice: Optional[str] = None) -> Path:
        clean = sanitize_for_edge_tts(text)
        chosen_voice = voice or (DEFAULT_ENGLISH_VOICE if tts_lang == "en" else self.voice)
        key = hashlib.sha1(f"edge:{chosen_voice}:{clean}".encode("utf-8")).hexdigest()
        out_path = self.cache_dir / f"edge_{chosen_voice}_{key}.mp3"
        if out_path.exists() and out_path.stat().st_size > 200:
            self.last_engine = f"edge-tts ({chosen_voice}, cached)"
            return out_path

        tmp_path = self.cache_dir / f"edge_{chosen_voice}_{key}.tmp.mp3"
        try:
            asyncio.run(_edge_tts_save(clean, chosen_voice, tmp_path))
            if tmp_path.exists() and tmp_path.stat().st_size > 200:
                tmp_path.replace(out_path)
                self.last_engine = f"edge-tts ({chosen_voice})"
                return out_path
        except Exception as exc:
            log.warning("edge-tts (%s) failed (%s); falling back to ur-IN-GulNeural / gTTS", chosen_voice, exc)
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

            # Secondary neural Urdu fallback before gTTS
            if tts_lang == "ur" and chosen_voice != "ur-IN-GulNeural":
                try:
                    asyncio.run(_edge_tts_save(clean, "ur-IN-GulNeural", tmp_path))
                    if tmp_path.exists() and tmp_path.stat().st_size > 200:
                        tmp_path.replace(out_path)
                        self.last_engine = "edge-tts (ur-IN-GulNeural fallback)"
                        return out_path
                except Exception:
                    if tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)

        # Final guaranteed fallback: gTTS
        g_key = hashlib.sha1(f"gtts:{tts_lang}:{text.strip()}".encode("utf-8")).hexdigest()
        g_path = self.cache_dir / f"gtts_{tts_lang}_{g_key}.mp3"
        if not (g_path.exists() and g_path.stat().st_size > 200):
            g_tmp = self.cache_dir / f"gtts_{tts_lang}_{g_key}.tmp.mp3"
            gTTS(text=text.strip(), lang=tts_lang, slow=False).save(str(g_tmp))
            g_tmp.replace(g_path)
        self.last_engine = f"gTTS ({tts_lang} fallback)"
        return g_path

    def speak(self, text: str, tts_lang: str = "ur", voice: Optional[str] = None) -> bool:
        """Queue a full sentence if idle and unmuted. Never interrupts current speech."""
        clean = text.strip()
        if not clean:
            return False
        with self._lock:
            if self.muted:
                return False
            chosen_voice = voice or (DEFAULT_ENGLISH_VOICE if tts_lang == "en" else self.voice)
        if self.is_busy:
            return False
        try:
            self._queue.put_nowait((clean, tts_lang, chosen_voice))
            return True
        except queue.Full:
            return False

    def stop(self) -> None:
        self._stop.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def _notify(self, speaking: bool, text: str) -> None:
        if self._on_state_change:
            try:
                self._on_state_change(speaking, text)
            except Exception:
                pass

    def _run(self) -> None:
        clip_seq = 0
        while not self._stop.is_set():
            item = self._queue.get()
            if item is None:
                break
            text, tts_lang, chosen_voice = item
            with self._lock:
                if self.muted:
                    continue

            self._busy.set()
            self._notify(True, text)
            try:
                t0 = time.perf_counter()
                mp3_path = self.synthesize_to_cache(text, tts_lang=tts_lang, voice=chosen_voice)
                synth_ms = (time.perf_counter() - t0) * 1000.0
                log.info("[%s] (%.0fms) %s", self.last_engine, synth_ms, text)

                with self._lock:
                    if self.muted:
                        continue
                clip_seq += 1
                play_mp3_blocking(mp3_path, alias=f"ba_clip_{clip_seq}")
                self.utterances_played += 1
            except Exception as exc:
                self.errors += 1
                log.error("Natural speaker error: %s", exc)
            finally:
                self.last_finished_at = time.monotonic()
                self._busy.clear()
                self._notify(False, text)
