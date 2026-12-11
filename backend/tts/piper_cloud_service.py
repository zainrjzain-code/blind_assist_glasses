"""Cloud-ready wrapper reusing BlindAssist's existing offline Piper Urdu TTS + loud mastering.

Zero rewrite of TTS logic: reuses `validate_piper_files`, `tune_urdu_for_piper`,
`cap_sentence_words`, and `master_speech_pcm` directly from `audio/priority_speaker.py`,
returning mastered 22050 Hz 16-bit mono WAV bytes for secure HTTP delivery (works on Linux & Windows).
"""

from __future__ import annotations

import hashlib
import io
import logging
import sys
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from audio.priority_speaker import (
    SPEECH_PEAK_CAP,
    SPEECH_TARGET_RMS_DBFS,
    cap_sentence_words,
    master_speech_pcm,
    tune_urdu_for_piper,
    validate_piper_files,
)

log = logging.getLogger("BlindAssistCloudTTS")


@dataclass
class SynthesizedClip:
    wav_bytes: bytes
    duration_s: float
    synth_ms: float
    cached: bool
    metrics: Dict[str, float]


class CloudPiperTTSService:
    """Thread-safe Piper Urdu synthesizer returning loud, soft-capped WAV bytes."""

    def __init__(
        self,
        piper_model_path: Path,
        cache_dir: Path,
        target_rms_dbfs: float = SPEECH_TARGET_RMS_DBFS,
        peak_cap: float = SPEECH_PEAK_CAP,
        mock_mode: bool = False,
    ) -> None:
        self.piper_model_path = Path(piper_model_path)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.target_rms_dbfs = float(target_rms_dbfs)
        self.peak_cap = float(peak_cap)
        self.mock_mode = bool(mock_mode)
        self._lock = threading.Lock()
        self._voice = None
        self.active_backend = "mock-wav" if mock_mode else "unloaded"
        self.fail_next_tts = False  # Test hook for fault-injection testing

    def load(self) -> str:
        if self.mock_mode:
            self.active_backend = "mock-wav (test)"
            return self.active_backend
        try:
            model_path, _cfg_path = validate_piper_files(self.piper_model_path)
            from piper.voice import PiperVoice

            with self._lock:
                self._voice = PiperVoice.load(str(model_path))
            self.active_backend = f"piper-offline ({model_path.stem})"
            log.info("Cloud TTS loaded existing Piper voice: %s", model_path.name)
            return self.active_backend
        except Exception as exc:
            # Serverless fallback (e.g. Vercel Hobby without espeak-ng): Microsoft Pakistani Urdu Neural voice
            try:
                import edge_tts  # noqa: F401

                self._voice = "edge-tts"
                self.active_backend = "edge-tts (ur-PK-AsadNeural)"
                log.info("Piper unavailable (%s); using cloud Pakistani Urdu voice: ur-PK-AsadNeural", exc)
                return self.active_backend
            except Exception:
                raise exc

    def _synthesize_edge_tts_mp3(self, urdu_text: str) -> Tuple[bytes, Dict[str, float]]:
        import asyncio
        import edge_tts

        async def _gen() -> bytes:
            comm = edge_tts.Communicate(urdu_text, voice="ur-PK-AsadNeural", rate="+6%")
            chunks = []
            async for chunk in comm.stream():
                if chunk.get("type") == "audio":
                    chunks.append(chunk["data"])
            return b"".join(chunks)

        # Safe inside both sync threadpools and running event loops
        try:
            asyncio.get_running_loop()
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                mp3_bytes = pool.submit(lambda: asyncio.run(_gen())).result(timeout=15)
        except RuntimeError:
            mp3_bytes = asyncio.run(_gen())

        if not mp3_bytes or len(mp3_bytes) < 200:
            raise RuntimeError("edge-tts returned empty audio")
        est_dur = round(max(0.8, len(mp3_bytes) / 6000.0), 3)
        return mp3_bytes, {"duration_s": est_dur}

    def _synthesize_mock_wav(self, urdu_text: str) -> Tuple[bytes, Dict[str, float]]:
        import numpy as np

        sr = 22050
        dur = min(2.5, max(0.4, 0.04 * len(urdu_text)))
        t = np.linspace(0.0, dur, int(sr * dur), dtype=np.float32)
        sig = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        raw_pcm = np.clip(np.round(sig * 32767.0), -32768, 32767).astype(np.int16).tobytes()
        mastered, metrics = master_speech_pcm(
            raw_pcm, sample_rate=sr, target_rms_dbfs=self.target_rms_dbfs, peak_cap=self.peak_cap
        )
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(mastered)
        return buf.getvalue(), metrics

    def synthesize(self, urdu_text: str, priority: int = 2) -> SynthesizedClip:
        """Synthesize mastered WAV bytes using existing Piper Urdu voice + SHA-1 cache."""
        if self.fail_next_tts:
            self.fail_next_tts = False
            raise RuntimeError("Simulated TTS synthesis failure")

        t0 = time.perf_counter()
        capped = cap_sentence_words(urdu_text, priority)
        tuned = tune_urdu_for_piper(capped)
        if not tuned:
            raise ValueError("Cannot synthesize empty text")

        cache_key = hashlib.sha1(
            f"cloud:piper:v3:{self.mock_mode}:{self.target_rms_dbfs:.1f}:{self.peak_cap:.2f}:{tuned}".encode("utf-8")
        ).hexdigest()
        cached_path = self.cache_dir / f"cloud_{cache_key}.wav"

        if cached_path.is_file() and cached_path.stat().st_size > 200:
            wav_bytes = cached_path.read_bytes()
            if wav_bytes[:4] == b"RIFF":
                with wave.open(io.BytesIO(wav_bytes), "rb") as rf:
                    dur_s = rf.getnframes() / float(rf.getframerate() or 22050)
            else:
                dur_s = max(0.8, len(wav_bytes) / 6000.0)
            return SynthesizedClip(
                wav_bytes=wav_bytes,
                duration_s=round(dur_s, 3),
                synth_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                cached=True,
                metrics={"duration_s": round(dur_s, 3)},
            )

        if self.mock_mode:
            wav_bytes, metrics = self._synthesize_mock_wav(tuned)
        else:
            if self._voice is None:
                self.load()
            if self._voice == "edge-tts":
                wav_bytes, metrics = self._synthesize_edge_tts_mp3(tuned)
            else:
                raw_buf = io.BytesIO()
                syn_cfg = None
                try:
                    from piper.config import SynthesisConfig

                    syn_cfg = SynthesisConfig(
                        length_scale=0.95,
                        noise_scale=0.55,
                        noise_w_scale=0.75,
                        normalize_audio=True,
                        volume=1.0,
                    )
                except Exception:
                    syn_cfg = None

                with self._lock:
                    with wave.open(raw_buf, "wb") as wf:
                        if hasattr(self._voice, "synthesize_wav"):
                            if syn_cfg is not None:
                                self._voice.synthesize_wav(tuned, wf, syn_config=syn_cfg)
                            else:
                                self._voice.synthesize_wav(tuned, wf)
                        else:
                            self._voice.synthesize(tuned, wf)

                raw_buf.seek(0)
                with wave.open(raw_buf, "rb") as rf:
                    sr = rf.getframerate() or 22050
                    sw = rf.getsampwidth() or 2
                    ch = rf.getnchannels() or 1
                    raw_pcm = rf.readframes(rf.getnframes())

                mastered_pcm, metrics = master_speech_pcm(
                    raw_pcm,
                    sample_rate=sr,
                    target_rms_dbfs=self.target_rms_dbfs,
                    peak_cap=self.peak_cap,
                )
                out_buf = io.BytesIO()
                with wave.open(out_buf, "wb") as out_wf:
                    out_wf.setnchannels(ch)
                    out_wf.setsampwidth(sw)
                    out_wf.setframerate(sr)
                    out_wf.writeframes(mastered_pcm)
                wav_bytes = out_buf.getvalue()

        tmp = self.cache_dir / f"cloud_{cache_key}.tmp.wav"
        tmp.write_bytes(wav_bytes)
        tmp.replace(cached_path)

        return SynthesizedClip(
            wav_bytes=wav_bytes,
            duration_s=round(float(metrics.get("duration_s", 0.0)), 3),
            synth_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            cached=False,
            metrics=metrics,
        )
