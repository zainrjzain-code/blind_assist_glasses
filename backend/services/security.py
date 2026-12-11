"""Authentication, HMAC signed audio URLs, input validation, and rate limiting."""

from __future__ import annotations

import hashlib
import hmac
import re
import threading
import time
from collections import deque
from typing import Deque, Dict, Optional, Tuple

SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9._-]{2,64}$")


def validate_safe_id(value: str, field_name: str = "id") -> str:
    cleaned = (value or "").strip()
    if not SAFE_ID_RE.match(cleaned):
        raise ValueError(f"Invalid {field_name}: must be 2-64 chars [a-zA-Z0-9._-]")
    return cleaned


def verify_token(provided: Optional[str], allowed_tokens: Tuple[str, ...]) -> bool:
    """Constant-time token check against configured allowed tokens."""
    if not allowed_tokens:
        # Fail closed when tokens are unconfigured!
        return False
    candidate = (provided or "").strip()
    if not candidate:
        return False
    return any(hmac.compare_digest(candidate, valid) for valid in allowed_tokens)


def extract_bearer_token(auth_header: Optional[str]) -> str:
    if not auth_header:
        return ""
    parts = auth_header.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return auth_header.strip()


def sign_audio_access(
    audio_id: str,
    session_id: str,
    expires_at: int,
    secret: str,
) -> str:
    """Compute HMAC-SHA256 signature binding audio_id + session_id + expiration."""
    payload = f"{audio_id}:{session_id}:{expires_at}".encode("utf-8")
    return hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def verify_audio_signature(
    audio_id: str,
    session_id: str,
    expires_at: int,
    signature: str,
    secret: str,
    now_ts: Optional[float] = None,
) -> Tuple[bool, str]:
    now = time.time() if now_ts is None else float(now_ts)
    if now > float(expires_at):
        return False, "Audio URL expired"
    expected = sign_audio_access(audio_id, session_id, expires_at, secret)
    if not signature or not hmac.compare_digest(signature.strip(), expected):
        return False, "Invalid audio signature"
    return True, "ok"


def validate_image_bytes(data: bytes, max_bytes: int) -> Tuple[bool, str]:
    """Validate uploaded image payload size and magic bytes (JPEG or PNG)."""
    if not data:
        return False, "Empty image payload"
    if len(data) > max_bytes:
        return False, f"Image exceeds max size ({len(data)} > {max_bytes} bytes)"
    is_jpeg = len(data) >= 4 and data[:2] == b"\xff\xd8" and b"\xff\xd9" in data[-64:]
    is_png = len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n"
    if not (is_jpeg or is_png):
        return False, "Unsupported image format (expected valid JPEG or PNG)"
    return True, "ok"


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter per device/client key."""

    def __init__(self, max_requests: int = 30, window_s: float = 10.0) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_s = max(1.0, float(window_s))
        self._lock = threading.Lock()
        self._hits: Dict[str, Deque[float]] = {}

    def allow(self, key: str, now_s: Optional[float] = None) -> Tuple[bool, float]:
        """Return (allowed, retry_after_s)."""
        now = time.monotonic() if now_s is None else float(now_s)
        cutoff = now - self.window_s
        with self._lock:
            dq = self._hits.setdefault(key, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                retry_after = max(0.2, self.window_s - (now - dq[0]))
                return False, round(retry_after, 2)
            dq.append(now)
            return True, 0.0
