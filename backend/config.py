"""Environment-driven configuration for BlindAssist Cloud Backend (zero hardcoded secrets)."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(env_path: Path) -> None:
    """Lightweight .env loader (avoids mandatory python-dotenv dependency)."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _split_csv(value: str) -> Tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _parse_bool(value: str, default: bool = False) -> bool:
    if not value:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class CloudConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    public_base_url: str = ""
    device_tokens: Tuple[str, ...] = field(default_factory=tuple)
    client_tokens: Tuple[str, ...] = field(default_factory=tuple)
    signing_secret: str = ""
    ai_runtime: str = "auto"  # auto | pytorch | onnx | mock
    model_id: str = "yolov8s-worldv2.pt"
    specialist_model: str = ""
    imgsz: int = 320
    conf_threshold: float = 0.24
    direction_calibrated: bool = False
    calibrated_steps: bool = False
    piper_model_path: Path = PROJECT_ROOT / "models" / "piper" / "ur_PK-fasih-medium-model.onnx"
    audio_ttl_s: int = 180
    signed_url_ttl_s: int = 180
    max_image_bytes: int = 2 * 1024 * 1024
    rate_limit_max_req: int = 30
    rate_limit_window_s: float = 10.0
    device_offline_s: float = 20.0
    data_dir: Path = PROJECT_ROOT / "logs" / "cloud_backend"
    supabase_url: str = ""
    supabase_service_key: str = ""
    supabase_storage_bucket: str = "blindassist-audio"


def load_cloud_config(env_file: Path | None = None) -> CloudConfig:
    """Load CloudConfig from environment variables (and optional `.env` file)."""
    _load_dotenv(env_file or (PROJECT_ROOT / ".env"))

    device_tokens = _split_csv(os.environ.get("BLINDASSIST_DEVICE_TOKENS", ""))
    client_tokens = _split_csv(os.environ.get("BLINDASSIST_CLIENT_TOKENS", ""))
    signing_secret = os.environ.get("BLINDASSIST_SIGNING_SECRET", "").strip()

    # For local dev without .env, generate ephemeral random tokens in memory (never hardcoded!)
    if not signing_secret:
        signing_secret = secrets.token_hex(32)

    piper_raw = os.environ.get("BLINDASSIST_PIPER_MODEL", "models/piper/ur_PK-fasih-medium-model.onnx").strip()
    piper_path = Path(piper_raw)
    if not piper_path.is_absolute():
        piper_path = PROJECT_ROOT / piper_path

    data_raw = os.environ.get("BLINDASSIST_DATA_DIR", "logs/cloud_backend").strip()
    data_dir = Path(data_raw)
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir

    return CloudConfig(
        host=os.environ.get("BLINDASSIST_HOST", "0.0.0.0"),
        port=int(os.environ.get("BLINDASSIST_PORT", os.environ.get("PORT", "8000"))),
        public_base_url=os.environ.get("BLINDASSIST_PUBLIC_BASE_URL", "").strip().rstrip("/"),
        device_tokens=device_tokens,
        client_tokens=client_tokens,
        signing_secret=signing_secret,
        ai_runtime=os.environ.get("BLINDASSIST_AI_RUNTIME", "auto").strip().lower(),
        model_id=os.environ.get("BLINDASSIST_MODEL_ID", "yolov8s-worldv2.pt").strip(),
        specialist_model=os.environ.get("BLINDASSIST_SPECIALIST_MODEL", "").strip(),
        imgsz=int(os.environ.get("BLINDASSIST_IMGSZ", "320")),
        conf_threshold=float(os.environ.get("BLINDASSIST_CONF", "0.24")),
        direction_calibrated=_parse_bool(os.environ.get("BLINDASSIST_DIRECTION_CALIBRATED", "false")),
        calibrated_steps=_parse_bool(os.environ.get("BLINDASSIST_CALIBRATED_STEPS", "false")),
        piper_model_path=piper_path,
        audio_ttl_s=int(os.environ.get("BLINDASSIST_AUDIO_TTL_S", "180")),
        signed_url_ttl_s=int(os.environ.get("BLINDASSIST_SIGNED_URL_TTL_S", "180")),
        max_image_bytes=int(os.environ.get("BLINDASSIST_MAX_IMAGE_BYTES", str(2 * 1024 * 1024))),
        rate_limit_max_req=int(os.environ.get("BLINDASSIST_RATE_LIMIT_MAX_REQ", "30")),
        rate_limit_window_s=float(os.environ.get("BLINDASSIST_RATE_LIMIT_WINDOW_S", "10")),
        device_offline_s=float(os.environ.get("BLINDASSIST_DEVICE_OFFLINE_S", "20")),
        data_dir=data_dir,
        supabase_url=os.environ.get("SUPABASE_URL", "").strip().rstrip("/"),
        supabase_service_key=os.environ.get("SUPABASE_SERVICE_KEY", "").strip(),
        supabase_storage_bucket=os.environ.get("SUPABASE_STORAGE_BUCKET", "blindassist-audio").strip(),
    )
