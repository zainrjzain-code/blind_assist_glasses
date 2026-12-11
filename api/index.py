"""Vercel Serverless Fluid Compute entrypoint for BlindAssist 24/7 Cloud AI + Pakistani Urdu TTS.

100% Free on Vercel Hobby (NO credit card required):
  - Downloads pre-exported ONNX models (`yolo11s_320.onnx`, `uvh26_320.onnx`) once into `/tmp`
    from free Hugging Face Model Hub (`Ammailah/blindassist-models`).
  - Uses pure `onnxruntime` (zero PyTorch) + Pakistani Urdu Neural TTS (`edge-tts` / Piper).
"""

from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

HF_BASE = os.environ.get(
    "BLINDASSIST_HF_MODEL_BASE",
    "https://huggingface.co/Ammailah/blindassist-models/resolve/main",
).rstrip("/")


def _ensure_file(url: str, dst: Path) -> Path:
    if dst.is_file() and dst.stat().st_size > 1024:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    urllib.request.urlretrieve(url, str(tmp))
    tmp.replace(dst)
    return dst


def _bootstrap_vercel_models() -> None:
    os.environ.setdefault("BLINDASSIST_CLOUD_MODE", "1")
    os.environ.setdefault("BLINDASSIST_AI_RUNTIME", "onnx")
    os.environ.setdefault("BLINDASSIST_DATA_DIR", "/tmp/blindassist_data")
    os.environ.setdefault("BLINDASSIST_IMGSZ", "320")
    os.environ.setdefault("BLINDASSIST_CONF", "0.35")
    os.environ.setdefault("BLINDASSIST_RATE_LIMIT_MAX_REQ", "120")
    os.environ.setdefault("BLINDASSIST_RATE_LIMIT_WINDOW_S", "60")

    onnx_dir = Path("/tmp/blindassist_models/onnx")
    y_onnx = _ensure_file(f"{HF_BASE}/onnx/yolo11s_320.onnx", onnx_dir / "yolo11s_320.onnx")
    _ensure_file(f"{HF_BASE}/onnx/yolo11s_320.names.json", onnx_dir / "yolo11s_320.names.json")
    os.environ["BLINDASSIST_MODEL_ID"] = str(y_onnx)

    if os.environ.get("BLINDASSIST_ENABLE_SPECIALIST", "1") == "1":
        try:
            u_onnx = _ensure_file(f"{HF_BASE}/onnx/uvh26_320.onnx", onnx_dir / "uvh26_320.onnx")
            _ensure_file(f"{HF_BASE}/onnx/uvh26_320.names.json", onnx_dir / "uvh26_320.names.json")
            os.environ["BLINDASSIST_SPECIALIST_MODEL"] = str(u_onnx)
        except Exception:
            os.environ["BLINDASSIST_SPECIALIST_MODEL"] = ""


_bootstrap_vercel_models()

from backend.api.app import create_app  # noqa: E402

app = create_app()
