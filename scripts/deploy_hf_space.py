"""Deploy BlindAssist 24/7 Cloud Backend to Hugging Face Spaces (Free 16GB RAM Docker CPU).

Usage:
    set HF_TOKEN=hf_xxxxxxxxxxxxxxxxx
    python scripts/deploy_hf_space.py

Zero secrets are committed to any file:
  - Device tokens, client tokens, and signing secret are uploaded ONLY as Hugging Face Space Secrets.
  - Uses local `.env` tokens (so existing ESP32-CAM & Mobile tokens keep working seamlessly).
"""

from __future__ import annotations

import os
import secrets
import shutil
import sys
import tempfile
import time
from pathlib import Path

import requests
from huggingface_hub import HfApi

PROJECT_ROOT = Path(__file__).resolve().parent.parent

HF_SPACE_README = """---
title: BlindAssist Cloud AI
emoji: 👓
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# BlindAssist — 24/7 Cloud AI + Pakistani Urdu Piper TTS

Real-time assistive smart-glasses backend (ESP32-CAM -> YOLO11s + Pakistani UVH-26 -> Offline Pakistani Urdu Piper TTS -> Real-Time Mobile Audio).

Open `/mobile` with your BlindAssist Mobile Client Token.
"""


def load_env_dict(env_path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not env_path.is_file():
        return out
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def build_stage_dir(stage: Path) -> None:
    """Copy ONLY clean runtime files + models (never .env, secrets.h, logs, or tests)."""
    (stage / "README.md").write_text(HF_SPACE_README, encoding="utf-8")
    shutil.copy2(PROJECT_ROOT / "Dockerfile", stage / "Dockerfile")

    dirs_to_copy = [
        "audio",
        "camera",
        "config",
        "detection",
        "intelligence",
        "utils",
        "backend",
        "shared",
        "models/piper",
    ]
    for rel in dirs_to_copy:
        src = PROJECT_ROOT / rel
        dst = stage / rel
        shutil.copytree(
            src,
            dst,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", "*.db", "*.wav"),
        )

    # Copy trained YOLO models
    shutil.copy2(PROJECT_ROOT / "yolo11s.pt", stage / "yolo11s.pt")
    pak_dir = stage / "models" / "pakistan_street"
    pak_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        PROJECT_ROOT / "models" / "pakistan_street" / "UVH-26-MV-YOLOv11-S.pt",
        pak_dir / "UVH-26-MV-YOLOv11-S.pt",
    )


def main() -> int:
    hf_token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or "").strip()
    if not hf_token:
        print("ERROR: Set HF_TOKEN environment variable first (free Write token from https://huggingface.co/settings/tokens).")
        return 1

    space_name = os.environ.get("HF_SPACE_NAME", "blindassist-cloud").strip()
    env_vars = load_env_dict(PROJECT_ROOT / ".env")
    device_tokens = env_vars.get("BLINDASSIST_DEVICE_TOKENS") or f"ba_dev_{secrets.token_urlsafe(24)}"
    client_tokens = env_vars.get("BLINDASSIST_CLIENT_TOKENS") or f"ba_mob_{secrets.token_urlsafe(24)}"
    signing_secret = env_vars.get("BLINDASSIST_SIGNING_SECRET") or secrets.token_hex(32)

    api = HfApi(token=hf_token)
    who = api.whoami()
    username = who["name"]
    repo_id = f"{username}/{space_name}"
    subdomain = f"{username}-{space_name}".lower().replace("_", "-")
    public_url = f"https://{subdomain}.hf.space"

    print(f"[1/4] Authenticated as '{username}' -> creating/updating Space '{repo_id}'...")
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="docker",
        space_hardware="cpu-basic",
        private=False,
        exist_ok=True,
    )

    print("[2/4] Configuring encrypted Space Secrets (zero secrets in repo files)...")
    space_secrets = {
        "BLINDASSIST_DEVICE_TOKENS": device_tokens,
        "BLINDASSIST_CLIENT_TOKENS": client_tokens,
        "BLINDASSIST_SIGNING_SECRET": signing_secret,
        "BLINDASSIST_PUBLIC_BASE_URL": public_url,
    }
    for k, v in space_secrets.items():
        api.add_space_secret(repo_id=repo_id, key=k, value=v)

    print("[3/4] Staging & uploading BlindAssist Cloud + YOLO11s + Pakistani UVH-26 + Urdu Piper TTS...")
    with tempfile.TemporaryDirectory(prefix="ba_hf_stage_") as tmp:
        stage = Path(tmp)
        build_stage_dir(stage)
        api.upload_folder(
            folder_path=str(stage),
            repo_id=repo_id,
            repo_type="space",
            commit_message="Deploy BlindAssist 24/7 Cloud AI + Pakistani Urdu Piper TTS",
            delete_patterns=["*.pyc", "__pycache__/*"],
        )

    print(f"[4/4] Uploaded! Space URL: {public_url}")
    print(f"      Build logs: https://huggingface.co/spaces/{repo_id}?logs=build")
    print(f"      Mobile 1-click URL: {public_url}/mobile?token={client_tokens.split(',')[0]}&session=default-session")

    # Quick non-blocking status check
    try:
        rt = api.get_space_runtime(repo_id=repo_id)
        print(f"      Current Space stage: {rt.stage}")
    except Exception as exc:
        print(f"      Runtime status check note: {exc}")

    # Optionally wait if WAIT_FOR_HEALTH=1
    if os.environ.get("WAIT_FOR_HEALTH", "0") == "1":
        print("Waiting up to 8 minutes for Docker image build & /health -> 200 OK...")
        deadline = time.time() + 480
        while time.time() < deadline:
            try:
                rt = api.get_space_runtime(repo_id=repo_id)
                stage_str = str(rt.stage)
                r = requests.get(f"{public_url}/health", timeout=6)
                if r.status_code == 200 and '"status":"ok"' in r.text.replace(" ", ""):
                    print(f"CLOUD LIVE & VERIFIED! {public_url}/health -> {r.text}")
                    return 0
                print(f"  stage={stage_str} health={r.status_code}")
            except Exception as exc:
                print(f"  building/starting... ({type(exc).__name__})")
            time.sleep(15)
        print("Timed out waiting for Space build — check build logs URL above.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
