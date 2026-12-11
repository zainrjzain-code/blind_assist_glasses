"""Create or inspect BlindAssist Free Web Service on Render via Render REST API v1."""

from __future__ import annotations

import json
import os
import secrets
import sys
import requests


def main() -> int:
    key = (os.environ.get("RENDER_API_KEY") or "").strip()
    if not key:
        print("ERROR: Set RENDER_API_KEY")
        return 1
    hdr = {
        "Authorization": f"Bearer {key}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    }

    owners = requests.get("https://api.render.com/v1/owners", headers=hdr, timeout=15).json()
    owner_id = owners[0]["owner"]["id"]
    print("Owner:", owner_id, owners[0]["owner"].get("email"))

    existing = requests.get("https://api.render.com/v1/services?limit=20", headers=hdr, timeout=15).json()
    for item in existing:
        svc = item.get("service", {})
        if svc.get("name") == "blindassist-cloud":
            print("EXISTING SERVICE:", svc.get("id"), svc.get("serviceDetails", {}).get("url"))
            return 0

    mode = os.environ.get("RENDER_RUNTIME", "docker").strip().lower()
    region = os.environ.get("RENDER_REGION", "singapore").strip().lower()

    if mode == "python":
        svc_details = {
            "runtime": "python",
            "plan": "free",
            "region": region,
            "healthCheckPath": "/health",
            "envSpecificDetails": {
                "buildCommand": "pip install -r backend/requirements-render.txt",
                "startCommand": "uvicorn backend.api.app:app --host 0.0.0.0 --port $PORT",
            },
        }
    else:
        svc_details = {
            "runtime": "docker",
            "plan": "free",
            "region": region,
            "healthCheckPath": "/health",
            "envSpecificDetails": {
                "dockerfilePath": "./Dockerfile.render",
                "dockerContext": ".",
            },
        }

    payload = {
        "type": "web_service",
        "name": "blindassist-cloud",
        "ownerId": owner_id,
        "repo": "https://github.com/zainrjzain-code/blind_assist_glasses",
        "branch": "main",
        "autoDeploy": "yes",
        "serviceDetails": svc_details,
        "envVars": [
            {"key": "BLINDASSIST_CLOUD_MODE", "value": "1"},
            {"key": "BLINDASSIST_AI_RUNTIME", "value": "onnx"},
            {"key": "BLINDASSIST_MODEL_ID", "value": "models/onnx/yolo11s_320.onnx"},
            {"key": "BLINDASSIST_SPECIALIST_MODEL", "value": "models/onnx/uvh26_320.onnx"},
            {"key": "BLINDASSIST_IMGSZ", "value": "320"},
            {"key": "BLINDASSIST_CONF", "value": "0.35"},
            {"key": "BLINDASSIST_DATA_DIR", "value": "/tmp/blindassist_data"},
            {"key": "BLINDASSIST_DEVICE_TOKENS", "value": os.environ.get("BLINDASSIST_DEVICE_TOKENS", "")},
            {"key": "BLINDASSIST_CLIENT_TOKENS", "value": os.environ.get("BLINDASSIST_CLIENT_TOKENS", "")},
            {"key": "BLINDASSIST_SIGNING_SECRET", "value": secrets.token_hex(32)},
        ],
    }
    r = requests.post("https://api.render.com/v1/services", headers=hdr, json=payload, timeout=30)
    print(f"CREATE ({mode}/{region}) STATUS:", r.status_code)
    print(r.text[:1500])
    return 0 if r.status_code in (200, 201) else 1


if __name__ == "__main__":
    raise SystemExit(main())
