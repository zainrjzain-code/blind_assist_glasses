# BlindAssist 24/7 Cloud Backend Container (Hugging Face Spaces Free 16GB RAM / Docker)
# Runs FastAPI + YOLO11s @ 480px + Pakistani UVH-26 Specialist + Offline Piper Urdu TTS
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    BLINDASSIST_HOST=0.0.0.0 \
    BLINDASSIST_PORT=7860 \
    BLINDASSIST_CLOUD_MODE=1 \
    BLINDASSIST_DATA_DIR=/tmp/blindassist_data \
    BLINDASSIST_MODEL_ID=yolo11s.pt \
    BLINDASSIST_SPECIALIST_MODEL=models/pakistan_street/UVH-26-MV-YOLOv11-S.pt \
    BLINDASSIST_IMGSZ=480 \
    BLINDASSIST_CONF=0.48 \
    BLINDASSIST_RATE_LIMIT_MAX_REQ=120 \
    BLINDASSIST_RATE_LIMIT_WINDOW_S=60 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

# System deps for OpenCV headless + Piper eSpeak-ng runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    espeak-ng \
    && rm -rf /var/lib/apt/lists/*

# Non-root user (UID 1000 — Hugging Face Spaces standard)
RUN useradd -m -u 1000 user
WORKDIR /app

COPY backend/requirements-cloud.txt /app/backend/requirements-cloud.txt
RUN pip install --upgrade pip && \
    pip install --extra-index-url https://download.pytorch.org/whl/cpu torch torchvision && \
    pip install -r /app/backend/requirements-cloud.txt

# Copy BlindAssist AI, Urdu TTS, and Cloud API modules
COPY audio/ /app/audio/
COPY camera/ /app/camera/
COPY config/ /app/config/
COPY detection/ /app/detection/
COPY intelligence/ /app/intelligence/
COPY utils/ /app/utils/
COPY backend/ /app/backend/
COPY shared/ /app/shared/
COPY models/piper/ /app/models/piper/
COPY models/pakistan_street/UVH-26-MV-YOLOv11-S.pt /app/models/pakistan_street/UVH-26-MV-YOLOv11-S.pt
COPY yolo11s.pt /app/yolo11s.pt

RUN mkdir -p /tmp/blindassist_data /tmp/Ultralytics && \
    chown -R user:user /app /tmp/blindassist_data /tmp/Ultralytics

USER user

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import os, urllib.request; p=os.environ.get('PORT','7860'); urllib.request.urlopen(f'http://127.0.0.1:{p}/health', timeout=3)"

CMD ["sh", "-c", "uvicorn backend.api.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
