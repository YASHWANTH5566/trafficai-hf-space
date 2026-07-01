# Hugging Face Spaces Dockerfile.
# Spaces requires the container to listen on port 7860 and run as a
# non-root user with a writable HOME (HF mounts the repo read-only-ish and
# enforces user-namespace restrictions on the free tier).

FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    wget \
    && rm -rf /var/lib/apt/lists/*

# HF Spaces runs containers as a non-root user (uid 1000) by convention.
RUN useradd -m -u 1000 appuser
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Generate short synthetic placeholder clips (no external network dependency)
# so the Space works out of the box. Swap in real footage afterward via the
# HF web UI or git push - see videos/README.md.
RUN mkdir -p videos models logs uploads outputs && \
    python generate_placeholder_videos.py

# Pre-download YOLOv8-nano weights at build time (not first-request time) so
# the Space's health check doesn't time out waiting on a ~6MB download plus
# model load on first hit. The `ultralytics` package downloads+caches the
# weights file to the given path the first time YOLO(...) is constructed.
RUN python -c "from ultralytics import YOLO; YOLO('models/yolov8n.pt')"

RUN chown -R appuser:appuser /app
USER appuser

ENV PYTHONUNBUFFERED=1 \
    HOME=/home/appuser \
    LOG_DIR=/app/logs \
    DEVICE=cpu \
    MODEL_WEIGHTS=models/yolov8n.pt \
    TARGET_FPS=6 \
    FRAME_WIDTH=640 \
    FRAME_HEIGHT=360

EXPOSE 7860

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
