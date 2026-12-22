FROM python:3.11-slim

# libgl/libglib for opencv-headless + mediapipe native libs
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY watcher/ ./watcher/

RUN useradd --system --no-create-home wavegreet
USER wavegreet

ENV WAVE_GREET_CONFIG=/config/config.yaml PYTHONUNBUFFERED=1
HEALTHCHECK --interval=60s --timeout=5s --retries=3 \
    CMD curl -fs http://127.0.0.1:8765/health || exit 1

CMD ["python", "-m", "watcher.main"]
