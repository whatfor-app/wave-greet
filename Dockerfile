FROM python:3.11-slim

# libgl/libglib for opencv + mediapipe native libs
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

ARG BUILD_SHA=local
ENV WAVE_GREET_BUILD_SHA=${BUILD_SHA}
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Bake the Pose lite model into the image + verify the solutions API at
# BUILD time. Without this, first Pose() tries to download the model at
# runtime into root-owned site-packages (non-root user can't write, NAS
# may be offline). Build fails loudly if mediapipe ever drops solutions.
RUN python -c "import mediapipe as mp; print('mediapipe', mp.__version__); \
    mp.solutions.pose.Pose(model_complexity=0).close(); print('pose model baked, solutions API OK')"
COPY watcher/ ./watcher/

RUN useradd --system --no-create-home wavegreet
USER wavegreet

ENV WAVE_GREET_CONFIG=/config/config.yaml PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp
HEALTHCHECK --interval=60s --timeout=5s --retries=3 \
    CMD curl -fs http://127.0.0.1:8765/health || exit 1

CMD ["python", "-m", "watcher.main"]
