"""Frame capture + pose landmarks. Imported lazily so unit tests and
--check-config run without OpenCV/MediaPipe installed.

Tracking choice: MediaPipe Pose (legacy solutions API, model_complexity=0
"lite", bundled with the pip package — no separate model download).
Why pose, not hands: a wave at room distance is a wrist-above-shoulder
oscillation; pose gives wrist+shoulder in one pass and works when fingers
are a few pixels wide. CPU-only, ~30-60 ms/frame on an old x86 core at
640px wide, and it only runs for ~6 s after a person event.
"""
from __future__ import annotations

import logging
import time

from .config import Config
from .ha_client import HAClient
from .wave import Sample

log = logging.getLogger("wave-greet.frames")

# MediaPipe Pose landmark indices
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_WRIST, RIGHT_WRIST = 15, 16


class PoseTracker:
    def __init__(self):
        import mediapipe as mp  # heavy import, only on first person event
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=False, model_complexity=0,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def samples_from_frame(self, frame_bgr, t: float) -> tuple[Sample | None, Sample | None]:
        import cv2
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._pose.process(rgb)
        if not result.pose_landmarks:
            return None, None
        lm = result.pose_landmarks.landmark

        def make(wrist: int, shoulder: int) -> Sample:
            return Sample(t=t, wrist_x=lm[wrist].x, wrist_y=lm[wrist].y,
                          shoulder_y=lm[shoulder].y,
                          visibility=getattr(lm[wrist], "visibility", 1.0))

        return make(LEFT_WRIST, LEFT_SHOULDER), make(RIGHT_WRIST, RIGHT_SHOULDER)

    def close(self):
        self._pose.close()


def collect_samples(cfg: Config, ha: HAClient, tracker: PoseTracker):
    """Watch for watch_window_seconds at sample_fps. Returns (left, right)
    wrist sample lists. Source: RTSP directly, or HA camera proxy snapshots."""
    import cv2
    import numpy as np

    left: list[Sample] = []
    right: list[Sample] = []
    interval = 1.0 / cfg.sample_fps
    deadline = time.monotonic() + cfg.watch_window_seconds
    cap = None
    if cfg.rtsp_url:
        cap = cv2.VideoCapture(cfg.rtsp_url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            raise RuntimeError("could not open RTSP stream (check URL/credentials/"
                               "camera account enabled in Tapo app)")
    try:
        while time.monotonic() < deadline:
            start = time.monotonic()
            if cap is not None:
                ok, frame = cap.read()
                if not ok:
                    log.warning("RTSP frame read failed; stopping watch window")
                    break
            else:
                jpeg = ha.camera_snapshot(cfg.camera_entity)
                frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    log.warning("HA snapshot decode failed")
                    break
            l_sample, r_sample = tracker.samples_from_frame(frame, start)
            if l_sample:
                left.append(l_sample)
            if r_sample:
                right.append(r_sample)
            elapsed = time.monotonic() - start
            if elapsed < interval:
                time.sleep(interval - elapsed)
    finally:
        if cap is not None:
            cap.release()
    log.info("watch window done: %d left / %d right wrist samples",
             len(left), len(right))
    return left, right
