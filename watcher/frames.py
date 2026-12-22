"""Frame capture + pose landmarks. Imported lazily so unit tests and
--check-config run without OpenCV/MediaPipe installed.

Tracking choice: MediaPipe Pose (legacy solutions API, model_complexity=0
"lite"; mediapipe pinned ==0.10.21 — solutions removed in 0.10.30 — and
the lite model is baked into the Docker image at build time).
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


def pose_api_check() -> str:
    """Startup self-check: import mediapipe and verify the legacy
    solutions Pose API exists. Returns the mediapipe version.

    Why: mediapipe>=0.10.30 removed mp.solutions; a range pin pulled it
    and tracking crashed on the first live motion event (2026-12-22).
    Import-only (no model load), so idle cost is just the import; the
    container fails fast at start instead of silently never greeting.
    """
    import mediapipe as mp

    version = getattr(mp, "__version__", "unknown")
    pose_cls = getattr(getattr(getattr(mp, "solutions", None), "pose", None),
                       "Pose", None)
    if pose_cls is None:
        raise RuntimeError(
            f"mediapipe {version} has no solutions.pose.Pose API "
            "(removed in >=0.10.30); pin mediapipe==0.10.21")
    return version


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


def collect_samples(cfg: Config, ha: HAClient, tracker: PoseTracker,
                    early_check=None):
    """Watch for watch_window_seconds at sample_fps. Returns (left, right,
    early_result). Source: RTSP directly, or HA camera proxy snapshots.
    If early_check(left, right) returns a positive result, stop watching
    immediately so the greeting lands while the hand is still up."""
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
            if early_check is not None:
                early = early_check(left, right)
                if early is not None:
                    log.info("wave seen early after %.1fs; stopping watch",
                             time.monotonic() - (deadline - cfg.watch_window_seconds))
                    return left, right, early
            elapsed = time.monotonic() - start
            if elapsed < interval:
                time.sleep(interval - elapsed)
    finally:
        if cap is not None:
            cap.release()
    log.info("watch window done: %d left / %d right wrist samples",
             len(left), len(right))
    return left, right, None
