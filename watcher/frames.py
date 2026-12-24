"""Frame capture + pose landmarks. Imported lazily so unit tests and
--check-config run without OpenCV/MediaPipe installed.

Tracking choice: MediaPipe Pose (legacy solutions API, model_complexity=0
"lite"; mediapipe pinned ==0.10.21 — solutions removed in 0.10.30 — and
the lite model is baked into the Docker image at build time).
Why pose, not hands: a wave at room distance is a wrist-above-shoulder
oscillation; pose gives wrist+shoulder in one pass and works when fingers
are a few pixels wide.

Frame starvation fix (live 2026-12-22 21:10 IST): the old loop fetched
an HA camera_proxy *snapshot* per frame, serially with decode+Pose, and
got only 3-4 samples per 6s watch (~2s/frame; HA snapshot grabs are
slow). Now a producer thread streams MJPEG from HA
(/api/camera_proxy_stream/<entity>), keeps only the LATEST frame
(stale frames dropped, never queued), frames are downscaled to
<=640px wide before Pose, and the tracker is preloaded at startup.
Snapshot polling remains as fallback if the stream fails.
"""
from __future__ import annotations

import logging
import threading
import time

from .config import Config
from .ha_client import HAClient
from .wave import Sample

log = logging.getLogger("wave-greet.frames")

# MediaPipe Pose landmark indices
NOSE = 0
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_HIP, RIGHT_HIP = 23, 24

_JPEG_SOI = b"\xff\xd8"
_JPEG_EOI = b"\xff\xd9"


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


def downscale_frame(frame, max_width: int, cv2_module=None):
    """Resize frame to at most max_width wide (aspect kept). No-op if
    already small or max_width<=0. Pose lite gains nothing above 640px
    and full-size frames cost real time on an old NAS CPU."""
    if max_width <= 0:
        return frame
    height, width = frame.shape[0], frame.shape[1]
    if width <= max_width:
        return frame
    if cv2_module is None:
        import cv2 as cv2_module
    new_height = max(1, round(height * max_width / width))
    return cv2_module.resize(frame, (max_width, new_height),
                             interpolation=cv2_module.INTER_AREA)


class PoseTracker:
    def __init__(self, max_width: int = 640):
        import cv2
        cv2.setNumThreads(1)  # 1-CPU container: avoid thread thrash
        import mediapipe as mp  # heavy import; preloaded at startup
        self.max_width = max_width
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=False, model_complexity=0,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def warmup(self) -> float:
        """Run one blank frame so model load/JIT cost is paid at startup,
        not inside the first watch window. Returns elapsed seconds."""
        import numpy as np
        start = time.monotonic()
        self.samples_from_frame(np.zeros((360, 640, 3), dtype=np.uint8), start)
        return time.monotonic() - start

    def samples_from_frame(self, frame_bgr, t: float,
                           max_width: int | None = None
                           ) -> tuple[Sample | None, Sample | None]:
        import cv2
        frame_bgr = downscale_frame(
            frame_bgr, self.max_width if max_width is None else max_width, cv2)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._pose.process(rgb)
        if not result.pose_landmarks:
            return None, None
        lm = result.pose_landmarks.landmark

        body_x = (lm[LEFT_SHOULDER].x + lm[RIGHT_SHOULDER].x) / 2
        body_y = (lm[LEFT_SHOULDER].y + lm[RIGHT_SHOULDER].y) / 2
        shoulder_width = abs(lm[LEFT_SHOULDER].x - lm[RIGHT_SHOULDER].x)

        def make(wrist: int, shoulder: int, elbow: int, hip: int) -> Sample:
            return Sample(t=t, wrist_x=lm[wrist].x, wrist_y=lm[wrist].y,
                          shoulder_y=lm[shoulder].y, elbow_y=lm[elbow].y,
                          shoulder_x=lm[shoulder].x,
                          hip_x=lm[hip].x, hip_y=lm[hip].y,
                          nose_y=lm[NOSE].y, nose_x=lm[NOSE].x,
                          body_x=body_x, body_y=body_y,
                          shoulder_width=shoulder_width,
                          visibility=getattr(lm[wrist], "visibility", 1.0))

        return (make(LEFT_WRIST, LEFT_SHOULDER, LEFT_ELBOW, LEFT_HIP),
                make(RIGHT_WRIST, RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_HIP))

    def close(self):
        self._pose.close()


class MJPEGParser:
    """Incremental multipart-JPEG parser. Boundary-agnostic: scans for
    JPEG SOI/EOI markers, ignoring multipart headers between frames.
    (Entropy-coded JPEG data escapes 0xFF as 0xFF00, so FFD9 only
    appears as end-of-image.)"""

    def __init__(self, max_buffer: int = 4 * 1024 * 1024):
        self._buf = bytearray()
        self.max_buffer = max_buffer

    def feed(self, chunk: bytes) -> list[bytes]:
        self._buf += chunk
        frames = []
        while True:
            soi = self._buf.find(_JPEG_SOI)
            if soi < 0:
                # Keep a possible split SOI (trailing 0xFF) only.
                if self._buf.endswith(b"\xff"):
                    del self._buf[:-1]
                else:
                    self._buf.clear()
                break
            if soi:
                del self._buf[:soi]
            eoi = self._buf.find(_JPEG_EOI, 2)
            if eoi < 0:
                break
            frames.append(bytes(self._buf[:eoi + 2]))
            del self._buf[:eoi + 2]
        if len(self._buf) > self.max_buffer:  # corrupt stream guard
            log.warning("MJPEG buffer overflow (%d bytes); dropping", len(self._buf))
            self._buf.clear()
        return frames


class LatestFrameBuffer:
    """One-slot frame buffer: producer overwrites, consumer always gets
    the newest frame. Stale frames are dropped, never queued, so pose
    can never fall behind real time."""

    def __init__(self):
        self._cond = threading.Condition()
        self._seq = 0
        self._item = None        # jpeg bytes (HA) or decoded frame (RTSP)
        self._ts = 0.0
        self._fetch_ms = 0.0
        self.received = 0
        self.dropped = 0         # overwritten before being consumed
        self._consumed_seq = 0
        self.error: str | None = None

    def put(self, item, fetch_ms: float = 0.0) -> None:
        with self._cond:
            if self._seq > self._consumed_seq:
                self.dropped += 1
            self._seq += 1
            self.received += 1
            self._item = item
            self._ts = time.monotonic()
            self._fetch_ms = fetch_ms
            self._cond.notify_all()

    def set_error(self, message: str) -> None:
        with self._cond:
            self.error = message
            self._cond.notify_all()

    def wait_first(self, timeout: float) -> bool:
        with self._cond:
            return self._cond.wait_for(
                lambda: self._seq > 0 or self.error is not None, timeout) \
                and self._seq > 0

    def get_newer(self, after_seq: int, timeout: float):
        """Block up to timeout for a frame newer than after_seq.
        Returns (seq, item, ts, fetch_ms) or None."""
        with self._cond:
            ok = self._cond.wait_for(
                lambda: self._seq > after_seq or self.error is not None,
                max(0.0, timeout))
            if not ok or self._seq <= after_seq:
                return None
            self._consumed_seq = self._seq
            return self._seq, self._item, self._ts, self._fetch_ms


def _stream_producer(resp, buf: LatestFrameBuffer, stop: threading.Event):
    parser = MJPEGParser()
    last_frame_at = time.monotonic()
    try:
        read = getattr(resp, "read1", None) or resp.read
        while not stop.is_set():
            chunk = read(65536)
            if not chunk:
                buf.set_error("camera stream ended")
                return
            for jpeg in parser.feed(chunk):
                now = time.monotonic()
                # fetch_ms for a stream = inter-frame arrival interval.
                buf.put(jpeg, fetch_ms=(now - last_frame_at) * 1000)
                last_frame_at = now
    except Exception as exc:  # socket timeout, HA restart, close on stop
        if not stop.is_set():
            buf.set_error(f"camera stream failed: {exc}")


def _snapshot_producer(ha: HAClient, entity: str, buf: LatestFrameBuffer,
                       stop: threading.Event, min_interval: float = 0.0):
    failures = 0
    while not stop.is_set():
        start = time.monotonic()
        try:
            jpeg = ha.camera_snapshot(entity)
        except Exception as exc:
            failures += 1
            # Log first + every 10th: HA HTTP 500 storms (live
            # 2026-12-24 10:35, 0.2fps) must not flood the log or
            # hammer HA; backoff caps at 5s, recovery is logged.
            if failures == 1 or failures % 10 == 0:
                log.warning("snapshot fetch failed (x%d): %s",
                            failures, exc)
            stop.wait(min(5.0, 0.5 * (2 ** min(failures - 1, 4))))
            continue
        if failures:
            log.info("snapshot fetch recovered after %d failures",
                     failures)
            failures = 0
        buf.put(jpeg, fetch_ms=(time.monotonic() - start) * 1000)
        # Pace: fetching faster than pose samples just loads HA/camera.
        remaining = min_interval - (time.monotonic() - start)
        if remaining > 0:
            stop.wait(remaining)


def _rtsp_producer(cap, buf: LatestFrameBuffer, stop: threading.Event):
    last_frame_at = time.monotonic()
    while not stop.is_set():
        ok, frame = cap.read()
        if not ok:
            buf.set_error("RTSP frame read failed")
            return
        now = time.monotonic()
        buf.put(frame, fetch_ms=(now - last_frame_at) * 1000)
        last_frame_at = now


class _WatchStats:
    def __init__(self, source: str):
        self.source = source
        self.attempted = 0
        self.fetch_ms: list[float] = []
        self.decode_ms: list[float] = []
        self.pose_ms: list[float] = []
        self.frame_size = "?"

    @staticmethod
    def _avg(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    def log(self, buf: LatestFrameBuffer, left: int, right: int,
            elapsed: float) -> None:
        log.info(
            "watch stats: source=%s elapsed=%.1fs frames_received=%d "
            "attempted=%d dropped_stale=%d avg_fetch_ms=%.0f "
            "avg_decode_ms=%.0f avg_pose_ms=%.0f frame=%s "
            "samples=%dL/%dR effective_fps=%.1f",
            self.source, elapsed, buf.received, self.attempted, buf.dropped,
            self._avg(self.fetch_ms), self._avg(self.decode_ms),
            self._avg(self.pose_ms), self.frame_size, left, right,
            self.attempted / elapsed if elapsed > 0 else 0.0)


def collect_samples(cfg: Config, ha: HAClient, tracker,
                    early_check=None, decode_jpeg=None, cv2_module=None,
                    observer=None, watch_seconds=None, extend_check=None):
    """Watch for watch_window_seconds, sampling the latest frame at up
    to sample_fps. Returns (left, right, early_result).

    Source preference: RTSP > HA MJPEG stream > HA snapshots (fallback
    if the stream yields no frame quickly). Capture runs in a producer
    thread; pose always works on the newest frame.

    observer(frame, jpeg_or_none, left_sample, right_sample, t) is
    called per sampled frame (tamper guard); its failures are isolated.
    watch_seconds overrides the watch duration (tamper extended watch);
    extend_check(elapsed) is consulted once past the normal wave
    window — returning False ends the watch early (e.g. no person
    present, so don't burn NAS CPU on a motion false positive)."""
    if cv2_module is None:
        import cv2 as cv2_module
    if decode_jpeg is None:
        import numpy as np

        def decode_jpeg(jpeg: bytes):
            return cv2_module.imdecode(np.frombuffer(jpeg, np.uint8),
                                       cv2_module.IMREAD_COLOR)

    left: list[Sample] = []
    right: list[Sample] = []
    interval = 1.0 / cfg.sample_fps
    start_all = time.monotonic()
    duration = watch_seconds or cfg.watch_window_seconds
    deadline = start_all + duration
    buf = LatestFrameBuffer()
    stop = threading.Event()
    resp = None
    cap = None
    source = "snapshot"
    producer = None
    prior_received = 0
    prior_dropped = 0

    def start_producer(target, *args):
        nonlocal producer
        producer = threading.Thread(target=target, args=args, daemon=True,
                                    name="wave-greet-capture")
        producer.start()
        return producer

    def stop_producer():
        nonlocal resp, cap
        stop.set()
        if resp is not None:
            try:  # unblock a stuck socket read, then close
                sock = resp.fp.raw._sock  # type: ignore[attr-defined]
                sock.shutdown(2)
            except Exception:
                pass
            try:
                resp.close()
            except Exception:
                pass
            resp = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
            cap = None
        if producer is not None:
            producer.join(timeout=1.0)

    try:
        if cfg.rtsp_url:
            source = "rtsp"
            cap = cv2_module.VideoCapture(cfg.rtsp_url)
            cap.set(cv2_module.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                raise RuntimeError(
                    "could not open RTSP stream (check URL/credentials/"
                    "camera account enabled in Tapo app)")
            start_producer(_rtsp_producer, cap, buf, stop)
        elif getattr(cfg, "use_ha_camera_stream", True):
            source = "ha-stream"
            try:
                resp = ha.camera_stream(cfg.camera_entity)
                start_producer(_stream_producer, resp, buf, stop)
                # Give the stream a brief chance; snapshots are the
                # slow-but-known fallback if it never delivers.
                if not buf.wait_first(min(3.0, duration / 2)):
                    raise RuntimeError(buf.error or "no stream frame in time")
            except Exception as exc:
                log.warning("HA camera stream unavailable (%s); "
                            "falling back to snapshots", exc)
                stop_producer()
                stop = threading.Event()
                buf = LatestFrameBuffer()
                source = "snapshot"
                start_producer(_snapshot_producer, ha, cfg.camera_entity,
                               buf, stop, interval)
        else:
            start_producer(_snapshot_producer, ha, cfg.camera_entity, buf, stop, interval)

        stats = _WatchStats(source)
        seq = 0
        next_sample_at = time.monotonic()
        first_frame = True
        snapshot_wait_logged = False
        while time.monotonic() < deadline:
            # Stall guard: no new frame for ~2s mid-watch -> snapshots.
            # Snapshots themselves take ~2s per HA grab (live 2026-12-22:
            # stream failed, fallback started, consumer gave up after 2s
            # before the first snapshot landed -> 0 samples). So on the
            # snapshot source, wait for the producer until the deadline
            # instead of breaking; it logs each fetch failure itself.
            stall_timeout = (deadline - time.monotonic()
                             if source == "snapshot" else 2.0)
            got = buf.get_newer(
                seq, min(stall_timeout, deadline - time.monotonic()))
            if got is None:
                if time.monotonic() >= deadline:
                    if source == "snapshot" and stats.attempted == 0:
                        log.warning(
                            "snapshot fallback produced no frame before "
                            "the watch deadline (HA snapshot grab slower "
                            "than the remaining window, or failing — see "
                            "'snapshot fetch failed' lines above)")
                    break
                if source != "snapshot":
                    log.warning("capture stalled (%s); falling back to "
                                "snapshots", buf.error or "no new frame 2s")
                    prior_received += buf.received
                    prior_dropped += buf.dropped
                    stop_producer()
                    stop = threading.Event()
                    buf = LatestFrameBuffer()
                    source = "snapshot"
                    stats.source = "snapshot(stall-fallback)"
                    seq = 0
                    start_producer(_snapshot_producer, ha, cfg.camera_entity,
                                   buf, stop, interval)
                    continue
                if not snapshot_wait_logged:
                    log.warning("waiting on snapshot producer: %s",
                                buf.error or "no snapshot yet")
                    snapshot_wait_logged = True
                continue
            seq, item, frame_ts, fetch_ms = got
            if first_frame:
                # Watch window counts from first frame, not stream setup.
                first_frame = False
                start_all = frame_ts
                deadline = frame_ts + duration
            # Pace to sample_fps: if frames arrive faster than pose
            # should run, wait — buffer keeps only the newest meanwhile.
            wait = next_sample_at - time.monotonic()
            if wait > 0:
                time.sleep(min(wait, max(0.0, deadline - time.monotonic())))
                newer = buf.get_newer(seq, 0)
                if newer is not None:
                    seq, item, frame_ts, fetch_ms = newer
            if time.monotonic() >= deadline:
                break
            next_sample_at = time.monotonic() + interval
            stats.attempted += 1
            stats.fetch_ms.append(fetch_ms)

            decode_start = time.monotonic()
            frame = item if source == "rtsp" else decode_jpeg(item)
            stats.decode_ms.append((time.monotonic() - decode_start) * 1000)
            if frame is None:
                log.warning("frame decode failed; skipping")
                continue
            stats.frame_size = f"{frame.shape[1]}x{frame.shape[0]}"
            frame = downscale_frame(frame, cfg.frame_max_width, cv2_module)

            pose_start = time.monotonic()
            l_sample, r_sample = tracker.samples_from_frame(frame, frame_ts)
            stats.pose_ms.append((time.monotonic() - pose_start) * 1000)
            if l_sample:
                left.append(l_sample)
            if r_sample:
                right.append(r_sample)
            if observer is not None:
                try:
                    observer(frame, None if source == "rtsp" else item,
                             l_sample, r_sample, frame_ts)
                except Exception as exc:  # observer never breaks watch
                    log.error("frame observer failed: %s", exc)
            if early_check is not None:
                early = early_check(left, right)
                if early is not None:
                    log.info("wave seen early after %.1fs; stopping watch",
                             time.monotonic() - start_all)
                    buf.received += prior_received; buf.dropped += prior_dropped
                    stats.log(buf, len(left), len(right),
                              time.monotonic() - start_all)
                    return left, right, early
            if extend_check is not None:
                elapsed = time.monotonic() - start_all
                if elapsed >= cfg.watch_window_seconds:
                    try:
                        keep = extend_check(elapsed)
                    except Exception as exc:
                        log.error("extend_check failed: %s", exc)
                        keep = False
                    if not keep:
                        log.info("watch ended at %.1fs (extend_check: "
                                 "no person present)", elapsed)
                        buf.received += prior_received
                        buf.dropped += prior_dropped
                        stats.log(buf, len(left), len(right), elapsed)
                        return left, right, None
        buf.received += prior_received; buf.dropped += prior_dropped
        stats.log(buf, len(left), len(right), time.monotonic() - start_all)
        return left, right, None
    finally:
        stop_producer()
