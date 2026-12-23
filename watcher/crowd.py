"""Crowd at gate: 3+ people sustained -> alert / camera show.

Pose tracking here is single-person, so people are counted by
counting FACES with OpenCV Haar cascades (frontal, plus profile if
the bundled cascade loads) from the opencv-contrib wheel. This is
box counting only: NO face recognition, NO identity, no embeddings,
nothing stored per-person. A box is a box.

Honest limits of Haar face counting at a door camera:

- Backs of heads, turned-away faces, and the high-angle tops of
  heads this camera mostly sees are UNDERCOUNTED — a real crowd
  facing away may count 0-2 and stay silent. The caption says so.
- Posters, photos, screens, or face-like patterns could false-count;
  the sustained rule (>= crowd_seconds, mostly-qualifying
  observations) is the mitigation, not a cure.
- Small/distant faces below ~28 px at 480 px wide are ignored on
  purpose (conservative detectMultiScale), so far-corridor crowds
  undercount too.

Rule: an observation qualifies when count >= crowd_min_people
(default 3). A segment spans qualifying observations; gaps between
qualifying observations up to 2.5 s are tolerated (face flicker),
non-qualifying observations between qualifying ones count against
the segment, and the segment alerts when its span reaches
crowd_seconds (default 10) with >= 70% qualifying observations.
Two people never alert; a family group passing in under 10 s never
alerts. Counting runs at most ~2 fps (0.5 s cadence cap) on a grey
copy downscaled to <= 480 px wide, to bound NAS CPU.

Family exemption: a secret-handshake wave in the episode or within
+-3 minutes of the crowd segment means guests, not an alarm — no
Telegram, no camera show, just a log line and an optional Echo note
("Guests at the gate"). Decision is at episode end so a late wave
still exempts.

Alert legs (each failure-isolated): Telegram photo (best-evidence
frame at max count, face boxes annotated best-effort), bedroom
camera show via CameraShow.show_now(reason="crowd",
bypass_cooldown=False) if crowd_show_camera (go-home is handled
inside CameraShow), and an optional Echo announce if
crowd_alert_notify_entity is set. No Telegram env / dry-run / no
evidence frame = log-only would-alert (show + announce still run;
CameraShow and the announce leg handle dry-run themselves).
10-minute cooldown between crowd alerts. If cv2 or the cascade is
unavailable the counter returns None, the guard logs once and never
alerts — counting we cannot do must not guess.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import datetime

from .tamper import HANDSHAKE_WINDOW_SECONDS, TelegramSender, encode_frame_jpeg

log = logging.getLogger("wave-greet.crowd")

DEFAULT_MIN_PEOPLE = 3
DEFAULT_CROWD_SECONDS = 10.0
DEFAULT_COOLDOWN_SECONDS = 600.0    # 10 min between crowd alerts
COUNT_MIN_INTERVAL = 0.5            # ~2 fps counting cadence cap
MAX_GAP_SECONDS = 2.5               # qualifying-obs gap tolerated
MIN_QUALIFYING_FRACTION = 0.7       # of observations in segment
EXTEND_RECENT_SECONDS = 8.0         # qualifying count this recent
                                    # keeps the watch alive
MERGE_IOU = 0.3                     # frontal/profile dedupe
DETECT_MAX_WIDTH = 480              # grey downscale cap
DETECT_MIN_FACE_PX = 28             # at DETECT_MAX_WIDTH


# -- box geometry ----------------------------------------------------

def box_iou(a, b) -> float:
    """Intersection-over-union of normalised (x, y, w, h) boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def merge_boxes(boxes, iou_threshold: float = MERGE_IOU) -> list:
    """Dedupe overlapping detections (frontal + profile cascades
    firing on the same face). Largest box wins; a box overlapping a
    kept box with IoU > threshold is the same face, dropped."""
    ordered = sorted((tuple(float(v) for v in b) for b in boxes),
                     key=lambda b: b[2] * b[3], reverse=True)
    kept: list = []
    for box in ordered:
        if box[2] <= 0 or box[3] <= 0:
            continue
        if any(box_iou(box, k) > iou_threshold for k in kept):
            continue
        kept.append(box)
    return sorted(kept, key=lambda b: (b[0], b[1]))


def annotate_crowd_jpeg(jpeg: bytes, boxes, count: int,
                        cv2_module=None) -> bytes:
    """Draw face boxes + count on the alert photo. Best-effort: any
    failure (including cv2 missing) returns the original bytes."""
    try:
        cv2 = cv2_module
        if cv2 is None:
            import cv2
        import numpy as np
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8),
                             cv2.IMREAD_COLOR)
        if frame is None:
            return jpeg
        h, w = frame.shape[0], frame.shape[1]
        for (x, y, bw, bh) in boxes or []:
            cv2.rectangle(frame, (int(x * w), int(y * h)),
                          (int((x + bw) * w), int((y + bh) * h)),
                          (0, 0, 255), 2)
        cv2.putText(frame, f"{count} faces", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        ok, buf = cv2.imencode(".jpg", frame,
                               [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes() if ok else jpeg
    except Exception as exc:
        log.warning("crowd: photo annotate failed (%s); sending raw", exc)
        return jpeg


# -- face counting ---------------------------------------------------

class HaarFaceCounter:
    """Count faces with bundled Haar cascades. Callable:
    counter(frame) -> list of normalised (x, y, w, h) boxes, or None
    when counting is unavailable (cv2/cascade missing, undecodable
    frame) — None means "unknown", never "zero people".

    frame may be a BGR ndarray or jpeg bytes (whichever the capture
    source gave the observer). cv2 is imported lazily on first use.
    Counting only — no recognition or identity of any kind.
    """

    def __init__(self, cv2_module=None):
        self._cv2 = cv2_module
        self._tried = cv2_module is not None
        self._cascades: list = []
        self.available: bool | None = None  # None = not tried yet
        if cv2_module is not None:
            self._load_cascades(cv2_module)

    def _load(self):
        if not self._tried:
            self._tried = True
            try:
                import cv2
                self._cv2 = cv2
            except Exception as exc:
                log.warning("crowd: cv2 unavailable (%s); "
                            "face counting off", exc)
                self._cv2 = None
                self.available = False
                return None
            self._load_cascades(self._cv2)
        return self._cv2 if self.available else None

    def _load_cascades(self, cv2) -> None:
        base = getattr(getattr(cv2, "data", None), "haarcascades", "")
        frontal = self._cascade(
            cv2, os.path.join(base, "haarcascade_frontalface_default.xml"))
        if frontal is None:
            log.warning("crowd: frontal face cascade unavailable; "
                        "face counting off")
            self.available = False
            return
        self._cascades = [frontal]
        profile = self._cascade(
            cv2, os.path.join(base, "haarcascade_profileface.xml"))
        if profile is not None:
            self._cascades.append(profile)
        self.available = True

    @staticmethod
    def _cascade(cv2, path):
        try:
            if not path or not os.path.exists(path):
                return None
            cascade = cv2.CascadeClassifier(path)
            return None if cascade.empty() else cascade
        except Exception as exc:
            log.warning("crowd: cascade load failed (%s)", exc)
            return None

    def __call__(self, frame):
        cv2 = self._load()
        if cv2 is None or frame is None:
            return None
        try:
            if isinstance(frame, (bytes, bytearray)):
                import numpy as np
                frame = cv2.imdecode(
                    np.frombuffer(bytes(frame), np.uint8),
                    cv2.IMREAD_COLOR)
                if frame is None:
                    return None
            h, w = frame.shape[0], frame.shape[1]
            if len(frame.shape) == 2:
                gray = frame
            else:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if w > DETECT_MAX_WIDTH:
                scale = DETECT_MAX_WIDTH / w
                gray = cv2.resize(
                    gray, (DETECT_MAX_WIDTH, max(1, round(h * scale))),
                    interpolation=cv2.INTER_AREA)
            gh, gw = gray.shape[0], gray.shape[1]
            # ~28 px minimum face at 480 wide, scaled to actual width.
            min_face = max(16, round(DETECT_MIN_FACE_PX * gw
                                     / DETECT_MAX_WIDTH))
            boxes = []
            for cascade in self._cascades:
                found = cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5,
                    minSize=(min_face, min_face))
                for (x, y, bw, bh) in found if found is not None else []:
                    boxes.append((x / gw, y / gh, bw / gw, bh / gh))
            return merge_boxes(boxes)
        except Exception as exc:  # counting must never break the watch
            log.warning("crowd: face count failed (%s)", exc)
            return None


# -- segment ---------------------------------------------------------

@dataclass
class _Segment:
    start_t: float                 # first qualifying observation
    last_qual_t: float             # latest qualifying observation
    obs_total: int = 0             # observations inside the segment
    obs_qualifying: int = 0
    max_count: int = 0
    # Best evidence: frame/jpeg at max count (tie: latest).
    best_jpeg: bytes | None = None
    best_frame: object = None
    best_boxes: list = field(default_factory=list)
    best_count: int = 0

    @property
    def span(self) -> float:
        return max(0.0, self.last_qual_t - self.start_t)

    @property
    def qualifying_fraction(self) -> float:
        return (self.obs_qualifying / self.obs_total
                if self.obs_total else 0.0)


class CrowdGuard:
    """Episode-scoped crowd decision.

    Lifecycle mirrors LingerGuard/TamperGuard: begin_episode() ->
    observe(frame, jpeg, left, right, t) per sampled frame ->
    finish_episode(wave_detected=...) -> outcome string.
    note_handshake() whenever a wave is accepted in any episode.
    counter(frame) -> normalised boxes or None is injectable for
    tests; default is HaarFaceCounter. camera_show is a CameraShow
    (show_now) or None; speaker(entity, message) is HAClient.speak
    or None. Decision at episode end so a late wave exempts.
    """

    def __init__(self, cfg, state: dict, sender: TelegramSender | None = None,
                 clock=time.monotonic, wall_clock=datetime.now,
                 runner=None, speaker=None, camera_show=None,
                 counter=None):
        self.cfg = cfg
        self.state = state
        self.clock = clock
        self.wall_clock = wall_clock
        self.runner = runner or (lambda fn: fn())
        self.speaker = speaker
        self.camera_show = camera_show
        self.counter = counter if counter is not None else HaarFaceCounter()
        if sender is None:
            sender = TelegramSender(
                getattr(cfg, "telegram_bot_token", ""),
                getattr(cfg, "telegram_chat_id", ""))
        self.sender = sender
        self.enabled = bool(getattr(cfg, "crowd_enabled", True))
        self.min_people = max(1, int(getattr(cfg, "crowd_min_people",
                                             DEFAULT_MIN_PEOPLE)))
        self.threshold = float(getattr(cfg, "crowd_seconds",
                                       DEFAULT_CROWD_SECONDS))
        self.cooldown_seconds = float(
            getattr(cfg, "crowd_cooldown_seconds",
                    DEFAULT_COOLDOWN_SECONDS))
        self._last_alert_at: float | None = None
        self._last_handshake_at: float | None = None
        self._counter_unavailable_logged = False
        self._lock = threading.Lock()
        self._reset_episode()
        state.setdefault("last_crowd_alert", None)
        state.setdefault("last_crowd_would_alert", None)
        state.setdefault("crowd_guard",
                         "disabled" if not self.enabled else
                         "armed" if sender.configured else "log-only")

    # -- lifecycle ---------------------------------------------------
    def _reset_episode(self) -> None:
        self._segment: _Segment | None = None
        self._pending_nonqual = 0   # non-qualifying obs not yet known
        #                             to be inside the segment
        self._candidate: _Segment | None = None  # snapshot that met
        #                                          the sustained rule
        self._best_segment: _Segment | None = None
        self._last_count_t: float | None = None
        self._last_qualifying_t: float | None = None
        self._last_person_t: float | None = None
        self._last_count: int | None = None

    def begin_episode(self) -> None:
        with self._lock:
            self._reset_episode()

    def note_handshake(self, t: float | None = None) -> None:
        with self._lock:
            self._last_handshake_at = self.clock() if t is None else t

    @property
    def crowd_seen_recently(self) -> bool:
        """A qualifying count (>= min_people) within the last 8 s."""
        if self._last_qualifying_t is None:
            return False
        return self.clock() - self._last_qualifying_t \
            <= EXTEND_RECENT_SECONDS

    # Alias for coordinators that ask every guard the same question;
    # for crowd it means a qualifying crowd, not any single person
    # (main extends on pose presence separately).
    person_seen_recently = crowd_seen_recently

    def should_extend_watch(self, elapsed: float) -> bool:
        """Keep watching past the wave window only while a qualifying
        crowd count is recent; the coordinator caps total watch."""
        if not self.enabled:
            return False
        if elapsed < float(getattr(self.cfg, "watch_window_seconds", 8.0)):
            return True
        return self.crowd_seen_recently

    # -- observation -------------------------------------------------
    def observe(self, frame, jpeg, left, right, t: float) -> None:
        if not self.enabled:
            return
        try:
            with self._lock:
                self._observe(frame, jpeg, left, right, t)
        except Exception as exc:  # never break the watch/greeting
            log.error("crowd observe failed: %s", exc)

    def _close_segment(self) -> None:
        if self._segment is None:
            return
        if self._best_segment is None or \
                self._segment.span > self._best_segment.span:
            self._best_segment = self._segment
        self._segment = None
        self._pending_nonqual = 0

    def _observe(self, frame, jpeg, left, right, t: float) -> None:
        if left is not None or right is not None:
            self._last_person_t = t
        if frame is None and not jpeg:
            return  # nothing to count in
        if self._last_count_t is not None and \
                t - self._last_count_t < COUNT_MIN_INTERVAL - 1e-9:
            return  # ~2 fps cadence cap, bounds NAS CPU
        self._last_count_t = t
        try:
            boxes = self.counter(frame if frame is not None else jpeg)
        except Exception as exc:
            boxes = None
            if not self._counter_unavailable_logged:
                log.warning("crowd: counter raised (%s); treating as "
                            "unavailable", exc)
        if boxes is None:
            if not self._counter_unavailable_logged:
                self._counter_unavailable_logged = True
                log.warning("crowd: face counter unavailable; crowd "
                            "guard will not alert")
                if getattr(self.counter, "available", None) is False:
                    self.state["crowd_guard"] = "log-only"
            return
        boxes = [tuple(float(v) for v in b) for b in boxes]
        count = len(boxes)
        self._last_count = count
        if count < self.min_people:
            if self._segment is not None:
                if t - self._segment.last_qual_t > MAX_GAP_SECONDS:
                    self._close_segment()  # crowd dispersed
                else:
                    # Tentatively inside the segment; only committed
                    # if another qualifying obs lands within the gap
                    # (trailing dispersal doesn't drag the fraction).
                    self._pending_nonqual += 1
            return
        # Qualifying observation.
        self._last_qualifying_t = t
        if self._segment is not None and \
                t - self._segment.last_qual_t > MAX_GAP_SECONDS:
            self._close_segment()
        if self._segment is None:
            self._segment = _Segment(start_t=t, last_qual_t=t)
            self._pending_nonqual = 0
        seg = self._segment
        seg.obs_total += self._pending_nonqual + 1
        seg.obs_qualifying += 1
        self._pending_nonqual = 0
        seg.last_qual_t = max(seg.last_qual_t, t)
        seg.max_count = max(seg.max_count, count)
        if count >= seg.best_count and (jpeg or frame is not None):
            seg.best_jpeg = jpeg
            seg.best_frame = None if jpeg else (
                frame.copy() if hasattr(frame, "copy") else frame)
            seg.best_boxes = list(boxes)
            seg.best_count = count
        if seg.span >= self.threshold and \
                seg.qualifying_fraction >= MIN_QUALIFYING_FRACTION:
            # Snapshot: later dispersal/flicker must not un-happen a
            # crowd that already sustained. Keep the longest.
            if self._candidate is None or \
                    seg.span >= self._candidate.span:
                self._candidate = replace(seg,
                                          best_boxes=list(seg.best_boxes))

    # -- decision ----------------------------------------------------
    def finish_episode(self, wave_detected: bool = False) -> str:
        """Decide at watch end. Returns outcome string for logs/tests:
        disabled / below-threshold / guest-handshake / cooldown /
        would-alert / alerted / alert-failed. Never raises."""
        try:
            with self._lock:
                return self._finish(wave_detected)
        except Exception as exc:  # isolation from greeting legs
            log.error("crowd finish failed: %s", exc)
            return "alert-failed"

    def _finish(self, wave_detected: bool) -> str:
        if not self.enabled:
            return "disabled"
        now = self.clock()
        if wave_detected:
            self._last_handshake_at = now
        self._close_segment()
        seg = self._candidate
        if seg is None:
            best = self._best_segment
            if best is not None and best.max_count >= self.min_people:
                log.info(
                    "crowd: below threshold max_faces=%d span=%.1fs/%.0fs "
                    "qualifying=%.0f%% of %d obs",
                    best.max_count, best.span, self.threshold,
                    100 * best.qualifying_fraction, best.obs_total)
            return "below-threshold"
        # Family exemption: handshake in the episode or within
        # +-3 min of the crowd segment = guests, not an alarm.
        if self._last_handshake_at is not None and (
                seg.start_t - HANDSHAKE_WINDOW_SECONDS
                <= self._last_handshake_at
                <= seg.last_qual_t + HANDSHAKE_WINDOW_SECONDS):
            log.info("crowd: %d faces for %.0fs — family handshake "
                     "seen, guests", seg.max_count, seg.span)
            self._announce("Guests at the gate")
            return "guest-handshake"
        if (self._last_alert_at is not None
                and now - self._last_alert_at < self.cooldown_seconds):
            log.info("crowd: %d faces for %.0fs — cooldown, no alert",
                     seg.max_count, seg.span)
            return "cooldown"
        caption = self._caption(seg)
        jpeg = seg.best_jpeg
        if jpeg is None and seg.best_frame is not None:
            jpeg = encode_frame_jpeg(seg.best_frame)
        if jpeg:
            jpeg = annotate_crowd_jpeg(jpeg, seg.best_boxes,
                                       seg.best_count or seg.max_count)
        self._last_alert_at = now
        # Local legs first (fast, urgent): bedroom show + Echo. Both
        # isolated; both run even when Telegram is log-only.
        self._show_camera()
        self._announce(f"Crowd at the gate: {seg.max_count} people "
                       f"for {int(round(seg.span))} seconds.")
        if getattr(self.cfg, "dry_run", False) \
                or not self.sender.configured or not jpeg:
            why = ("dry-run" if getattr(self.cfg, "dry_run", False) else
                   "no telegram env (log-only)"
                   if not self.sender.configured else
                   "no evidence frame captured")
            log.info("crowd WOULD-ALERT (%s): %s", why, caption)
            self.state["last_crowd_would_alert"] = \
                self.wall_clock().isoformat(timespec="seconds")
            return "would-alert"

        def send():
            try:
                self.sender.send_photo(jpeg, caption)
                log.info("crowd alert sent: %s", caption)
                self.state["last_crowd_alert"] = \
                    self.wall_clock().isoformat(timespec="seconds")
            except Exception as exc:
                log.error("crowd telegram alert failed: %s", exc)

        try:
            self.runner(send)
        except Exception as exc:
            log.error("crowd alert runner failed: %s", exc)
            return "alert-failed"
        return "alerted"

    def _show_camera(self) -> None:
        """Bedroom camera show, crowd reason, shared cooldown respected
        (bypass_cooldown=False); go-home handled inside CameraShow.
        Called even in dry-run — CameraShow logs dry-run itself, same
        as the wave path. Fully isolated."""
        if not getattr(self.cfg, "crowd_show_camera", True):
            return
        if self.camera_show is None:
            return
        try:
            self.camera_show.show_now(reason="crowd",
                                      bypass_cooldown=False)
        except Exception as exc:  # never block Telegram/announce
            log.error("crowd camera show failed: %s", exc)

    def _announce(self, message: str) -> None:
        """Optional Echo announce / guest note. Blank entity (default)
        = no Echo leg. Fully isolated."""
        entity = getattr(self.cfg, "crowd_alert_notify_entity", "") or ""
        if not entity:
            return
        try:
            if getattr(self.cfg, "dry_run", False):
                log.info("DRY-RUN would crowd-announce via %s: %r",
                         entity, message)
            elif self.speaker is None:
                log.warning("crowd announce entity set but no speaker "
                            "wired; skipping")
            else:
                self.speaker(entity, message)
                log.info("crowd announce spoke via %s: %r",
                         entity, message)
        except Exception as exc:  # never block other legs
            log.error("crowd announce failed via %s: %s", entity, exc)

    def _caption(self, seg: _Segment) -> str:
        when = self.wall_clock().strftime("%d %b, %I:%M %p")
        return (f"👥 Crowd at the gate — {when}\n"
                f"{seg.max_count} faces counted for {seg.span:.0f}s "
                f"with no family handshake. Faces counted, may "
                f"undercount turned heads.")
