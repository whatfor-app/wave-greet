"""Photographing/filming guard: sustained phone-hold pose proxy.

What this detects, honestly: a person holding their hand(s) up at
chest/face height, close together or centred, elbows bent, facing
the camera, and *still* for >= photographing_seconds (default 5)
with NO secret-handshake wave in the episode or within +-3 minutes.
That shape is consistent with photographing/filming the house, so
it earns a Telegram photo (same sender as the tamper guard; no
Telegram env or dry-run = log-only would-alert).

Limits of the proxy — the caption says these too, because the pose
model cannot see a phone at all:

- It cannot distinguish filming the house from a selfie, a video
  call, reading a phone held up, or holding some other object.
  The alert photo is the evidence; the caption only ever claims
  "possible photographing/filming".
- Direction is unknown: hands up toward the camera and hands up
  toward the person's own face look the same in landmarks.
- Side-on people (narrow shoulder_width), people far away, an
  overhead hold, a moving/panning hold, and any hold shorter than
  the threshold are missed by design — those shapes overlap too
  much with waving, walking arm-swing, and phone calls.
- Family who photograph the house without waving will alert; a
  handshake exempts even if the person really was filming. That
  is the same family-exemption rule as tamper/linger.
- Stillness is measured in frame coordinates, so a hard camera
  pan mid-hold can break/restart the segment (the tracking camera
  normally keeps the person centred, which mostly cancels this).
- Single-person pose can jump between people; a midpoint jump
  splits the segment so two people's holds never stitch together.

Pose proxy per frame (both samples present, ALL must hold):

- Facing camera: shoulder_width >= 0.08 when known (side-on is
  narrow). Unknown width skips this gate (degraded pose).
- Two-hand hold: both wrists up (wrist_y <= shoulder_y + 0.10,
  and wrist_y >= nose_y - 0.18 when the nose is known, so an
  overhead wave is out), hands close together
  (|dx| <= max(0.10, 0.9 * shoulder_width), |dy| <= 0.08), and
  elbows bent (wrist_y <= elbow_y - 0.02; a missing elbow skips
  that hand's check — two close still hands are already narrow).
- One-hand hold (decision: allowed at the SAME duration, but with
  stricter geometry instead of a longer hold, because a one-hand
  house photo is usually quick and mixed one/two-hand holds are
  common): the raised wrist is centred in front of the torso
  (|wrist_x - body_x| <= 0.35 * shoulder_width), between nose
  height and shoulder_y + 0.05 (no nose: no more than 0.15 above
  the shoulder), the other wrist is down
  (wrist_y > shoulder_y + 0.10), and the elbow is verifiably bent
  harder (wrist_y <= elbow_y - 0.05, elbow must be known).
  Centred is what keeps a phone call silent: an ear wrist sits
  near shoulder_x, far from body centre. Unknown body_x or
  shoulder_width makes a one-hand hold unverifiable, so it never
  counts (two-hand still can).

Segment tracking: candidate frames accumulate into a segment. A
non-candidate gap > 1.5 s or a midpoint jump > 0.12 closes it
(short pose flicker does not reset), and at least 65% of the
observed frames inside the segment span must be candidate —
otherwise intermittent candidate frames (a wave sampled only at
its centre crossings) could stitch into a fake still hold.
Stillness: the wrist
midpoint (mean of both wrists, or the raised wrist one-handed)
must stay within a 0.06 x/y range for the whole segment; if the
range is exceeded the segment slides — earliest points drop until
the range fits again — so wave oscillation and a panning hold
never accumulate 5 still seconds, while a hold that settles after
moving starts counting from its recent frames. The longest
segment seen is snapshotted, so drifting away after a completed
hold does not erase it. Decision is at episode end (like
tamper/linger) so a wave later in the visit still exempts; the
alert therefore lands when the watch ends, not mid-hold.

Failure isolation: Telegram/encode failures log and never touch
the greeting, bedroom alert, camera show, tamper, or linger legs.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime

from .tamper import HANDSHAKE_WINDOW_SECONDS, TelegramSender, encode_frame_jpeg

log = logging.getLogger("wave-greet.photographing")

DEFAULT_PHOTOGRAPHING_SECONDS = 5.0
DEFAULT_COOLDOWN_SECONDS = 600.0    # 10 min between alerts
GAP_RESET_SECONDS = 1.5             # non-candidate gap closing a segment
MIN_CANDIDATE_FRACTION = 0.65       # candidate share of segment frames
RECENT_CANDIDATE_SECONDS = 4.0      # watch-extension recency window
MAX_MIDPOINT_JUMP = 0.12            # identity switch splits segment
STILLNESS_RANGE = 0.06              # max midpoint x/y range per segment
MIN_SHOULDER_WIDTH = 0.08           # facing-camera proxy
WRIST_BELOW_SHOULDER_TOLERANCE = 0.10   # two-hand "wrists up" line
WRIST_ABOVE_NOSE_TOLERANCE = 0.18       # two-hand overhead cut-off
HANDS_CLOSE_X_FLOOR = 0.10
HANDS_CLOSE_X_SHOULDER_RATIO = 0.9
HANDS_CLOSE_Y = 0.08
ELBOW_MARGIN_TWO_HAND = 0.02
ELBOW_MARGIN_ONE_HAND = 0.05
ONE_HAND_CENTRE_RATIO = 0.35
ONE_HAND_BELOW_SHOULDER_TOLERANCE = 0.05
ONE_HAND_NO_NOSE_ABOVE_SHOULDER = 0.15
_EPS = 1e-9


def _finite(value):
    """float(value) if a finite number, else None (missing landmark)."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _shared(left, right, attr):
    """Shared landmark (nose/body/width) from either sample; the
    mean when both carry it (production stamps both identically)."""
    values = [v for v in (_finite(getattr(left, attr, None)),
                          _finite(getattr(right, attr, None)))
              if v is not None]
    if not values:
        return None
    return sum(values) / len(values)


def _elbow_bent(sample, margin: float, required: bool) -> bool:
    elbow_y = _finite(getattr(sample, "elbow_y", None))
    if elbow_y is None:
        return not required
    return sample.wrist_y <= elbow_y - margin + _EPS


def photographing_candidate(left, right):
    """Classify one frame. Returns ("two-hand"|"one-hand",
    (mid_x, mid_y)) or None. Pure geometry; see module docstring
    for the exact thresholds and the one-hand decision."""
    if left is None or right is None:
        return None
    for sample in (left, right):
        if (_finite(getattr(sample, "wrist_x", None)) is None
                or _finite(getattr(sample, "wrist_y", None)) is None
                or _finite(getattr(sample, "shoulder_y", None)) is None):
            return None
    nose_y = _shared(left, right, "nose_y")
    body_x = _shared(left, right, "body_x")
    width = _shared(left, right, "shoulder_width")
    if width is not None and width <= 0:
        width = None
    # Facing-camera proxy: shoulders broad to the camera.
    if width is not None and width < MIN_SHOULDER_WIDTH - _EPS:
        return None

    def wrist_up(sample) -> bool:
        if sample.wrist_y > sample.shoulder_y \
                + WRIST_BELOW_SHOULDER_TOLERANCE + _EPS:
            return False
        # Not overhead (wave territory) when the nose is known.
        return nose_y is None or sample.wrist_y \
            >= nose_y - WRIST_ABOVE_NOSE_TOLERANCE - _EPS

    # Two-hand phone hold: both up, close together, elbows bent.
    close_x = max(HANDS_CLOSE_X_FLOOR,
                  HANDS_CLOSE_X_SHOULDER_RATIO * width if width else 0.0)
    if (wrist_up(left) and wrist_up(right)
            and abs(left.wrist_x - right.wrist_x) <= close_x + _EPS
            and abs(left.wrist_y - right.wrist_y) <= HANDS_CLOSE_Y + _EPS
            and _elbow_bent(left, ELBOW_MARGIN_TWO_HAND, required=False)
            and _elbow_bent(right, ELBOW_MARGIN_TWO_HAND, required=False)):
        return ("two-hand",
                ((left.wrist_x + right.wrist_x) / 2,
                 (left.wrist_y + right.wrist_y) / 2))

    # One-hand hold: centred, face/chest height, other hand down,
    # elbow verifiably bent. Unverifiable centre never counts.
    if body_x is None or width is None:
        return None
    for raised, other in ((left, right), (right, left)):
        if abs(raised.wrist_x - body_x) \
                > ONE_HAND_CENTRE_RATIO * width + _EPS:
            continue  # e.g. phone at ear, near shoulder_x
        top = nose_y if nose_y is not None else \
            raised.shoulder_y - ONE_HAND_NO_NOSE_ABOVE_SHOULDER
        if not (top - _EPS <= raised.wrist_y
                <= raised.shoulder_y
                + ONE_HAND_BELOW_SHOULDER_TOLERANCE + _EPS):
            continue
        if other.wrist_y <= other.shoulder_y \
                + WRIST_BELOW_SHOULDER_TOLERANCE + _EPS:
            continue  # other hand is up too: not a one-hand hold
        if not _elbow_bent(raised, ELBOW_MARGIN_ONE_HAND, required=True):
            continue
        return ("one-hand", (raised.wrist_x, raised.wrist_y))
    return None


@dataclass
class _Segment:
    # (t, mid_x, mid_y, mode, observe_index) per candidate frame.
    points: list = field(default_factory=list)
    best_jpeg: bytes | None = None
    best_frame: object = None

    @property
    def start_t(self) -> float:
        return self.points[0][0] if self.points else 0.0

    @property
    def last_t(self) -> float:
        return self.points[-1][0] if self.points else 0.0

    @property
    def duration(self) -> float:
        return max(0.0, self.last_t - self.start_t) if self.points else 0.0

    @property
    def candidate_fraction(self) -> float:
        """Candidate frames / observed frames inside the span."""
        if not self.points:
            return 0.0
        observed = self.points[-1][4] - self.points[0][4] + 1
        return len(self.points) / observed if observed > 0 else 0.0

    @property
    def mode(self) -> str:
        """Dominant hold shape, for the caption (ties: two-hand)."""
        two = sum(1 for p in self.points if p[3] == "two-hand")
        return "two-hand" if two * 2 >= len(self.points) else "one-hand"

    def clone(self) -> "_Segment":
        return _Segment(points=list(self.points),
                        best_jpeg=self.best_jpeg,
                        best_frame=self.best_frame)


class PhotographingGuard:
    """Episode-scoped sustained-hold decision.

    Lifecycle mirrors TamperGuard/LingerGuard: begin_episode() ->
    observe(...) per sampled frame -> finish_episode(wave_detected).
    note_handshake() whenever a wave is accepted in any episode.
    """

    def __init__(self, cfg, state: dict, sender: TelegramSender | None = None,
                 clock=time.monotonic, wall_clock=datetime.now,
                 runner=None):
        self.cfg = cfg
        self.state = state
        self.clock = clock
        self.wall_clock = wall_clock
        self.runner = runner or (lambda fn: fn())
        if sender is None:
            sender = TelegramSender(
                getattr(cfg, "telegram_bot_token", ""),
                getattr(cfg, "telegram_chat_id", ""))
        self.sender = sender
        self.enabled = bool(getattr(cfg, "photographing_enabled", True))
        self.threshold = float(getattr(
            cfg, "photographing_seconds", DEFAULT_PHOTOGRAPHING_SECONDS))
        self.cooldown_seconds = float(getattr(
            cfg, "photographing_cooldown_seconds",
            DEFAULT_COOLDOWN_SECONDS))
        self._last_alert_at: float | None = None
        self._last_handshake_at: float | None = None
        self._lock = threading.Lock()
        self._reset_episode()
        state.setdefault("last_photographing_alert", None)
        state.setdefault("last_photographing_would_alert", None)
        state["photographing_guard"] = (
            "disabled" if not self.enabled else
            "armed" if sender.configured else "log-only")

    # -- lifecycle ---------------------------------------------------
    def _reset_episode(self) -> None:
        self._segment: _Segment | None = None
        self._best: _Segment | None = None
        self._segments = 0
        self._gap_resets = 0
        self._jump_resets = 0
        self._stillness_restarts = 0
        self._candidate_frames = 0
        self._observe_count = 0
        self._best_duration_overall = 0.0
        self._last_candidate_t: float | None = None

    def begin_episode(self) -> None:
        with self._lock:
            self._reset_episode()

    def note_handshake(self, t: float | None = None) -> None:
        with self._lock:
            self._last_handshake_at = self.clock() if t is None else t

    @property
    def candidate_seen_recently(self) -> bool:
        if self._last_candidate_t is None:
            return False
        return self.clock() - self._last_candidate_t \
            <= RECENT_CANDIDATE_SECONDS

    def should_extend_watch(self, elapsed: float) -> bool:
        """Keep watching past the wave window while a candidate
        hold is active/recent (within 4 s); the coordinator caps
        the total watch, so a settled hold cannot extend forever."""
        if not self.enabled:
            return False
        try:
            if elapsed < float(getattr(self.cfg,
                                       "watch_window_seconds", 8.0)):
                return True
            return self.candidate_seen_recently
        except Exception as exc:  # never break the watch loop
            log.error("photographing should_extend_watch failed: %s", exc)
            return False

    # -- observation -------------------------------------------------
    def observe(self, frame, jpeg, left, right, t: float) -> None:
        if not self.enabled:
            return
        try:
            with self._lock:
                self._observe(frame, jpeg, left, right, t)
        except Exception as exc:  # never break the watch/greeting
            log.error("photographing observe failed: %s", exc)

    def _close_segment(self) -> None:
        if self._segment is None:
            return
        self._best_duration_overall = max(self._best_duration_overall,
                                          self._segment.duration)
        if self._segment.candidate_fraction \
                >= MIN_CANDIDATE_FRACTION - _EPS and (
                self._best is None
                or self._segment.duration > self._best.duration):
            self._best = self._segment.clone()
        self._segment = None

    def _observe(self, frame, jpeg, left, right, t: float) -> None:
        self._observe_count += 1
        candidate = photographing_candidate(left, right)
        if candidate is None:
            if (self._segment is not None
                    and self._last_candidate_t is not None
                    and t - self._last_candidate_t
                    > GAP_RESET_SECONDS + _EPS):
                self._close_segment()
                self._gap_resets += 1
            return
        mode, (mid_x, mid_y) = candidate
        if self._segment is not None and self._last_candidate_t is not None:
            if t - self._last_candidate_t > GAP_RESET_SECONDS + _EPS:
                self._close_segment()
                self._gap_resets += 1
            elif self._segment.points:
                _, prev_x, prev_y, _, _ = self._segment.points[-1]
                if math.hypot(mid_x - prev_x, mid_y - prev_y) \
                        > MAX_MIDPOINT_JUMP + _EPS:
                    # Pose identity switch: don't stitch two people.
                    self._close_segment()
                    self._jump_resets += 1
        if self._segment is None:
            self._segment = _Segment()
            self._segments += 1
        seg = self._segment
        seg.points.append((t, mid_x, mid_y, mode, self._observe_count))
        self._candidate_frames += 1
        self._last_candidate_t = t
        # Stillness, sliding: drop earliest points until the
        # midpoint range fits. Wave oscillation / panning holds
        # keep shedding their history and never reach threshold;
        # a hold that settles counts from its recent frames.
        dropped = False
        while len(seg.points) > 1:
            xs = [p[1] for p in seg.points]
            ys = [p[2] for p in seg.points]
            if (max(xs) - min(xs) <= STILLNESS_RANGE + _EPS
                    and max(ys) - min(ys) <= STILLNESS_RANGE + _EPS):
                break
            seg.points.pop(0)
            dropped = True
        if dropped:
            self._stillness_restarts += 1
        # Evidence: latest candidate frame (jpeg preferred; raw
        # frame copied only when no jpeg, to bound CPU/memory).
        if jpeg or frame is not None:
            seg.best_jpeg = jpeg
            seg.best_frame = None if jpeg else (
                frame.copy() if hasattr(frame, "copy") else frame)
        # Snapshot the peak: drifting after a completed hold slides
        # the live segment shorter, but the hold already happened.
        # Only density-qualifying snapshots replace the best, so a
        # later intermittent tail cannot erase a completed hold.
        self._best_duration_overall = max(self._best_duration_overall,
                                          seg.duration)
        if seg.candidate_fraction >= MIN_CANDIDATE_FRACTION - _EPS and (
                self._best is None
                or seg.duration > self._best.duration):
            self._best = seg.clone()

    # -- decision ----------------------------------------------------
    def finish_episode(self, wave_detected: bool = False) -> str:
        """Decide at watch end. Returns outcome string for logs/tests:
        disabled / below-threshold / exempt-handshake / cooldown /
        would-alert / alerted / alert-failed. Never raises."""
        try:
            with self._lock:
                return self._finish(wave_detected)
        except Exception as exc:  # isolation from greeting legs
            log.error("photographing finish failed: %s", exc)
            return "alert-failed"

    def _finish(self, wave_detected: bool) -> str:
        if not self.enabled:
            return "disabled"
        now = self.clock()
        if wave_detected:
            self._last_handshake_at = now
        self._close_segment()
        best = self._best
        duration = best.duration if best is not None else 0.0
        if best is None or duration < self.threshold - _EPS:
            if self._segments:
                # Calibration line: how close the best hold came.
                log.info(
                    "photographing: below threshold best_candidate=%.1fs"
                    "/%.1fs segments=%d gap_resets=%d jump_resets=%d "
                    "stillness_restarts=%d candidate_frames=%d",
                    max(duration, self._best_duration_overall),
                    self.threshold, self._segments,
                    self._gap_resets, self._jump_resets,
                    self._stillness_restarts, self._candidate_frames)
            return "below-threshold"
        # Family exemption: handshake in the episode or within
        # +-3 min of the hold segment.
        if self._last_handshake_at is not None and (
                best.start_t - HANDSHAKE_WINDOW_SECONDS - _EPS
                <= self._last_handshake_at
                <= best.last_t + HANDSHAKE_WINDOW_SECONDS + _EPS):
            log.info("photographing: hold %.1fs — family handshake "
                     "seen, exempt", duration)
            return "exempt-handshake"
        if (self._last_alert_at is not None
                and now - self._last_alert_at < self.cooldown_seconds):
            log.info("photographing: hold %.1fs — cooldown, no alert",
                     duration)
            return "cooldown"
        caption = self._caption(best)
        jpeg = best.best_jpeg
        if jpeg is None and best.best_frame is not None:
            jpeg = encode_frame_jpeg(best.best_frame)
        # Log-only consumes cooldown too, so calibration logs
        # mirror live alert cadence (tamper/linger pattern).
        self._last_alert_at = now
        if getattr(self.cfg, "dry_run", False) \
                or not self.sender.configured or not jpeg:
            why = ("dry-run" if getattr(self.cfg, "dry_run", False) else
                   "no telegram env (log-only)"
                   if not self.sender.configured else
                   "no evidence frame captured")
            log.info("photographing WOULD-ALERT (%s): %s", why, caption)
            self.state["last_photographing_would_alert"] = \
                self.wall_clock().isoformat(timespec="seconds")
            return "would-alert"

        def send():
            try:
                self.sender.send_photo(jpeg, caption)
                log.info("photographing alert sent: %s", caption)
                self.state["last_photographing_alert"] = \
                    self.wall_clock().isoformat(timespec="seconds")
            except Exception as exc:
                log.error("photographing telegram alert failed: %s", exc)

        try:
            self.runner(send)
        except Exception as exc:
            log.error("photographing alert runner failed: %s", exc)
            return "alert-failed"
        return "alerted"

    def _caption(self, seg: _Segment) -> str:
        when = self.wall_clock().strftime("%d %b, %I:%M %p")
        shape = "both hands up together" if seg.mode == "two-hand" \
            else "one hand up centred"
        return (f"⚠️ Door alert: possible photographing/filming — {when}\n"
                f"Hands held up and still for {seg.duration:.1f}s "
                f"({shape}), no family handshake. Pose proxy only — "
                f"phone not visible to pose model, so this cannot "
                f"distinguish filming the house from a selfie, "
                f"video call, or reading.")
