"""Stranger linger alert: unknown person loitering in the corridor.

A pose-present person who stays in view for >= linger_seconds
(default 60) with NO secret-handshake wave in the episode or within
+-3 minutes gets a Telegram photo alert (same sender as the tamper
guard; no Telegram env = log-only would-alert). Optionally an Echo
announce if WAVE_GREET_LINGER_ALERT_NOTIFY_ENTITY is set (blank =
Telegram only, the default).

Presence is tracked as segments, because single-person pose can jump
between people (live neighbours false-wave 2026-12-23):

- A presence gap > 5 s closes the segment: leaving and re-entering,
  or a second passer-by, starts a fresh timer. Short pose dropouts
  (<= 5 s) don't reset — pose flicker is normal at a door camera.
- A body-centre jump > 0.12 frame-widths between near-consecutive
  samples starts a *pending* relocation, it does not instantly
  close the segment: a pan/tilt tracking camera hunting around one
  loiterer makes the centre jump and return repeatedly (live
  2026-12-24: jump_resets=11 in 74s fragmented a 60s+ presence to
  35s). If the centre returns to the pre-jump neighbourhood within
  JUMP_RETURN_SECONDS, it is the same loiterer and the segment
  continues. Only a relocation that persists (one-way identity
  switch: 40s at x=0.2, then 40s at x=0.6) closes the old segment
  at its pre-jump end and starts the candidate as a fresh timer,
  so two people's timers still cannot stitch.
- Motion-sensor latch with no pose never counts: only pose samples
  build duration, so neighbours walking past (<20 s), a brief
  delivery stop, and curtains/shadows stay silent.
- Duration is primary. Stillness is only caption colour: walking
  back and forth in the corridor for 60 s still counts as lingering.

Watch extension (main.run): episode watch extends to
linger_seconds + 15 only while pose is present, ending early once
the person has been gone 8 s. Wave/tamper paths are unchanged; a
handshake at any point exempts linger and tamper alike.

Failure isolation: Telegram/Echo failures log and never touch the
greeting, bedroom alert, camera show, or tamper legs.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime

from .tamper import HANDSHAKE_WINDOW_SECONDS, TelegramSender, encode_frame_jpeg

log = logging.getLogger("wave-greet.linger")

DEFAULT_LINGER_SECONDS = 60.0
DEFAULT_COOLDOWN_SECONDS = 600.0   # 10 min between linger alerts
GAP_RESET_SECONDS = 5.0            # presence gap closing a segment
GONE_END_SECONDS = 8.0             # person gone this long ends watch
WATCH_MARGIN_SECONDS = 15.0        # watch cap = threshold + this
MAX_BODY_JUMP = 0.12               # identity switch splits segment
JUMP_MAX_DT = 2.0                  # jump rule only near-consecutive
JUMP_RETURN_SECONDS = 6.0          # centre returning within this = jitter
STILL_STEP = 0.01                  # centre move/sample counted still
EVIDENCE_REFRESH_SECONDS = 5.0     # best-frame update cadence


def episode_watch_seconds(cfg, tamper_enabled: bool,
                          linger_enabled: bool,
                          crowd_enabled: bool = False,
                          photographing_enabled: bool = False) -> float:
    """Episode watch cap: wave window, extended by the guards while
    a person is present (extend_check ends it early when nobody is
    there, so motion false positives stay cheap). Linger's 75s cap
    dominates when enabled; crowd/photographing alone still get
    threshold + 20s so a crowd can form / a phone can come up after
    the wave window."""
    candidates = [float(getattr(cfg, "watch_window_seconds", 8.0))]
    if tamper_enabled:
        candidates.append(float(getattr(cfg, "tamper_watch_seconds", 30.0)))
    if linger_enabled:
        candidates.append(float(getattr(cfg, "linger_seconds",
                                        DEFAULT_LINGER_SECONDS))
                          + WATCH_MARGIN_SECONDS)
    if crowd_enabled:
        candidates.append(float(getattr(cfg, "crowd_seconds", 10.0))
                          + 20.0)
    if photographing_enabled:
        candidates.append(float(getattr(cfg, "photographing_seconds",
                                        5.0)) + 20.0)
    return max(candidates)


def _body_centre(left, right):
    """Person centre: shoulder-centre body_x/y preferred, then hip,
    then shoulder. None if no usable landmark."""
    for s in (left, right):
        if s is None:
            continue
        if getattr(s, "body_x", None) is not None and s.body_y is not None:
            return (s.body_x, s.body_y)
    points = []
    for s in (left, right):
        if s is None:
            continue
        if getattr(s, "hip_x", None) is not None and s.hip_y is not None:
            points.append((s.hip_x, s.hip_y))
        elif getattr(s, "shoulder_x", None) is not None \
                and s.shoulder_y is not None:
            points.append((s.shoulder_x, s.shoulder_y))
    if not points:
        return None
    return (sum(p[0] for p in points) / len(points),
            sum(p[1] for p in points) / len(points))


@dataclass
class _Segment:
    start_t: float
    last_t: float
    still_seconds: float = 0.0
    path_length: float = 0.0
    best_jpeg: bytes | None = None
    best_frame: object = None
    _evidence_at_duration: float = -1.0

    @property
    def duration(self) -> float:
        return max(0.0, self.last_t - self.start_t)

    @property
    def mostly_still(self) -> bool:
        return self.duration > 0 and \
            self.still_seconds >= 0.6 * self.duration


class LingerGuard:
    """Episode-scoped presence-segment linger decision.

    Lifecycle mirrors TamperGuard: begin_episode() -> observe(...)
    per sampled frame -> finish_episode(wave_detected=...).
    note_handshake() whenever a wave is accepted in any episode.
    Decision at episode end so a wave later in the visit exempts.
    """

    def __init__(self, cfg, state: dict, sender: TelegramSender | None = None,
                 clock=time.monotonic, wall_clock=datetime.now,
                 runner=None, speaker=None):
        self.cfg = cfg
        self.state = state
        self.clock = clock
        self.wall_clock = wall_clock
        self.runner = runner or (lambda fn: fn())
        # speaker(entity, message) for the optional Echo announce;
        # production passes HAClient.speak. None = announce disabled
        # even if the entity is set (logged once at decision time).
        self.speaker = speaker
        if sender is None:
            sender = TelegramSender(
                getattr(cfg, "telegram_bot_token", ""),
                getattr(cfg, "telegram_chat_id", ""))
        self.sender = sender
        self.enabled = bool(getattr(cfg, "linger_enabled", True))
        self.threshold = float(getattr(cfg, "linger_seconds",
                                       DEFAULT_LINGER_SECONDS))
        self.cooldown_seconds = float(
            getattr(cfg, "linger_cooldown_seconds",
                    DEFAULT_COOLDOWN_SECONDS))
        self._last_alert_at: float | None = None
        self._last_handshake_at: float | None = None
        self._lock = threading.Lock()
        self._reset_episode()
        state.setdefault("last_linger_alert", None)
        state.setdefault("last_linger_would_alert", None)
        state.setdefault("linger_guard",
                         "disabled" if not self.enabled else
                         "armed" if sender.configured else "log-only")

    # -- lifecycle ---------------------------------------------------
    def _reset_episode(self) -> None:
        self._segment: _Segment | None = None
        self._best: _Segment | None = None
        self._segments = 0
        self._gap_resets = 0
        self._jump_resets = 0
        self._last_person_t: float | None = None
        self._last_centre: tuple | None = None
        self._pending = None  # dict: candidate segment + origin centre

    def begin_episode(self) -> None:
        with self._lock:
            self._reset_episode()

    def note_handshake(self, t: float | None = None) -> None:
        with self._lock:
            self._last_handshake_at = self.clock() if t is None else t

    @property
    def person_seen_recently(self) -> bool:
        if self._last_person_t is None:
            return False
        return self.clock() - self._last_person_t <= GONE_END_SECONDS

    def should_extend_watch(self, elapsed: float) -> bool:
        """Keep watching past the wave window only while pose is
        present; end early once the person has been gone 8 s (or
        was never seen — motion latch without pose)."""
        if not self.enabled:
            return False
        if elapsed < float(getattr(self.cfg, "watch_window_seconds", 8.0)):
            return True
        return self.person_seen_recently

    # -- observation -------------------------------------------------
    def observe(self, frame, jpeg, left, right, t: float) -> None:
        if not self.enabled:
            return
        try:
            with self._lock:
                self._observe(frame, jpeg, left, right, t)
        except Exception as exc:  # never break the watch/greeting
            log.error("linger observe failed: %s", exc)

    def _close_segment(self) -> None:
        if self._segment is None:
            return
        if self._best is None or \
                self._segment.duration > self._best.duration:
            self._best = self._segment
        self._segment = None
        self._last_centre = None

    def _observe(self, frame, jpeg, left, right, t: float) -> None:
        person = left is not None or right is not None
        if not person:
            if (self._segment is not None
                    and self._last_person_t is not None
                    and t - self._last_person_t > GAP_RESET_SECONDS):
                self._close_segment()
                self._gap_resets += 1
            return
        centre = _body_centre(left, right)
        if self._segment is not None and self._last_person_t is not None:
            gap = t - self._last_person_t
            if gap > GAP_RESET_SECONDS:
                self._pending = None
                self._close_segment()
                self._gap_resets += 1
            elif centre is not None and self._pending is not None:
                pend = self._pending
                if abs(centre[0] - pend["origin"][0]) <= MAX_BODY_JUMP:
                    # Centre returned: pan jitter around one loiterer.
                    self._pending = None
                    self._segment.last_t = t
                elif t - pend["since"] > JUMP_RETURN_SECONDS:
                    # Persisted relocation = identity switch. Old
                    # segment ends pre-jump; candidate starts fresh
                    # from its own first sample.
                    cand = pend["candidate"]
                    self._pending = None
                    self._close_segment()
                    self._jump_resets += 1
                    self._segment = cand
                    self._segments += 1
                else:
                    pend["candidate"].last_t = t
                    self._last_person_t = t
                    return
            elif (centre is not None and self._last_centre is not None
                    and gap <= JUMP_MAX_DT
                    and abs(centre[0] - self._last_centre[0])
                    > MAX_BODY_JUMP):
                # Possible identity switch OR pan jitter: defer.
                self._pending = {
                    "origin": self._last_centre, "since": t,
                    "candidate": _Segment(start_t=t, last_t=t)}
                self._last_person_t = t
                return
        if self._segment is None:
            self._segment = _Segment(start_t=t, last_t=t)
            self._segments += 1
            self._last_centre = None
        seg = self._segment
        dt = t - seg.last_t if t > seg.last_t else 0.0
        if centre is not None and self._last_centre is not None \
                and 0 < dt <= JUMP_MAX_DT:
            step = abs(centre[0] - self._last_centre[0]) + \
                abs(centre[1] - self._last_centre[1])
            seg.path_length += step
            if step <= STILL_STEP:
                seg.still_seconds += dt
        seg.last_t = max(seg.last_t, t)
        self._last_person_t = t
        if centre is not None:
            self._last_centre = centre
        # Evidence frame: person visible, refreshed as the segment
        # grows so the photo is from deep into the linger, not the
        # first frame. Jpeg bytes are kept by reference; raw frames
        # (RTSP) copied only on refresh to bound CPU/memory.
        if (jpeg or frame is not None) and (
                seg.best_jpeg is None and seg.best_frame is None
                or seg.duration - seg._evidence_at_duration
                >= EVIDENCE_REFRESH_SECONDS):
            seg.best_jpeg = jpeg
            seg.best_frame = None if jpeg else (
                frame.copy() if hasattr(frame, "copy") else frame)
            seg._evidence_at_duration = seg.duration

    # -- decision ----------------------------------------------------
    def finish_episode(self, wave_detected: bool = False) -> str:
        """Decide at watch end. Returns outcome string for logs/tests:
        disabled / below-threshold / exempt-handshake / cooldown /
        would-alert / alerted / alert-failed. Never raises."""
        try:
            with self._lock:
                return self._finish(wave_detected)
        except Exception as exc:  # isolation from greeting legs
            log.error("linger finish failed: %s", exc)
            return "alert-failed"

    def _finish(self, wave_detected: bool) -> str:
        if not self.enabled:
            return "disabled"
        now = self.clock()
        if wave_detected:
            self._last_handshake_at = now
        if self._pending is not None:
            # Unresolved at episode end: candidate never returned,
            # treat as relocation (old ends pre-jump).
            cand = self._pending["candidate"]
            self._pending = None
            self._close_segment()
            if cand.duration > 0:
                self._segment = cand
                self._close_segment()
        else:
            self._close_segment()
        best = self._best
        duration = best.duration if best is not None else 0.0
        if best is None or duration < self.threshold:
            if duration > 0:
                log.info(
                    "linger: below threshold duration=%.0fs/%.0fs "
                    "segments=%d gap_resets=%d jump_resets=%d",
                    duration, self.threshold, self._segments,
                    self._gap_resets, self._jump_resets)
            return "below-threshold"
        # Family exemption: handshake in the episode or within
        # +-3 min of the linger segment.
        if self._last_handshake_at is not None and (
                best.start_t - HANDSHAKE_WINDOW_SECONDS
                <= self._last_handshake_at
                <= best.last_t + HANDSHAKE_WINDOW_SECONDS):
            log.info("linger: person present %.0fs — family handshake "
                     "seen, exempt", duration)
            return "exempt-handshake"
        if (self._last_alert_at is not None
                and now - self._last_alert_at < self.cooldown_seconds):
            log.info("linger: person present %.0fs — cooldown, no alert",
                     duration)
            return "cooldown"
        caption = self._caption(best)
        jpeg = best.best_jpeg
        if jpeg is None and best.best_frame is not None:
            jpeg = encode_frame_jpeg(best.best_frame)
        self._last_alert_at = now
        if self.cfg.dry_run or not self.sender.configured or not jpeg:
            why = ("dry-run" if self.cfg.dry_run else
                   "no telegram env (log-only)"
                   if not self.sender.configured else
                   "no evidence frame captured")
            log.info("linger WOULD-ALERT (%s): %s", why, caption)
            self.state["last_linger_would_alert"] = \
                self.wall_clock().isoformat(timespec="seconds")
            self._announce(duration)
            return "would-alert"

        def send():
            try:
                self.sender.send_photo(jpeg, caption)
                log.info("linger alert sent: %s", caption)
                self.state["last_linger_alert"] = \
                    self.wall_clock().isoformat(timespec="seconds")
            except Exception as exc:
                log.error("linger telegram alert failed: %s", exc)
            self._announce(duration)

        try:
            self.runner(send)
        except Exception as exc:
            log.error("linger alert runner failed: %s", exc)
            return "alert-failed"
        return "alerted"

    def _announce(self, duration: float) -> None:
        """Optional Echo announce, once per alert decision. Blank
        entity (default) = Telegram only. Fully isolated."""
        entity = getattr(self.cfg, "linger_alert_notify_entity", "") or ""
        if not entity:
            return
        message = (f"Someone has been at the gate for "
                   f"{int(round(duration))} seconds.")
        try:
            if self.cfg.dry_run:
                log.info("DRY-RUN would linger-announce via %s: %r",
                         entity, message)
            elif self.speaker is None:
                log.warning("linger announce entity set but no speaker "
                            "wired; skipping")
            else:
                self.speaker(entity, message)
                log.info("linger announce spoke via %s: %r",
                         entity, message)
        except Exception as exc:  # never block Telegram/other legs
            log.error("linger announce failed via %s: %s", entity, exc)

    def _caption(self, seg: _Segment) -> str:
        when = self.wall_clock().strftime("%d %b, %I:%M %p")
        movement = "Mostly still" if seg.mostly_still else \
            "Moving around the corridor"
        return (f"⚠️ Unknown person lingering — {when}\n"
                f"In the corridor for {seg.duration:.0f}s with no "
                f"family handshake. {movement}.")
