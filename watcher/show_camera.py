"""Sustained-motion camera show: brief motion is a false positive, motion
that stays on is someone actually at the door.

A tiny state machine fed sensor states with timestamps. It runs on its
own polling thread because the main loop blocks — first waiting for a
person event, then up to 8s watching for a wave — and a 30s sustained
check must not depend on either.
"""
from __future__ import annotations

import logging
import threading
import time

log = logging.getLogger("wave-greet.show")


class SustainedMotion:
    """Fire once per motion episode, only after `after_seconds` of
    continuous on-time, and only if the cooldown has passed.

    observe(state, now) -> True exactly on the observation that should
    trigger the camera show. Any state other than the on-state
    (off / unavailable / unknown / None) resets the episode timer.
    """

    def __init__(self, after_seconds: float = 30.0,
                 cooldown_seconds: float = 300.0,
                 on_state: str = "on"):
        self.after_seconds = float(after_seconds)
        self.cooldown_seconds = float(cooldown_seconds)
        self.on_state = on_state
        self._on_since: float | None = None
        self._fired_this_episode = False
        self._cooldown_until = 0.0

    def observe(self, state: str | None, now: float) -> bool:
        if state != self.on_state:
            self._on_since = None
            self._fired_this_episode = False
            return False
        if self._on_since is None:
            # Episode start. Also covers sensor already on at startup:
            # the first observation starts the timer from then.
            self._on_since = now
            self._fired_this_episode = False
            return False
        if self._fired_this_episode:
            return False
        if now - self._on_since < self.after_seconds:
            return False
        if now < self._cooldown_until:
            # Sustained, but too soon after the last show. If motion is
            # still continuous when the cooldown ends, fire then — it is
            # still the same >30s episode, not a brief blip.
            return False
        self._fired_this_episode = True
        # Cooldown starts at fire time even if the HA call then fails,
        # so a broken Echo/command can't cause a retry spam loop.
        self._cooldown_until = now + self.cooldown_seconds
        return True

    def on_duration(self, now: float) -> float:
        return 0.0 if self._on_since is None else now - self._on_since


class DelayedHome:
    """Resettable one-shot timer: send the Echo back home a fixed
    delay after a camera show. Scheduling again (a new show fired
    before the timer) cancels the pending timer and starts a fresh
    delay, so the camera stays up for the full delay after the
    *latest* show. delay <= 0 disables it entirely.

    timer_factory(interval, callback) -> timer with start()/cancel();
    injectable so tests can use a fake timer instead of sleeping.
    """

    def __init__(self, delay_seconds: float, action,
                 timer_factory=threading.Timer):
        self.delay_seconds = float(delay_seconds)
        self.action = action
        self.timer_factory = timer_factory
        self._timer = None
        self._lock = threading.Lock()

    def schedule(self) -> bool:
        """(Re)start the countdown. Returns False when disabled."""
        with self._lock:
            self._cancel_locked()
            if self.delay_seconds <= 0:
                return False
            timer = self.timer_factory(self.delay_seconds, self._fire)
            timer.daemon = True
            self._timer = timer
            timer.start()
            return True

    def cancel(self) -> None:
        with self._lock:
            self._cancel_locked()

    def _cancel_locked(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _fire(self) -> None:
        with self._lock:
            self._timer = None
        try:
            self.action()
        except Exception as exc:  # never crash/retry-spam on failure
            log.error("camera go-home failed: %s", exc)


def start_show_camera_thread(cfg, ha, state: dict | None = None,
                             clock=time.monotonic,
                             stop_event: threading.Event | None = None,
                             timer_factory=threading.Timer):
    """Poll the motion sensor and show the camera on sustained motion.

    Returns the thread, or None when disabled (no media player set).
    Never raises into the watcher: HA errors are logged and polling
    continues.
    """
    if not cfg.show_camera_media_player:
        log.info("sustained-motion camera show disabled "
                 "(WAVE_GREET_SHOW_CAMERA_MEDIA_PLAYER not set)")
        return None

    tracker = SustainedMotion(cfg.show_after_seconds,
                              cfg.show_cooldown_seconds,
                              cfg.person_sensor_on_state)
    stop = stop_event or threading.Event()

    def go_home() -> None:
        if cfg.dry_run:
            log.info("DRY-RUN would send Echo home: play_media %s %r",
                     cfg.show_camera_media_player, cfg.show_home_command)
            return
        ha.echo_custom_command(cfg.show_camera_media_player,
                               cfg.show_home_command)
        log.info("Echo sent home: %s %r", cfg.show_camera_media_player,
                 cfg.show_home_command)
        if state is not None:
            from datetime import datetime
            state["last_camera_home"] = datetime.now().isoformat(
                timespec="seconds")

    home_timer = DelayedHome(cfg.show_home_after_seconds, go_home,
                             timer_factory=timer_factory)

    def loop() -> None:
        log.info("sustained-motion camera show armed: sensor=%s "
                 "after=%.0fs -> %s %r cooldown=%.0fs home_after=%.0fs",
                 cfg.person_sensor_entity, cfg.show_after_seconds,
                 cfg.show_camera_media_player, cfg.show_camera_command,
                 cfg.show_cooldown_seconds, cfg.show_home_after_seconds)
        while not stop.is_set():
            try:
                sensor_state = ha.get_state(cfg.person_sensor_entity)
            except Exception as exc:  # HA down/restarting: reset, retry
                log.warning("show-camera sensor poll failed (%s); "
                            "timer reset", exc)
                sensor_state = None
            now = clock()
            if tracker.observe(sensor_state, now):
                log.info("motion sustained %.0fs; showing camera on %s",
                         tracker.on_duration(now),
                         cfg.show_camera_media_player)
                shown = False
                if cfg.dry_run:
                    log.info("DRY-RUN would show camera: play_media %s %r",
                             cfg.show_camera_media_player,
                             cfg.show_camera_command)
                    shown = True
                else:
                    try:
                        ha.show_camera(cfg.show_camera_media_player,
                                       cfg.show_camera_command)
                        log.info("camera show sent to %s: %r",
                                 cfg.show_camera_media_player,
                                 cfg.show_camera_command)
                        shown = True
                    except Exception as exc:
                        log.error("camera show failed: %s", exc)
                if shown and home_timer.schedule():
                    log.info("Echo will go home in %.0fs (%r)",
                             cfg.show_home_after_seconds,
                             cfg.show_home_command)
                if state is not None:
                    from datetime import datetime
                    state["last_camera_show"] = datetime.now().isoformat(
                        timespec="seconds")
            stop.wait(cfg.poll_interval_seconds)
        home_timer.cancel()

    thread = threading.Thread(target=loop, daemon=True, name="show-camera")
    thread.start()
    return thread
