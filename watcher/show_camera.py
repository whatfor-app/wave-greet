"""Camera show on the bedroom Echo, two triggers:

1. Sustained motion (strangers): brief motion is a false positive,
   motion that stays on >=30s is someone actually at the door.
   Runs on its own polling thread because the main loop blocks.
2. Secret-handshake wave (family): show immediately, no 30s wait,
   so the bedroom sees who is home the moment they wave.

Cooldown decision (deliberate): a wave show BYPASSES the motion-show
cooldown — family arrival outranks a recent stranger show, and the
greeting cooldown already limits waves. A wave show DOES refresh
the shared cooldown, so the sustained-motion path won't redundantly
re-show the same arrival. Either way, go-home fires
show_home_after_seconds after the latest successful show.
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

    def defer(self, now: float, seconds: float) -> None:
        """Show was blocked/failed downstream: don't strand this
        episode. Re-fire once the deferral passes if motion is
        still sustained (double-cooldown stranding fix)."""
        self._fired_this_episode = False
        self._cooldown_until = now + max(0.0, seconds)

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
        self._pending_action = None
        self._lock = threading.Lock()

    def schedule(self, action=None) -> bool:
        """(Re)start the countdown. Returns False when disabled.
        Optional per-schedule action (generation-guarded go-home)."""
        with self._lock:
            self._cancel_locked()
            if self.delay_seconds <= 0:
                return False
            self._pending_action = action
            captured = action
            timer = self.timer_factory(
                self.delay_seconds, lambda: self._fire(captured))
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

    def _fire(self, captured=None) -> None:
        with self._lock:
            self._timer = None
            action = captured or self._pending_action or self.action
            if captured is None or captured is self._pending_action:
                self._pending_action = None
        try:
            action()
        except Exception as exc:  # never crash/retry-spam on failure
            log.error("camera go-home failed: %s", exc)



class CameraShow:
    """Shared show/go-home controller for motion + wave triggers.

    show_now(reason, bypass_cooldown): motion path respects the
    shared cooldown; wave path bypasses it (see module docstring)
    but refreshes it. Failure is logged, never raised, and still
    consumes cooldown (no retry spam). Dry-run logs and counts as
    shown so go-home scheduling is exercised in logs.
    """

    def __init__(self, cfg, ha, state: dict | None = None,
                 clock=time.monotonic, timer_factory=threading.Timer):
        self.cfg = cfg
        self.ha = ha
        self.state = state
        self.clock = clock
        self._lock = threading.Lock()
        self._cooldown_until = 0.0
        self._show_gen = 0  # go-home generation guard
        self.home_timer = DelayedHome(cfg.show_home_after_seconds,
                                      self._go_home,
                                      timer_factory=timer_factory)

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.show_camera_media_player
                    or self.cfg.show_camera_routine_button)

    @property
    def target(self) -> str:
        return (self.cfg.show_camera_media_player
                or self.cfg.show_camera_routine_button)

    def _stamp(self, key):
        if self.state is not None:
            from datetime import datetime
            self.state[key] = datetime.now().isoformat(timespec="seconds")

    def cooldown_remaining(self) -> float:
        with self._lock:
            return max(0.0, self._cooldown_until - self.clock())

    def _go_home(self, gen: int | None = None) -> None:
        if gen is not None and gen != self._show_gen:
            log.info("stale go-home skipped (newer show since)")
            return
        if self.cfg.dry_run:
            log.info("DRY-RUN would send Echo home: %s %r",
                     self.target, self.cfg.show_home_command)
            self._stamp("last_camera_home")
            return
        route = self.ha.echo_custom_command(
            self.cfg.show_camera_media_player,
            self.cfg.show_home_command,
            routine_button=self.cfg.show_home_routine_button,
            device_id=self.cfg.show_camera_device_id)
        log.info("Echo sent home via %s: %s %r", route or "unknown",
                 self.target, self.cfg.show_home_command)
        self._stamp("last_camera_home")

    def show_now(self, reason: str = "motion",
                 bypass_cooldown: bool = False) -> bool:
        if not self.enabled:
            log.info("camera show (%s) skipped: no media player / "
                     "routine button configured", reason)
            return False
        # Serialized: concurrent wave+motion shows cannot complete
        # out of order and schedule go-home backwards.
        with self._lock:
            now = self.clock()
            if not bypass_cooldown and now < self._cooldown_until:
                log.info("camera show (%s) skipped: cooldown %.0fs left "
                         "(recent show)", reason,
                         self._cooldown_until - now)
                return False
            # Consume/refresh cooldown up front, even on failure.
            self._cooldown_until = now + float(
                self.cfg.show_cooldown_seconds)
            shown = False
            try:
                if self.cfg.dry_run:
                    log.info("DRY-RUN would show camera (%s): %s %r",
                             reason, self.target,
                             self.cfg.show_camera_command)
                    shown = True
                else:
                    route = self.ha.show_camera(
                        self.cfg.show_camera_media_player,
                        self.cfg.show_camera_command,
                        routine_button=self.cfg.show_camera_routine_button,
                        device_id=self.cfg.show_camera_device_id)
                    log.info("camera show sent (%s) via %s to %s: %r",
                             reason, route or "unknown", self.target,
                             self.cfg.show_camera_command)
                    shown = True
            except Exception as exc:  # isolated: never blocks other legs
                log.error("camera show (%s) failed: %s", reason, exc)
            if shown:
                self._show_gen += 1
                gen = self._show_gen
                self._stamp("last_camera_show")
                if reason == "wave":
                    self._stamp("last_wave_camera_show")
                try:
                    if self.home_timer.schedule(
                            action=lambda: self._go_home(gen)):
                        log.info("Echo will go home in %.0fs (%r)",
                                 self.cfg.show_home_after_seconds,
                                 self.cfg.show_home_command)
                except Exception as exc:  # timer failure must not wedge
                    log.error("go-home scheduling failed: %s", exc)
            return shown

    def cancel_home(self) -> None:
        self.home_timer.cancel()


def start_show_camera_thread(cfg, ha, state: dict | None = None,
                             clock=time.monotonic,
                             stop_event: threading.Event | None = None,
                             timer_factory=threading.Timer,
                             controller: CameraShow | None = None):
    """Poll the motion sensor and show the camera on sustained motion.

    Returns the thread, or None when disabled (no media player set).
    Never raises into the watcher: HA errors are logged and polling
    continues.
    """
    if not (cfg.show_camera_media_player
            or cfg.show_camera_routine_button):
        log.info("sustained-motion camera show disabled "
                 "(no media player / routine button configured)")
        return None

    tracker = SustainedMotion(cfg.show_after_seconds,
                              cfg.show_cooldown_seconds,
                              cfg.person_sensor_on_state)
    stop = stop_event or threading.Event()
    show = controller or CameraShow(cfg, ha, state, clock=clock,
                                    timer_factory=timer_factory)

    def loop() -> None:
        log.info("sustained-motion camera show armed: sensor=%s "
                 "after=%.0fs -> %s %r cooldown=%.0fs home_after=%.0fs",
                 cfg.person_sensor_entity, cfg.show_after_seconds,
                 cfg.show_camera_media_player
                 or cfg.show_camera_routine_button,
                 cfg.show_camera_command,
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
                         cfg.show_camera_media_player
                         or cfg.show_camera_routine_button)
                # Shared cooldown: a recent wave show already put the
                # camera up for this arrival — don't re-show. If
                # blocked/failed, defer the tracker so a lingering
                # stranger is not stranded by double cooldowns.
                try:
                    shown = show.show_now(reason="motion",
                                          bypass_cooldown=False)
                except Exception as exc:
                    log.error("motion camera show failed: %s", exc)
                    shown = False
                if not shown:
                    tracker.defer(now, show.cooldown_remaining() or 30.0)
            stop.wait(cfg.poll_interval_seconds)
        show.cancel_home()

    thread = threading.Thread(target=loop, daemon=True, name="show-camera")
    thread.start()
    return thread
