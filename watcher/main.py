"""WaveGreet watcher: person event -> watch for a wave -> Alexa greeting.

Idle cost is near zero: the process blocks on HA's websocket (or slow
polling) and only loads MediaPipe / opens the camera stream after Tapo
reports a person. Everything is local-network only.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer

from .config import Config, load_config
from .cooldown import Cooldown
from .greeting import SmartGreeter, render_template, wave_alert_message
from .ha_client import HAClient, HAError
from .crowd import CrowdGuard
from .linger import LingerGuard, episode_watch_seconds
from .photographing import PhotographingGuard
from .show_camera import CameraShow, start_show_camera_thread
from .tamper import TamperGuard
from .version import BUILD, VERSION
from .wave import detect_wave_early, detect_wave_either_hand

log = logging.getLogger("wave-greet")


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format='{"ts":"%(asctime)s","level":"%(levelname)s",'
               '"logger":"%(name)s","msg":"%(message)s"}',
        datefmt="%Y-%m-%dT%H:%M:%S%z")


def render_greeting(cfg: Config, now: datetime | None = None) -> str:
    now = now or datetime.now()
    return render_template(cfg.greeting_template, cfg.greeting_name,
                           now.strftime("%I:%M %p").lstrip("0"))


def start_health_server(cfg: Config, state: dict) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/health":
                self.send_response(404); self.end_headers(); return
            body = json.dumps(state).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # keep logs structured/clean
            pass

    server = HTTPServer(("127.0.0.1", cfg.health_port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True,
                     name="health").start()
    log.info("health endpoint on 127.0.0.1:%d/health", cfg.health_port)


def heartbeat(cfg: Config, state: dict) -> None:
    state["heartbeat"] = datetime.now().isoformat(timespec="seconds")
    try:
        with open(cfg.heartbeat_file, "w", encoding="utf-8") as fh:
            json.dump(state, fh)
    except OSError as exc:
        log.warning("heartbeat write failed: %s", exc)


def presence_ok(cfg: Config, ha: HAClient) -> bool:
    if not cfg.presence_entity:
        return True
    try:
        state = ha.get_state(cfg.presence_entity)
    except HAError as exc:
        log.warning("presence check failed (%s); allowing greeting", exc)
        return True
    ok = state == cfg.presence_required_state
    log.info("presence %s=%s required=%s ok=%s",
             cfg.presence_entity, state, cfg.presence_required_state, ok)
    return ok


class GreetingAnnouncer:
    """Wave -> (delay) -> Alexa speaks, without blocking the watcher.

    The camera is outside the gate and the Echo is inside, so speaking
    the instant a wave lands means the greeting is over before he gets
    through the gate. With greeting_delay_seconds > 0 the greeting is
    scheduled on a daemon timer and the main loop (and the independent
    sustained-motion show thread) carry on unaffected.

    Semantics, decided deliberately:
    - Cooldown starts at the wave, when the greeting is accepted and
      scheduled — same point it started before the delay existed. A
      failed speak therefore still consumes the cooldown (no retry
      spam), exactly as the old immediate path behaved.
    - A second wave while a greeting is pending is ignored and does
      not touch the cooldown, so duplicates never queue — this holds
      even if cooldown_seconds is shorter than the delay (or 0).
    - The message is rendered when it is spoken, not when scheduled,
      so the spoken time/context is right when he hears it.
    - delay <= 0 speaks immediately, synchronously, as before.
    - If wave_alert_notify_entity is set (e.g. bedroom Echo), an
      immediate family alert ("Secret handshake at the gate — one
      of us is home!" — no name, anyone in the household may wave)
      is spoken there the moment
      a wave is accepted, while the main greeting stays delayed.
      Alert failure never blocks the main greeting, and vice versa.
      One alert per accepted wave (same cooldown/pending guard).
    - On the same accepted wave, the bedroom Echo also shows the
      front-door camera immediately (CameraShow, bypassing the
      motion-show cooldown; go-home after show_home_after_seconds)
      so family inside sees who is home — no 30s sustained wait.
      Every leg (alert / show / greeting) is failure-isolated.
    """

    def __init__(self, cfg: Config, ha, greeter, cooldown: Cooldown,
                 state: dict, timer_factory=threading.Timer,
                 camera_show=None, legs_runner=None):
        self.cfg = cfg
        self.ha = ha
        self.greeter = greeter
        self.cooldown = cooldown
        self.state = state
        self.timer_factory = timer_factory
        self.camera_show = camera_show  # CameraShow or None
        # Alert+show legs runner: production passes a daemon-thread
        # runner so slow HA legs never block the watcher loop or the
        # greeting timer; tests use the synchronous default.
        self.legs_runner = legs_runner or (lambda fn: fn())
        self._lock = threading.Lock()
        self._pending = False
        self._timer = None
        self._alert_count = 0
        state.setdefault("greeting_pending", False)

    @property
    def pending(self) -> bool:
        with self._lock:
            return self._pending

    def wave_detected(self) -> bool:
        """Accept a wave for greeting. False = ignored (pending or
        cooldown); True = greeting spoken now or scheduled."""
        delay = float(getattr(self.cfg, "greeting_delay_seconds", 0) or 0)
        with self._lock:
            if self._pending:
                log.info("wave seen but greeting already pending "
                         "(%.0fs delay); no duplicate queued", delay)
                return False
            if not self.cooldown.fire():
                log.info("wave seen but cooldown active (%.0fs left); "
                         "no greeting", self.cooldown.remaining())
                return False
            self._pending = True
            self.state["greeting_pending"] = True
            timer = None
            if delay > 0:
                try:
                    timer = self.timer_factory(delay, self._speak)
                    timer.daemon = True
                    self._timer = timer
                except Exception as exc:
                    # Timer failure must never wedge pending forever:
                    # fall back to speaking now.
                    log.error("greeting timer failed (%s); speaking now",
                              exc)
                    timer = None
        if timer is None:
            self._run_legs()
            self._speak()
        else:
            log.info("wave seen; greeting in %.0fs via %s "
                     "(WAVE_GREET_GREETING_DELAY_SECONDS)",
                     delay, self.cfg.alexa_notify_entity)
            try:
                timer.start()
            except Exception as exc:
                log.error("greeting timer start failed (%s); "
                          "speaking now", exc)
                self._run_legs()
                self._speak()
                return True
            # Timer already running: alert + camera now, main
            # greeting unaffected whatever these legs do.
            self._run_legs()
        return True

    def _run_legs(self) -> None:
        def legs():
            self._alert()
            self._show_camera()
        try:
            self.legs_runner(legs)
        except Exception as exc:
            log.error("wave legs runner failed: %s", exc)

    def cancel(self) -> None:
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            self._pending = False
            self.state["greeting_pending"] = False

    def _alert(self) -> None:
        """Immediate generic alert to the second Echo, if configured.
        Fully isolated: any failure is logged, never raised."""
        entity = getattr(self.cfg, "wave_alert_notify_entity", "") or ""
        if not entity:
            return
        message = wave_alert_message(self._alert_count)
        self._alert_count += 1
        try:
            if self.cfg.dry_run:
                log.info("DRY-RUN would alert via %s: %r", entity, message)
            else:
                self.ha.speak(entity, message)
                log.info("wave alert spoke via %s: %r", entity, message)
            self.state["last_wave_alert"] = datetime.now().isoformat(
                timespec="seconds")
        except Exception as exc:  # must never block the main greeting
            log.error("wave alert failed via %s: %s", entity, exc)

    def _show_camera(self) -> None:
        """Immediate bedroom camera show on wave. Isolated: any
        failure is logged, never raised into alert/greeting legs."""
        if self.camera_show is None:
            return
        try:
            self.camera_show.show_now(reason="wave",
                                      bypass_cooldown=True)
        except Exception as exc:  # CameraShow already isolates; belt+braces
            log.error("wave camera show failed: %s", exc)

    def _greeting_targets(self) -> list[str]:
        """Main Echo only by default. Opt-in
        WAVE_GREET_GREETING_ON_ALERT_ENTITY=true also speaks on
        the alert (bedroom) Echo."""
        targets = [self.cfg.alexa_notify_entity]
        alert = getattr(self.cfg, "wave_alert_notify_entity", "") or ""
        if (alert and alert not in targets
                and getattr(self.cfg, "greeting_on_alert_entity", False)):
            targets.append(alert)
        return [t for t in targets if t]

    def _speak(self) -> None:
        try:
            message = self.greeter.greet()
            spoken = False
            for entity in self._greeting_targets():
                try:
                    if self.cfg.dry_run:
                        log.info("DRY-RUN would speak via %s: %r",
                                 entity, message)
                    else:
                        self.ha.speak(entity, message)
                        log.info("spoke via %s: %r", entity, message)
                    spoken = True
                except Exception as exc:  # isolate: other Echo still tries
                    log.error("Alexa speak failed via %s: %s",
                              entity, exc)
            if spoken:
                self.state["last_greeting"] = datetime.now().isoformat(
                    timespec="seconds")
        except Exception as exc:  # timer thread must never die silently
            log.error("greeting failed: %s", exc)
        finally:
            with self._lock:
                self._timer = None
                self._pending = False
                self.state["greeting_pending"] = False


def run(cfg: Config) -> int:
    problems = cfg.problems()
    if problems and not cfg.dry_run:
        for p in problems:
            log.error("config problem: %s", p)
        return 2
    if problems:
        for p in problems:
            log.warning("config incomplete (dry-run continues): %s", p)

    # Fail fast if the pose API is missing (mediapipe>=0.10.30 removed
    # mp.solutions; live crash 2026-12-22). Import-only, no model load.
    try:
        from .frames import pose_api_check
        mp_version = pose_api_check()
    except Exception as exc:
        log.error("pose API self-check FAILED: %s", exc)
        return 3
    log.info("wave-greet version %s build %s starting", VERSION, BUILD)
    log.info("pose API self-check OK: mediapipe %s solutions.pose available",
             mp_version)

    # Preload pose model now: constructing PoseTracker on the first
    # motion event ate part of that watch window (live 2026-12-22).
    try:
        from .frames import PoseTracker
        preload_start = time.monotonic()
        tracker = PoseTracker(max_width=cfg.frame_max_width)
        warmup_s = tracker.warmup()
    except Exception as exc:
        log.error("pose tracker preload FAILED: %s", exc)
        return 3
    log.info("pose tracker preloaded in %.1fs (warmup %.1fs)",
             time.monotonic() - preload_start, warmup_s)

    ha = HAClient(cfg.ha_url, cfg.ha_token)
    greeter = SmartGreeter(cfg, ha)
    cooldown = Cooldown(cfg.cooldown_seconds)
    state = {"status": "idle", "dry_run": cfg.dry_run,
             "version": VERSION, "build": BUILD,
             "last_wave": None, "last_greeting": None,
             "greeting_pending": False, "last_wave_alert": None,
             "last_wave_camera_show": None, "last_camera_home": None,
             "last_camera_show": None, "last_tamper_alert": None,
             "last_tamper_would_alert": None, "last_linger_alert": None,
             "last_linger_would_alert": None, "last_crowd_alert": None,
             "last_crowd_would_alert": None,
             "last_photographing_alert": None,
             "last_photographing_would_alert": None}
    # One shared controller: wave shows immediately (family),
    # sustained-motion thread shows after 30s (strangers), same
    # go-home timer and shared cooldown (wave bypasses+refreshes).
    camera_show = CameraShow(cfg, ha, state)
    announcer = GreetingAnnouncer(
        cfg, ha, greeter, cooldown, state, camera_show=camera_show,
        legs_runner=lambda fn: threading.Thread(
            target=fn, daemon=True, name="wave-legs").start())
    # Tamper guard: shoe-rack/dustbin interaction -> Telegram photo.
    # Alert always, handshake exempts; no telegram env = log-only.
    # Telegram send runs on a daemon thread, isolated from all legs.
    tamper = TamperGuard(
        cfg, state,
        runner=lambda fn: threading.Thread(
            target=fn, daemon=True, name="tamper-alert").start())
    # Stranger linger: pose present >=60s, no handshake -> Telegram
    # photo via the same sender (no env = log-only). Optional Echo
    # announce only if linger_alert_notify_entity is set.
    linger = LingerGuard(
        cfg, state, sender=tamper.sender, speaker=ha.speak,
        runner=lambda fn: threading.Thread(
            target=fn, daemon=True, name="linger-alert").start())
    # Crowd at gate: 3+ faces (Haar count, no identity) sustained
    # 10s -> Telegram + bedroom camera show; handshake = guests.
    crowd = CrowdGuard(
        cfg, state, sender=tamper.sender, speaker=ha.speak,
        camera_show=camera_show,
        runner=lambda fn: threading.Thread(
            target=fn, daemon=True, name="crowd-alert").start())
    # Stranger photographing: sustained phone-hold pose proxy, no
    # handshake -> Telegram "possible photographing/filming".
    photographing = PhotographingGuard(
        cfg, state, sender=tamper.sender,
        runner=lambda fn: threading.Thread(
            target=fn, daemon=True, name="photographing-alert").start())
    guards_all = (tamper, linger, crowd, photographing)
    start_health_server(cfg, state)
    # Independent thread: sustained-motion check must keep running while
    # the main loop blocks waiting/watching. No-op if not configured.
    start_show_camera_thread(cfg, ha, state, controller=camera_show)

    log.info("WaveGreet up. dry_run=%s person_sensor=%s cooldown=%ss "
             "greeting_delay=%.0fs wave_alert=%s",
             cfg.dry_run, cfg.person_sensor_entity, cfg.cooldown_seconds,
             cfg.greeting_delay_seconds,
             cfg.wave_alert_notify_entity or "disabled")
    log.info("wave camera show: %s",
             cfg.show_camera_media_player
             or cfg.show_camera_routine_button or "disabled")
    log.info("tamper guard: %s zones=%s watch=%.0fs telegram=%s",
             "enabled" if tamper.enabled else "disabled",
             ",".join(z.name for z in tamper.zones) or "none",
             cfg.tamper_watch_seconds,
             "configured" if tamper.sender.configured
             else "log-only (no env)")
    log.info("linger guard: %s threshold=%.0fs cooldown=%.0fs "
             "telegram=%s echo_announce=%s",
             "enabled" if linger.enabled else "disabled",
             cfg.linger_seconds, cfg.linger_cooldown_seconds,
             "configured" if linger.sender.configured
             else "log-only (no env)",
             cfg.linger_alert_notify_entity or "disabled")
    log.info("crowd guard: %s min_people=%d seconds=%.0fs show=%s "
             "telegram=%s echo_announce=%s",
             "enabled" if crowd.enabled else "disabled",
             cfg.crowd_min_people, cfg.crowd_seconds,
             cfg.crowd_show_camera,
             "configured" if crowd.sender.configured
             else "log-only (no env)",
             cfg.crowd_alert_notify_entity or "disabled")
    log.info("photographing guard: %s seconds=%.0fs telegram=%s",
             "enabled" if photographing.enabled else "disabled",
             cfg.photographing_seconds,
             "configured" if photographing.sender.configured
             else "log-only (no env)")
    while True:
        heartbeat(cfg, state)
        state["status"] = "waiting_for_person"
        ha.wait_for_person(cfg.person_sensor_entity,
                           cfg.person_sensor_on_state,
                           cfg.poll_interval_seconds)
        watch_seconds = episode_watch_seconds(
            cfg, tamper.enabled, linger.enabled, crowd.enabled,
            photographing.enabled)
        guards = [name for name, guard in (("tamper", tamper),
                                           ("linger", linger),
                                           ("crowd", crowd),
                                           ("photographing",
                                            photographing))
                  if guard.enabled]
        log.info("person detected; watching %.0fs for a wave%s",
                 cfg.watch_window_seconds,
                 f" ({'+'.join(guards)} watch to {watch_seconds:.0f}s "
                 "while person present)" if guards else "")
        state["status"] = "watching"
        heartbeat(cfg, state)
        for guard in guards_all:
            guard.begin_episode()
        last_person = {"t": None}

        def observer(frame, jpeg, left_s, right_s, t):
            if left_s is not None or right_s is not None:
                last_person["t"] = t
            for guard in guards_all:
                if guard.enabled:
                    guard.observe(frame, jpeg, left_s, right_s, t)

        def extend_check(elapsed):
            # Any guard may keep the watch alive: linger (person
            # present, gone-8s), tamper (gone-4s), crowd (qualifying
            # count recent), photographing (candidate hold recent).
            # Crowd/photographing also extend while a pose person is
            # present so a crowd can form / phone come up after the
            # wave window even if linger+tamper are disabled; the
            # episode cap bounds total CPU either way.
            for guard in guards_all:
                if guard.enabled and guard.should_extend_watch(elapsed):
                    return True
            if (crowd.enabled or photographing.enabled) \
                    and last_person["t"] is not None:
                return time.monotonic() - last_person["t"] <= 8.0
            return False

        try:
            from .frames import collect_samples
            left, right, early = collect_samples(
                cfg, ha, tracker,
                early_check=lambda l, r: detect_wave_early(l, r, cfg.wave),
                observer=observer if guards else None,
                watch_seconds=watch_seconds,
                extend_check=extend_check if guards else None)
        except Exception as exc:
            log.error("frame capture/tracking failed: %s", exc)
            for guard in guards_all:
                guard.finish_episode(wave_detected=False)
            time.sleep(5)
            continue

        result = early or detect_wave_either_hand(left, right, cfg.wave)
        log.info("wave check: is_wave=%s reversals=%d raised=%.2f reason=%s %s",
                 result.is_wave, result.reversals, result.raised_fraction,
                 result.reason, result.geometry)
        # Tamper + linger decisions at episode end: a wave anywhere
        # in the episode exempts both (family), otherwise scored
        # interaction / long presence alerts/logs. Isolated — never
        # blocks greeting legs.
        for guard in guards_all:
            guard.finish_episode(wave_detected=result.is_wave)
        if not result.is_wave:
            continue
        for guard in guards_all:
            guard.note_handshake()
        state["last_wave"] = datetime.now().isoformat(timespec="seconds")
        if not presence_ok(cfg, ha):
            log.info("wave seen but presence condition not met; no greeting")
            continue
        # Non-blocking: with a delay set, the greeting is scheduled on
        # a timer and this loop goes straight back to waiting, so the
        # next watch / sustained-motion show are unaffected.
        announcer.wave_detected()
        heartbeat(cfg, state)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="wave-greet")
    parser.add_argument("--config", default=os.environ.get(
        "WAVE_GREET_CONFIG", "config.yaml"))
    parser.add_argument("--check-config", action="store_true",
                        help="validate config and exit")
    parser.add_argument("--dry-run", action="store_true",
                        help="force dry-run (log instead of speaking)")
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    if args.dry_run:
        cfg.dry_run = True
    if args.check_config:
        problems = cfg.problems()
        if problems:
            print("Config problems:")
            for p in problems:
                print(f" - {p}")
            return 2
        print("Config OK (dry_run=%s)" % cfg.dry_run)
        return 0
    try:
        return run(cfg)
    except KeyboardInterrupt:
        log.info("stopped")
        return 0


if __name__ == "__main__":
    sys.exit(main())
