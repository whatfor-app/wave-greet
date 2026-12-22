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
from .greeting import SmartGreeter
from .ha_client import HAClient, HAError
from .show_camera import start_show_camera_thread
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
    return cfg.greeting_template.format(
        name=cfg.greeting_name, time=now.strftime("%I:%M %p").lstrip("0"))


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
             "last_wave": None, "last_greeting": None,
             "last_camera_show": None}
    start_health_server(cfg, state)
    # Independent thread: sustained-motion check must keep running while
    # the main loop blocks waiting/watching. No-op if not configured.
    start_show_camera_thread(cfg, ha, state)

    log.info("WaveGreet up. dry_run=%s person_sensor=%s cooldown=%ss",
             cfg.dry_run, cfg.person_sensor_entity, cfg.cooldown_seconds)
    while True:
        heartbeat(cfg, state)
        state["status"] = "waiting_for_person"
        ha.wait_for_person(cfg.person_sensor_entity,
                           cfg.person_sensor_on_state,
                           cfg.poll_interval_seconds)
        log.info("person detected; watching %.0fs for a wave",
                 cfg.watch_window_seconds)
        state["status"] = "watching"
        heartbeat(cfg, state)
        try:
            from .frames import collect_samples
            left, right, early = collect_samples(
                cfg, ha, tracker,
                early_check=lambda l, r: detect_wave_early(l, r, cfg.wave))
        except Exception as exc:
            log.error("frame capture/tracking failed: %s", exc)
            time.sleep(5)
            continue

        result = early or detect_wave_either_hand(left, right, cfg.wave)
        log.info("wave check: is_wave=%s reversals=%d raised=%.2f reason=%s %s",
                 result.is_wave, result.reversals, result.raised_fraction,
                 result.reason, result.geometry)
        if not result.is_wave:
            continue
        state["last_wave"] = datetime.now().isoformat(timespec="seconds")
        if not presence_ok(cfg, ha):
            log.info("wave seen but presence condition not met; no greeting")
            continue
        if not cooldown.fire():
            log.info("wave seen but cooldown active (%.0fs left); no greeting",
                     cooldown.remaining())
            continue
        message = greeter.greet()
        if cfg.dry_run:
            log.info("DRY-RUN would speak via %s: %r",
                     cfg.alexa_notify_entity, message)
        else:
            try:
                ha.speak(cfg.alexa_notify_entity, message)
                log.info("spoke via %s: %r", cfg.alexa_notify_entity, message)
            except HAError as exc:
                log.error("Alexa speak failed: %s", exc)
                continue
        state["last_greeting"] = datetime.now().isoformat(timespec="seconds")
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
