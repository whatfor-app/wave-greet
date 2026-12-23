"""Sustained-motion camera show: fake-clock state machine, config env,
HA payload shape, disabled-by-default, thread wiring with a fake HA."""
import threading
import time
import unittest

from watcher.config import Config, load_config
from watcher.ha_client import HAClient, HAError
from watcher.show_camera import (DelayedHome, SustainedMotion,
                                 start_show_camera_thread)


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += seconds
        return self.t


class TestSustainedMotion(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.m = SustainedMotion(after_seconds=30, cooldown_seconds=300)

    def observe(self, state):
        return self.m.observe(state, self.clock())

    def test_29s_no_fire_30s_fires_once(self):
        self.assertFalse(self.observe("on"))          # episode start
        self.clock.advance(29)
        self.assertFalse(self.observe("on"))          # 29s: too brief
        self.clock.advance(1)
        self.assertTrue(self.observe("on"))           # 30s: fire
        self.clock.advance(60)
        self.assertFalse(self.observe("on"))          # same episode: once

    def test_brief_motion_never_fires(self):
        self.observe("on")
        self.clock.advance(10)
        self.assertFalse(self.observe("off"))         # cleared at 10s
        self.clock.advance(100)
        self.assertFalse(self.observe("on"))          # new episode starts
        self.clock.advance(29)
        self.assertFalse(self.observe("on"))

    def test_clear_and_retrigger_after_cooldown_fires_again(self):
        self.observe("on")
        self.clock.advance(30)
        self.assertTrue(self.observe("on"))
        self.observe("off")
        self.clock.advance(301)                       # cooldown passed
        self.observe("on")
        self.clock.advance(30)
        self.assertTrue(self.observe("on"))

    def test_cooldown_blocks_refire(self):
        self.observe("on")
        self.clock.advance(30)
        self.assertTrue(self.observe("on"))           # fired at t+30
        self.observe("off")
        self.clock.advance(60)                        # retrigger 60s later
        self.observe("on")
        self.clock.advance(30)                        # sustained again...
        self.assertFalse(self.observe("on"))          # ...but cooldown
        self.observe("off")                           # clears before
        self.clock.advance(300)                       # cooldown expiry
        self.assertFalse(self.observe("off"))

    def test_still_sustained_when_cooldown_expires_fires(self):
        self.observe("on")
        self.clock.advance(30)
        self.assertTrue(self.observe("on"))
        self.observe("off")
        self.clock.advance(60)
        self.observe("on")                            # episode 2 starts
        self.clock.advance(30)
        self.assertFalse(self.observe("on"))          # cooldown blocks
        self.clock.advance(240)                       # motion never cleared
        self.assertTrue(self.observe("on"))           # cooldown over: fire

    def test_unavailable_and_unknown_reset_timer(self):
        for bad in ("unavailable", "unknown", None, "off"):
            m = SustainedMotion(after_seconds=30, cooldown_seconds=300)
            clock = FakeClock()
            self.assertFalse(m.observe("on", clock()))
            clock.advance(29)
            self.assertFalse(m.observe(bad, clock()))   # reset at 29s
            self.assertFalse(m.observe("on", clock()))  # timer restarts
            clock.advance(29)
            self.assertFalse(m.observe("on", clock()))
            clock.advance(1)
            self.assertTrue(m.observe("on", clock()))

    def test_sensor_already_on_at_startup(self):
        # First observation is "on" (no off->on edge seen): timer runs
        # from that first observation, fires 30s later.
        self.assertFalse(self.observe("on"))
        self.clock.advance(30)
        self.assertTrue(self.observe("on"))


class TestConfig(unittest.TestCase):
    def test_disabled_by_default(self):
        cfg = Config()
        self.assertEqual(cfg.show_camera_media_player, "")
        self.assertEqual(cfg.show_camera_command, "Show front door")
        self.assertEqual(cfg.show_after_seconds, 30)
        self.assertEqual(cfg.show_cooldown_seconds, 300)
        self.assertEqual(cfg.show_home_after_seconds, 15)
        self.assertEqual(cfg.show_home_command, "Go home")

    def test_env_overrides(self):
        cfg = load_config(path=None, env={
            "WAVE_GREET_SHOW_CAMERA_MEDIA_PLAYER": "media_player.bedroom_show",
            "WAVE_GREET_SHOW_CAMERA_COMMAND": "Show front door",
            "WAVE_GREET_SHOW_AFTER_SECONDS": "45",
            "WAVE_GREET_SHOW_COOLDOWN_SECONDS": "120",
            "WAVE_GREET_SHOW_HOME_AFTER_SECONDS": "20",
            "WAVE_GREET_SHOW_HOME_COMMAND": "Go home",
        })
        self.assertEqual(cfg.show_camera_media_player,
                         "media_player.bedroom_show")
        self.assertEqual(cfg.show_after_seconds, 45)
        self.assertEqual(cfg.show_cooldown_seconds, 120)
        self.assertEqual(cfg.show_home_after_seconds, 20)
        self.assertEqual(cfg.show_home_command, "Go home")

    def test_problems_only_when_enabled(self):
        cfg = Config()
        cfg.show_after_seconds = 0
        self.assertFalse(any("show_after" in p for p in cfg.problems()))
        cfg.show_camera_media_player = "media_player.bedroom_show"
        self.assertTrue(any("show_after" in p for p in cfg.problems()))


class TestShowCameraCall(unittest.TestCase):
    def test_text_command_is_first_route(self):
        # Official Alexa Devices: send_text_command, device_id
        # resolved from the media_player entity via template.
        ha = HAClient("http://127.0.0.1:8123", "token")
        calls = []
        ha.call_service = lambda d, s, data: calls.append((d, s, data))
        ha.render_template = lambda t: "device123"
        route = ha.show_camera("media_player.bedroom_show",
                               "Show front door")
        self.assertEqual(route, "alexa-devices-text-command")
        self.assertEqual(calls, [("alexa_devices", "send_text_command", {
            "device_id": "device123",
            "text_command": "Show front door",
        })])

    def test_play_media_custom_is_legacy_fallback(self):
        # Alexa Media Player route, only after text command fails
        # (live 2026-12-23: official integration 500s on "custom").
        ha = HAClient("http://127.0.0.1:8123", "token")
        calls = []
        def call(d, s, data):
            calls.append((d, s, data))
            if d == "alexa_devices":
                raise HAError("HTTP 400 no such service")
        ha.call_service = call
        ha.render_template = lambda t: "device123"
        route = ha.show_camera("media_player.bedroom_show",
                               "Show front door")
        self.assertEqual(route, "alexa-media-player-custom")
        self.assertEqual(calls[-1], ("media_player", "play_media", {
            "entity_id": "media_player.bedroom_show",
            "media_content_id": "Show front door",
            "media_content_type": "custom",
        }))


class FakeHA:
    def __init__(self, states, fail_show=False, fail_home=False):
        self.states = list(states)
        self.shown = []
        self.commands = []
        self.fail_show = fail_show
        self.fail_home = fail_home

    def get_state(self, entity_id):
        return self.states.pop(0) if self.states else "off"

    def show_camera(self, media_player, command, **kw):
        if self.fail_show:
            raise HAError("POST /api/services/media_player/play_media "
                          "failed: HTTP 400 Bad Request: nope")
        self.shown.append((media_player, command))
        self.commands.append((media_player, command))

    def echo_custom_command(self, media_player, command, **kw):
        if self.fail_home:
            raise HAError("POST /api/services/media_player/play_media "
                          "failed: HTTP 400 Bad Request: nope")
        self.commands.append((media_player, command))


class TestThread(unittest.TestCase):
    def make_cfg(self, **kw):
        cfg = Config()
        cfg.person_sensor_entity = "binary_sensor.front_door_motion"
        cfg.show_camera_media_player = "media_player.bedroom_show"
        cfg.poll_interval_seconds = 0.01
        cfg.dry_run = False
        for k, v in kw.items():
            setattr(cfg, k, v)
        return cfg

    def run_thread(self, cfg, ha, clock, seconds=0.3):
        stop = threading.Event()
        thread = start_show_camera_thread(cfg, ha, {}, clock=clock,
                                          stop_event=stop)
        self.assertIsNotNone(thread)
        time.sleep(seconds)
        stop.set()
        thread.join(timeout=2)
        self.assertFalse(thread.is_alive())

    def test_disabled_returns_none(self):
        cfg = self.make_cfg(show_camera_media_player="")
        self.assertIsNone(start_show_camera_thread(cfg, FakeHA([]), {}))

    def test_thread_fires_on_sustained_motion(self):
        clock = FakeClock()
        ha = FakeHA(["on"] * 50)
        cfg = self.make_cfg()
        stop = threading.Event()
        thread = start_show_camera_thread(cfg, ha, {}, clock=clock,
                                          stop_event=stop)
        time.sleep(0.05)
        self.assertEqual(ha.shown, [])                # not yet 30s
        clock.advance(31)
        time.sleep(0.1)
        stop.set()
        thread.join(timeout=2)
        self.assertEqual(ha.shown, [("media_player.bedroom_show",
                                     "Show front door")])

    def test_show_failure_does_not_kill_thread_or_spam(self):
        clock = FakeClock()
        ha = FakeHA(["on"] * 100, fail_show=True)
        cfg = self.make_cfg()
        stop = threading.Event()
        thread = start_show_camera_thread(cfg, ha, {}, clock=clock,
                                          stop_event=stop)
        clock.advance(31)
        time.sleep(0.15)                              # many polls, 1 attempt
        self.assertTrue(thread.is_alive())
        stop.set()
        thread.join(timeout=2)


class FakeTimer:
    """Records interval/callback; fire() simulates the delay elapsing."""
    instances = []

    def __init__(self, interval, callback):
        self.interval = interval
        self.callback = callback
        self.started = False
        self.cancelled = False
        self.daemon = False
        FakeTimer.instances.append(self)

    def start(self):
        self.started = True

    def cancel(self):
        self.cancelled = True

    def fire(self):
        if not self.cancelled:
            self.callback()


class TestDelayedHome(unittest.TestCase):
    def setUp(self):
        FakeTimer.instances = []
        self.fired = []

    def make(self, delay=15, action=None):
        return DelayedHome(delay, action or (lambda: self.fired.append(1)),
                           timer_factory=FakeTimer)

    def test_fires_after_delay(self):
        home = self.make(15)
        self.assertTrue(home.schedule())
        self.assertEqual(len(FakeTimer.instances), 1)
        timer = FakeTimer.instances[0]
        self.assertEqual(timer.interval, 15)
        self.assertTrue(timer.started)
        self.assertEqual(self.fired, [])       # not before delay
        timer.fire()                            # 15s elapse
        self.assertEqual(self.fired, [1])

    def test_zero_disables(self):
        home = self.make(0)
        self.assertFalse(home.schedule())
        self.assertEqual(FakeTimer.instances, [])
        self.assertEqual(self.fired, [])

    def test_reschedule_resets_timer(self):
        home = self.make(15)
        home.schedule()                         # first show
        home.schedule()                         # re-show before 15s
        first, second = FakeTimer.instances
        self.assertTrue(first.cancelled)        # old countdown dropped
        self.assertFalse(second.cancelled)
        first.fire()                            # stale timer: no-op
        self.assertEqual(self.fired, [])
        second.fire()                           # full delay after re-show
        self.assertEqual(self.fired, [1])

    def test_action_failure_is_safe(self):
        def boom():
            raise HAError("HTTP 400 Bad Request")
        home = self.make(15, action=boom)
        home.schedule()
        FakeTimer.instances[0].fire()           # must not raise
        # and scheduling again still works (no wedged state)
        self.assertTrue(home.schedule())


class TestGoHomeThread(unittest.TestCase):
    """Integration: show -> home timer -> 'Go home' custom command."""

    def make_cfg(self, **kw):
        cfg = Config()
        cfg.person_sensor_entity = "binary_sensor.front_door_motion"
        cfg.show_camera_media_player = "media_player.bedroom_show"
        cfg.poll_interval_seconds = 0.01
        cfg.dry_run = False
        for k, v in kw.items():
            setattr(cfg, k, v)
        return cfg

    def start(self, cfg, ha, clock):
        FakeTimer.instances = []
        stop = threading.Event()
        thread = start_show_camera_thread(cfg, ha, {}, clock=clock,
                                          stop_event=stop,
                                          timer_factory=FakeTimer)
        self.assertIsNotNone(thread)
        return thread, stop

    def show_once(self, clock):
        time.sleep(0.05)                        # episode starts
        clock.advance(31)                       # sustained >30s
        time.sleep(0.1)                         # poll fires the show

    def test_home_fires_15s_after_show(self):
        clock = FakeClock()
        ha = FakeHA(["on"] * 200)
        thread, stop = self.start(self.make_cfg(), ha, clock)
        self.show_once(clock)
        self.assertEqual(ha.commands, [("media_player.bedroom_show",
                                        "Show front door")])
        self.assertEqual(len(FakeTimer.instances), 1)
        self.assertEqual(FakeTimer.instances[0].interval, 15)
        FakeTimer.instances[0].fire()           # 15s later
        self.assertEqual(ha.commands[-1], ("media_player.bedroom_show",
                                           "Go home"))
        stop.set(); thread.join(timeout=2)

    def test_home_disabled_at_zero(self):
        clock = FakeClock()
        ha = FakeHA(["on"] * 200)
        cfg = self.make_cfg(show_home_after_seconds=0)
        thread, stop = self.start(cfg, ha, clock)
        self.show_once(clock)
        self.assertEqual(len(ha.commands), 1)   # show only
        self.assertEqual(FakeTimer.instances, [])
        stop.set(); thread.join(timeout=2)

    def test_home_failure_does_not_kill_thread(self):
        clock = FakeClock()
        ha = FakeHA(["on"] * 200, fail_home=True)
        thread, stop = self.start(self.make_cfg(), ha, clock)
        self.show_once(clock)
        FakeTimer.instances[0].fire()           # go-home raises inside
        time.sleep(0.05)
        self.assertTrue(thread.is_alive())      # polling continues
        self.assertEqual(len(ha.commands), 1)   # no retry spam
        stop.set(); thread.join(timeout=2)

    def test_dry_run_sends_nothing(self):
        clock = FakeClock()
        ha = FakeHA(["on"] * 200)
        cfg = self.make_cfg(dry_run=True)
        thread, stop = self.start(cfg, ha, clock)
        self.show_once(clock)
        self.assertEqual(ha.commands, [])
        self.assertEqual(len(FakeTimer.instances), 1)  # timer still set
        FakeTimer.instances[0].fire()           # logs only
        self.assertEqual(ha.commands, [])
        stop.set(); thread.join(timeout=2)

    def test_failed_show_schedules_no_home(self):
        clock = FakeClock()
        ha = FakeHA(["on"] * 200, fail_show=True)
        thread, stop = self.start(self.make_cfg(), ha, clock)
        self.show_once(clock)
        self.assertEqual(ha.commands, [])
        self.assertEqual(FakeTimer.instances, [])
        stop.set(); thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
