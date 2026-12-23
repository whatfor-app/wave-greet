"""Independent-QA P0 fold-ins: double-cooldown stranding, stale
go-home, timer-failure wedge, failure combos/stamps, duplicate
lifecycle, config matrix, async legs."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import math
import unittest

from watcher.config import Config, load_config
from watcher.cooldown import Cooldown
from watcher.main import GreetingAnnouncer
from watcher.show_camera import CameraShow, SustainedMotion
from tests.test_greeting_delay import FakeClock, FakeGreeter, FakeTimer
from tests.test_wave_show import BEDROOM, MAIN, PLAYER, FakeHA, rig, legs


class TestDoubleCooldown(unittest.TestCase):
    def test_lingering_stranger_not_stranded(self):
        # Wave show t0 (shared cooldown to t300). Stranger motion
        # sustained at t280: tracker fires, controller blocks,
        # tracker defers; still sustained at t301 -> shows.
        ann, ha, show, state, clock = rig()
        ann.wave_detected()
        tracker = SustainedMotion(after_seconds=30, cooldown_seconds=300)
        clock.now += 250
        tracker.observe("on", clock.now)
        clock.now += 30  # t+280 sustained
        self.assertTrue(tracker.observe("on", clock.now))
        self.assertFalse(show.show_now(reason="motion"))  # blocked
        tracker.defer(clock.now, show.cooldown_remaining())
        clock.now += 21  # past shared cooldown, still at door
        self.assertTrue(tracker.observe("on", clock.now))
        self.assertTrue(show.show_now(reason="motion"))
        self.assertEqual(legs(ha).count("show"), 2)


class TestStaleGoHome(unittest.TestCase):
    def test_stale_go_home_skipped_after_newer_show(self):
        ann, ha, show, state, clock = rig()
        show.show_now(reason="motion")
        stale = [t for t in FakeTimer.instances if t.interval == 15][-1]
        ann.wave_detected()  # newer show cancels + reschedules
        self.assertTrue(stale.cancelled)
        stale.callback()  # even if it somehow fires, gen guard skips
        self.assertNotIn("home", legs(ha))
        fresh = [t for t in FakeTimer.instances if t.interval == 15][-1]
        fresh.fire()
        self.assertEqual(legs(ha).count("home"), 1)

    def test_failed_reshow_keeps_existing_go_home(self):
        ha = FakeHA()
        ann, ha, show, state, clock = rig(ha=ha)
        show.show_now(reason="motion")
        home = [t for t in FakeTimer.instances if t.interval == 15][-1]
        ha.fail_legs = {"show"}
        with self.assertLogs("wave-greet", level="ERROR"):
            ann.wave_detected()
        self.assertFalse(home.cancelled)
        home.fire()
        self.assertIn("home", legs(ha))


class ExplodingTimer:
    def __init__(self, interval, callback):
        raise RuntimeError("timer boom")


class TestTimerWedge(unittest.TestCase):
    def test_greeting_timer_failure_speaks_now_not_wedged(self):
        cfg = Config(dry_run=False, greeting_delay_seconds=25,
                     alexa_notify_entity=MAIN,
                     wave_alert_notify_entity=BEDROOM,
                     greeting_on_alert_entity=True)
        ha = FakeHA()
        clock = FakeClock()
        ann = GreetingAnnouncer(cfg, ha, FakeGreeter(),
                                Cooldown(0, clock=clock),
                                {"last_greeting": None},
                                timer_factory=ExplodingTimer)
        with self.assertLogs("wave-greet", level="ERROR"):
            self.assertTrue(ann.wave_detected())
        self.assertEqual(legs(ha), ["alert", "main", "bedroom"])
        self.assertFalse(ann.pending)
        with self.assertLogs("wave-greet", level="ERROR"):
            self.assertTrue(ann.wave_detected())  # not wedged


class TestFailureCombos(unittest.TestCase):
    def test_alert_and_show_fail_greeting_fires(self):
        ann, ha, show, state, _ = rig(
            ha=FakeHA(fail_legs={"alert", "show"}))
        with self.assertLogs("wave-greet", level="ERROR"):
            ann.wave_detected()
        [t for t in FakeTimer.instances if t.interval == 25][0].fire()
        self.assertEqual(legs(ha), ["main"])
        self.assertIsNone(state.get("last_wave_alert"))
        self.assertIsNone(state.get("last_wave_camera_show"))

    def test_all_legs_fail_pending_cleared_no_stamps(self):
        ann, ha, show, state, _ = rig(
            ha=FakeHA(fail_legs={"alert", "show", "main"}))
        with self.assertLogs("wave-greet", level="ERROR"):
            ann.wave_detected()
            [t for t in FakeTimer.instances if t.interval == 25][0].fire()
        self.assertEqual(ha.events, [])
        self.assertFalse(ann.pending)
        self.assertIsNone(state["last_greeting"])


class TestDuplicateLifecycle(unittest.TestCase):
    def test_duplicate_no_home_reset_then_cooldown_second_set(self):
        ann, ha, show, state, clock = rig(cooldown_seconds=600)
        ann.wave_detected()
        home = [t for t in FakeTimer.instances if t.interval == 15][-1]
        clock.now += 10
        self.assertFalse(ann.wave_detected())
        self.assertFalse(home.cancelled)
        home.fire()
        [t for t in FakeTimer.instances if t.interval == 25][0].fire()
        self.assertEqual(legs(ha), ["alert", "show", "home", "main", "bedroom"])
        # Inside cooldown: no second set.
        self.assertFalse(ann.wave_detected())
        self.assertEqual(len(ha.events), 5)
        # After cooldown: fresh set, alert variant rotated.
        clock.now += 600
        self.assertTrue(ann.wave_detected())
        alerts = [m for leg, _, m in ha.events if leg == "alert"]
        self.assertEqual(len(alerts), 2)
        self.assertNotEqual(alerts[0], alerts[1])


class TestConfigMatrix(unittest.TestCase):
    def test_player_validation(self):
        for bad in ("notify.x", "media_player.CHANGE_ME"):
            cfg = Config(show_camera_media_player=bad)
            self.assertTrue(any("show_camera_media_player" in p
                                for p in cfg.problems()), bad)
        ok = Config(show_camera_media_player=PLAYER)
        self.assertFalse(any("show_camera_media_player" in p
                             for p in ok.problems()))

    def test_env_values_stripped(self):
        cfg = load_config(None, env={
            "WAVE_GREET_WAVE_ALERT_NOTIFY_ENTITY": f"  {BEDROOM}  ",
            "WAVE_GREET_SHOW_CAMERA_MEDIA_PLAYER": f" {PLAYER} "})
        self.assertEqual(cfg.wave_alert_notify_entity, BEDROOM)
        self.assertEqual(cfg.show_camera_media_player, PLAYER)

    def test_nonfinite_delay_rejected(self):
        cfg = Config(greeting_delay_seconds=math.inf)
        self.assertTrue(any("finite" in p for p in cfg.problems()))


class TestAsyncLegs(unittest.TestCase):
    def test_legs_runner_defers_legs_greeting_timer_first(self):
        captured = []
        ann, ha, show, state, clock = rig()
        ann.legs_runner = captured.append
        self.assertTrue(ann.wave_detected())
        self.assertEqual(ha.events, [])  # legs not run yet
        self.assertEqual(len(captured), 1)
        self.assertTrue(any(t.interval == 25
                            for t in FakeTimer.instances))
        captured[0]()
        self.assertEqual(legs(ha), ["alert", "show"])


if __name__ == "__main__":
    unittest.main()
