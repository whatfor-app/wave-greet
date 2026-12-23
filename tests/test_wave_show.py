"""Mega-cook acceptance: wave = secret handshake.
Bedroom alert immediate + camera show immediate + go-home;
main greeting delayed; failure isolation every leg; duplicate
wave single set; dry-run logs all; cooldown decision tests."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import unittest

from watcher.config import Config
from watcher.cooldown import Cooldown
from watcher.ha_client import HAError
from watcher.main import GreetingAnnouncer
from watcher.show_camera import CameraShow
from tests.test_greeting_delay import FakeClock, FakeGreeter, FakeTimer

MAIN = "notify.echo_announce"
BEDROOM = "notify.bedroom_echo_announce"
PLAYER = "media_player.bedroom_echo_show"


class FakeHA:
    """Records every leg in order; fail_legs subset of
    {alert, main, show, home}."""
    def __init__(self, fail_legs=()):
        self.events = []
        self.fail_legs = set(fail_legs)

    def speak(self, entity, message):
        if entity == BEDROOM:
            # Immediate alert vs delayed greeting on same Echo.
            leg = "bedroom" if message.startswith("Welcome") else "alert"
        else:
            leg = "main"
        if leg in self.fail_legs or (leg == "bedroom"
                                     and "alert" in self.fail_legs):
            raise HAError(f"boom {leg}")
        self.events.append((leg, entity, message))

    def show_camera(self, entity, command, **kw):
        if "show" in self.fail_legs:
            raise HAError("boom show")
        self.events.append(("show", entity, command))

    def echo_custom_command(self, entity, command, **kw):
        if "home" in self.fail_legs:
            raise HAError("boom home")
        self.events.append(("home", entity, command))


def rig(ha=None, dry_run=False, delay=25, cooldown_seconds=600,
        alert=BEDROOM, player=PLAYER, home_after=15):
    FakeTimer.instances = []
    cfg = Config(dry_run=dry_run, greeting_delay_seconds=delay,
                 alexa_notify_entity=MAIN,
                 wave_alert_notify_entity=alert,
                 show_camera_media_player=player,
                 show_camera_command="Show front door",
                 show_home_after_seconds=home_after,
                 show_home_command="Go home",
                 show_cooldown_seconds=300,
                 greeting_on_alert_entity=True)  # opt-in dual
    ha = ha or FakeHA()
    clock = FakeClock()
    state = {"last_greeting": None}
    show = CameraShow(cfg, ha, state, clock=clock,
                      timer_factory=FakeTimer)
    ann = GreetingAnnouncer(cfg, ha, FakeGreeter(),
                            Cooldown(cooldown_seconds, clock=clock),
                            state, timer_factory=FakeTimer,
                            camera_show=show)
    return ann, ha, show, state, clock


def legs(ha):
    return [e[0] for e in ha.events]


def greeting_timer():
    return [t for t in FakeTimer.instances if t.interval == 25][0]


def home_timer():
    return [t for t in FakeTimer.instances if t.interval == 15][-1]


class TestWaveShow(unittest.TestCase):
    def test_wave_alert_show_immediate_greeting_delayed_home(self):
        ann, ha, show, state, _ = rig()
        self.assertTrue(ann.wave_detected())
        # Alert + show NOW, greeting not yet.
        self.assertEqual(legs(ha), ["alert", "show"])
        self.assertIn("Secret handshake", ha.events[0][2])
        self.assertEqual(ha.events[1], ("show", PLAYER, "Show front door"))
        self.assertIsNotNone(state["last_wave_camera_show"])
        home_timer().fire()
        self.assertEqual(legs(ha), ["alert", "show", "home"])
        self.assertEqual(ha.events[-1], ("home", PLAYER, "Go home"))
        greeting_timer().fire()
        self.assertEqual(legs(ha), ["alert", "show", "home", "main", "bedroom"])

    def test_no_player_no_show_alert_and_greeting_unaffected(self):
        ann, ha, *_ = rig(player="")
        ann.wave_detected()
        self.assertEqual(legs(ha), ["alert"])
        greeting_timer().fire()
        self.assertEqual(legs(ha), ["alert", "main", "bedroom"])

    def test_no_alert_entity_show_still_fires(self):
        ann, ha, *_ = rig(alert="")
        ann.wave_detected()
        self.assertEqual(legs(ha), ["show"])

    def test_alert_failure_show_and_greeting_still_fire(self):
        ann, ha, *_ = rig(ha=FakeHA(fail_legs={"alert"}))
        with self.assertLogs("wave-greet", level="ERROR"):
            ann.wave_detected()
        self.assertEqual(legs(ha), ["show"])
        greeting_timer().fire()
        self.assertEqual(legs(ha), ["show", "main"])

    def test_show_failure_alert_and_greeting_still_fire(self):
        ann, ha, *_ = rig(ha=FakeHA(fail_legs={"show"}))
        with self.assertLogs("wave-greet", level="ERROR"):
            ann.wave_detected()
        self.assertEqual(legs(ha), ["alert"])
        # Failed show schedules no go-home.
        self.assertEqual([t.interval for t in FakeTimer.instances], [25])
        greeting_timer().fire()
        self.assertEqual(legs(ha), ["alert", "main", "bedroom"])

    def test_greeting_failure_alert_and_show_already_done(self):
        ann, ha, *_ = rig(ha=FakeHA(fail_legs={"main"}))
        ann.wave_detected()
        with self.assertLogs("wave-greet", level="ERROR"):
            greeting_timer().fire()
        # Main failed; bedroom greeting still spoke (isolation).
        self.assertEqual(legs(ha), ["alert", "show", "bedroom"])
        self.assertFalse(ann.pending)

    def test_home_failure_isolated(self):
        ann, ha, *_ = rig(ha=FakeHA(fail_legs={"home"}))
        ann.wave_detected()
        with self.assertLogs("wave-greet", level="ERROR"):
            home_timer().fire()
        greeting_timer().fire()
        self.assertEqual(legs(ha), ["alert", "show", "main", "bedroom"])

    def test_duplicate_wave_single_set(self):
        ann, ha, show, state, clock = rig(cooldown_seconds=0)
        self.assertTrue(ann.wave_detected())
        clock.now += 10
        self.assertFalse(ann.wave_detected())  # pending guard
        self.assertEqual(legs(ha), ["alert", "show"])  # one set only

    def test_dry_run_logs_all_legs_sends_nothing(self):
        ann, ha, *_ = rig(dry_run=True)
        with self.assertLogs("wave-greet", level="INFO") as logs:
            ann.wave_detected()
        out = "\n".join(logs.output)
        self.assertIn("DRY-RUN would alert", out)
        self.assertIn("Secret handshake", out)
        self.assertIn("DRY-RUN would show camera (wave)", out)
        with self.assertLogs("wave-greet", level="INFO") as logs:
            home_timer().fire()
            greeting_timer().fire()
        out = "\n".join(logs.output)
        self.assertIn("DRY-RUN would send Echo home", out)
        self.assertIn("DRY-RUN would speak", out)
        self.assertEqual(ha.events, [])


class TestShowCooldownDecision(unittest.TestCase):
    """Wave bypasses motion cooldown but refreshes it; motion
    respects it. Documented in show_camera module docstring."""

    def test_wave_bypasses_motion_cooldown(self):
        ann, ha, show, state, clock = rig()
        # Stranger motion show just happened -> cooldown active.
        self.assertTrue(show.show_now(reason="motion"))
        clock.now += 30
        # Motion re-show blocked...
        self.assertFalse(show.show_now(reason="motion"))
        # ...but family wave show goes through immediately.
        self.assertTrue(ann.wave_detected())
        self.assertEqual(legs(ha), ["show", "alert", "show"])

    def test_wave_show_refreshes_cooldown_blocks_motion(self):
        ann, ha, show, state, clock = rig()
        ann.wave_detected()  # wave show at t
        clock.now += 60      # sustained motion would fire now
        self.assertFalse(show.show_now(reason="motion"))
        clock.now += 241     # past 300s shared cooldown
        self.assertTrue(show.show_now(reason="motion"))

    def test_failed_wave_show_still_consumes_cooldown(self):
        ann, ha, show, state, clock = rig(ha=FakeHA(fail_legs={"show"}))
        with self.assertLogs("wave-greet", level="ERROR"):
            ann.wave_detected()
        clock.now += 10
        self.assertFalse(show.show_now(reason="motion"))  # no spam

    def test_go_home_reset_by_wave_show(self):
        ann, ha, show, state, clock = rig()
        show.show_now(reason="motion")
        first_home = home_timer()
        ann.wave_detected()  # wave re-show resets home countdown
        self.assertTrue(first_home.cancelled)
        home_timer().fire()
        self.assertEqual(legs(ha).count("home"), 1)


if __name__ == "__main__":
    unittest.main()
