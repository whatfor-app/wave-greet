import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import random
import unittest
from datetime import datetime

from watcher.config import Config, load_config
from watcher.cooldown import Cooldown
from watcher.greeting import (WAVE_ALERT_VARIANTS, SmartGreeter,
                              render_template, wave_alert_message)
from watcher.ha_client import HAError
from watcher.main import GreetingAnnouncer, render_greeting
from tests.test_greeting_delay import FakeClock, FakeGreeter, FakeTimer

MAIN = "notify.echo_announce"
BEDROOM = "notify.bedroom_echo_announce"


class FakeHA:
    def __init__(self, fail_entities=()):
        self.spoken = []
        self.fail_entities = set(fail_entities)

    def speak(self, entity, message):
        if entity in self.fail_entities:
            raise HAError(f"boom {entity}")
        self.spoken.append((entity, message))


def announcer(alert=BEDROOM, delay=25, cooldown_seconds=600,
              dry_run=False, ha=None, greeting_name=""):
    FakeTimer.instances = []
    cfg = Config(dry_run=dry_run, greeting_delay_seconds=delay,
                 alexa_notify_entity=MAIN,
                 wave_alert_notify_entity=alert,
                 greeting_on_alert_entity=True,  # opt-in dual
                 greeting_name=greeting_name)
    ha = ha or FakeHA()
    greeter = FakeGreeter()
    clock = FakeClock()
    state = {"last_greeting": None}
    ann = GreetingAnnouncer(cfg, ha, greeter,
                            Cooldown(cooldown_seconds, clock=clock),
                            state, timer_factory=FakeTimer)
    return ann, ha, greeter, state, clock


class TestWaveAlert(unittest.TestCase):
    def test_alert_immediate_main_delayed(self):
        ann, ha, greeter, state, _ = announcer()
        self.assertTrue(ann.wave_detected())
        # Bedroom alert already spoken; main greeting not yet.
        self.assertEqual(ha.spoken, [(BEDROOM, WAVE_ALERT_VARIANTS[0])])
        self.assertEqual(greeter.calls, 0)
        self.assertEqual(len(FakeTimer.instances), 1)
        self.assertEqual(FakeTimer.instances[0].interval, 25)
        FakeTimer.instances[0].fire()
        # Delayed greeting on BOTH Echos, same message.
        self.assertEqual(ha.spoken[-2:], [(MAIN, "Welcome home #1"),
                                          (BEDROOM, "Welcome home #1")])
        self.assertIsNotNone(state["last_wave_alert"])
        self.assertIsNotNone(state["last_greeting"])

    def test_generic_no_name_even_if_greeting_name_set(self):
        # Wife may wave: alert never names anyone, even when the
        # greeting name is configured.
        ann, ha, *_ = announcer(greeting_name="Alex")
        ann.wave_detected()
        self.assertEqual(
            ha.spoken[0][1],
            "Secret handshake at the gate — one of us is home!")
        self.assertNotIn("Alex", ha.spoken[0][1])
        for variant in WAVE_ALERT_VARIANTS:
            self.assertNotIn("{name}", variant)
            self.assertNotIn("someone", variant.lower())
            low = variant.lower()
            self.assertTrue("secret handshake" in low or "wave" in low)
            self.assertTrue("one of us" in low or "one of ours" in low
                            or "family" in low)

    def test_variants_rotate(self):
        self.assertEqual(wave_alert_message(0), WAVE_ALERT_VARIANTS[0])
        self.assertEqual(wave_alert_message(1), WAVE_ALERT_VARIANTS[1])
        self.assertEqual(wave_alert_message(len(WAVE_ALERT_VARIANTS)),
                         WAVE_ALERT_VARIANTS[0])
        ann, ha, *_ = announcer(cooldown_seconds=0, delay=0)
        ann.wave_detected(); ann.wave_detected()
        alerts = [m for e, m in ha.spoken
                  if e == BEDROOM and m in WAVE_ALERT_VARIANTS]
        self.assertEqual(alerts, WAVE_ALERT_VARIANTS[:2])

    def test_disabled_when_blank(self):
        ann, ha, greeter, state, _ = announcer(alert="")
        ann.wave_detected()
        self.assertEqual(ha.spoken, [])
        FakeTimer.instances[0].fire()
        self.assertEqual(ha.spoken, [(MAIN, "Welcome home #1")])

    def test_alert_failure_does_not_block_main(self):
        ann, ha, greeter, state, _ = announcer(
            ha=FakeHA(fail_entities={BEDROOM}))
        with self.assertLogs("wave-greet", level="ERROR"):
            self.assertTrue(ann.wave_detected())
        self.assertTrue(ann.pending)  # main greeting still scheduled
        FakeTimer.instances[0].fire()
        self.assertEqual(ha.spoken, [(MAIN, "Welcome home #1")])

    def test_main_failure_alert_already_spoke(self):
        ann, ha, greeter, state, _ = announcer(
            ha=FakeHA(fail_entities={MAIN}))
        ann.wave_detected()
        with self.assertLogs("wave-greet", level="ERROR"):
            FakeTimer.instances[0].fire()
        # Main failed; bedroom greeting still spoke.
        self.assertEqual(ha.spoken, [(BEDROOM, WAVE_ALERT_VARIANTS[0]),
                                     (BEDROOM, "Welcome home #1")])
        self.assertFalse(ann.pending)

    def test_duplicate_wave_single_alert(self):
        ann, ha, greeter, state, clock = announcer(cooldown_seconds=0)
        self.assertTrue(ann.wave_detected())
        clock.now += 10
        self.assertFalse(ann.wave_detected())  # pending guard
        self.assertEqual(len([1 for e, _ in ha.spoken if e == BEDROOM]), 1)
        FakeTimer.instances[0].fire()
        self.assertEqual(len(ha.spoken), 3)  # alert + greeting x2

    def test_cooldown_wave_no_alert(self):
        ann, ha, greeter, state, clock = announcer(delay=0)
        ann.wave_detected()
        self.assertFalse(ann.wave_detected())  # cooldown
        alerts = [m for e, m in ha.spoken
                  if e == BEDROOM and m in WAVE_ALERT_VARIANTS]
        self.assertEqual(len(alerts), 1)

    def test_dry_run_logs_both_speaks_neither(self):
        ann, ha, greeter, state, _ = announcer(dry_run=True)
        with self.assertLogs("wave-greet", level="INFO") as logs:
            ann.wave_detected()
        self.assertTrue(any("DRY-RUN would alert" in l and BEDROOM in l
                            for l in logs.output))
        with self.assertLogs("wave-greet", level="INFO") as logs:
            FakeTimer.instances[0].fire()
        self.assertTrue(any("DRY-RUN would speak" in l and MAIN in l
                            for l in logs.output))
        self.assertEqual(ha.spoken, [])

    def test_zero_delay_alert_then_main(self):
        ann, ha, *_ = announcer(delay=0)
        ann.wave_detected()
        self.assertEqual([e for e, _ in ha.spoken], [BEDROOM, MAIN, BEDROOM])

    def test_config_default_env_and_validation(self):
        self.assertEqual(Config().wave_alert_notify_entity, "")
        cfg = load_config(None, env={
            "WAVE_GREET_WAVE_ALERT_NOTIFY_ENTITY": BEDROOM})
        self.assertEqual(cfg.wave_alert_notify_entity, BEDROOM)
        for bad_value in ("media_player.bedroom", "notify.CHANGE_ME"):
            bad = Config(wave_alert_notify_entity=bad_value)
            self.assertTrue(any("wave_alert_notify_entity" in p
                                for p in bad.problems()))


class TestNamelessGreeting(unittest.TestCase):
    def test_default_name_blank(self):
        self.assertEqual(Config().greeting_name, "")

    def test_render_template_nameless(self):
        self.assertEqual(
            render_template("Welcome home, {name}. It's {time}.", "",
                            "7:05 PM"),
            "Welcome home. It's 7:05 PM.")
        self.assertEqual(
            render_template("Morning, {name}! It's {time}.", "", "8:00 AM"),
            "Morning! It's 8:00 AM.")
        self.assertEqual(
            render_template("Hello, night owl. It's {time}, {name}.", "",
                            "11:00 PM"),
            "Hello, night owl. It's 11:00 PM.")
        self.assertEqual(
            render_template("Still up, {name}? It's {time}.", "  ",
                            "11:00 PM"),
            "Still up? It's 11:00 PM.")

    def test_render_template_named_unchanged(self):
        self.assertEqual(
            render_template("Welcome home, {name}. It's {time}.", "Alex",
                            "7:05 PM"),
            "Welcome home, Alex. It's 7:05 PM.")

    def test_default_greeting_nameless_all_bands(self):
        for hour in (8, 14, 19, 23):
            g = SmartGreeter(Config(), None, rng=random.Random(hour))
            msg = g.greet(datetime(2026, 12, 22, hour, 0))
            self.assertNotIn("{name}", msg)
            self.assertNotIn("friend", msg.lower())
            self.assertNotIn(" ,", msg)
            self.assertNotIn("  ", msg)

    def test_render_greeting_default_nameless(self):
        self.assertEqual(
            render_greeting(Config(), datetime(2026, 12, 22, 19, 5)),
            "Welcome home. It's 7:05 PM.")

    def test_env_name_is_user_choice(self):
        cfg = load_config(None, env={"WAVE_GREET_GREETING_NAME": "Alex"})
        self.assertIn("Alex", render_greeting(
            cfg, datetime(2026, 12, 22, 19, 5)))


if __name__ == "__main__":
    unittest.main()
