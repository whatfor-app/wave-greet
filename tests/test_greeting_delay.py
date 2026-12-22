import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import unittest

from watcher.config import Config, load_config
from watcher.cooldown import Cooldown
from watcher.ha_client import HAError
from watcher.main import GreetingAnnouncer


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class FakeTimer:
    """threading.Timer stand-in: records, fires only when told."""
    instances = []

    def __init__(self, interval, callback):
        self.interval = interval
        self.callback = callback
        self.daemon = False
        self.started = False
        self.cancelled = False
        FakeTimer.instances.append(self)

    def start(self):
        self.started = True

    def cancel(self):
        self.cancelled = True

    def fire(self):
        if not self.cancelled:
            self.callback()


class FakeHA:
    def __init__(self, fail=False):
        self.spoken = []
        self.fail = fail

    def speak(self, entity, message):
        if self.fail:
            raise HAError("boom")
        self.spoken.append((entity, message))


class FakeGreeter:
    def __init__(self):
        self.calls = 0

    def greet(self):
        self.calls += 1
        return f"Welcome home #{self.calls}"


def announcer(delay=25, cooldown_seconds=600, dry_run=False, ha=None,
              clock=None):
    FakeTimer.instances = []
    cfg = Config(dry_run=dry_run, greeting_delay_seconds=delay,
                 alexa_notify_entity="notify.echo_announce")
    ha = ha or FakeHA()
    greeter = FakeGreeter()
    clock = clock or FakeClock()
    cd = Cooldown(cooldown_seconds, clock=clock)
    state = {"last_greeting": None}
    ann = GreetingAnnouncer(cfg, ha, greeter, cd, state,
                            timer_factory=FakeTimer)
    return ann, ha, greeter, cd, state, clock


class TestGreetingDelay(unittest.TestCase):
    def test_delay_applied_speaks_after_timer(self):
        ann, ha, greeter, cd, state, _ = announcer(delay=25)
        self.assertTrue(ann.wave_detected())
        # Nothing spoken/rendered yet; watcher is free to carry on.
        self.assertEqual(ha.spoken, [])
        self.assertEqual(greeter.calls, 0)
        self.assertTrue(ann.pending)
        self.assertTrue(state["greeting_pending"])
        self.assertEqual(len(FakeTimer.instances), 1)
        timer = FakeTimer.instances[0]
        self.assertEqual(timer.interval, 25)
        self.assertTrue(timer.started)
        self.assertTrue(timer.daemon)
        timer.fire()
        self.assertEqual(ha.spoken,
                         [("notify.echo_announce", "Welcome home #1")])
        self.assertFalse(ann.pending)
        self.assertFalse(state["greeting_pending"])
        self.assertIsNotNone(state["last_greeting"])

    def test_zero_delay_immediate_no_timer(self):
        ann, ha, greeter, cd, state, _ = announcer(delay=0)
        self.assertTrue(ann.wave_detected())
        self.assertEqual(len(ha.spoken), 1)
        self.assertEqual(FakeTimer.instances, [])
        self.assertFalse(ann.pending)

    def test_duplicate_wave_during_delay_single_greeting(self):
        # Cooldown 0: pending guard alone must stop the duplicate.
        ann, ha, greeter, cd, state, clock = announcer(
            delay=25, cooldown_seconds=0)
        self.assertTrue(ann.wave_detected())
        clock.now += 10
        self.assertFalse(ann.wave_detected())
        self.assertEqual(len(FakeTimer.instances), 1)
        FakeTimer.instances[0].fire()
        self.assertEqual(len(ha.spoken), 1)
        # After it speaks, a fresh wave may greet again (cooldown 0).
        self.assertTrue(ann.wave_detected())
        self.assertEqual(len(FakeTimer.instances), 2)

    def test_cooldown_starts_at_wave_not_speak(self):
        ann, ha, greeter, cd, state, clock = announcer(
            delay=25, cooldown_seconds=600)
        self.assertTrue(ann.wave_detected())
        # Cooldown already consumed while greeting is still pending.
        self.assertAlmostEqual(cd.remaining(), 600)
        clock.now += 25
        FakeTimer.instances[0].fire()
        self.assertEqual(len(ha.spoken), 1)
        # 575s left from the wave, not a fresh 600 from speaking.
        self.assertAlmostEqual(cd.remaining(), 575)
        self.assertFalse(ann.wave_detected())  # cooldown blocks

    def test_cooldown_shorter_than_delay_pending_still_blocks(self):
        ann, ha, greeter, cd, state, clock = announcer(
            delay=25, cooldown_seconds=10)
        self.assertTrue(ann.wave_detected())
        clock.now += 15  # cooldown expired, greeting still pending
        self.assertTrue(cd.ready())
        self.assertFalse(ann.wave_detected())  # no duplicate queued
        self.assertEqual(len(FakeTimer.instances), 1)
        FakeTimer.instances[0].fire()
        self.assertEqual(len(ha.spoken), 1)
        # Spoken + cooldown long expired: next wave accepted.
        self.assertTrue(ann.wave_detected())

    def test_duplicate_does_not_extend_cooldown(self):
        ann, ha, greeter, cd, state, clock = announcer(
            delay=25, cooldown_seconds=600)
        ann.wave_detected()
        clock.now += 10
        self.assertFalse(ann.wave_detected())
        self.assertAlmostEqual(cd.remaining(), 590)

    def test_dry_run_logs_delay_and_would_speak(self):
        ann, ha, greeter, cd, state, _ = announcer(delay=25, dry_run=True)
        with self.assertLogs("wave-greet", level="INFO") as logs:
            self.assertTrue(ann.wave_detected())
        self.assertTrue(any("greeting in 25s" in line
                            for line in logs.output))
        self.assertEqual(ha.spoken, [])
        with self.assertLogs("wave-greet", level="INFO") as logs:
            FakeTimer.instances[0].fire()
        self.assertTrue(any("DRY-RUN would speak" in line
                            for line in logs.output))
        self.assertEqual(ha.spoken, [])

    def test_speak_failure_clears_pending_no_retry(self):
        ann, ha, greeter, cd, state, clock = announcer(
            delay=25, cooldown_seconds=0, ha=FakeHA(fail=True))
        self.assertTrue(ann.wave_detected())
        with self.assertLogs("wave-greet", level="ERROR"):
            FakeTimer.instances[0].fire()
        self.assertFalse(ann.pending)
        self.assertIsNone(state["last_greeting"])
        # Pending cleared: a later wave can try again.
        self.assertTrue(ann.wave_detected())

    def test_config_default_env_and_validation(self):
        self.assertEqual(Config().greeting_delay_seconds, 25)
        cfg = load_config(None, env={
            "WAVE_GREET_GREETING_DELAY_SECONDS": "40"})
        self.assertEqual(cfg.greeting_delay_seconds, 40)
        cfg = load_config(None, env={
            "WAVE_GREET_GREETING_DELAY_SECONDS": "0"})
        self.assertEqual(cfg.greeting_delay_seconds, 0)
        bad = Config(greeting_delay_seconds=-1)
        self.assertTrue(any("greeting_delay_seconds" in p
                            for p in bad.problems()))


if __name__ == "__main__":
    unittest.main()
