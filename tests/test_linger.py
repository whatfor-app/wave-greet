import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import unittest
from datetime import datetime

from watcher.config import Config, load_config
from watcher.linger import LingerGuard, episode_watch_seconds
from watcher.wave import Sample

JPEG = b"\xff\xd8fakejpeg\xff\xd9"


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t
    def __call__(self):
        return self.t


class FakeSender:
    def __init__(self, configured=True, fail=False):
        self.configured = configured
        self.fail = fail
        self.sent = []
    def send_photo(self, jpeg, caption):
        if self.fail:
            raise RuntimeError("telegram boom")
        self.sent.append((jpeg, caption))


def make_guard(sender=None, clock=None, speaker=None, **cfg_kw):
    cfg_kw.setdefault("dry_run", False)
    cfg = Config(**cfg_kw)
    state = {}
    clock = clock or FakeClock()
    guard = LingerGuard(cfg, state, sender=sender or FakeSender(),
                        clock=clock,
                        wall_clock=lambda: datetime(2026, 12, 23, 21, 14),
                        speaker=speaker)
    guard.begin_episode()
    return guard, state, clock


def sample(t, x=0.5, y=0.45):
    return Sample(t=t, wrist_x=x, wrist_y=0.7, shoulder_y=0.35,
                  shoulder_x=x, hip_x=x, hip_y=0.6,
                  body_x=x, body_y=y)


def feed(guard, seconds, start=0.0, fps=2, x=0.5, move=False):
    """Pose-present frames. move=True walks back and forth."""
    n = int(seconds * fps)
    for i in range(n + 1):
        t = start + i / fps
        phase = (i % 40) / 40.0
        tri = 1 - abs(2 * phase - 1)  # 0..1..0, no wrap jump
        cx = x + (0.3 * (tri - 0.5) if move else 0.0)
        guard.observe(None, JPEG, sample(t, x=cx), None, t)
    return start + seconds


def feed_absent(guard, seconds, start, fps=2):
    n = int(seconds * fps)
    for i in range(n + 1):
        t = start + i / fps
        guard.observe(None, JPEG, None, None, t)
    return start + seconds


class TestThreshold(unittest.TestCase):
    def test_59s_silent(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 59)
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_61s_alerts_with_caption_and_photo(self):
        sender = FakeSender()
        guard, state, clock = make_guard(sender=sender)
        clock.t = feed(guard, 61)
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertEqual(len(sender.sent), 1)
        jpeg, caption = sender.sent[0]
        self.assertEqual(jpeg, JPEG)
        self.assertIn("Unknown person lingering", caption)
        self.assertIn("61s", caption)
        self.assertIn("no family handshake", caption)
        self.assertIn("Mostly still", caption)
        self.assertIn("23 Dec, 09:14 PM", caption)
        self.assertIsNotNone(state["last_linger_alert"])

    def test_exactly_60s_alerts(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 60)
        self.assertEqual(guard.finish_episode(), "alerted")

    def test_neighbours_walking_past_silent(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 15, move=True)
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_delivery_brief_stop_silent(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 30)
        self.assertEqual(guard.finish_episode(), "below-threshold")

    def test_walking_back_and_forth_still_lingers(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 61, move=True)
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertIn("Moving around the corridor", sender.sent[0][1])

    def test_motion_latch_no_pose_never_alerts(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed_absent(guard, 75, start=0.0)
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])


class TestSegments(unittest.TestCase):
    def test_gap_over_5s_resets_timer(self):
        # 40s + gone 6s + 40s: two people / leave+return, no stitch.
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        feed(guard, 40, start=0.0)
        feed_absent(guard, 6, start=40.5)
        clock.t = feed(guard, 40, start=47.0)
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_short_pose_dropout_does_not_reset(self):
        # 30s + 4s pose flicker + 30s = one 64s presence.
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        feed(guard, 30, start=0.0)
        feed_absent(guard, 3.5, start=30.5)
        clock.t = feed(guard, 30, start=34.0)
        self.assertEqual(guard.finish_episode(), "alerted")

    def test_identity_jump_does_not_stitch_people(self):
        # 40s at x=0.2, pose jumps to x=0.6, 40s more: no alert.
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        feed(guard, 40, start=0.0, x=0.2)
        clock.t = feed(guard, 40, start=40.5, x=0.6)
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_long_segment_then_new_person_still_alerts(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        feed(guard, 61, start=0.0, x=0.2)
        clock.t = feed(guard, 10, start=61.5, x=0.6)
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertIn("61s", sender.sent[0][1])


class TestExemptionCooldown(unittest.TestCase):
    def test_wave_same_episode_exempts(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 61)
        self.assertEqual(guard.finish_episode(wave_detected=True),
                         "exempt-handshake")
        self.assertEqual(sender.sent, [])

    def test_handshake_within_3min_before_exempts(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        guard.note_handshake(-120.0)
        clock.t = feed(guard, 61)
        self.assertEqual(guard.finish_episode(), "exempt-handshake")

    def test_handshake_over_3min_ago_alerts(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        guard.note_handshake(-200.0)
        clock.t = feed(guard, 61)
        self.assertEqual(guard.finish_episode(), "alerted")

    def test_cooldown_blocks_second_alert(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 61, start=1000.0)
        self.assertEqual(guard.finish_episode(), "alerted")
        guard.begin_episode()
        clock.t = feed(guard, 61, start=1200.0)
        self.assertEqual(guard.finish_episode(), "cooldown")
        self.assertEqual(len(sender.sent), 1)
        guard.begin_episode()
        clock.t = feed(guard, 61, start=1800.0)  # >10 min after first
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertEqual(len(sender.sent), 2)


class TestDeliveryModes(unittest.TestCase):
    def test_no_telegram_env_log_only(self):
        sender = FakeSender(configured=False)
        guard, state, clock = make_guard(sender=sender)
        clock.t = feed(guard, 61)
        self.assertEqual(guard.finish_episode(), "would-alert")
        self.assertEqual(sender.sent, [])
        self.assertIsNotNone(state["last_linger_would_alert"])
        self.assertEqual(state["linger_guard"], "log-only")

    def test_dry_run_log_only(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender, dry_run=True)
        clock.t = feed(guard, 61)
        self.assertEqual(guard.finish_episode(), "would-alert")
        self.assertEqual(sender.sent, [])

    def test_telegram_failure_isolated(self):
        sender = FakeSender(fail=True)
        guard, state, clock = make_guard(sender=sender)
        clock.t = feed(guard, 61)
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertIsNone(state["last_linger_alert"])

    def test_disabled_guard(self):
        guard, state, clock = make_guard(linger_enabled=False)
        clock.t = feed(guard, 61)
        self.assertEqual(guard.finish_episode(), "disabled")
        self.assertEqual(state["linger_guard"], "disabled")

    def test_echo_announce_once_when_configured(self):
        spoken = []
        guard, _, clock = make_guard(
            speaker=lambda e, m: spoken.append((e, m)),
            linger_alert_notify_entity="notify.bedroom_echo_announce")
        clock.t = feed(guard, 61)
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertEqual(len(spoken), 1)
        self.assertEqual(spoken[0][0], "notify.bedroom_echo_announce")
        self.assertIn("61 seconds", spoken[0][1])

    def test_echo_announce_default_off(self):
        spoken = []
        guard, _, clock = make_guard(
            speaker=lambda e, m: spoken.append((e, m)))
        clock.t = feed(guard, 61)
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertEqual(spoken, [])

    def test_echo_failure_isolated_from_telegram(self):
        sender = FakeSender()

        def boom(entity, message):
            raise RuntimeError("echo boom")

        guard, _, clock = make_guard(
            sender=sender, speaker=boom,
            linger_alert_notify_entity="notify.bedroom_echo_announce")
        clock.t = feed(guard, 61)
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertEqual(len(sender.sent), 1)


class TestWatchExtension(unittest.TestCase):
    def test_episode_watch_seconds(self):
        cfg = Config()
        self.assertEqual(episode_watch_seconds(cfg, False, False), 8.0)
        self.assertEqual(episode_watch_seconds(cfg, True, False), 30.0)
        self.assertEqual(episode_watch_seconds(cfg, True, True), 75.0)
        self.assertEqual(episode_watch_seconds(cfg, False, True), 75.0)
        cfg = Config(linger_seconds=45.0)
        self.assertEqual(episode_watch_seconds(cfg, True, True), 60.0)

    def test_extend_only_while_person_present(self):
        clock = FakeClock(1000.0)
        guard, _, _ = make_guard(clock=clock)
        self.assertTrue(guard.should_extend_watch(4.0))    # wave window
        self.assertFalse(guard.should_extend_watch(10.0))  # nobody seen
        guard.observe(None, JPEG, sample(1000.0), None, 1000.0)
        clock.t = 1005.0
        self.assertTrue(guard.should_extend_watch(13.0))
        clock.t = 1009.0  # gone >8s: end early
        self.assertFalse(guard.should_extend_watch(17.0))


class TestConfig(unittest.TestCase):
    def test_defaults_zero_new_required_env(self):
        cfg = Config()
        self.assertTrue(cfg.linger_enabled)
        self.assertEqual(cfg.linger_seconds, 60.0)
        self.assertEqual(cfg.linger_cooldown_seconds, 600.0)
        self.assertEqual(cfg.linger_alert_notify_entity, "")
        self.assertFalse(any("linger" in p for p in cfg.problems()))

    def test_env_overrides(self):
        cfg = load_config(None, env={
            "WAVE_GREET_LINGER_ENABLED": "true",
            "WAVE_GREET_LINGER_SECONDS": "45",
            "WAVE_GREET_LINGER_COOLDOWN_SECONDS": "300",
            "WAVE_GREET_LINGER_ALERT_NOTIFY_ENTITY":
                "notify.bedroom_echo_announce",
        })
        self.assertEqual(cfg.linger_seconds, 45.0)
        self.assertEqual(cfg.linger_cooldown_seconds, 300.0)
        self.assertEqual(cfg.linger_alert_notify_entity,
                         "notify.bedroom_echo_announce")

    def test_bad_linger_config_problems(self):
        cfg = Config(linger_seconds=0)
        self.assertTrue(any("linger_seconds" in p for p in cfg.problems()))
        cfg = Config(linger_cooldown_seconds=-1)
        self.assertTrue(any("linger_cooldown" in p
                            for p in cfg.problems()))
        cfg = Config(linger_alert_notify_entity="media_player.echo")
        self.assertTrue(any("linger_alert" in p for p in cfg.problems()))

    def test_half_telegram_problem_even_if_tamper_off(self):
        cfg = Config(tamper_enabled=False, telegram_bot_token="tok")
        self.assertTrue(any("telegram" in p for p in cfg.problems()))


if __name__ == "__main__":
    unittest.main()
