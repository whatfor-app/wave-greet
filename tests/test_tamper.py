import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import unittest
from datetime import datetime

from watcher.config import Config, load_config
from watcher.tamper import (PanAnchor, TamperGuard, TelegramSender,
                            median_shift, parse_zones, point_in_polygon)
from watcher.wave import Sample

ZONES_JSON = json.dumps([
    {"name": "shoe_rack",
     "polygon": [[0.0, 0.4], [0.4, 0.4], [0.4, 1.0], [0.0, 1.0]]},
    {"name": "dustbin",
     "polygon": [[0.6, 0.5], [0.9, 0.5], [0.9, 1.0], [0.6, 1.0]]},
])
JPEG = b"\xff\xd8fakejpeg\xff\xd9"


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t
    def __call__(self):
        return self.t


class FakeAnchor:
    """Anchored with configurable shift/confidence; no cv2."""
    def __init__(self, anchored=True, dx=0.0, dy=0.0,
                 confidence=0.9, matched_updates=10):
        self.anchored = anchored
        self.dx, self.dy = dx, dy
        self.confidence = confidence
        self.matched_updates = matched_updates
    def reset(self):
        pass
    def update(self, frame, t):
        return self.anchored


class FakeSender:
    def __init__(self, configured=True, fail=False):
        self.configured = configured
        self.fail = fail
        self.sent = []
    def send_photo(self, jpeg, caption):
        if self.fail:
            raise RuntimeError("telegram boom")
        self.sent.append((jpeg, caption))


def make_guard(sender=None, anchor=None, clock=None, **cfg_kw):
    cfg_kw.setdefault("dry_run", False)
    cfg = Config(tamper_zones=ZONES_JSON, **cfg_kw)
    state = {}
    clock = clock or FakeClock()
    guard = TamperGuard(cfg, state, sender=sender or FakeSender(),
                        clock=clock,
                        wall_clock=lambda: datetime(2026, 12, 23, 14, 14),
                        anchor=anchor or FakeAnchor())
    guard.begin_episode()
    return guard, state, clock


def sample(t, wrist=(0.2, 0.7), hip=(0.2, 0.6), shoulder=(0.2, 0.35)):
    return Sample(t=t, wrist_x=wrist[0], wrist_y=wrist[1],
                  shoulder_y=shoulder[1], shoulder_x=shoulder[0],
                  hip_x=hip[0], hip_y=hip[1])


def feed(guard, seconds, start=0.0, fps=6, **kw):
    n = int(seconds * fps)
    for i in range(n + 1):
        t = start + i / fps
        guard.observe(None, JPEG, sample(t, **kw), None, t)
    return start + seconds


class TestZones(unittest.TestCase):
    def test_defaults_when_blank(self):
        zones = parse_zones("")
        self.assertEqual([z.name for z in zones], ["shoe_rack", "dustbin"])

    def test_parse_custom(self):
        zones = parse_zones(ZONES_JSON)
        self.assertEqual(len(zones), 2)
        self.assertEqual(zones[0].polygon[0], (0.0, 0.4))

    def test_invalid_json(self):
        with self.assertRaises(ValueError):
            parse_zones("{nope")

    def test_validation_errors(self):
        for bad in ('[]', '[{"name":"x","polygon":[[0,0],[1,1]]}]',
                    '[{"name":"x","polygon":[[0,0],[2,0],[1,1]]}]',
                    '[{"polygon":[[0,0],[1,0],[1,1]]}]',
                    '[{"name":"x","polygon":[[0,0],[1,0],[1,1]]},'
                    '{"name":"x","polygon":[[0,0],[1,0],[1,1]]}]'):
            with self.assertRaises(ValueError, msg=bad):
                parse_zones(bad)

    def test_point_in_polygon(self):
        poly = [(0.0, 0.4), (0.4, 0.4), (0.4, 1.0), (0.0, 1.0)]
        self.assertTrue(point_in_polygon(0.2, 0.7, poly))
        self.assertFalse(point_in_polygon(0.5, 0.7, poly))
        self.assertFalse(point_in_polygon(0.2, 0.2, poly))

    def test_median_shift_ignores_person_outliers(self):
        pairs = [((0.1 + i * 0.05, 0.2), (0.05 + i * 0.05, 0.22))
                 for i in range(10)]
        pairs += [((0.5, 0.5), (0.9, 0.9))] * 2  # person features
        dx, dy, inliers = median_shift(pairs)
        self.assertAlmostEqual(dx, -0.05, places=6)
        self.assertAlmostEqual(dy, 0.02, places=6)
        self.assertGreater(inliers, 0.8)

    def test_median_shift_too_few(self):
        self.assertIsNone(median_shift([((0, 0), (1, 1))] * 3))


class TestScoring(unittest.TestCase):
    def test_reach_in_alerts(self):
        sender = FakeSender()
        guard, state, _ = make_guard(sender=sender)
        feed(guard, 2.0)  # wrist in shoe_rack, low, adjacent
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertEqual(len(sender.sent), 1)
        caption = sender.sent[0][1]
        self.assertIn("shoe rack interaction", caption)
        self.assertIn("No family handshake seen", caption)
        self.assertIn("Score ", caption)
        self.assertIn("Anchor confidence", caption)
        self.assertIn("23 Dec, 02:14 PM", caption)
        self.assertIsNotNone(state["last_tamper_alert"])

    def test_walk_past_no_alert(self):
        # Wrist swinging at hip height outside zones, body moving.
        sender = FakeSender()
        guard, _, _ = make_guard(sender=sender)
        for i in range(37):
            t = i / 6
            x = 0.45 + i * 0.002
            guard.observe(None, JPEG,
                          sample(t, wrist=(x, 0.65), hip=(x, 0.6),
                                 shoulder=(x, 0.35)), None, t)
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_brief_touch_below_threshold(self):
        # One short entry (<0.8s, single entry) + no bend/linger:
        # wrist in zone but high (not low hand), body not adjacent.
        sender = FakeSender()
        guard, _, _ = make_guard(sender=sender)
        feed(guard, 0.5, wrist=(0.2, 0.45), hip=(0.55, 0.6),
             shoulder=(0.55, 0.35))
        self.assertEqual(guard.finish_episode(), "below-threshold")

    def test_two_brief_entries_never_alert(self):
        # Live false alerts 2026-12-23: reach-in x2 totalling 0.4s
        # alerted. Entries award nothing now; body adjacent, low
        # hand briefly, still far below threshold.
        sender = FakeSender()
        guard, _, _ = make_guard(sender=sender)
        feed(guard, 0.2, start=0.0)                       # in zone
        feed(guard, 0.2, start=0.4, wrist=(0.55, 0.7),
             hip=(0.55, 0.6), shoulder=(0.55, 0.35))      # out
        feed(guard, 0.2, start=0.8)                       # in again
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_false_alert_1552_shape_rejected(self):
        # 15:52 shoe_rack: bend/low-reach 1.6s + reach x2 (0.4s).
        # Bend now needs 2.0s, brief reach awards nothing.
        sender = FakeSender()
        guard, _, _ = make_guard(sender=sender)
        # Adjacent low hand just outside zone edge; total bend
        # incl. the dips = 1.6s, as in the live caption.
        feed(guard, 1.2, start=0.0, wrist=(0.45, 0.75), hip=(0.42, 0.6),
             shoulder=(0.42, 0.35))
        # Two brief wrist dips into the zone (0.4s total).
        feed(guard, 0.2, start=1.2)
        feed(guard, 0.2, start=1.4, wrist=(0.55, 0.7), hip=(0.55, 0.6),
             shoulder=(0.55, 0.35))
        feed(guard, 0.2, start=1.6)
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_false_alert_1816_dustbin_shape_rejected(self):
        # 18:16 dustbin: reach-in x2 (0.4s) only.
        sender = FakeSender()
        guard, _, _ = make_guard(sender=sender)
        kw = dict(wrist=(0.75, 0.75), hip=(0.75, 0.6),
                  shoulder=(0.75, 0.35))
        feed(guard, 0.2, start=0.0, **kw)
        feed(guard, 0.2, start=0.4, wrist=(0.5, 0.75), hip=(0.5, 0.6),
             shoulder=(0.5, 0.35))
        feed(guard, 0.2, start=0.8, **kw)
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_person_far_from_zone_no_alert(self):
        # Wrist in zone for 3s but body far away (misplaced zone /
        # pose mixing people, as in the false-alert photos).
        sender = FakeSender()
        guard, _, _ = make_guard(sender=sender)
        feed(guard, 3.0, wrist=(0.2, 0.7), hip=(0.8, 0.6),
             shoulder=(0.8, 0.35))
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])
        zs = guard._zone_states[0]
        self.assertEqual(zs.reach_seconds, 0.0)
        self.assertGreater(zs.rejected_reach_seconds, 2.0)

    def test_sustained_reach_alone_alerts(self):
        # Deliberate rack use: wrist in zone >=2s, body adjacent,
        # hand high so no bend points — sustained reach alerts.
        sender = FakeSender()
        guard, _, _ = make_guard(sender=sender)
        feed(guard, 2.5, wrist=(0.2, 0.45), hip=(0.2, 0.6),
             shoulder=(0.2, 0.35))
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertIn("sustained reach-in", sender.sent[0][1])
        self.assertIn("Score 4/4", sender.sent[0][1])
        self.assertIn("Anchor confidence 90%", sender.sent[0][1])

    def test_partial_reach_plus_bend_alerts(self):
        # Real rack touch shape (15:27 was reach 0.8s): partial
        # reach + sustained bend = threshold.
        sender = FakeSender()
        guard, _, _ = make_guard(sender=sender)
        feed(guard, 1.0, start=0.0)  # wrist in zone, low, adjacent
        feed(guard, 1.5, start=1.2, wrist=(0.45, 0.75),
             hip=(0.42, 0.6), shoulder=(0.42, 0.35))  # bend continues
        self.assertEqual(guard.finish_episode(), "alerted")

    def test_low_anchor_confidence_downgrades_to_log_only(self):
        # Moderate confidence scores, but alert needs >=0.60 on the
        # evidence frame: downgrade to would-alert, nothing sent.
        sender = FakeSender()
        guard, state, _ = make_guard(
            sender=sender, anchor=FakeAnchor(confidence=0.5))
        feed(guard, 2.5)
        self.assertEqual(guard.finish_episode(), "would-alert")
        self.assertEqual(sender.sent, [])
        self.assertIsNotNone(state["last_tamper_would_alert"])

    def test_no_adjacent_evidence_frame_downgrades(self):
        sender = FakeSender()
        guard, _, _ = make_guard(sender=sender)
        feed(guard, 2.5)
        guard._zone_states[0].best_adjacent = False
        guard._zone_states[0].best_jpeg = None
        self.assertEqual(guard.finish_episode(), "would-alert")
        self.assertEqual(sender.sent, [])

    def test_default_zones_bottom_left(self):
        # Recalibrated from alert photos: rack bottom-left, dustbin
        # centre-left bottom; neither covers right-of-centre floor.
        zones = {z.name: z for z in parse_zones("")}
        rack = zones["shoe_rack"].bbox()
        dust = zones["dustbin"].bbox()
        self.assertLess(rack[2], 0.35)          # rack left side
        self.assertGreater(rack[1], 0.55)       # rack bottom
        self.assertLess(dust[0], 0.45)          # bin centre-left
        self.assertLess(dust[2], 0.50)
        self.assertGreater(dust[1], 0.60)

    def test_bend_plus_linger_alerts_without_reach(self):
        # Wrist just outside zone edge, low hand, stationary adjacent.
        sender = FakeSender()
        guard, _, _ = make_guard(sender=sender)
        feed(guard, 9.0, wrist=(0.45, 0.75), hip=(0.42, 0.6),
             shoulder=(0.42, 0.35))
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertIn("bend", sender.sent[0][1])
        self.assertIn("linger", sender.sent[0][1])

    def test_linger_alone_below_threshold(self):
        # Stationary adjacent but hands up (no bend, no reach).
        guard, _, _ = make_guard()
        feed(guard, 9.0, wrist=(0.45, 0.3), hip=(0.42, 0.6),
             shoulder=(0.42, 0.35))
        self.assertEqual(guard.finish_episode(), "below-threshold")

    def test_unanchored_never_alerts(self):
        # Same reach+bend+linger, but geometry unanchored throughout:
        # reach doesn't accrue, pose-relative capped below threshold.
        sender = FakeSender()
        guard, _, _ = make_guard(sender=sender,
                                 anchor=FakeAnchor(anchored=False))
        feed(guard, 9.0)
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_shifted_zone_follows_pan(self):
        # Camera panned: zone shifted +0.3 x. Wrist at 0.5 is inside
        # the shifted shoe_rack (0.3..0.7) though outside park zone.
        sender = FakeSender()
        guard, _, _ = make_guard(sender=sender,
                                 anchor=FakeAnchor(dx=0.3))
        feed(guard, 2.0, wrist=(0.5, 0.7), hip=(0.5, 0.6),
             shoulder=(0.5, 0.35))
        self.assertEqual(guard.finish_episode(), "alerted")

    def test_no_person_no_score(self):
        guard, _, _ = make_guard()
        for i in range(60):
            guard.observe(None, JPEG, None, None, i / 6)
        self.assertEqual(guard.finish_episode(), "below-threshold")


class TestExemptionCooldown(unittest.TestCase):
    def test_wave_same_episode_exempts(self):
        sender = FakeSender()
        clock = FakeClock(1000.0)
        guard, _, _ = make_guard(sender=sender, clock=clock)
        feed(guard, 2.0, start=1000.0)
        clock.t = 1002.0
        self.assertEqual(guard.finish_episode(wave_detected=True),
                         "exempt-handshake")
        self.assertEqual(sender.sent, [])

    def test_handshake_within_3min_before_exempts(self):
        sender = FakeSender()
        clock = FakeClock(1000.0)
        guard, _, _ = make_guard(sender=sender, clock=clock)
        guard.note_handshake(1000.0)
        clock.t = 1100.0
        feed(guard, 2.0, start=1100.0)
        clock.t = 1102.0
        self.assertEqual(guard.finish_episode(), "exempt-handshake")

    def test_handshake_over_3min_ago_alerts(self):
        sender = FakeSender()
        clock = FakeClock(1000.0)
        guard, _, _ = make_guard(sender=sender, clock=clock)
        guard.note_handshake(800.0)  # >3 min before interaction
        feed(guard, 2.0, start=1000.0)
        clock.t = 1002.0
        self.assertEqual(guard.finish_episode(), "alerted")

    def test_cooldown_blocks_second_alert(self):
        sender = FakeSender()
        clock = FakeClock(1000.0)
        guard, _, _ = make_guard(sender=sender, clock=clock)
        feed(guard, 2.0, start=1000.0)
        clock.t = 1002.0
        self.assertEqual(guard.finish_episode(), "alerted")
        guard.begin_episode()
        feed(guard, 2.0, start=1100.0)
        clock.t = 1102.0
        self.assertEqual(guard.finish_episode(), "cooldown")
        self.assertEqual(len(sender.sent), 1)
        # After 10 min it alerts again.
        guard.begin_episode()
        feed(guard, 2.0, start=1700.0)
        clock.t = 1702.0
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertEqual(len(sender.sent), 2)


class TestDeliveryModes(unittest.TestCase):
    def test_no_telegram_env_log_only(self):
        sender = FakeSender(configured=False)
        guard, state, _ = make_guard(sender=sender)
        feed(guard, 2.0)
        self.assertEqual(guard.finish_episode(), "would-alert")
        self.assertEqual(sender.sent, [])
        self.assertIsNotNone(state["last_tamper_would_alert"])

    def test_dry_run_log_only(self):
        sender = FakeSender()
        guard, _, _ = make_guard(sender=sender, dry_run=True)
        feed(guard, 2.0)
        self.assertEqual(guard.finish_episode(), "would-alert")
        self.assertEqual(sender.sent, [])

    def test_telegram_failure_isolated(self):
        sender = FakeSender(fail=True)
        guard, state, _ = make_guard(sender=sender)
        feed(guard, 2.0)
        # Send runs via runner; failure logged, finish doesn't raise.
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertIsNone(state["last_tamper_alert"])

    def test_disabled_guard(self):
        guard, _, _ = make_guard(tamper_enabled=False)
        feed(guard, 2.0)
        self.assertEqual(guard.finish_episode(), "disabled")

    def test_bad_zones_disable_guard(self):
        cfg = Config(dry_run=False, tamper_zones="{bad")
        guard = TamperGuard(cfg, {}, sender=FakeSender(),
                            anchor=FakeAnchor())
        self.assertFalse(guard.enabled)
        self.assertEqual(guard.finish_episode(), "disabled")

    def test_extend_watch_only_while_person_present(self):
        clock = FakeClock(1000.0)
        guard, _, _ = make_guard(clock=clock)
        self.assertTrue(guard.should_extend_watch(4.0))   # wave window
        self.assertFalse(guard.should_extend_watch(10.0))  # nobody seen
        guard.observe(None, JPEG, sample(1000.0), None, 1000.0)
        clock.t = 1002.0
        self.assertTrue(guard.should_extend_watch(10.0))
        clock.t = 1010.0  # person gone >4s
        self.assertFalse(guard.should_extend_watch(18.0))


class TestTelegramSender(unittest.TestCase):
    def test_payload_mocked_no_token_in_caption_or_body_fields(self):
        captured = {}

        class Resp:
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def read(self):
                return b'{"ok": true}'

        def opener(req, timeout=None):
            captured["url"] = req.full_url
            captured["body"] = req.data
            captured["ctype"] = req.headers.get("Content-type")
            return Resp()

        sender = TelegramSender("TESTTOKEN", "12345", opener=opener)
        self.assertTrue(sender.configured)
        sender.send_photo(JPEG, "hello caption")
        self.assertIn("/botTESTTOKEN/sendPhoto", captured["url"])
        self.assertIn(b"12345", captured["body"])
        self.assertIn(b"hello caption", captured["body"])
        self.assertIn(JPEG, captured["body"])
        self.assertNotIn(b"TESTTOKEN", captured["body"])
        self.assertIn("multipart/form-data", captured["ctype"])

    def test_unconfigured(self):
        self.assertFalse(TelegramSender("", "").configured)
        self.assertFalse(TelegramSender("x", "").configured)
        with self.assertRaises(RuntimeError):
            TelegramSender("", "").send_photo(JPEG, "x")

    def test_http_error_no_token_leak(self):
        import urllib.error

        def opener(req, timeout=None):
            raise urllib.error.HTTPError(
                req.full_url, 401, "Unauthorized", {},
                __import__("io").BytesIO(b'{"ok":false}'))

        sender = TelegramSender("SECRETTOKEN", "1", opener=opener)
        with self.assertRaises(RuntimeError) as ctx:
            sender.send_photo(JPEG, "x")
        self.assertNotIn("SECRETTOKEN", str(ctx.exception))


class TestConfig(unittest.TestCase):
    def test_env_overrides(self):
        cfg = load_config(None, env={
            "WAVE_GREET_TELEGRAM_BOT_TOKEN": "tok",
            "WAVE_GREET_TELEGRAM_CHAT_ID": "42",
            "WAVE_GREET_TAMPER_ZONES": ZONES_JSON,
            "WAVE_GREET_TAMPER_ENABLED": "true",
            "WAVE_GREET_TAMPER_WATCH_SECONDS": "45",
        })
        self.assertEqual(cfg.telegram_chat_id, "42")
        self.assertEqual(cfg.tamper_watch_seconds, 45.0)
        self.assertEqual(cfg.tamper_zones, ZONES_JSON)

    def test_half_telegram_config_problem(self):
        cfg = Config(telegram_bot_token="tok")
        self.assertTrue(any("telegram" in p for p in cfg.problems()))
        cfg = Config()  # both blank = log-only, not a problem
        self.assertFalse(any("telegram" in p for p in cfg.problems()))

    def test_bad_zones_config_problem(self):
        cfg = Config(tamper_zones="{bad")
        self.assertTrue(any("tamper_zones" in p for p in cfg.problems()))

    def test_bad_watch_seconds_problem(self):
        cfg = Config(tamper_watch_seconds=0)
        self.assertTrue(any("tamper_watch" in p for p in cfg.problems()))


class TestPanAnchor(unittest.TestCase):
    def test_no_frame_unanchored(self):
        anchor = PanAnchor()
        self.assertFalse(anchor.update(None, 0.0))

    def test_synthetic_pan_shift(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("cv2 not installed")
        rng = np.random.default_rng(7)
        frame = (rng.random((360, 640, 3)) * 255).astype("uint8")
        # Shift background left by 32px (camera panned right).
        shifted = np.roll(frame, -32, axis=1)
        anchor = PanAnchor()
        self.assertTrue(anchor.update(frame, 0.0))
        self.assertTrue(anchor.update(shifted, 1.0))
        self.assertAlmostEqual(anchor.dx, -32 / 640, delta=0.02)


if __name__ == "__main__":
    unittest.main()
