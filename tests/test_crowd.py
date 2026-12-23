import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import types
import unittest
from datetime import datetime

from watcher.crowd import (CrowdGuard, HaarFaceCounter, annotate_crowd_jpeg,
                           box_iou, merge_boxes)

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


class FakeShow:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []
    def show_now(self, reason="motion", bypass_cooldown=False):
        self.calls.append((reason, bypass_cooldown))
        if self.fail:
            raise RuntimeError("show boom")
        return True


def boxes_for(count):
    # Distinct non-overlapping normalised boxes; frame token = count.
    return [(0.05 + 0.2 * i, 0.1, 0.12, 0.12) for i in range(count)]


class FakeCounter:
    """counter(frame) where the test frame token is the face count."""
    def __init__(self):
        self.calls = 0
    def __call__(self, frame):
        self.calls += 1
        return boxes_for(int(frame))


def make_guard(sender=None, clock=None, speaker=None, camera_show=None,
               counter=None, runner=None, **cfg_kw):
    # SimpleNamespace on purpose: crowd config fields are integrated
    # by the coordinator; these tests must not depend on Config.
    cfg = types.SimpleNamespace(
        dry_run=False, watch_window_seconds=8.0,
        telegram_bot_token="", telegram_chat_id="",
        crowd_enabled=True, crowd_min_people=3, crowd_seconds=10.0,
        crowd_cooldown_seconds=600, crowd_show_camera=True,
        crowd_alert_notify_entity="")
    for k, v in cfg_kw.items():
        setattr(cfg, k, v)
    state = {}
    clock = clock or FakeClock()
    guard = CrowdGuard(cfg, state, sender=sender or FakeSender(),
                       clock=clock,
                       wall_clock=lambda: datetime(2026, 12, 23, 21, 14),
                       speaker=speaker, camera_show=camera_show,
                       counter=counter if counter is not None
                       else FakeCounter(),
                       runner=runner)
    guard.begin_episode()
    return guard, state, clock


def feed_counts(guard, counts, start=0.0, fps=2, jpeg=JPEG):
    """One observation per count; frame token carries the count."""
    t = start
    for i, count in enumerate(counts):
        t = start + i / fps
        guard.observe(count, jpeg, None, None, t)
    return t


def feed(guard, count, seconds, start=0.0, fps=2, jpeg=JPEG):
    return feed_counts(guard, [count] * (int(seconds * fps) + 1),
                       start=start, fps=fps, jpeg=jpeg)


class TestThreshold(unittest.TestCase):
    def test_two_people_30s_silent(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 2, 30)
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_three_people_9s_silent(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 3, 9)
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_three_people_11s_alerts_caption_and_show(self):
        sender, show = FakeSender(), FakeShow()
        guard, state, clock = make_guard(sender=sender, camera_show=show)
        clock.t = feed(guard, 3, 11)
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertEqual(len(sender.sent), 1)
        jpeg, caption = sender.sent[0]
        self.assertEqual(jpeg, JPEG)  # annotate fallback: raw bytes
        self.assertIn("Crowd at the gate", caption)
        self.assertIn("3 faces counted for 11s", caption)
        self.assertIn("23 Dec, 09:14 PM", caption)
        self.assertIn("may undercount turned heads", caption)
        self.assertEqual(show.calls, [("crowd", False)])
        self.assertIsNotNone(state["last_crowd_alert"])
        self.assertEqual(state["crowd_guard"], "armed")

    def test_exactly_10s_alerts(self):
        guard, _, clock = make_guard()
        clock.t = feed(guard, 3, 10)
        self.assertEqual(guard.finish_episode(), "alerted")

    def test_brief_crowd_then_disperses_silent(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        feed(guard, 4, 5)
        clock.t = feed(guard, 1, 15, start=5.5)
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_sustained_then_disperses_still_alerts(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        feed(guard, 3, 11)
        clock.t = feed(guard, 1, 10, start=11.5)
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertEqual(len(sender.sent), 1)

    def test_gap_over_2p5s_splits_segments(self):
        # 6s crowd + dispersed + 6s crowd: no stitching to 10s+.
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        feed(guard, 3, 6)
        feed(guard, 1, 4, start=6.5)
        clock.t = feed(guard, 3, 6, start=11.0)
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_best_evidence_max_count_tie_latest(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        counts = [3] * 23
        counts[10] = 4
        counts[20] = 4
        for i, count in enumerate(counts):
            guard.observe(count, b"jpeg-%d" % i, None, None, i / 2)
        clock.t = 11.0
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertEqual(sender.sent[0][0], b"jpeg-20")
        self.assertIn("4 faces counted", sender.sent[0][1])


class TestFlickerFraction(unittest.TestCase):
    def test_mostly_qualifying_flicker_alerts(self):
        # 3,3,3,2 repeating = 75% qualifying over 12s.
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed_counts(guard, [3, 3, 3, 2] * 6 + [3])
        self.assertEqual(guard.finish_episode(), "alerted")

    def test_half_qualifying_flicker_silent(self):
        # 3,2 alternating = 50% qualifying; span is long, fraction
        # rule keeps it silent.
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed_counts(guard, [3, 2] * 15 + [3])
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])


class TestHandshakeGuests(unittest.TestCase):
    def test_wave_same_episode_guests_no_telegram(self):
        sender, show, spoken = FakeSender(), FakeShow(), []
        guard, _, clock = make_guard(
            sender=sender, camera_show=show,
            speaker=lambda e, m: spoken.append((e, m)),
            crowd_alert_notify_entity="notify.bedroom_echo_announce")
        clock.t = feed(guard, 5, 12)
        self.assertEqual(guard.finish_episode(wave_detected=True),
                         "guest-handshake")
        self.assertEqual(sender.sent, [])
        self.assertEqual(show.calls, [])
        self.assertEqual(spoken, [("notify.bedroom_echo_announce",
                                   "Guests at the gate")])

    def test_handshake_within_3min_before_guests(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        guard.note_handshake(-120.0)
        clock.t = feed(guard, 3, 11)
        self.assertEqual(guard.finish_episode(), "guest-handshake")
        self.assertEqual(sender.sent, [])

    def test_handshake_over_3min_ago_alerts(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        guard.note_handshake(-200.0)
        clock.t = feed(guard, 3, 11)
        self.assertEqual(guard.finish_episode(), "alerted")

    def test_guest_note_default_off(self):
        spoken = []
        guard, _, clock = make_guard(
            speaker=lambda e, m: spoken.append((e, m)))
        clock.t = feed(guard, 3, 11)
        self.assertEqual(guard.finish_episode(wave_detected=True),
                         "guest-handshake")
        self.assertEqual(spoken, [])


class TestCooldownAndDeliveryModes(unittest.TestCase):
    def test_cooldown_blocks_second_alert(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 3, 11, start=1000.0)
        self.assertEqual(guard.finish_episode(), "alerted")
        guard.begin_episode()
        clock.t = feed(guard, 3, 11, start=1200.0)
        self.assertEqual(guard.finish_episode(), "cooldown")
        self.assertEqual(len(sender.sent), 1)
        guard.begin_episode()
        clock.t = feed(guard, 3, 11, start=1700.0)  # >10 min later
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertEqual(len(sender.sent), 2)

    def test_no_telegram_log_only_but_show_runs(self):
        sender, show = FakeSender(configured=False), FakeShow()
        guard, state, clock = make_guard(sender=sender, camera_show=show)
        clock.t = feed(guard, 3, 11)
        self.assertEqual(guard.finish_episode(), "would-alert")
        self.assertEqual(sender.sent, [])
        self.assertEqual(show.calls, [("crowd", False)])
        self.assertIsNotNone(state["last_crowd_would_alert"])
        self.assertEqual(state["crowd_guard"], "log-only")

    def test_dry_run_log_only(self):
        sender, show, spoken = FakeSender(), FakeShow(), []
        guard, state, clock = make_guard(
            sender=sender, camera_show=show, dry_run=True,
            speaker=lambda e, m: spoken.append((e, m)),
            crowd_alert_notify_entity="notify.bedroom_echo_announce")
        clock.t = feed(guard, 3, 11)
        self.assertEqual(guard.finish_episode(), "would-alert")
        self.assertEqual(sender.sent, [])
        self.assertEqual(spoken, [])  # announce leg dry-runs itself
        # CameraShow handles dry-run internally (wave path pattern).
        self.assertEqual(show.calls, [("crowd", False)])
        self.assertIsNotNone(state["last_crowd_would_alert"])

    def test_no_evidence_frame_log_only(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 3, 11, jpeg=None)
        self.assertEqual(guard.finish_episode(), "would-alert")
        self.assertEqual(sender.sent, [])

    def test_show_disabled_by_config(self):
        sender, show = FakeSender(), FakeShow()
        guard, _, clock = make_guard(sender=sender, camera_show=show,
                                     crowd_show_camera=False)
        clock.t = feed(guard, 3, 11)
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertEqual(show.calls, [])
        self.assertEqual(len(sender.sent), 1)

    def test_show_failure_isolated(self):
        sender, show = FakeSender(), FakeShow(fail=True)
        guard, _, clock = make_guard(sender=sender, camera_show=show)
        clock.t = feed(guard, 3, 11)
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertEqual(len(sender.sent), 1)

    def test_no_camera_show_wired_still_alerts(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender, camera_show=None)
        clock.t = feed(guard, 3, 11)
        self.assertEqual(guard.finish_episode(), "alerted")

    def test_echo_announce_when_configured(self):
        spoken = []
        guard, _, clock = make_guard(
            speaker=lambda e, m: spoken.append((e, m)),
            crowd_alert_notify_entity="notify.bedroom_echo_announce")
        clock.t = feed(guard, 4, 11)
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertEqual(spoken, [("notify.bedroom_echo_announce",
                                   "Crowd at the gate: 4 people "
                                   "for 11 seconds.")])

    def test_echo_failure_isolated(self):
        sender = FakeSender()

        def boom(entity, message):
            raise RuntimeError("echo boom")

        guard, _, clock = make_guard(
            sender=sender, speaker=boom,
            crowd_alert_notify_entity="notify.bedroom_echo_announce")
        clock.t = feed(guard, 3, 11)
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertEqual(len(sender.sent), 1)

    def test_telegram_failure_isolated(self):
        sender = FakeSender(fail=True)
        guard, state, clock = make_guard(sender=sender)
        clock.t = feed(guard, 3, 11)
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertIsNone(state["last_crowd_alert"])

    def test_runner_daemon_pattern(self):
        sender, queued = FakeSender(), []
        guard, _, clock = make_guard(sender=sender,
                                     runner=queued.append)
        clock.t = feed(guard, 3, 11)
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertEqual(sender.sent, [])  # not run yet
        queued[0]()
        self.assertEqual(len(sender.sent), 1)

    def test_disabled_guard(self):
        guard, state, clock = make_guard(crowd_enabled=False)
        clock.t = feed(guard, 5, 20)
        self.assertEqual(guard.finish_episode(), "disabled")
        self.assertEqual(state["crowd_guard"], "disabled")


class TestCounterUnavailable(unittest.TestCase):
    def test_counter_none_never_alerts(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender,
                                     counter=lambda frame: None)
        clock.t = feed(guard, 3, 30)
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_counter_raising_never_alerts_or_raises(self):
        def boom(frame):
            raise RuntimeError("counter boom")
        guard, _, clock = make_guard(counter=boom)
        clock.t = feed(guard, 3, 30)
        self.assertEqual(guard.finish_episode(), "below-threshold")

    def test_haar_counter_missing_cascade_unavailable(self):
        fake_cv2 = types.SimpleNamespace(
            data=types.SimpleNamespace(haarcascades="/nonexistent/"))
        counter = HaarFaceCounter(cv2_module=fake_cv2)
        self.assertFalse(counter.available)
        self.assertIsNone(counter(object()))


class TestCountingMechanics(unittest.TestCase):
    def test_cadence_cap_2fps(self):
        counter = FakeCounter()
        guard, _, _ = make_guard(counter=counter)
        feed(guard, 3, 2, fps=10)  # 21 frames over 2s
        self.assertLessEqual(counter.calls, 5)

    def test_merge_boxes_dedupes_frontal_profile(self):
        frontal = (0.10, 0.10, 0.20, 0.20)
        profile = (0.12, 0.11, 0.19, 0.19)   # same face, IoU > 0.3
        other = (0.60, 0.10, 0.20, 0.20)
        self.assertGreater(box_iou(frontal, profile), 0.3)
        merged = merge_boxes([frontal, profile, other])
        self.assertEqual(len(merged), 2)
        self.assertIn(frontal, merged)  # largest wins
        self.assertIn(other, merged)

    def test_merge_boxes_keeps_distinct_faces(self):
        boxes = boxes_for(4)
        self.assertEqual(len(merge_boxes(boxes)), 4)
        self.assertEqual(merge_boxes([]), [])

    def test_annotate_fallback_returns_original_bytes(self):
        self.assertEqual(
            annotate_crowd_jpeg(JPEG, boxes_for(3), 3), JPEG)

        class BoomCV2:
            def imdecode(self, *a):
                raise RuntimeError("decode boom")
        self.assertEqual(
            annotate_crowd_jpeg(JPEG, boxes_for(3), 3,
                                cv2_module=BoomCV2()), JPEG)

    def test_should_extend_watch(self):
        clock = FakeClock(1000.0)
        guard, _, _ = make_guard(clock=clock)
        self.assertTrue(guard.should_extend_watch(4.0))    # wave window
        self.assertFalse(guard.should_extend_watch(10.0))  # no crowd yet
        feed(guard, 3, 2, start=1000.0)
        clock.t = 1007.0
        self.assertTrue(guard.should_extend_watch(15.0))
        self.assertTrue(guard.crowd_seen_recently)
        clock.t = 1011.0  # qualifying count >8s ago
        self.assertFalse(guard.should_extend_watch(19.0))
        self.assertFalse(guard.person_seen_recently)


if __name__ == "__main__":
    unittest.main()
