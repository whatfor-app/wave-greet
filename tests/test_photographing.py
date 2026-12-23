import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import math
import types
import unittest
from datetime import datetime
from unittest import mock

import watcher.photographing as photographing
from watcher.photographing import PhotographingGuard, photographing_candidate
from watcher.wave import Sample

JPEG = b"\xff\xd8fakejpeg\xff\xd9"

# Default geometry: nose_y=0.30, shoulders y=0.40 x=0.40/0.60,
# body_x=0.50, shoulder_width=0.20. Two-hand hold wrists at
# (0.47,0.38)/(0.53,0.38), elbows at 0.48: up, close, bent.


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


def make_guard(sender=None, clock=None, **cfg_kw):
    # Config lacks photographing fields until the coordinator adds
    # them, so tests drive the guard with a namespace cfg.
    cfg_kw.setdefault("dry_run", False)
    cfg = types.SimpleNamespace(**cfg_kw)
    state = {}
    clock = clock or FakeClock()
    guard = PhotographingGuard(
        cfg, state, sender=sender or FakeSender(), clock=clock,
        wall_clock=lambda: datetime(2026, 12, 23, 21, 14))
    guard.begin_episode()
    return guard, state, clock


def pair(t, left_wrist=(0.47, 0.38), right_wrist=(0.53, 0.38),
         left_elbow=0.48, right_elbow=0.48, nose_y=0.30,
         body_x=0.50, shoulder_width=0.20, shoulder_y=0.40):
    common = dict(t=t, shoulder_y=shoulder_y, hip_y=0.62,
                  nose_x=body_x, nose_y=nose_y,
                  body_x=body_x, body_y=0.45,
                  shoulder_width=shoulder_width)
    left = Sample(wrist_x=left_wrist[0], wrist_y=left_wrist[1],
                  elbow_y=left_elbow, shoulder_x=0.40, hip_x=0.44,
                  **common)
    right = Sample(wrist_x=right_wrist[0], wrist_y=right_wrist[1],
                   elbow_y=right_elbow, shoulder_x=0.60, hip_x=0.56,
                   **common)
    return left, right


def feed(guard, seconds, start=0.0, fps=2, pair_fn=None, jpeg=JPEG):
    """Candidate-shaped frames (default two-hand hold). jpeg may be
    a callable(t) for evidence-frame checks."""
    n = int(round(seconds * fps))
    for i in range(n + 1):
        t = start + i / fps
        left, right = pair_fn(t) if pair_fn else pair(t)
        guard.observe(None, jpeg(t) if callable(jpeg) else jpeg,
                      left, right, t)
    return start + seconds


def feed_absent(guard, seconds, start, fps=2):
    n = int(round(seconds * fps))
    for i in range(n + 1):
        t = start + i / fps
        guard.observe(None, JPEG, None, None, t)
    return start + seconds


class TestTwoHandHold(unittest.TestCase):
    def test_sustained_6s_alerts_with_honest_caption(self):
        sender = FakeSender()
        guard, state, clock = make_guard(sender=sender)
        clock.t = feed(guard, 6)
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertEqual(len(sender.sent), 1)
        jpeg, caption = sender.sent[0]
        self.assertEqual(jpeg, JPEG)
        self.assertIn("possible photographing/filming", caption)
        self.assertIn("phone not visible to pose model", caption)
        self.assertIn("selfie", caption)
        self.assertIn("6.0s", caption)
        self.assertIn("both hands up together", caption)
        self.assertIn("23 Dec, 09:14 PM", caption)
        self.assertIsNotNone(state["last_photographing_alert"])
        self.assertEqual(state["photographing_guard"], "armed")

    def test_exactly_5s_alerts(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 5)
        self.assertEqual(guard.finish_episode(), "alerted")

    def test_brief_holds_silent(self):
        for seconds in (3, 4):
            with self.subTest(seconds=seconds):
                sender = FakeSender()
                guard, _, clock = make_guard(sender=sender)
                clock.t = feed(guard, seconds)
                self.assertEqual(guard.finish_episode(),
                                 "below-threshold")
                self.assertEqual(sender.sent, [])

    def test_below_threshold_logs_best_candidate_duration(self):
        guard, _, clock = make_guard()
        clock.t = feed(guard, 4)
        with self.assertLogs("wave-greet.photographing",
                             level="INFO") as logs:
            self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertTrue(any("best_candidate=4.0s/5.0s" in line
                            for line in logs.output))

    def test_latest_candidate_frame_is_evidence(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 6, jpeg=lambda t: f"jpeg-{t:.1f}".encode())
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertEqual(sender.sent[0][0], b"jpeg-6.0")

    def test_raw_frame_encoded_when_no_jpeg(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        for i in range(13):
            t = i / 2
            left, right = pair(t)
            guard.observe(object(), None, left, right, t)
        clock.t = 6.0
        with mock.patch.object(photographing, "encode_frame_jpeg",
                               return_value=b"encoded") as encode:
            self.assertEqual(guard.finish_episode(), "alerted")
        encode.assert_called_once()
        self.assertEqual(sender.sent[0][0], b"encoded")

    def test_no_evidence_frame_is_log_only(self):
        sender = FakeSender()
        guard, state, clock = make_guard(sender=sender)
        clock.t = feed(guard, 6, jpeg=None)
        self.assertEqual(guard.finish_episode(), "would-alert")
        self.assertEqual(sender.sent, [])
        self.assertIsNotNone(state["last_photographing_would_alert"])


class TestDistinguishingShapes(unittest.TestCase):
    def test_wave_oscillation_silent(self):
        # One wrist at nose height swinging +-0.12 around centre:
        # candidate only near centre, stillness range sheds history.
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(
            guard, 8, fps=4,
            pair_fn=lambda t: pair(
                t, left_wrist=(0.38, 0.65), left_elbow=0.55,
                right_wrist=(0.50 + 0.12 * math.sin(2 * math.pi * t),
                             0.30),
                right_elbow=0.45))
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_overhead_wave_silent(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 6, pair_fn=lambda t: pair(
            t, left_wrist=(0.38, 0.65), left_elbow=0.55,
            right_wrist=(0.55, 0.10), right_elbow=0.30))
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_phone_call_at_ear_silent(self):
        # Right wrist at the ear (near shoulder_x=0.60, far from
        # body centre 0.50), left hand down.
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 6, pair_fn=lambda t: pair(
            t, left_wrist=(0.38, 0.65), left_elbow=0.55,
            right_wrist=(0.62, 0.30), right_elbow=0.45))
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_waist_phone_check_silent(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 6, pair_fn=lambda t: pair(
            t, left_wrist=(0.47, 0.58), right_wrist=(0.53, 0.58),
            left_elbow=0.62, right_elbow=0.62))
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_hands_far_apart_silent(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 6, pair_fn=lambda t: pair(
            t, left_wrist=(0.35, 0.38), right_wrist=(0.65, 0.38)))
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_straight_elbows_silent(self):
        # Both wrists up and close but forearms not raised
        # (wrist below elbow line): pointing, not holding up.
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 6, pair_fn=lambda t: pair(
            t, left_elbow=0.36, right_elbow=0.36))
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_side_on_narrow_shoulders_silent(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 6, pair_fn=lambda t: pair(
            t, shoulder_width=0.05))
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])


class TestOneHandHold(unittest.TestCase):
    # Decision under test: one-hand counts at the same 5s, but only
    # centred, nose..shoulder+0.05, other hand down, and elbow bent
    # by >= 0.05 with the elbow landmark known.
    def one_hand(self, t, **kw):
        kw.setdefault("left_wrist", (0.38, 0.65))
        kw.setdefault("left_elbow", 0.55)
        kw.setdefault("right_wrist", (0.52, 0.36))
        kw.setdefault("right_elbow", 0.45)
        return pair(t, **kw)

    def test_centred_one_hand_6s_alerts(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 6, pair_fn=self.one_hand)
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertIn("one hand up centred", sender.sent[0][1])

    def test_one_hand_weak_elbow_bend_silent(self):
        # Wrist only 0.03 above elbow: passes two-hand margin,
        # fails the stricter one-hand 0.05.
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 6, pair_fn=lambda t: self.one_hand(
            t, right_elbow=0.39))
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_one_hand_missing_elbow_silent(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 6, pair_fn=lambda t: self.one_hand(
            t, right_elbow=None))
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_one_hand_other_hand_up_silent(self):
        # Other wrist also up but hands far apart: neither shape.
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 6, pair_fn=lambda t: self.one_hand(
            t, left_wrist=(0.30, 0.38), left_elbow=0.48))
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_one_hand_unverifiable_centre_silent(self):
        for kw in ({"body_x": None}, {"shoulder_width": None}):
            with self.subTest(**kw):
                sender = FakeSender()
                guard, _, clock = make_guard(sender=sender)
                clock.t = feed(guard, 6, pair_fn=lambda t: self.one_hand(
                    t, **kw))
                self.assertEqual(guard.finish_episode(),
                                 "below-threshold")
                self.assertEqual(sender.sent, [])


class TestSegments(unittest.TestCase):
    def test_moving_panning_hold_silent(self):
        # Midpoint drifts 0.04/s: sliding stillness window never
        # holds 5s within a 0.06 range.
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 8, pair_fn=lambda t: pair(
            t, left_wrist=(0.35 + 0.04 * t, 0.38),
            right_wrist=(0.41 + 0.04 * t, 0.38),
            body_x=0.38 + 0.04 * t))
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_hold_that_settles_after_moving_alerts(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        feed(guard, 4, pair_fn=lambda t: pair(
            t, left_wrist=(0.35 + 0.04 * t, 0.38),
            right_wrist=(0.41 + 0.04 * t, 0.38),
            body_x=0.38 + 0.04 * t))
        clock.t = feed(guard, 6, start=4.5, pair_fn=lambda t: pair(
            t, left_wrist=(0.51, 0.38), right_wrist=(0.57, 0.38),
            body_x=0.54))
        self.assertEqual(guard.finish_episode(), "alerted")

    def test_completed_hold_survives_later_drift(self):
        # Still 6s, then drifts while still candidate-shaped: the
        # peak segment is snapshotted, not slid away.
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        feed(guard, 6)
        clock.t = feed(guard, 4, start=6.5, pair_fn=lambda t: pair(
            t, left_wrist=(0.47 + 0.04 * (t - 6), 0.38),
            right_wrist=(0.53 + 0.04 * (t - 6), 0.38),
            body_x=0.50 + 0.04 * (t - 6)))
        self.assertEqual(guard.finish_episode(), "alerted")

    def test_gap_over_1p5s_breaks_segment(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        feed(guard, 4)
        feed_absent(guard, 1.5, start=4.5)
        clock.t = feed(guard, 4, start=6.5)
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_short_pose_dropout_does_not_break(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        feed(guard, 3)
        feed_absent(guard, 0.5, start=3.5)
        clock.t = feed(guard, 3, start=4.5)
        self.assertEqual(guard.finish_episode(), "alerted")

    def test_intermittent_candidate_frames_silent(self):
        # Candidate shape on only half the frames for 8s: gaps are
        # under 1.5s and the midpoint is still, but a sustained
        # hold must be mostly candidate frames (>= 65%).
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        for i in range(17):
            t = i / 2
            if i % 2 == 0:
                left, right = pair(t)
                guard.observe(None, JPEG, left, right, t)
            else:
                guard.observe(None, JPEG, None, None, t)
        clock.t = 8.0
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_midpoint_jump_does_not_stitch_people(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        feed(guard, 4, pair_fn=lambda t: pair(
            t, left_wrist=(0.32, 0.38), right_wrist=(0.38, 0.38),
            body_x=0.35))
        clock.t = feed(guard, 4, start=4.5, pair_fn=lambda t: pair(
            t, left_wrist=(0.62, 0.38), right_wrist=(0.68, 0.38),
            body_x=0.65))
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])


class TestExemptionCooldownDelivery(unittest.TestCase):
    def test_wave_same_episode_exempts(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 6)
        self.assertEqual(guard.finish_episode(wave_detected=True),
                         "exempt-handshake")
        self.assertEqual(sender.sent, [])

    def test_handshake_within_3min_before_exempts(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        guard.note_handshake(-120.0)
        clock.t = feed(guard, 6)
        self.assertEqual(guard.finish_episode(), "exempt-handshake")
        self.assertEqual(sender.sent, [])

    def test_handshake_over_3min_ago_alerts(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        guard.note_handshake(-200.0)
        clock.t = feed(guard, 6)
        self.assertEqual(guard.finish_episode(), "alerted")

    def test_cooldown_blocks_second_alert(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 6, start=1000.0)
        self.assertEqual(guard.finish_episode(), "alerted")
        guard.begin_episode()
        clock.t = feed(guard, 6, start=1200.0)
        self.assertEqual(guard.finish_episode(), "cooldown")
        self.assertEqual(len(sender.sent), 1)
        guard.begin_episode()
        clock.t = feed(guard, 6, start=1700.0)  # >10 min after first
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertEqual(len(sender.sent), 2)

    def test_no_telegram_env_log_only(self):
        sender = FakeSender(configured=False)
        guard, state, clock = make_guard(sender=sender)
        clock.t = feed(guard, 6)
        self.assertEqual(guard.finish_episode(), "would-alert")
        self.assertEqual(sender.sent, [])
        self.assertIsNotNone(state["last_photographing_would_alert"])
        self.assertEqual(state["photographing_guard"], "log-only")

    def test_dry_run_log_only(self):
        sender = FakeSender()
        guard, state, clock = make_guard(sender=sender, dry_run=True)
        clock.t = feed(guard, 6)
        self.assertEqual(guard.finish_episode(), "would-alert")
        self.assertEqual(sender.sent, [])
        self.assertIsNotNone(state["last_photographing_would_alert"])

    def test_telegram_failure_isolated(self):
        sender = FakeSender(fail=True)
        guard, state, clock = make_guard(sender=sender)
        clock.t = feed(guard, 6)
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertIsNone(state["last_photographing_alert"])

    def test_disabled_guard(self):
        guard, state, clock = make_guard(photographing_enabled=False)
        clock.t = feed(guard, 6)
        self.assertEqual(guard.finish_episode(), "disabled")
        self.assertEqual(state["photographing_guard"], "disabled")
        self.assertFalse(guard.should_extend_watch(4.0))

    def test_cfg_defaults_and_overrides(self):
        guard, _, _ = make_guard()
        self.assertTrue(guard.enabled)
        self.assertEqual(guard.threshold, 5.0)
        self.assertEqual(guard.cooldown_seconds, 600.0)
        sender = FakeSender()
        guard, _, clock = make_guard(
            sender=sender, photographing_seconds=3.0,
            photographing_cooldown_seconds=60)
        self.assertEqual(guard.threshold, 3.0)
        self.assertEqual(guard.cooldown_seconds, 60.0)
        clock.t = feed(guard, 3)
        self.assertEqual(guard.finish_episode(), "alerted")


class TestMissingLandmarks(unittest.TestCase):
    def test_no_samples_graceful(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed_absent(guard, 6, start=0.0)
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_single_sample_never_counts(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        for i in range(13):
            t = i / 2
            left, _ = pair(t)
            guard.observe(None, JPEG, left, None, t)
        clock.t = 6.0
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_missing_nose_two_hand_still_alerts(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 6,
                       pair_fn=lambda t: pair(t, nose_y=None))
        self.assertEqual(guard.finish_episode(), "alerted")

    def test_missing_shoulder_width_two_hand_still_alerts(self):
        # Hands-close falls back to the 0.10 floor; facing gate
        # is skipped when width is unknown.
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 6,
                       pair_fn=lambda t: pair(t, shoulder_width=None))
        self.assertEqual(guard.finish_episode(), "alerted")

    def test_missing_elbows_two_hand_still_alerts(self):
        sender = FakeSender()
        guard, _, clock = make_guard(sender=sender)
        clock.t = feed(guard, 6, pair_fn=lambda t: pair(
            t, left_elbow=None, right_elbow=None))
        self.assertEqual(guard.finish_episode(), "alerted")

    def test_candidate_classifier_shapes(self):
        left, right = pair(0.0)
        mode, midpoint = photographing_candidate(left, right)
        self.assertEqual(mode, "two-hand")
        self.assertAlmostEqual(midpoint[0], 0.50)
        self.assertAlmostEqual(midpoint[1], 0.38)
        self.assertIsNone(photographing_candidate(None, right))
        self.assertIsNone(photographing_candidate(left, None))


class TestWatchExtension(unittest.TestCase):
    def test_extend_only_while_candidate_recent(self):
        clock = FakeClock(1000.0)
        guard, _, _ = make_guard(clock=clock)
        self.assertTrue(guard.should_extend_watch(4.0))    # wave window
        self.assertFalse(guard.should_extend_watch(10.0))  # no candidate
        left, right = pair(1000.0)
        guard.observe(None, JPEG, left, right, 1000.0)
        clock.t = 1003.0
        self.assertTrue(guard.should_extend_watch(11.0))
        clock.t = 1004.5  # candidate stale > 4s
        self.assertFalse(guard.should_extend_watch(12.5))


if __name__ == "__main__":
    unittest.main()
