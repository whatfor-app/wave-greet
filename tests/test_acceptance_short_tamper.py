"""Acceptance tests for SHORT tracked-framing tamper interactions.

Written as an independent QA slice (2026-12-24): these encode desired
behaviour and are expected to FAIL against the build that missed live.
Do not weaken them to make a build pass; fix the guard, or explicitly
re-decide a case.

Live evidence being encoded:
  2026-12-24 13:13:51, new build: pose_interaction=4.3s, score 0,
  below the 4.5s POSE_INTERACTION_MIN_SECONDS threshold -- a short
  cabinet / green-dustbin interaction of ~4s with no family wave did
  not alert. The owner acceptance bar is that a short (~4s) no-wave
  interaction at the cabinet/dustbin DOES alert.

Interpretation / assumptions (stated so the builder can challenge
them, not silently overfit to them):

B1. Duration is the span of the interaction (first to last
    qualifying sample), at the live ~4.8fps sampling rate. A 4.0s
    and a 4.3s tracked-framing rummage must alert; a 3.0s pause and
    a 3.5s borderline interaction must stay silent. Together these
    pin the effective span threshold to (3.5s, 4.0s] -- e.g. ~3.8s
    -- rather than the current 4.5s, without demanding that every
    brief low-hand pause alerts.
B2. Real pose streams are not clean: the alert shapes include
    realistic qualifying gaps -- every 5th sample the wrist estimate
    briefly leaves the interaction band (hand occluded by the
    cabinet/bin, estimate collapses toward the hip), or the pose
    drops out entirely for 1-2 samples at a time. Gaps of that size
    (~15-20% of samples, never >~0.65s between qualifying samples)
    must not fragment or disqualify a 4.0-4.3s interaction. The
    first and last samples qualify, so the span is honest.
B3. Silence must come from the discriminators, not just duration:
    walk-past and neighbours (body traversing, hand swinging),
    resting hand for 12s (upright, wrist just below hip at the
    side), and phone-at-waist still for 8s (wrist near hip centre,
    small movement) all stay silent even though the last two far
    exceed any duration threshold in B1.
B4. A family wave exempts even the short shape: the 4.3s
    interaction with a wave in the same episode returns
    "exempt-handshake" and sends nothing. (Against the missing
    build this fails as "below-threshold" for the same root cause
    as the alert cases: there is no alert candidate to exempt.)

Shapes/fakes are reused from tests/test_acceptance_tamper_miss.py
(tracked framing: body centred, wrist low beside the body, park-frame
zones elsewhere, anchoring good). Only public behaviour is exercised:
TamperGuard begin_episode/observe/finish_episode.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import math
import unittest

from tests.test_acceptance_tamper_miss import (
    FakeAnchor, FakeSender, JPEG, make_tamper, pose, rummage)

FPS = 4.8        # live watch rate around the 13:13 miss
START = 1000.0


def feed(guard, seconds, shape):
    """Feed `shape(dt, t, index) -> Sample|None` for exactly
    `seconds` of span (first sample at dt=0, last at dt=seconds)
    at ~FPS. Returns end time."""
    intervals = max(1, round(seconds * FPS))
    for i in range(intervals + 1):
        dt = seconds * i / intervals
        t = START + dt
        guard.observe(None, JPEG, shape(dt, t, i), None, t)
    return START + seconds


def cabinet(dt, t, i):
    # Tracked-framing cabinet rummage: body centred, bent, wrist
    # low beside the body, outside every park-frame zone.
    return rummage(0.55, (0.44, 0.82))(dt, t)


def dustbin(dt, t, i):
    # Green dustbin on the body's other side, deeper bend.
    return rummage(0.52, (0.64, 0.86), hip_y=0.62, shoulder_y=0.46)(dt, t)


def with_wrist_out_of_band(base, seconds, body_x, hip_y, shoulder_y):
    """Every 5th sample (index 4, 9, 14, ...) the wrist estimate
    briefly collapses to near the hip centre -- out of the
    interaction band -- then recovers. First/last samples qualify."""
    def shape(dt, t, i):
        if i % 5 == 4 and dt < seconds:
            return pose(t, body_x=body_x, hip_y=hip_y,
                        shoulder_y=shoulder_y,
                        wrist=(body_x - 0.02, hip_y + 0.02))
        return base(dt, t, i)
    return shape


def with_pose_dropout(base, dropout=frozenset({6, 7, 13})):
    """Pose absent for a 2-sample stretch and a 1-sample stretch
    (~0.65s / ~0.42s between qualifying samples at 4.8fps)."""
    def shape(dt, t, i):
        if i in dropout:
            return None
        return base(dt, t, i)
    return shape


class ShortTamperCase(unittest.TestCase):
    def assert_alerts(self, guard, sender, clock, end_t):
        clock.t = end_t
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertEqual(len(sender.sent), 1)
        caption = sender.sent[0][1]
        self.assertIn("interaction", caption)
        self.assertIn("No family handshake seen", caption)

    def assert_silent(self, guard, sender, clock, end_t):
        clock.t = end_t
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])


class TestShortInteractionAlerts(ShortTamperCase):
    """~4s no-wave cabinet/dustbin interactions must alert (B1/B2),
    gaps in the pose stream notwithstanding."""

    def test_cabinet_4_0s_wrist_gaps_alerts(self):
        sender = FakeSender()
        guard, clock = make_tamper(sender=sender)
        shape = with_wrist_out_of_band(cabinet, 4.0, body_x=0.55,
                                       hip_y=0.60, shoulder_y=0.44)
        end = feed(guard, 4.0, shape)
        self.assert_alerts(guard, sender, clock, end)

    def test_cabinet_4_3s_pose_dropout_alerts(self):
        # The live 13:13 shape: 4.3s interaction, score 0, missed.
        sender = FakeSender()
        guard, clock = make_tamper(sender=sender)
        end = feed(guard, 4.3, with_pose_dropout(cabinet))
        self.assert_alerts(guard, sender, clock, end)

    def test_green_dustbin_4_0s_pose_dropout_alerts(self):
        sender = FakeSender()
        guard, clock = make_tamper(
            sender=sender,
            anchor=FakeAnchor(dx=-0.12, confidence=0.88,
                              matched_updates=35))
        end = feed(guard, 4.0, with_pose_dropout(dustbin))
        self.assert_alerts(guard, sender, clock, end)

    def test_green_dustbin_4_3s_wrist_gaps_alerts(self):
        sender = FakeSender()
        guard, clock = make_tamper(
            sender=sender,
            anchor=FakeAnchor(dx=-0.12, confidence=0.88,
                              matched_updates=35))
        shape = with_wrist_out_of_band(dustbin, 4.3, body_x=0.52,
                                       hip_y=0.62, shoulder_y=0.46)
        end = feed(guard, 4.3, shape)
        self.assert_alerts(guard, sender, clock, end)


class TestShortInteractionStaysSilent(ShortTamperCase):
    def test_pause_3_0s_silent(self):
        # Same cabinet shape, clean stream, only 3.0s: a pause.
        sender = FakeSender()
        guard, clock = make_tamper(sender=sender)
        end = feed(guard, 3.0, cabinet)
        self.assert_silent(guard, sender, clock, end)

    def test_borderline_3_5s_silent(self):
        # 3.5s clean is encoded silent (B1): the threshold must sit
        # above 3.5s, not merely below the live 4.3s miss.
        sender = FakeSender()
        guard, clock = make_tamper(sender=sender)
        end = feed(guard, 3.5, cabinet)
        self.assert_silent(guard, sender, clock, end)

    def test_walk_past_silent(self):
        # Corridor walk-past: body traverses the frame, wrist
        # swinging low beside the hip, never still.
        sender = FakeSender()
        guard, clock = make_tamper(sender=sender)

        def shape(dt, t, i):
            x = 0.25 + 0.50 * (dt / 6.0)
            return pose(t, body_x=x, hip_y=0.60, shoulder_y=0.36,
                        wrist=(x - 0.09, 0.68 + 0.03 * math.sin(dt * 6)))
        end = feed(guard, 6.0, shape)
        self.assert_silent(guard, sender, clock, end)

    def test_neighbours_passing_silent(self):
        # Two passers-by: pose follows one walking body, jumps
        # back, follows the next; low swinging hands, 12s total.
        sender = FakeSender()
        guard, clock = make_tamper(sender=sender)

        def shape(dt, t, i):
            phase = (dt % 6.0) / 6.0
            x = 0.35 + 0.40 * phase
            return pose(t, body_x=x, hip_y=0.62, shoulder_y=0.38,
                        wrist=(x - 0.06, 0.67 + 0.02 * math.sin(dt * 7)))
        end = feed(guard, 12.0, shape)
        self.assert_silent(guard, sender, clock, end)

    def test_resting_hand_12s_silent(self):
        # Still for 12s, upright, wrist merely at the side (just
        # below hip, tiny sway, no rummaging): waiting at the gate
        # is not tamper, however long it lasts (B3).
        sender = FakeSender()
        guard, clock = make_tamper(sender=sender)

        def shape(dt, t, i):
            return pose(t, body_x=0.55, hip_y=0.60, shoulder_y=0.35,
                        wrist=(0.48 + 0.004 * math.sin(dt * 1.1),
                               0.64 + 0.004 * math.sin(dt * 0.9)))
        end = feed(guard, 12.0, shape)
        self.assert_silent(guard, sender, clock, end)

    def test_phone_at_waist_still_8s_silent(self):
        # Still for 8s looking at a phone held at the waist: wrist
        # near hip centre (not reaching sideways/down into
        # anything), only small thumb-scroll movement (B3).
        sender = FakeSender()
        guard, clock = make_tamper(sender=sender)

        def shape(dt, t, i):
            return pose(t, body_x=0.55, hip_y=0.60, shoulder_y=0.38,
                        wrist=(0.53 + 0.008 * math.sin(dt * 0.9),
                               0.62 + 0.006 * math.sin(dt * 1.3)))
        end = feed(guard, 8.0, shape)
        self.assert_silent(guard, sender, clock, end)


class TestWaveExemptsShortInteraction(ShortTamperCase):
    def test_wave_exempts_4_3s_shape(self):
        # B4: same 4.3s cabinet shape that must alert without a
        # wave; with the family handshake it is exempt, no send.
        sender = FakeSender()
        guard, clock = make_tamper(sender=sender)
        end = feed(guard, 4.3, with_pose_dropout(cabinet))
        clock.t = end
        self.assertEqual(guard.finish_episode(wave_detected=True),
                         "exempt-handshake")
        self.assertEqual(sender.sent, [])


if __name__ == "__main__":
    unittest.main()
