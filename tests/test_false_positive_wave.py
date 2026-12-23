"""False-positive wave regression (live 2026-12-23 14:10 IST).

Neighbours walking past (man holding child's hand + others), nobody
waved, camera panning fast, single-person pose mixing people. Log:
wave seen early 4.6s, is_wave=True reversals=2 raised=0.50,
Lgeom[min_wrist_y=0.35 shoulder_y=0.36 elbow_y=0.42 nose_y=0.29],
samples 23L/23R at 6.1fps.

His real wave same day 13:25: 1.5s, reversals=2, raised=0.88,
Rgeom[wrist_y=0.51 shoulder_y=0.57 elbow_y=0.60 nose_y=0.50].

Discriminators: raised fraction (0.50 vs 0.88), wrist-vs-nose
(0.06 below vs 0.01 below), body continuity/velocity (passing
traffic + identity switches vs stationary waver), swing amplitude
relative to shoulder width.
"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from watcher.config import load_config
from watcher.wave import (Sample, WaveConfig, detect_wave,
                          detect_wave_early, detect_wave_either_hand)

FPS = 6.0


def make(t, x, wrist_y, shoulder_y, elbow_y, nose_y, body_x=0.5,
         body_y=0.45, shoulder_width=0.16, shoulder_x=None):
    return Sample(t=t, wrist_x=x, wrist_y=wrist_y, shoulder_y=shoulder_y,
                  elbow_y=elbow_y, nose_y=nose_y, body_x=body_x,
                  body_y=body_y, shoulder_width=shoulder_width,
                  shoulder_x=body_x - 0.08 if shoulder_x is None else shoulder_x)


def false_positive_shape():
    """23 samples, raised exactly ~0.50, wrist below nose, body
    drifting with pan, identity jump mid-way, modest swing."""
    samples = []
    for i in range(23):
        raised = i % 2 == 0
        body_x = 0.35 + 0.012 * i + (0.22 if i >= 14 else 0.0)
        samples.append(make(
            i / FPS,
            body_x + 0.05 * math.sin(2 * math.pi * 1.2 * i / 23),
            wrist_y=0.35 if raised else 0.44,
            shoulder_y=0.36, elbow_y=0.42, nose_y=0.29,
            body_x=body_x))
    return samples


def real_wave_shape():
    """13:25 shape: raised 0.88, wrist at nose height, stationary."""
    samples = []
    for i in range(17):
        raised = i not in (0, 16)
        samples.append(make(
            i / FPS,
            0.58 + 0.06 * math.sin(2 * math.pi * 2 * i / 17),
            wrist_y=0.51 if raised else 0.66,
            shoulder_y=0.57, elbow_y=0.60, nose_y=0.50,
            body_x=0.50, body_y=0.62))
    return samples


class TestFalsePositiveWave(unittest.TestCase):
    def test_neighbours_shape_rejected_full_and_early(self):
        samples = false_positive_shape()
        r = detect_wave(samples)
        self.assertFalse(r.is_wave, r.reason)
        self.assertIsNone(detect_wave_early(samples, []))
        self.assertIsNone(detect_wave_early([], samples))

    def test_real_wave_shape_accepted_full_and_early(self):
        samples = real_wave_shape()
        r = detect_wave(samples)
        self.assertTrue(r.is_wave, r.reason)
        self.assertGreaterEqual(r.raised_fraction, 0.8)
        early = detect_wave_early([], samples)
        self.assertIsNotNone(early)
        self.assertTrue(early.is_wave)

    def test_raised_exactly_half_rejected_even_at_head_height(self):
        # Isolate raised-fraction gate: head height, stationary,
        # big swing, but raised only half the segment.
        samples = []
        for i in range(24):
            samples.append(make(
                i / FPS, 0.58 + 0.07 * math.sin(2 * math.pi * 2 * i / 24),
                wrist_y=0.50 if i % 2 == 0 else 0.68,
                shoulder_y=0.57, elbow_y=0.60, nose_y=0.50,
                body_y=0.62))
        self.assertFalse(detect_wave(samples).is_wave)

    def test_below_nose_rejected_even_when_raised(self):
        # Isolate nose gate: raised 100% (bent elbow), stationary,
        # but wrist 0.06 below nose like the false positive.
        samples = [make(i / FPS,
                        0.58 + 0.07 * math.sin(2 * math.pi * 2 * i / 18),
                        wrist_y=0.35, shoulder_y=0.36, elbow_y=0.42,
                        nose_y=0.29)
                   for i in range(18)]
        r = detect_wave(samples)
        self.assertFalse(r.is_wave)
        self.assertIn("nose gate", r.reason)

    def test_identity_jump_cannot_stitch_two_people(self):
        # First half of a wave from person A, second half from
        # person B 0.30 across the frame: neither half alone has
        # 2 reversals, stitched they would.
        samples = []
        for i in range(18):
            body_x = 0.30 if i < 9 else 0.60
            samples.append(make(
                i / FPS,
                body_x + 0.08 + 0.06 * math.sin(2 * math.pi * i / 18),
                wrist_y=0.50, shoulder_y=0.57, elbow_y=0.60,
                nose_y=0.50, body_x=body_x, body_y=0.62))
        self.assertFalse(detect_wave(samples).is_wave)

    def test_wave_after_identity_switch_still_counts(self):
        # Neighbour passes (jump), then household member waves:
        # continuity split must not poison the real wave.
        samples = [make(i / FPS, 0.30, wrist_y=0.66, shoulder_y=0.57,
                        elbow_y=0.60, nose_y=0.50, body_x=0.25,
                        body_y=0.62) for i in range(6)]
        samples += real_wave_shape()
        for s in samples[6:]:
            s.t += 1.0
        self.assertTrue(detect_wave(samples).is_wave)

    def test_fast_pan_passing_traffic_rejected(self):
        # Head-height oscillation but body whipping across frame
        # (camera pan + walking past): velocity gate.
        samples = []
        for i in range(18):
            body_x = 0.15 + 0.07 * i  # 0.42 frame-widths/sec
            samples.append(make(
                i / FPS,
                body_x + 0.08 + 0.06 * math.sin(2 * math.pi * 2 * i / 18),
                wrist_y=0.50, shoulder_y=0.57, elbow_y=0.60,
                nose_y=0.50, body_x=body_x, body_y=0.62))
        r = detect_wave(samples)
        self.assertFalse(r.is_wave)

    def test_holding_child_hand_small_swing_rejected(self):
        # Amplitude scaled to shoulder width: small swing relative
        # to a large/close body does not count, even head-height.
        samples = [make(i / FPS,
                        0.58 + 0.02 * math.sin(2 * math.pi * 2 * i / 18),
                        wrist_y=0.50, shoulder_y=0.57, elbow_y=0.60,
                        nose_y=0.50, body_y=0.62, shoulder_width=0.20)
                   for i in range(18)]
        self.assertFalse(detect_wave(samples).is_wave)

    def test_walking_arm_swing_multi_person_rejected(self):
        left = [make(i / FPS, 0.4 + 0.06 * math.sin(2 * math.pi * 2 * i / 24),
                     wrist_y=0.68, shoulder_y=0.50, elbow_y=0.58,
                     nose_y=0.42, body_x=0.35 + 0.01 * i)
                for i in range(24)]
        right = [make(i / FPS, 0.6 + 0.06 * math.sin(2 * math.pi * 2 * i / 24 + 3),
                      wrist_y=0.70, shoulder_y=0.52, elbow_y=0.60,
                      nose_y=0.44, body_x=0.55 + 0.01 * i)
                 for i in range(24)]
        self.assertFalse(detect_wave_either_hand(left, right).is_wave)

    def test_env_overrides_still_work(self):
        cfg = load_config(env={
            "WAVE_GREET_WAVE_MIN_RAISED_FRACTION": "0.55",
            "WAVE_GREET_WAVE_EARLY_MIN_RAISED_FRACTION": "0.7",
            "WAVE_GREET_WAVE_NOSE_TOLERANCE": "0.06",
            "WAVE_GREET_WAVE_MIN_HEAD_FRACTION": "0.25",
            "WAVE_GREET_WAVE_AMPLITUDE_SHOULDER_RATIO": "0.2",
            "WAVE_GREET_WAVE_MAX_BODY_JUMP": "0.2",
            "WAVE_GREET_WAVE_MAX_BODY_VELOCITY": "0.5",
        })
        self.assertEqual(cfg.wave.min_raised_fraction, 0.55)
        self.assertEqual(cfg.wave.early_min_raised_fraction, 0.7)
        self.assertEqual(cfg.wave.nose_tolerance, 0.06)
        self.assertEqual(cfg.wave.min_head_fraction, 0.25)
        self.assertEqual(cfg.wave.amplitude_shoulder_ratio, 0.2)
        self.assertEqual(cfg.wave.max_body_jump, 0.2)
        self.assertEqual(cfg.wave.max_body_velocity, 0.5)

    def test_defaults_pinned(self):
        cfg = WaveConfig()
        self.assertEqual(cfg.min_raised_fraction, 0.60)
        self.assertEqual(cfg.early_min_raised_fraction, 0.65)
        self.assertEqual(cfg.nose_tolerance, 0.045)
        self.assertEqual(cfg.min_head_fraction, 0.35)
        self.assertEqual(cfg.amplitude_shoulder_ratio, 0.30)
        self.assertEqual(cfg.max_body_jump, 0.12)
        self.assertEqual(cfg.max_body_velocity, 0.35)


if __name__ == "__main__":
    unittest.main()
