"""Bent-elbow wave gate. Live 2026-12-22: user raising wrist, 44-47
samples at 6fps, reversals=2, but raised=0.00/0.09 rejected
"wrist not raised above shoulder". A natural bent-elbow wave at a
high/angled door camera keeps wrist_y below shoulder_y in image
coordinates; a straight arm must not be required."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import math
import unittest

from watcher.config import load_config
from watcher.wave import Sample, WaveConfig, detect_wave, detect_wave_either_hand

FPS = 6.0


def traj(xs, wrist_y, shoulder_y, elbow_y=None, nose_y=None):
    return [Sample(t=i / FPS, wrist_x=x, wrist_y=wrist_y,
                   shoulder_y=shoulder_y, elbow_y=elbow_y, nose_y=nose_y)
            for i, x in enumerate(xs)]


def wave_xs(n=36, centre=0.6, amp=0.09, cycles=2.0):
    return [centre + amp * math.sin(2 * math.pi * cycles * i / n)
            for i in range(n)]


class TestBentElbow(unittest.TestCase):
    def test_bent_elbow_wave_wrist_below_shoulder_detected(self):
        # Head-height wrist, but shoulder higher in image (camera angle):
        # wrist_y=0.35 > shoulder_y=0.30, elbow down at 0.52, nose 0.25.
        # Old gate: raised=0.00, rejected despite reversals.
        r = detect_wave(traj(wave_xs(), wrist_y=0.35, shoulder_y=0.30,
                             elbow_y=0.52, nose_y=0.31))
        self.assertTrue(r.is_wave, r.reason)
        self.assertGreaterEqual(r.reversals, 2)
        self.assertIn("min_wrist_y=0.35", r.geometry)
        self.assertIn("elbow_y=0.52", r.geometry)
        self.assertIn("nose_y=0.31", r.geometry)

    def test_chest_height_forearm_wave_rejected(self):
        # 2026-12-23 false positive: forearm/chest-height oscillation
        # (holding a child's hand, arm swing) is NOT the handshake.
        # Wrist must reach head height (nose gate).
        r = detect_wave(traj(wave_xs(), wrist_y=0.50, shoulder_y=0.45,
                             elbow_y=0.62, nose_y=0.32))
        self.assertFalse(r.is_wave)
        self.assertIn("nose gate", r.reason)

    def test_walking_swing_wrist_below_elbow_rejected(self):
        # Arm hanging/swinging: wrist below elbow, big oscillation.
        r = detect_wave(traj(wave_xs(centre=0.5, amp=0.07), wrist_y=0.68,
                             shoulder_y=0.45, elbow_y=0.56, nose_y=0.32))
        self.assertFalse(r.is_wave)
        self.assertIn("not raised", r.reason)

    def test_wrist_far_below_shoulder_rejected_even_above_elbow(self):
        # Forearm up but hand at waist level: beyond shoulder tolerance.
        r = detect_wave(traj(wave_xs(), wrist_y=0.65, shoulder_y=0.45,
                             elbow_y=0.75, nose_y=0.32))
        self.assertFalse(r.is_wave)

    def test_bent_elbow_static_rejected(self):
        r = detect_wave(traj([0.6] * 36, wrist_y=0.35, shoulder_y=0.30,
                             elbow_y=0.52, nose_y=0.31))
        self.assertFalse(r.is_wave)
        self.assertEqual(r.reversals, 0)

    def test_no_elbow_data_falls_back_to_shoulder_gate(self):
        # Old samples without elbow: below-shoulder wave still rejected.
        r = detect_wave(traj(wave_xs(), wrist_y=0.35, shoulder_y=0.30))
        self.assertFalse(r.is_wave)

    def test_either_hand_geometry_has_both_hands(self):
        left = traj([0.35] * 36, wrist_y=0.68, shoulder_y=0.45,
                    elbow_y=0.56, nose_y=0.32)
        right = traj(wave_xs(), wrist_y=0.35, shoulder_y=0.30,
                     elbow_y=0.52, nose_y=0.31)
        r = detect_wave_either_hand(left, right)
        self.assertTrue(r.is_wave, r.reason)
        self.assertIn("Lgeom[", r.geometry)
        self.assertIn("Rgeom[", r.geometry)

    def test_wave_env_overrides(self):
        cfg = load_config(env={
            "WAVE_GREET_WAVE_SHOULDER_TOLERANCE": "0.25",
            "WAVE_GREET_WAVE_RAISED_MARGIN": "-0.10",
            "WAVE_GREET_WAVE_MIN_REVERSALS": "3",
        })
        self.assertEqual(cfg.wave.shoulder_tolerance, 0.25)
        self.assertEqual(cfg.wave.raised_margin, -0.10)
        self.assertEqual(cfg.wave.min_reversals, 3)

    def test_defaults(self):
        cfg = WaveConfig()
        self.assertEqual(cfg.elbow_margin, 0.03)
        self.assertEqual(cfg.shoulder_tolerance, 0.15)


if __name__ == "__main__":
    unittest.main()
