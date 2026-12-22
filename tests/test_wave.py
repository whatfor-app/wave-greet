import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import math
import random
import unittest

from watcher.wave import Sample, WaveConfig, detect_wave, detect_wave_either_hand

FPS = 6.0
SHOULDER_Y = 0.45


def traj(xs, wrist_y=0.25, shoulder_y=SHOULDER_Y, visibility=1.0):
    return [Sample(t=i / FPS, wrist_x=x, wrist_y=wrist_y,
                   shoulder_y=shoulder_y, visibility=visibility)
            for i, x in enumerate(xs)]


def wave_xs(n=36, centre=0.6, amp=0.09, cycles=2.0):
    return [centre + amp * math.sin(2 * math.pi * cycles * i / n)
            for i in range(n)]


class TestWave(unittest.TestCase):
    def test_tc01_clear_wave(self):
        r = detect_wave(traj(wave_xs()))
        self.assertTrue(r.is_wave, r.reason)
        self.assertGreaterEqual(r.reversals, 2)

    def test_tc02_left_hand_wave(self):
        r = detect_wave_either_hand(traj(wave_xs()), traj([0.4] * 36))
        self.assertTrue(r.is_wave, r.reason)

    def test_tc03_raised_static(self):
        r = detect_wave(traj([0.6] * 36))
        self.assertFalse(r.is_wave)
        self.assertEqual(r.reversals, 0)

    def test_tc04_walking_arm_swing_below_shoulder(self):
        r = detect_wave(traj(wave_xs(centre=0.5, amp=0.07), wrist_y=0.65))
        self.assertFalse(r.is_wave)
        self.assertIn("not raised", r.reason)

    def test_tc05_jitter(self):
        rng = random.Random(42)
        xs = [0.6 + rng.uniform(-0.01, 0.01) for _ in range(36)]
        r = detect_wave(traj(xs))
        self.assertFalse(r.is_wave)

    def test_tc06_two_hands_one_waves(self):
        r = detect_wave_either_hand(traj([0.35] * 36), traj(wave_xs()))
        self.assertTrue(r.is_wave, r.reason)

    def test_tc07_two_hands_static(self):
        r = detect_wave_either_hand(traj([0.35] * 36), traj([0.65] * 36))
        self.assertFalse(r.is_wave)

    def test_tc08_slow_drift(self):
        xs = [0.4 + 0.3 * i / 35 for i in range(36)]
        r = detect_wave(traj(xs))
        self.assertFalse(r.is_wave)

    def test_tc09_low_visibility(self):
        r = detect_wave(traj(wave_xs(), visibility=0.2))
        self.assertFalse(r.is_wave)
        self.assertIn("too few", r.reason)

    def test_tc10_barely_raised(self):
        # wrist only 0.02 above shoulder, inside the 0.05 margin
        r = detect_wave(traj(wave_xs(), wrist_y=SHOULDER_Y - 0.02))
        self.assertFalse(r.is_wave)

    def test_tc11_configurable_thresholds(self):
        strict = WaveConfig(min_reversals=6)
        r = detect_wave(traj(wave_xs(cycles=2.0)), strict)
        self.assertFalse(r.is_wave)


if __name__ == "__main__":
    unittest.main()
