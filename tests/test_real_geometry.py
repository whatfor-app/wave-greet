"""Real-wave geometry 2026-12-23 12:42 Tapo video: high-angle
corridor camera, auto pan/tilt tracks him (background/landmarks
shift during wave), right hand, elbow bent ~90deg, hand beside/
slightly above head, moderate left-right amplitude, repeated wave
bursts ~20s waiting for feedback, enters ~22s after first wave
(25s greeting delay fits). Synthetic mimics, 6fps."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import math
import unittest

from watcher.wave import (Sample, WaveConfig, detect_wave,
                          detect_wave_early, detect_wave_either_hand)

FPS = 6.0


def sample(t, x, wrist_y=0.34, shoulder_y=0.40, elbow_y=0.56,
           nose_y=0.30, shoulder_x=None):
    return Sample(t=t, wrist_x=x, wrist_y=wrist_y,
                  shoulder_y=shoulder_y, elbow_y=elbow_y, nose_y=nose_y,
                  shoulder_x=shoulder_x)


def burst(t0, seconds=2.0, centre=0.62, amp=0.055, cycles=2.0, **kw):
    n = int(seconds * FPS)
    return [sample(t0 + i / FPS,
                   centre + amp * math.sin(2 * math.pi * cycles * i / n),
                   **kw) for i in range(n)]


class TestRealGeometry(unittest.TestCase):
    def test_bent_elbow_head_height_moderate_amplitude(self):
        # Hand beside head (wrist_y~nose), elbow ~90deg well below,
        # moderate 0.11 peak-to-peak swing, right hand only.
        right = burst(0, seconds=2.5)
        left = [sample(i / FPS, 0.35, wrist_y=0.66, elbow_y=0.55)
                for i in range(15)]  # left arm hanging
        r = detect_wave_either_hand(left, right)
        self.assertTrue(r.is_wave, r.reason)
        self.assertGreaterEqual(r.reversals, 2)

    def test_bent_elbow_wrist_below_shoulder_line_high_angle(self):
        # High camera: shoulder_y above wrist_y in image despite hand
        # at head height; bent-elbow path must pass.
        r = detect_wave(burst(0, wrist_y=0.38, shoulder_y=0.34,
                              elbow_y=0.56, nose_y=0.335))
        self.assertTrue(r.is_wave, r.reason)
        self.assertGreaterEqual(r.raised_fraction, 0.6)

    def test_pan_tracking_drift_relative_to_shoulder(self):
        # Camera pans to track him: every landmark drifts +0.18 in x
        # over the burst, comparable to the wave swing itself.
        # Wrist-relative-to-shoulder cancels the pan.
        samples = []
        n = 18
        for i in range(n):
            drift = 0.18 * i / (n - 1)
            x = 0.45 + drift + 0.05 * math.sin(2 * math.pi * 1.5 * i / n)
            samples.append(sample(i / FPS, x, shoulder_x=0.40 + drift))
        r = detect_wave(samples)
        self.assertTrue(r.is_wave, r.reason)
        self.assertGreaterEqual(r.reversals, 2)

    def test_pan_drift_without_shoulder_x_still_moderate(self):
        # Fallback absolute-x path: moderate pan (+0.06) must not
        # break reversals of a moderate-amplitude wave.
        samples = []
        n = 18
        for i in range(n):
            drift = 0.06 * i / (n - 1)
            x = 0.55 + drift + 0.06 * math.sin(2 * math.pi * 1.5 * i / n)
            samples.append(sample(i / FPS, x))
        self.assertTrue(detect_wave(samples).is_wave)

    def test_burst_pause_burst_not_diluted(self):
        # Wave 2s, hand down pause 3s, wave again — within one 8s
        # watch. Raised fraction over whole window ~0.5 borderline;
        # segment logic must find a burst.
        samples = burst(0, seconds=2.0)
        samples += [sample(2.0 + i / FPS, 0.60, wrist_y=0.68,
                           elbow_y=0.55) for i in range(18)]
        samples += burst(5.0, seconds=2.0)
        r = detect_wave(samples)
        self.assertTrue(r.is_wave, r.reason)

    def test_early_exit_on_first_good_burst(self):
        # He waved ~20s waiting for feedback; early check must fire
        # on the first burst, not need the repeats.
        right = burst(0, seconds=2.0)
        r = detect_wave_early([], right)
        self.assertIsNotNone(r)
        self.assertTrue(r.is_wave)

    def test_long_repeated_bursts_still_wave(self):
        # 20s of burst-pause-burst (multiple watch windows in prod,
        # but detector must not dilute to reject on a long buffer).
        samples = []
        t = 0.0
        for _ in range(4):
            samples += burst(t, seconds=2.0)
            samples += [sample(t + 2.0 + i / FPS, 0.60, wrist_y=0.68,
                               elbow_y=0.55) for i in range(18)]
            t += 5.0
        self.assertTrue(detect_wave(samples).is_wave)

    def test_pan_drift_walking_still_rejected(self):
        # Pan + walking arm swing (wrist below elbow): no wave.
        samples = []
        n = 24
        for i in range(n):
            drift = 0.15 * i / (n - 1)
            x = 0.45 + drift + 0.06 * math.sin(2 * math.pi * 2 * i / n)
            samples.append(sample(i / FPS, x, wrist_y=0.68,
                                  elbow_y=0.56, shoulder_x=0.40 + drift))
        self.assertFalse(detect_wave(samples).is_wave)


if __name__ == "__main__":
    unittest.main()
