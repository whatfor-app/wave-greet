"""Wave-latency tuning (live 2026-12-22 22:07-22:08 IST).

Live evidence: one 8.0s watch, 41 samples, is_wave=False raised=0.44
"wrist not raised"; next watch only fired at the full 8.1s
(reversals=3 raised=0.67); then stream stall -> snapshot fallback
produced 0 samples. User had to wave a lot / wait long.

Fixes covered here:
- raised defaults loosened (margin 0.05->0.02, fraction 0.6->0.5,
  amplitude 0.04->0.03): partial-raise wave at his camera angle counts.
- detect_wave segment-searches (suffix from hand-rise, trailing
  windows) so hand-down walk-in samples don't dilute raised fraction.
- snapshot fallback waits for the slow HA snapshot instead of giving
  up after 2s (the 0-samples bug).
False positives must stay dead: walking swing, raised static, jitter.
"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from watcher.config import Config
from watcher.frames import collect_samples
from watcher.wave import Sample, WaveConfig, detect_wave, detect_wave_early

FPS = 6.0
SHOULDER = 0.45


def wave_samples(t0, seconds, wrist_y=0.25, amp=0.07, centre=0.6,
                 cycles_per_sec=0.75):
    n = int(seconds * FPS)
    return [Sample(t=t0 + i / FPS,
                   wrist_x=centre + amp * math.sin(
                       2 * math.pi * cycles_per_sec * i / FPS),
                   wrist_y=wrist_y, shoulder_y=SHOULDER)
            for i in range(n)]


class TestWaveLatency(unittest.TestCase):
    def test_hand_down_4s_then_wave_fires_by_6s_not_8(self):
        # Walk in hand-down for 4s, then wave. Early check after every
        # sample (as collect_samples does) must fire during the wave,
        # by ~6s, not wait for an 8s watch to end.
        samples = [Sample(t=i / FPS, wrist_x=0.5, wrist_y=0.65,
                          shoulder_y=SHOULDER) for i in range(int(4 * FPS))]
        fired_at = None
        for s in wave_samples(4.0, 4.0):
            samples.append(s)
            if detect_wave_early([], samples, WaveConfig()):
                fired_at = s.t
                break
        self.assertIsNotNone(fired_at, "wave after walk-in never fired")
        self.assertLessEqual(fired_at, 6.2)
        # And the final whole-window check also sees it (segment search),
        # where the old whole-window raised fraction would be ~0.5 diluted.
        self.assertTrue(detect_wave(samples, WaveConfig()).is_wave)

    def test_partial_raise_wave_detected(self):
        # Live raised=0.44 shape: wrist mostly just above the shoulder
        # line (0.03 above = inside the old 0.05 margin, outside the new
        # 0.02), sometimes clearly raised. Old defaults reject this.
        samples = []
        for i, s in enumerate(wave_samples(0.0, 4.0)):
            s.wrist_y = SHOULDER - 0.08 if i % 9 < 4 else SHOULDER - 0.03
            samples.append(s)
        old = WaveConfig(raised_margin=0.05, min_raised_fraction=0.6,
                         min_amplitude=0.04)
        self.assertFalse(detect_wave(samples, old).is_wave)
        r = detect_wave(samples, WaveConfig())
        self.assertTrue(r.is_wave, r.reason)

    def test_raised_static_still_false(self):
        samples = [Sample(t=i / FPS, wrist_x=0.6, wrist_y=0.25,
                          shoulder_y=SHOULDER) for i in range(48)]
        self.assertFalse(detect_wave(samples, WaveConfig()).is_wave)
        self.assertIsNone(detect_wave_early([], samples, WaveConfig()))

    def test_walking_swing_below_shoulder_still_false(self):
        samples = wave_samples(0.0, 8.0, wrist_y=0.65, amp=0.07)
        r = detect_wave(samples, WaveConfig())
        self.assertFalse(r.is_wave)
        self.assertIn("not raised", r.reason)
        self.assertIsNone(detect_wave_early([], samples, WaveConfig()))

    def test_jitter_raised_still_false(self):
        import random
        rng = random.Random(7)
        samples = [Sample(t=i / FPS, wrist_x=0.6 + rng.uniform(-0.01, 0.01),
                          wrist_y=0.25, shoulder_y=SHOULDER)
                   for i in range(48)]
        self.assertFalse(detect_wave(samples, WaveConfig()).is_wave)

    def test_defaults_are_the_loosened_ones(self):
        cfg = WaveConfig()
        self.assertEqual(cfg.raised_margin, 0.02)
        self.assertEqual(cfg.min_raised_fraction, 0.6)
        self.assertEqual(cfg.early_min_raised_fraction, 0.65)
        self.assertEqual(cfg.min_amplitude, 0.03)
        self.assertEqual(cfg.min_reversals, 2)


class FakeFrame:
    def __init__(self, h=360, w=640):
        self.shape = (h, w, 3)


class FakeCV2:
    INTER_AREA = 3
    IMREAD_COLOR = 1
    CAP_PROP_BUFFERSIZE = 38

    def resize(self, frame, size, interpolation=None):
        return FakeFrame(size[1], size[0])


class FakeTracker:
    def samples_from_frame(self, frame, t):
        s = Sample(t=t, wrist_x=0.5, wrist_y=0.2, shoulder_y=0.4)
        return s, s


class SlowSnapshotHA:
    """Stream dead, snapshot grab slower than the old 2s stall guard."""

    def __init__(self, snapshot_delay):
        self.snapshot_delay = snapshot_delay
        self.snapshots = 0

    def camera_stream(self, _entity):
        raise RuntimeError("stream unavailable")

    def camera_snapshot(self, _entity):
        import time
        self.snapshots += 1
        time.sleep(self.snapshot_delay)
        return b"\xff\xd8snapshot\xff\xd9"


class TestSnapshotFallbackStall(unittest.TestCase):
    def test_slow_snapshot_still_produces_samples(self):
        # Regression: snapshot_delay 2.5s > old 2s consumer stall guard
        # gave 0 samples live. Fallback must wait for the producer.
        cfg = Config()
        cfg.use_ha_camera_proxy = True
        cfg.camera_entity = "camera.front_door"
        cfg.watch_window_seconds = 3.0
        cfg.sample_fps = 6.0
        ha = SlowSnapshotHA(snapshot_delay=2.5)
        with self.assertLogs("wave-greet.frames", level="INFO") as logs:
            left, _right, _early = collect_samples(
                cfg, ha, FakeTracker(),
                decode_jpeg=lambda b: FakeFrame(), cv2_module=FakeCV2())
        self.assertGreaterEqual(len(left), 1)
        self.assertIn("source=snapshot", "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()
