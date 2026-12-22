"""Frame-starvation fix (live 2026-12-22 21:10 IST): serial HA
snapshots gave 3-4 samples per 6s watch. MJPEG stream + latest-frame
buffer + downscale must keep pose fed even when frames arrive faster
than pose consumes, and snapshot fallback must still work."""
import threading
import time
import unittest

from watcher.config import Config, load_config
from watcher.frames import (LatestFrameBuffer, MJPEGParser, collect_samples,
                            downscale_frame)
from watcher.wave import Sample


def jpeg(payload: bytes) -> bytes:
    return b"\xff\xd8" + payload + b"\xff\xd9"


class FakeFrame:
    def __init__(self, h=720, w=1280):
        self.shape = (h, w, 3)


class FakeCV2:
    INTER_AREA = 3
    IMREAD_COLOR = 1
    CAP_PROP_BUFFERSIZE = 38

    def __init__(self):
        self.resizes = []

    def resize(self, frame, size, interpolation=None):
        self.resizes.append(size)
        return FakeFrame(size[1], size[0])


class FakeTracker:
    def __init__(self, pose_delay=0.0):
        self.pose_delay = pose_delay
        self.seen_widths = []

    def samples_from_frame(self, frame, t):
        if self.pose_delay:
            time.sleep(self.pose_delay)
        self.seen_widths.append(frame.shape[1])
        s = Sample(t=t, wrist_x=0.5, wrist_y=0.2, shoulder_y=0.4)
        return s, s


class FakeStreamResponse:
    """MJPEG-ish response: headers + frames, drip-fed."""

    def __init__(self, n_frames=200, delay=0.01):
        self.n_frames = n_frames
        self.delay = delay
        self.sent = 0
        self.closed = False

    def read1(self, _size):
        if self.closed or self.sent >= self.n_frames:
            time.sleep(0.05)
            return b"--frameboundary\r\nContent-Type: image/jpeg\r\n\r\n" \
                if not self.closed else b""
        time.sleep(self.delay)
        self.sent += 1
        return (b"--frameboundary\r\nContent-Type: image/jpeg\r\n\r\n"
                + jpeg(b"frame-%d" % self.sent) + b"\r\n")

    def close(self):
        self.closed = True


class FakeHA:
    def __init__(self, stream=None, stream_error=False, snapshot_delay=0.0):
        self.stream = stream
        self.stream_error = stream_error
        self.snapshot_delay = snapshot_delay
        self.snapshots = 0

    def camera_stream(self, _entity):
        if self.stream_error:
            raise RuntimeError("stream unavailable")
        return self.stream

    def camera_snapshot(self, _entity):
        self.snapshots += 1
        time.sleep(self.snapshot_delay)  # slow HA snapshot grab
        return jpeg(b"snapshot-%d" % self.snapshots)


def make_cfg(**kw):
    cfg = Config()
    cfg.use_ha_camera_proxy = True
    cfg.camera_entity = "camera.front_door"
    cfg.watch_window_seconds = kw.pop("watch", 1.0)
    cfg.sample_fps = kw.pop("fps", 20.0)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


class TestMJPEGParser(unittest.TestCase):
    def test_headers_and_multiple_frames(self):
        p = MJPEGParser()
        chunk = (b"--b\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg(b"one")
                 + b"\r\n--b\r\n\r\n" + jpeg(b"two") + b"\r\n")
        self.assertEqual(p.feed(chunk), [jpeg(b"one"), jpeg(b"two")])

    def test_split_across_chunks_including_markers(self):
        p = MJPEGParser()
        data = b"junk" + jpeg(b"hello") + jpeg(b"world")
        out = []
        for i in range(len(data)):
            out += p.feed(data[i:i + 1])
        self.assertEqual(out, [jpeg(b"hello"), jpeg(b"world")])

    def test_garbage_only_yields_nothing(self):
        self.assertEqual(MJPEGParser().feed(b"no frames here"), [])


class TestLatestFrameBuffer(unittest.TestCase):
    def test_stale_frames_dropped_never_queued(self):
        buf = LatestFrameBuffer()
        for i in range(5):
            buf.put(i)
        seq, item, _ts, _ms = buf.get_newer(0, 0)
        self.assertEqual((seq, item), (5, 4))  # newest only
        self.assertEqual(buf.dropped, 4)
        self.assertIsNone(buf.get_newer(seq, 0.05))


class TestDownscale(unittest.TestCase):
    def test_downscales_to_max_width_keeping_aspect(self):
        cv2 = FakeCV2()
        out = downscale_frame(FakeFrame(720, 1280), 640, cv2)
        self.assertEqual(out.shape, (360, 640, 3))

    def test_small_frame_untouched(self):
        cv2 = FakeCV2()
        frame = FakeFrame(360, 640)
        self.assertIs(downscale_frame(frame, 640, cv2), frame)
        self.assertEqual(cv2.resizes, [])


class TestCollectSamples(unittest.TestCase):
    def test_stream_feeds_pose_despite_slow_pose(self):
        # Frames every 10ms, pose 30ms, target 20fps, 1s window:
        # old serial snapshot loop got ~0.5fps; stream must give >=8.
        ha = FakeHA(stream=FakeStreamResponse(delay=0.01))
        tracker = FakeTracker(pose_delay=0.03)
        with self.assertLogs("wave-greet.frames", level="INFO") as logs:
            left, right, early = collect_samples(
                make_cfg(), ha, tracker,
                decode_jpeg=lambda b: FakeFrame(), cv2_module=FakeCV2())
        self.assertGreaterEqual(len(left), 8)
        self.assertEqual(len(left), len(right))
        self.assertTrue(all(w == 640 for w in tracker.seen_widths))
        stats = "\n".join(logs.output)
        self.assertIn("source=ha-stream", stats)
        self.assertIn("avg_pose_ms=", stats)
        self.assertIn("avg_fetch_ms=", stats)
        self.assertIn("frame=1280x720", stats)
        self.assertIn("effective_fps=", stats)

    def test_snapshot_fallback_when_stream_fails(self):
        # Slow snapshots (200ms) still produce samples via fallback,
        # decoupled from pose by the producer thread.
        ha = FakeHA(stream_error=True, snapshot_delay=0.2)
        tracker = FakeTracker()
        with self.assertLogs("wave-greet.frames", level="INFO") as logs:
            left, _right, _early = collect_samples(
                make_cfg(watch=0.9), ha, tracker,
                decode_jpeg=lambda b: FakeFrame(360, 640),
                cv2_module=FakeCV2())
        self.assertGreaterEqual(len(left), 2)
        self.assertIn("source=snapshot", "\n".join(logs.output))

    def test_early_exit_still_fires(self):
        ha = FakeHA(stream=FakeStreamResponse(delay=0.01))
        tracker = FakeTracker()
        calls = {"n": 0}

        def early_check(left, right):
            calls["n"] += 1
            return "WAVE" if len(left) >= 3 else None

        _l, _r, early = collect_samples(
            make_cfg(watch=5.0), ha, tracker, early_check=early_check,
            decode_jpeg=lambda b: FakeFrame(), cv2_module=FakeCV2())
        self.assertEqual(early, "WAVE")


class StallStream(FakeStreamResponse):
    def read1(self, _size):
        if self.sent >= 2:
            time.sleep(0.2)
            return b"--frameboundary\r\n\r\n"  # headers, no frames: stall
        return super().read1(_size)


class TestStallFallback(unittest.TestCase):
    def test_mid_watch_stall_falls_back_to_snapshots(self):
        ha = FakeHA(stream=StallStream(delay=0.01), snapshot_delay=0.05)
        tracker = FakeTracker()
        with self.assertLogs("wave-greet.frames", level="INFO") as logs:
            left, _r, _e = collect_samples(
                make_cfg(watch=3.0), ha, tracker,
                decode_jpeg=lambda b: FakeFrame(360, 640),
                cv2_module=FakeCV2())
        self.assertGreaterEqual(len(left), 4)  # stream frames + snapshots
        self.assertIn("stall-fallback", "\n".join(logs.output))


class TestConfigDefaults(unittest.TestCase):
    def test_stream_and_downscale_defaults_and_env(self):
        cfg = Config()
        self.assertTrue(cfg.use_ha_camera_stream)
        self.assertEqual(cfg.frame_max_width, 640)
        self.assertEqual(cfg.watch_window_seconds, 8.0)
        cfg = load_config(None, env={"WAVE_GREET_FRAME_MAX_WIDTH": "480",
                                     "WAVE_GREET_USE_HA_CAMERA_STREAM": "false"})
        self.assertEqual(cfg.frame_max_width, 480)
        self.assertFalse(cfg.use_ha_camera_stream)


if __name__ == "__main__":
    unittest.main()
