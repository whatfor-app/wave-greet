"""Acceptance tests for the live tamper/linger miss, 2026-12-24.

Written FIRST (independent QA slice): these encode desired behaviour
and may fail against the code as of the miss. Do not weaken them to
make a build pass; fix the guards, or explicitly re-decide a case.

Live evidence being encoded (logs supplied 2026-12-24):
  11:40 watch 40s at 4.5fps, tamper below threshold: shoe_rack
        score 0/4, reach 0.6s, entries 1, bend 1.1s, linger 0.3s,
        rejected 0.2s, anchor conf 1.00, matched 61.
  11:54 linger 35/60s, jump_resets 11.
  Container was on the floating `latest` tag (no version stamp in
        the startup log to prove which build was running).

Interpretation / assumptions (stated so the builder can challenge
them, not silently overfit to them):

A1. Tracked framing: the pan/tilt camera centres the person, so in
    the frames that matter the body is near frame centre and the
    wrist is low beside the body, while the park-frame zones
    (shoe_rack bottom-left, dustbin centre-left) sit elsewhere.
    Bend/linger/reach gated on park-zone adjacency therefore
    accrue ~nothing (score 0 shape above) even though anchoring
    itself is perfect (conf 1.00, matched 61). Desired: a sustained
    low-hand interaction must alert on pose-relative evidence --
    hand well below hip, bent posture, small rummaging wrist
    movement, body near-stationary -- even when the wrist is
    rarely/never inside the park-frame zone. Zone attribution in
    the caption may be generic ("interaction") when geometry
    cannot honestly name the object; these tests do not require a
    specific object label for the tracked-framing cases.
A2. "Sustained" is encoded as >= ~8s of that shape (cabinet 12s,
    grey rack 9s, dustbin 8s). A 0.4s brush and a 3s low-hand
    pause must stay silent, as must standing still with a hand
    merely at one's side (wrist only just below hip, upright, no
    rummaging) -- stillness + a normal resting hand is not tamper.
A3. Linger pan-jitter: body centre jumps >0.12 between samples
    because the camera hunts / pose re-centres, but the centre
    keeps returning to the same neighbourhood (oscillation or
    isolated excursions) with continuous pose presence for >60s.
    That is one loiterer and must alert; jump_resets must not
    fragment it. This is deliberately different from a one-way
    identity relocation (covered in test_linger.py: 40s at x=0.2
    then 40s at x=0.6 stays silent) and from passers-by separated
    by presence gaps (silent here).
A4. Version stamp: some public stamp (watcher.version module, or
    VERSION/__version__/BUILD* in watcher.main / watcher.config /
    watcher package, or a version/build field on Config) holding a
    non-empty string that is not "latest"/"unknown", AND the
    startup log in watcher.main must mention version/build (the
    mediapipe version line does not count) so a floating-tag
    container can be identified from its own logs.
A5. Snapshot fallback: HA stream unavailable + snapshot fetches
    failing must log the fallback/failure and return cleanly (no
    crash, no hang past the watch deadline); if snapshots later
    succeed, sampling must recover within the same watch.

Only public behaviour is exercised: TamperGuard/LingerGuard
begin_episode/observe/finish_episode/note_handshake with Sample
feeding (same fakes pattern as test_tamper.py / test_linger.py),
frames.collect_samples with fake HA/tracker, and importable
version surfaces. No private guard internals are asserted.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import inspect
import math
import re
import unittest
from datetime import datetime

from watcher.config import Config
from watcher.linger import LingerGuard
from watcher.tamper import TamperGuard
from watcher.wave import Sample

JPEG = b"\xff\xd8fakejpeg\xff\xd9"
FPS = 4.5  # live watch rate in the 11:40 log


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


class FakeAnchor:
    """Anchored with configurable shift/confidence; no cv2.

    Defaults mirror the live miss: anchoring perfect (conf 1.00,
    matched 61), zones simply not where the tracked person is."""

    def __init__(self, anchored=True, dx=0.0, dy=0.0,
                 confidence=1.0, matched_updates=61):
        self.anchored = anchored
        self.dx, self.dy = dx, dy
        self.confidence = confidence
        self.matched_updates = matched_updates
        self.last_method = "fake"

    def reset(self):
        pass

    def update(self, frame, t):
        return self.anchored


class FakeSender:
    def __init__(self, configured=True):
        self.configured = configured
        self.sent = []

    def send_photo(self, jpeg, caption):
        self.sent.append((jpeg, caption))


def make_tamper(sender=None, anchor=None, clock=None):
    # Default (park-frame) zones: the live configuration shape.
    cfg = Config(dry_run=False, tamper_zones="")
    clock = clock or FakeClock()
    guard = TamperGuard(cfg, {}, sender=sender or FakeSender(),
                        clock=clock,
                        wall_clock=lambda: datetime(2026, 12, 24, 11, 40),
                        anchor=anchor or FakeAnchor())
    guard.begin_episode()
    return guard, clock


def make_linger(sender=None, clock=None):
    cfg = Config(dry_run=False)
    clock = clock or FakeClock()
    guard = LingerGuard(cfg, {}, sender=sender or FakeSender(),
                        clock=clock,
                        wall_clock=lambda: datetime(2026, 12, 24, 11, 54))
    guard.begin_episode()
    return guard, clock


def pose(t, body_x=0.55, hip_y=0.60, shoulder_y=0.44,
         wrist=(0.44, 0.82)):
    """One pose sample. Defaults: tracked framing, body centred,
    bent posture (shoulder dropped toward hip), hand low."""
    return Sample(t=t, wrist_x=wrist[0], wrist_y=wrist[1],
                  shoulder_x=body_x, shoulder_y=shoulder_y,
                  hip_x=body_x, hip_y=hip_y,
                  body_x=body_x, body_y=shoulder_y,
                  nose_x=body_x, nose_y=shoulder_y - 0.10)


def feed_tamper(guard, seconds, start=1000.0, fps=FPS, shape=None):
    """shape(t_offset) -> Sample. Returns end time."""
    n = int(round(seconds * fps))
    for i in range(n + 1):
        t = start + i / fps
        guard.observe(None, JPEG, shape(i / fps, t), None, t)
    return start + seconds


def rummage(body_x, wrist_base, hip_y=0.60, shoulder_y=0.44):
    """Sustained low-hand interaction: body near-stationary (tiny
    jitter), wrist well below hip, small rummaging movement."""
    def shape(dt, t):
        jx = 0.004 * math.sin(dt * 1.7)
        wx = wrist_base[0] + 0.030 * math.sin(dt * 2.3)
        wy = wrist_base[1] + 0.035 * math.sin(dt * 1.9 + 1.0)
        return pose(t, body_x=body_x + jx, hip_y=hip_y,
                    shoulder_y=shoulder_y, wrist=(wx, wy))
    return shape


def cabinet_shape(dt, t):
    # Live-miss shape: wrist inside the park shoe_rack zone for only
    # the first ~0.6s (body centred, so adjacency rejects it), then
    # 11+ s of low-hand rummaging beside the body, wrist outside
    # every park zone.
    if dt < 0.6:
        return pose(t, body_x=0.55, wrist=(0.26, 0.82))
    return rummage(0.55, (0.44, 0.82))(dt, t)


class TestTrackedFramingTamperAlerts(unittest.TestCase):
    """Sustained low-hand interaction in tracked framing must alert
    for each object, even with the wrist rarely/never in the
    park-frame zone and anchoring perfect."""

    def _assert_alerts(self, guard, sender, clock, end_t):
        clock.t = end_t
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertEqual(len(sender.sent), 1)
        caption = sender.sent[0][1]
        self.assertIn("interaction", caption)
        self.assertIn("No family handshake seen", caption)

    def test_cabinet_live_miss_shape_alerts(self):
        # 11:40 replay shape (assumption A1): 12s interaction,
        # wrist in park zone 0.6s only, anchor conf 1.00 matched 61.
        sender = FakeSender()
        guard, clock = make_tamper(sender=sender)
        end = feed_tamper(guard, 12.0, shape=cabinet_shape)
        self._assert_alerts(guard, sender, clock, end)

    def test_grey_rack_tracked_framing_alerts(self):
        # Zones shifted left by the pan that centred the person;
        # wrist never enters a park/shifted zone. 9s rummage.
        sender = FakeSender()
        guard, clock = make_tamper(
            sender=sender,
            anchor=FakeAnchor(dx=-0.18, confidence=0.92,
                              matched_updates=40))
        end = feed_tamper(guard, 9.0,
                          shape=rummage(0.58, (0.47, 0.84),
                                        hip_y=0.61, shoulder_y=0.45))
        self._assert_alerts(guard, sender, clock, end)

    def test_green_dustbin_tracked_framing_alerts(self):
        # Hand down into the bin on the body's other side, deeper
        # bend, 8s. Wrist x~0.64 is outside every default zone.
        sender = FakeSender()
        guard, clock = make_tamper(
            sender=sender,
            anchor=FakeAnchor(dx=-0.12, confidence=0.88,
                              matched_updates=35))
        end = feed_tamper(guard, 8.0,
                          shape=rummage(0.52, (0.64, 0.86),
                                        hip_y=0.62, shoulder_y=0.46))
        self._assert_alerts(guard, sender, clock, end)


class TestTamperStaysSilent(unittest.TestCase):
    def _assert_silent(self, guard, sender, clock, end_t):
        clock.t = end_t
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_walk_past_silent(self):
        # Corridor walk-past: body traverses the frame, wrist
        # swinging at hip height, never still, hand not deep.
        sender = FakeSender()
        guard, clock = make_tamper(sender=sender)

        def shape(dt, t):
            x = 0.25 + 0.50 * (dt / 6.0)
            return pose(t, body_x=x, hip_y=0.60, shoulder_y=0.36,
                        wrist=(x - 0.06, 0.68 + 0.03 * math.sin(dt * 6)))
        end = feed_tamper(guard, 6.0, shape=shape)
        self._assert_silent(guard, sender, clock, end)

    def test_neighbours_passing_silent(self):
        # Two passers-by in tracked framing: pose follows one
        # walking body, jumps back, follows the next. Low-ish
        # swinging hands, continuous motion, 12s total.
        sender = FakeSender()
        guard, clock = make_tamper(sender=sender)

        def shape(dt, t):
            phase = (dt % 6.0) / 6.0
            x = 0.35 + 0.40 * phase
            return pose(t, body_x=x, hip_y=0.62, shoulder_y=0.38,
                        wrist=(x - 0.06, 0.67 + 0.02 * math.sin(dt * 7)))
        end = feed_tamper(guard, 12.0, shape=shape)
        self._assert_silent(guard, sender, clock, end)

    def test_brief_brush_0_4s_silent(self):
        # Cabinet geometry, but only a 0.4s brush, then gone.
        sender = FakeSender()
        guard, clock = make_tamper(sender=sender)
        end = feed_tamper(guard, 0.4,
                          shape=rummage(0.55, (0.44, 0.82)))
        for i in range(1, 14):  # ~3s of nobody
            t = end + i / FPS
            guard.observe(None, JPEG, None, None, t)
        self._assert_silent(guard, sender, clock, end + 3.0)

    def test_low_hand_pause_3s_silent(self):
        # Same interaction shape, only 3s: a pause, not sustained.
        sender = FakeSender()
        guard, clock = make_tamper(sender=sender)
        end = feed_tamper(guard, 3.0,
                          shape=rummage(0.55, (0.44, 0.82)))
        self._assert_silent(guard, sender, clock, end)

    def test_standing_still_hand_at_side_silent(self):
        # Still for 12s in tracked framing, but upright with the
        # wrist merely at the side (just below hip, no rummaging):
        # waiting at the gate is not tamper (assumption A2).
        sender = FakeSender()
        guard, clock = make_tamper(sender=sender)

        def shape(dt, t):
            return pose(t, body_x=0.55, hip_y=0.60, shoulder_y=0.35,
                        wrist=(0.48, 0.64))
        end = feed_tamper(guard, 12.0, shape=shape)
        self._assert_silent(guard, sender, clock, end)


class TestHandshakeExemptsTrackedTamper(unittest.TestCase):
    def test_wave_same_episode_exempts(self):
        sender = FakeSender()
        guard, clock = make_tamper(sender=sender)
        end = feed_tamper(guard, 12.0, shape=cabinet_shape)
        clock.t = end
        self.assertEqual(guard.finish_episode(wave_detected=True),
                         "exempt-handshake")
        self.assertEqual(sender.sent, [])

    def test_handshake_within_3min_before_exempts(self):
        sender = FakeSender()
        guard, clock = make_tamper(sender=sender)
        guard.note_handshake(970.0)  # 30s before interaction starts
        end = feed_tamper(guard, 12.0, shape=cabinet_shape)
        clock.t = end
        self.assertEqual(guard.finish_episode(), "exempt-handshake")
        self.assertEqual(sender.sent, [])


def feed_linger(guard, seconds, start=1000.0, fps=2.0, centre=None):
    """centre(t_offset) -> body_x, or None for pose-absent."""
    n = int(round(seconds * fps))
    for i in range(n + 1):
        dt = i / fps
        t = start + dt
        x = centre(dt)
        sample = None if x is None else pose(
            t, body_x=x, hip_y=0.60, shoulder_y=0.36,
            wrist=(x - 0.06, 0.66))
        guard.observe(None, JPEG, sample, None, t)
    return start + seconds


class TestLingerPanJitter(unittest.TestCase):
    def test_pan_jitter_oscillation_66s_alerts(self):
        # 11:54 shape extended past threshold (assumption A3):
        # centre hunts between two framings 0.16 apart every ~3s
        # (jump_resets would fire ~11 times in 35s), continuous
        # presence, same neighbourhood. One loiterer: alert.
        sender = FakeSender()
        guard, clock = make_linger(sender=sender)
        end = feed_linger(
            guard, 66.0,
            centre=lambda dt: 0.42 if int(dt // 3) % 2 == 0 else 0.58)
        clock.t = end
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertEqual(len(sender.sent), 1)
        self.assertIn("lingering", sender.sent[0][1])

    def test_isolated_centre_excursions_66s_alerts(self):
        # Mostly centred at 0.50; a single-sample excursion to 0.66
        # every 6s (pose re-centre / pan overshoot) and straight
        # back. Isolated outliers must not fragment the segment.
        sender = FakeSender()
        guard, clock = make_linger(sender=sender)

        def centre(dt):
            return 0.66 if abs(dt % 6.0) < 0.26 and dt > 0 else 0.50
        end = feed_linger(guard, 66.0, centre=centre)
        clock.t = end
        self.assertEqual(guard.finish_episode(), "alerted")
        self.assertEqual(len(sender.sent), 1)

    def test_pan_jitter_wave_exempts(self):
        sender = FakeSender()
        guard, clock = make_linger(sender=sender)
        end = feed_linger(
            guard, 66.0,
            centre=lambda dt: 0.42 if int(dt // 3) % 2 == 0 else 0.58)
        clock.t = end
        self.assertEqual(guard.finish_episode(wave_detected=True),
                         "exempt-handshake")
        self.assertEqual(sender.sent, [])


class TestLingerStaysSilent(unittest.TestCase):
    def test_passers_by_with_gaps_silent(self):
        # Four people, 15s each in view, 6s gaps: >60s of total
        # presence, nobody loitering.
        sender = FakeSender()
        guard, clock = make_linger(sender=sender)

        def centre(dt):
            return 0.50 if (dt % 21.0) < 15.0 else None
        end = feed_linger(guard, 84.0, centre=centre)
        clock.t = end
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])

    def test_neighbours_walking_past_silent(self):
        # One neighbour traverses, then another: continuous pose
        # for 36s but always walking through, then gone.
        sender = FakeSender()
        guard, clock = make_linger(sender=sender)

        def centre(dt):
            if dt >= 36.0:
                return None
            return 0.20 + 0.60 * ((dt % 18.0) / 18.0)
        end = feed_linger(guard, 40.0, centre=centre)
        clock.t = end
        self.assertEqual(guard.finish_episode(), "below-threshold")
        self.assertEqual(sender.sent, [])


def _find_version_stamp():
    """First plausible public version/build stamp, or None (A4)."""
    import importlib
    names = ("__version__", "VERSION", "BUILD", "BUILD_VERSION",
             "BUILD_STAMP", "VERSION_STAMP", "GIT_SHA", "COMMIT")
    for mod_name in ("watcher.version", "watcher.main",
                     "watcher.config", "watcher"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        for name in names:
            value = getattr(mod, name, None)
            if isinstance(value, str) and value.strip() \
                    and value.strip().lower() not in ("latest",
                                                      "unknown"):
                return f"{mod_name}.{name}={value!r}"
    cfg = Config()
    for attr, value in vars(cfg).items():
        if ("version" in attr or "build" in attr) \
                and isinstance(value, str) and value.strip() \
                and value.strip().lower() not in ("latest", "unknown"):
            return f"Config.{attr}={value!r}"
    return None


class TestStartupVersionStamp(unittest.TestCase):
    def test_version_stamp_present(self):
        stamp = _find_version_stamp()
        self.assertIsNotNone(
            stamp,
            "no version/build stamp in watcher.version, "
            "watcher.main, watcher.config, watcher package, or "
            "Config fields (floating `latest` tag is unidentifiable)")

    def test_startup_log_mentions_version_or_build(self):
        import watcher.main as main_mod
        source = inspect.getsource(main_mod)
        mentions = []
        for match in re.finditer(
                r"log\.(?:info|warning)\((.{0,500}?)\)\s*\n",
                source, re.DOTALL):
            chunk = match.group(1)
            if re.search(r"version|build", chunk, re.IGNORECASE) \
                    and "mediapipe" not in chunk.lower() \
                    and "mp_version" not in chunk:
                mentions.append(chunk.strip()[:120])
        self.assertTrue(
            mentions,
            "watcher.main startup logging never mentions the "
            "watcher version/build (mediapipe version line does "
            "not count); a `latest`-tag container must identify "
            "itself in its own logs")


class _FakeFrame:
    shape = (360, 640, 3)


class _FakeTracker:
    def samples_from_frame(self, frame, t):
        return pose(t), None


class TestSnapshotFallbackFailure(unittest.TestCase):
    """Assumption A5, via public frames.collect_samples."""

    def _cfg(self):
        return Config(dry_run=False, use_ha_camera_stream=True,
                      camera_entity="camera.front_door",
                      watch_window_seconds=2.0, sample_fps=6.0)

    def test_stream_and_snapshot_failure_logs_no_crash(self):
        from watcher.frames import collect_samples

        class FailingHA:
            def camera_stream(self, entity):
                raise RuntimeError("stream boom")

            def camera_snapshot(self, entity):
                raise RuntimeError("snapshot boom")

        with self.assertLogs("wave-greet.frames", level="WARNING") as cm:
            left, right, early = collect_samples(
                self._cfg(), FailingHA(), _FakeTracker(),
                decode_jpeg=lambda jpeg: _FakeFrame(),
                cv2_module=object(), watch_seconds=1.2)
        self.assertEqual((left, right, early), ([], [], None))
        text = "\n".join(cm.output).lower()
        self.assertIn("snapshot", text)
        self.assertTrue("falling back" in text or "fallback" in text,
                        cm.output)
        self.assertIn("snapshot fetch failed", text)

    def test_snapshot_fallback_recovers_after_failures(self):
        from watcher.frames import collect_samples

        class FlakyHA:
            def __init__(self):
                self.calls = 0

            def camera_stream(self, entity):
                raise RuntimeError("stream boom")

            def camera_snapshot(self, entity):
                self.calls += 1
                if self.calls <= 2:
                    raise RuntimeError("snapshot boom")
                return JPEG

        with self.assertLogs("wave-greet.frames", level="WARNING") as cm:
            left, right, early = collect_samples(
                self._cfg(), FlakyHA(), _FakeTracker(),
                decode_jpeg=lambda jpeg: _FakeFrame(),
                cv2_module=object(), watch_seconds=3.0)
        self.assertIsNone(early)
        self.assertGreaterEqual(len(left), 1,
                                "no samples after snapshot recovery")
        self.assertIn("snapshot fetch failed",
                      "\n".join(cm.output).lower())


if __name__ == "__main__":
    unittest.main()
