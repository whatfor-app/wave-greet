import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os
import tempfile
import unittest
from datetime import datetime

from watcher.config import Config, load_config
from watcher.cooldown import Cooldown
from watcher.main import render_greeting


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class TestCooldown(unittest.TestCase):
    def test_tc12_fire_block_allow(self):
        clock = FakeClock()
        cd = Cooldown(600, clock=clock)
        self.assertTrue(cd.fire())
        self.assertFalse(cd.fire())
        clock.now += 599
        self.assertFalse(cd.fire())
        clock.now += 1
        self.assertTrue(cd.fire())

    def test_tc13_remaining_and_zero(self):
        clock = FakeClock()
        cd = Cooldown(600, clock=clock)
        self.assertEqual(cd.remaining(), 0.0)
        cd.fire()
        clock.now += 100
        self.assertAlmostEqual(cd.remaining(), 500.0)
        zero = Cooldown(0, clock=clock)
        self.assertTrue(zero.fire())
        self.assertTrue(zero.fire())


class TestConfig(unittest.TestCase):
    def test_tc14_safe_defaults(self):
        cfg = Config()
        self.assertTrue(cfg.dry_run)
        self.assertTrue(cfg.problems())  # placeholders reported

    def test_tc15_yaml_parse(self):
        with tempfile.NamedTemporaryFile("w", suffix=".yaml",
                                         delete=False) as fh:
            fh.write(
                'ha_url: "http://192.168.1.10:8123"\n'
                'person_sensor_entity: "binary_sensor.tapo_person"\n'
                'alexa_notify_entity: "notify.alexa_media_echo"\n'
                'rtsp_url: "rtsp://u:p@192.168.1.50:554/stream1"\n'
                'dry_run: false\n'
                'cooldown_seconds: 300\n'
                'wave:\n  min_reversals: 3\n  min_amplitude: 0.06\n')
            path = fh.name
        try:
            cfg = load_config(path, env={})
        finally:
            os.unlink(path)
        self.assertEqual(cfg.ha_url, "http://192.168.1.10:8123")
        self.assertFalse(cfg.dry_run)
        self.assertEqual(cfg.cooldown_seconds, 300)
        self.assertEqual(cfg.wave.min_reversals, 3)
        self.assertAlmostEqual(cfg.wave.min_amplitude, 0.06)

    def test_tc16_env_overrides(self):
        cfg = load_config(None, env={"HA_TOKEN": "secret-token",
                                     "WAVE_GREET_DRY_RUN": "false",
                                     "WAVE_GREET_COOLDOWN_SECONDS": "60"})
        self.assertEqual(cfg.ha_token, "secret-token")
        self.assertFalse(cfg.dry_run)
        self.assertEqual(cfg.cooldown_seconds, 60)

    def test_tc17_camera_source_problem(self):
        cfg = Config(ha_token="t", person_sensor_entity="binary_sensor.x",
                     alexa_notify_entity="notify.y")
        self.assertTrue(any("rtsp_url" in p for p in cfg.problems()))
        cfg.use_ha_camera_proxy = True
        cfg.camera_entity = "camera.tapo"
        self.assertEqual(cfg.problems(), [])
        cfg.use_ha_camera_proxy = False
        cfg.rtsp_url = "rtsp://u:p@192.168.1.50:554/stream1"
        self.assertEqual(cfg.problems(), [])


class TestGreeting(unittest.TestCase):
    def test_tc18_render(self):
        cfg = Config()
        msg = render_greeting(cfg, datetime(2026, 12, 22, 19, 5))
        self.assertEqual(msg, "Welcome home. It's 7:05 PM.")  # nameless default


if __name__ == "__main__":
    unittest.main()
