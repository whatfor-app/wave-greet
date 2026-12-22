"""v1.1: early wave exit + websocket keepalive (both spotted live 2026-12-22)."""
import json
import sys
import types
import unittest

from watcher.ha_client import HAClient
from watcher.wave import Sample, WaveConfig, detect_wave_early


def raised(t, x):
    return Sample(t=t, wrist_x=x, wrist_y=0.2, shoulder_y=0.4)


class TestEarlyWave(unittest.TestCase):
    def test_fires_as_soon_as_second_reversal_lands(self):
        # Hand-down walk-in, then a ~2s wave starting at t=3.
        samples = [Sample(t=i / 6, wrist_x=0.5, wrist_y=0.7, shoulder_y=0.4)
                   for i in range(18)]
        xs = [0.4, 0.45, 0.5, 0.55, 0.5, 0.45, 0.4, 0.45, 0.5, 0.55]
        fired_at = None
        for i, x in enumerate(xs):
            samples.append(raised(3 + i / 6, x))
            if detect_wave_early([], samples, WaveConfig()):
                fired_at = 3 + i / 6
                break
        self.assertIsNotNone(fired_at)
        self.assertLess(fired_at, 5.0)  # well before a 6s window ends

    def test_no_early_fire_on_static_raised_hand(self):
        samples = [raised(i / 6, 0.5) for i in range(36)]
        self.assertIsNone(detect_wave_early([], samples, WaveConfig()))

    def test_empty(self):
        self.assertIsNone(detect_wave_early([], [], WaveConfig()))


class FakeTimeout(Exception):
    pass


class FakeWS:
    def __init__(self, script):
        self.script = list(script)
        self.pings = 0
        self.timeout = None

    def recv(self):
        item = self.script.pop(0)
        if item == "timeout":
            raise FakeTimeout()
        return item

    def send(self, _msg):
        pass

    def ping(self):
        self.pings += 1

    def settimeout(self, value):
        self.timeout = value

    def close(self):
        pass


class TestWebsocketKeepalive(unittest.TestCase):
    def test_idle_timeouts_ping_instead_of_dropping_to_polling(self):
        entity = "binary_sensor.front_door_person"
        event = {"event": {"data": {"entity_id": entity,
                                    "old_state": {"state": "off"},
                                    "new_state": {"state": "on"}}}}
        fake = FakeWS([
            json.dumps({"type": "auth_required"}),
            json.dumps({"type": "auth_ok"}),
            "timeout", "timeout",  # idle periods that killed v1
            json.dumps(event),
        ])
        module = types.ModuleType("websocket")
        module.WebSocketTimeoutException = FakeTimeout
        module.create_connection = lambda *a, **k: fake
        sys.modules["websocket"] = module
        try:
            HAClient("http://127.0.0.1:8123", "token")._wait_websocket(entity, "on")
        finally:
            del sys.modules["websocket"]
        self.assertEqual(fake.pings, 2)
        self.assertEqual(fake.timeout, 20)


if __name__ == "__main__":
    unittest.main()
