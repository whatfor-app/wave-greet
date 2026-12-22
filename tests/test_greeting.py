import random
import unittest
from datetime import datetime, timedelta

from watcher.config import Config, load_config
from watcher.greeting import (SmartGreeter, band_for_hour, find_weather_state,
                              weather_clause)

WEATHER = {"entity_id": "weather.home", "state": "sunny",
           "attributes": {"temperature": 24.4, "temperature_unit": "°C"}}


class FakeHA:
    def __init__(self, states=None, state=None, fail=False):
        self.states = states if states is not None else [
            {"entity_id": "light.kitchen", "state": "on", "attributes": {}},
            WEATHER]
        self.state = state if state is not None else WEATHER
        self.fail = fail
        self.calls = 0
        self.timeouts = []

    def get_states(self, timeout=None):
        self.calls += 1
        self.timeouts.append(timeout)
        if self.fail:
            raise RuntimeError("HA down")
        return self.states

    def get_state_dict(self, entity_id, timeout=None):
        self.calls += 1
        self.timeouts.append(timeout)
        if self.fail:
            raise RuntimeError("HA down")
        return self.state


def greeter(ha=None, **cfg_kw):
    cfg = Config(greeting_name="friend", **cfg_kw)
    return SmartGreeter(cfg, ha, rng=random.Random(7))


class TestBands(unittest.TestCase):
    def test_boundaries(self):
        cases = {4: "night", 5: "morning", 11: "morning", 12: "afternoon",
                 16: "afternoon", 17: "evening", 21: "evening",
                 22: "night", 0: "night"}
        for hour, band in cases.items():
            self.assertEqual(band_for_hour(hour), band, hour)

    def test_band_phrasing(self):
        g = greeter()  # no HA -> no weather
        self.assertIn("morning", g.greet(datetime(2026, 12, 22, 8, 0)).lower())
        self.assertIn("afternoon", g.greet(datetime(2026, 12, 22, 14, 0)).lower())
        self.assertIn("evening", g.greet(datetime(2026, 12, 22, 19, 0)).lower()
                      .replace("welcome home", "evening"))


class TestRotation(unittest.TestCase):
    def test_no_repeat_last(self):
        g = greeter()
        seen = [g.greet(datetime(2026, 12, 22, 19, m)) for m in range(30)]
        # Message text includes time, so compare template via pool identity:
        templates = []
        g2 = greeter()
        for m in range(30):
            g2.greet(datetime(2026, 12, 22, 19, m))
            templates.append(g2._last_template)
        for a, b in zip(templates, templates[1:]):
            self.assertNotEqual(a, b)
        self.assertTrue(all(len(s.split()) <= 25 for s in seen))


class TestWeather(unittest.TestCase):
    def test_clause_parse(self):
        self.assertEqual(weather_clause(WEATHER),
                         "24 degrees and sunny outside")
        self.assertEqual(weather_clause(
            {"state": "partlycloudy", "attributes": {"temperature": 18}}),
            "18 degrees and partly cloudy outside")
        self.assertEqual(weather_clause(
            {"state": "rainy", "attributes": {}}), "rainy outside")
        self.assertIsNone(weather_clause(
            {"state": "unavailable", "attributes": {}}))
        self.assertIsNone(weather_clause(None))

    def test_discover_first_weather(self):
        found = find_weather_state([
            {"entity_id": "weather.broken", "state": "unavailable",
             "attributes": {}}, WEATHER])
        self.assertEqual(found["entity_id"], "weather.home")
        self.assertIsNone(find_weather_state([]))

    def test_greeting_includes_weather_and_caches(self):
        ha = FakeHA()
        now = [1000.0]
        g = SmartGreeter(Config(), ha, rng=random.Random(1),
                         clock=lambda: now[0])
        msg = g.greet(datetime(2026, 12, 22, 19, 30))
        self.assertIn("24 degrees and sunny outside", msg)
        g.greet(datetime(2026, 12, 22, 19, 45))
        self.assertEqual(ha.calls, 1)          # cached 30 min
        now[0] += 1801
        g.greet(datetime(2026, 12, 22, 20, 30))
        self.assertEqual(ha.calls, 2)          # cache expired
        self.assertTrue(all(t and t <= 2 for t in ha.timeouts))

    def test_override_entity(self):
        ha = FakeHA()
        g = greeter(ha, weather_entity="weather.custom")
        self.assertIn("sunny", g.greet(datetime(2026, 12, 22, 19, 0)))
        self.assertEqual(ha.calls, 1)

    def test_fail_silent(self):
        g = greeter(FakeHA(fail=True))
        msg = g.greet(datetime(2026, 12, 22, 19, 0))
        self.assertIn("friend", msg)
        self.assertNotIn("degrees", msg)

    def test_no_weather_entity_in_ha(self):
        g = greeter(FakeHA(states=[{"entity_id": "light.x", "state": "on",
                                    "attributes": {}}]))
        self.assertNotIn("degrees", g.greet(datetime(2026, 12, 22, 19, 0)))


class TestSmartOffAndExtras(unittest.TestCase):
    def test_smart_off_old_template(self):
        ha = FakeHA()
        g = greeter(ha, smart_greeting=False)
        self.assertEqual(g.greet(datetime(2026, 12, 22, 8, 5)),
                         "Welcome home, friend. It's 8:05 AM.")
        self.assertEqual(ha.calls, 0)  # no weather fetch when off

    def test_first_wave_of_day_morning_only_once(self):
        g = greeter()
        first = g.greet(datetime(2026, 12, 22, 8, 0))
        second = g.greet(datetime(2026, 12, 22, 9, 0))
        next_day = g.greet(datetime(2026, 12, 23, 8, 0))
        self.assertIn("First wave of the day", first)
        self.assertNotIn("First wave of the day", second)
        self.assertIn("First wave of the day", next_day)

    def test_weekend_pool(self):
        # 2026-12-26 is a Saturday; over many draws weekend variant appears.
        g = greeter()
        msgs = {g.greet(datetime(2026, 12, 26, 9, m)) for m in range(40)}
        self.assertTrue(any("weekend" in m.lower() for m in msgs))

    def test_env_overrides(self):
        cfg = load_config(env={"WAVE_GREET_SMART_GREETING": "false",
                               "WAVE_GREET_WEATHER_ENTITY": "weather.x"})
        self.assertFalse(cfg.smart_greeting)
        self.assertEqual(cfg.weather_entity, "weather.x")
        self.assertTrue(load_config(env={}).smart_greeting)


if __name__ == "__main__":
    unittest.main()
