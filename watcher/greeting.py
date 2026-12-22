"""Smart greeting v2: time-of-day phrasing, optional HA weather, first
wave of the day, weekend flavour. Zero extra setup: weather entity is
auto-discovered from HA, and every failure falls back silently to a
plain greeting so Alexa always speaks. Disable with
WAVE_GREET_SMART_GREETING=false (old greeting_template behaviour)."""
from __future__ import annotations

import logging
import random
import time
from datetime import datetime

log = logging.getLogger("wave-greet.greeting")

# Bands: (start_hour_inclusive, end_hour_exclusive); night wraps midnight.
BANDS = ("morning", "afternoon", "evening", "night")

VARIANTS: dict[str, list[str]] = {
    "morning": [
        "Good morning, {name}. It's {time}.",
        "Morning, {name}! It's {time}.",
        "Good morning, {name}. Lovely to see you at {time}.",
        "Rise and shine, {name}. It's {time}.",
    ],
    "afternoon": [
        "Good afternoon, {name}. It's {time}.",
        "Afternoon, {name}! It's {time}.",
        "Good afternoon, {name}. Nice wave — it's {time}.",
        "Hello, {name}. It's {time} this afternoon.",
    ],
    "evening": [
        "Good evening, {name}. It's {time}.",
        "Evening, {name}! It's {time}.",
        "Welcome home, {name}. It's {time}.",
        "Good evening, {name}. Nice to see you at {time}.",
    ],
    "night": [
        "Good night, {name}. It's {time}.",
        "Still up, {name}? It's {time}.",
        "Hello, night owl. It's {time}, {name}.",
        "Welcome home, {name}. It's {time}.",
    ],
}

# Extra pool members only on Sat/Sun (morning/afternoon).
WEEKEND_VARIANTS: dict[str, list[str]] = {
    "morning": ["Good morning, {name}. Happy weekend — it's {time}."],
    "afternoon": ["Good afternoon, {name}. Enjoying the weekend? It's {time}."],
}

# HA weather condition -> spoken adjective.
CONDITIONS = {
    "clear-night": "clear", "sunny": "sunny", "partlycloudy": "partly cloudy",
    "cloudy": "cloudy", "fog": "foggy", "rainy": "rainy",
    "pouring": "pouring with rain", "snowy": "snowy",
    "snowy-rainy": "sleety", "hail": "hailing", "lightning": "stormy",
    "lightning-rainy": "stormy with rain", "windy": "windy",
    "windy-variant": "windy", "exceptional": "unusual",
}


def band_for_hour(hour: int) -> str:
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 22:
        return "evening"
    return "night"


def weather_clause(state: dict | None) -> str | None:
    """Spoken clause from an HA weather entity state dict, or None.
    e.g. "24 degrees and clear outside"."""
    if not state:
        return None
    condition = str(state.get("state") or "").strip().lower()
    if condition in ("", "unknown", "unavailable"):
        condition = ""
    attrs = state.get("attributes") or {}
    temp = attrs.get("temperature")
    parts = []
    if isinstance(temp, (int, float)):
        parts.append(f"{round(temp)} degrees")
    spoken = CONDITIONS.get(condition, condition.replace("-", " "))
    if spoken:
        parts.append(spoken)
    if not parts:
        return None
    return " and ".join(parts) + " outside"


def find_weather_state(states: list) -> dict | None:
    """First usable weather.* entity from GET /api/states payload."""
    for entry in states or []:
        if not isinstance(entry, dict):
            continue
        entity = str(entry.get("entity_id") or "")
        if entity.startswith("weather.") and weather_clause(entry):
            return entry
    return None


class SmartGreeter:
    """Stateful greeting builder: no-repeat rotation, first-of-day,
    30-minute weather cache. `ha` needs get_states()/get_state_dict()
    (see HAClient); any exception there is swallowed."""

    def __init__(self, cfg, ha=None, rng: random.Random | None = None,
                 clock=time.monotonic):
        self.cfg = cfg
        self.ha = ha
        self.rng = rng or random.Random()
        self.clock = clock
        self._last_template: str | None = None
        self._last_greeting_date = None
        self._weather_clause: str | None = None
        self._weather_entity: str = getattr(cfg, "weather_entity", "") or ""
        self._weather_expires = 0.0

    # -- weather ------------------------------------------------------
    def _fetch_weather(self) -> str | None:
        if self.ha is None:
            return None
        timeout = 1.5  # greeting must never wait on weather
        if self._weather_entity:
            state = self.ha.get_state_dict(self._weather_entity,
                                           timeout=timeout)
        else:
            state = find_weather_state(
                self.ha.get_states(timeout=timeout))
            if state:
                self._weather_entity = state["entity_id"]
                log.info("weather entity auto-discovered: %s",
                         self._weather_entity)
        return weather_clause(state)

    def weather(self) -> str | None:
        now = self.clock()
        if now < self._weather_expires:
            return self._weather_clause
        try:
            clause = self._fetch_weather()
        except Exception as exc:  # fail silent: greeting still speaks
            log.info("weather unavailable (%s); greeting without it", exc)
            clause = None
        self._weather_clause = clause
        cache_s = getattr(self.cfg, "weather_cache_seconds", 1800)
        # Cache failures briefly too, so a broken HA weather setup
        # doesn't add latency to every greeting.
        self._weather_expires = now + (cache_s if clause else 300)
        return clause

    # -- greeting -----------------------------------------------------
    def greet(self, now: datetime | None = None) -> str:
        now = now or datetime.now()
        if not getattr(self.cfg, "smart_greeting", True):
            return self.cfg.greeting_template.format(
                name=self.cfg.greeting_name,
                time=now.strftime("%I:%M %p").lstrip("0"))

        band = band_for_hour(now.hour)
        pool = list(VARIANTS[band])
        if now.weekday() >= 5:  # Sat/Sun flavour
            pool += WEEKEND_VARIANTS.get(band, [])
        choices = [t for t in pool if t != self._last_template] or pool
        template = self.rng.choice(choices)
        self._last_template = template
        message = template.format(
            name=self.cfg.greeting_name,
            time=now.strftime("%I:%M %p").lstrip("0"))

        first_today = self._last_greeting_date != now.date()
        self._last_greeting_date = now.date()
        clause = self.weather()
        extras = []
        if first_today and band in ("morning", "afternoon"):
            extras.append("First wave of the day.")
        if clause:
            extras.append(f"It's {clause}.")
        candidate = " ".join([message] + extras)
        # Keep it short enough to speak comfortably.
        if len(candidate.split()) <= 25:
            return candidate
        return message + (f" It's {clause}." if clause else "")
