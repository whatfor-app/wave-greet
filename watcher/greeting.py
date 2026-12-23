"""Smart greeting: time-of-day phrasing, first wave of the day, weekend
flavour. Context matters: the camera is outside the main door, so a
wave usually means arriving home — outside weather is only spoken on
the first wave of a morning (leaving / starting the day). Arrival
greetings instead mention indoor temperature when HA has a climate.*
entity with current_temperature. Zero extra setup: entities are
auto-discovered from HA states, and every failure falls back silently
to a plain greeting so Alexa always speaks. Disable with
WAVE_GREET_SMART_GREETING=false (old greeting_template behaviour)."""
from __future__ import annotations

import logging
import random
import re
import time
from datetime import datetime

log = logging.getLogger("wave-greet.greeting")

# Bands: (start_hour_inclusive, end_hour_exclusive); night wraps midnight.
BANDS = ("morning", "afternoon", "evening", "night")

VARIANTS: dict[str, list[str]] = {
    "morning": [
        "Good morning, {name}. It's {time}.",
        "Morning, {name}! Secret handshake received — it's {time}.",
        "Good morning, {name}. Lovely to see you at {time}.",
        "Rise and shine, {name}. It's {time}.",
    ],
    "afternoon": [
        "Good afternoon, {name}. It's {time}.",
        "Afternoon, {name}! It's {time}.",
        "Good afternoon, {name}. Nice wave — secret handshake accepted, it's {time}.",
        "Hello, {name}. It's {time} this afternoon.",
    ],
    "evening": [
        "Good evening, {name}. It's {time}.",
        "Evening, {name}! Secret handshake accepted — it's {time}.",
        "Welcome home, {name}. One of us is home — it's {time}.",
        "Good evening, {name}. Nice to see you at {time}.",
    ],
    "night": [
        "Good night, {name}. It's {time}.",
        "Still up, {name}? It's {time}.",
        "Hello, night owl. It's {time}, {name}.",
        "Welcome home, {name}. Secret handshake at this hour — it's {time}.",
    ],
}

# Extra pool members only on Sat/Sun (morning/afternoon).
WEEKEND_VARIANTS: dict[str, list[str]] = {
    "morning": ["Good morning, {name}. Happy weekend — it's {time}."],
    "afternoon": ["Good afternoon, {name}. Enjoying the weekend? It's {time}."],
}

# Bedroom/second-Echo alert: the wave IS the secret handshake —
# only the household knows it, so the waver is family. Warm and
# personal, but never a name: anyone in the household may wave.
WAVE_ALERT_VARIANTS = [
    "Secret handshake at the gate — one of us is home!",
    "The wave! One of ours is at the gate.",
    "Secret handshake received — family at the front gate!",
    "That's our wave — one of us is outside the main door!",
]


def wave_alert_message(index: int = 0) -> str:
    return WAVE_ALERT_VARIANTS[index % len(WAVE_ALERT_VARIANTS)]


def render_template(template: str, name: str, time_str: str) -> str:
    """Render {name}/{time}; blank name drops the name cleanly
    ("Welcome home, {name}." -> "Welcome home.") so the default
    greeting assumes nobody in particular is waving."""
    name = (name or "").strip()
    if name:
        return template.format(name=name, time=time_str)
    text = re.sub(r",\s*\{name\}", "", template)
    text = re.sub(r"\s*\{name\}\s*", " ", text)
    text = re.sub(r"\s+([.!?])", r"\1", text)
    return text.format(name="", time=time_str).strip()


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


def indoor_clause(state: dict | None) -> str | None:
    """Spoken clause from an HA climate entity state dict, or None.
    e.g. "26 degrees inside". Only from a real current_temperature
    attribute — never invented."""
    if not state:
        return None
    if str(state.get("state") or "").strip().lower() in (
            "", "unknown", "unavailable"):
        return None
    temp = (state.get("attributes") or {}).get("current_temperature")
    if not isinstance(temp, (int, float)):
        return None
    return f"{round(temp)} degrees inside"


def find_climate_state(states: list) -> dict | None:
    """First usable climate.* entity from GET /api/states payload."""
    for entry in states or []:
        if not isinstance(entry, dict):
            continue
        entity = str(entry.get("entity_id") or "")
        if entity.startswith("climate.") and indoor_clause(entry):
            return entry
    return None


class SmartGreeter:
    """Stateful greeting builder: no-repeat rotation, first-of-day,
    30-minute HA-context cache (outside weather + indoor temperature
    from one GET /api/states). `ha` needs get_states()/get_state_dict()
    (see HAClient); any exception there is swallowed."""

    def __init__(self, cfg, ha=None, rng: random.Random | None = None,
                 clock=time.monotonic):
        self.cfg = cfg
        self.ha = ha
        self.rng = rng or random.Random()
        self.clock = clock
        self._last_template: str | None = None
        self._last_greeting_date = None
        self._context: tuple[str | None, str | None] = (None, None)
        self._weather_entity: str = getattr(cfg, "weather_entity", "") or ""
        self._context_expires = 0.0

    # -- HA context (weather + indoor) --------------------------------
    def _fetch_context(self) -> tuple[str | None, str | None]:
        """(outside weather clause, indoor clause) from one states fetch."""
        if self.ha is None:
            return (None, None)
        timeout = 1.5  # greeting must never wait on HA context
        states = self.ha.get_states(timeout=timeout)
        if self._weather_entity:
            state = next(
                (s for s in states or []
                 if isinstance(s, dict)
                 and s.get("entity_id") == self._weather_entity), None)
            if state is None:  # override not in states: ask HA directly
                state = self.ha.get_state_dict(self._weather_entity,
                                               timeout=timeout)
        else:
            state = find_weather_state(states)
            if state:
                self._weather_entity = state["entity_id"]
                log.info("weather entity auto-discovered: %s",
                         self._weather_entity)
        climate = find_climate_state(states)
        if climate:
            log.info("climate entity auto-discovered: %s",
                     climate["entity_id"])
        return (weather_clause(state), indoor_clause(climate))

    def context(self) -> tuple[str | None, str | None]:
        now = self.clock()
        if now < self._context_expires:
            return self._context
        try:
            ctx = self._fetch_context()
        except Exception as exc:  # fail silent: greeting still speaks
            log.info("HA context unavailable (%s); greeting without it",
                     exc)
            ctx = (None, None)
        self._context = ctx
        cache_s = getattr(self.cfg, "weather_cache_seconds", 1800)
        # Cache failures briefly too, so a broken HA setup doesn't add
        # latency to every greeting.
        self._context_expires = now + (cache_s if any(ctx) else 300)
        return ctx

    def weather(self) -> str | None:
        return self.context()[0]

    # -- greeting -----------------------------------------------------
    def greet(self, now: datetime | None = None) -> str:
        now = now or datetime.now()
        if not getattr(self.cfg, "smart_greeting", True):
            return render_template(
                self.cfg.greeting_template, self.cfg.greeting_name,
                now.strftime("%I:%M %p").lstrip("0"))

        band = band_for_hour(now.hour)
        pool = list(VARIANTS[band])
        if now.weekday() >= 5:  # Sat/Sun flavour
            pool += WEEKEND_VARIANTS.get(band, [])
        choices = [t for t in pool if t != self._last_template] or pool
        template = self.rng.choice(choices)
        self._last_template = template
        message = render_template(
            template, self.cfg.greeting_name,
            now.strftime("%I:%M %p").lstrip("0"))

        first_today = self._last_greeting_date != now.date()
        self._last_greeting_date = now.date()
        outside, inside = self.context()
        extras = []
        if first_today and band in ("morning", "afternoon"):
            extras.append("First wave of the day.")
        if first_today and band == "morning":
            # Leaving / starting the day: outside weather is useful.
            if outside:
                extras.append(f"It's {outside}.")
        elif inside:
            # Arriving home from outside: he knows the outside temp;
            # indoor temperature is the useful context.
            extras.append(f"It's {inside}.")
        candidate = " ".join([message] + extras)
        # Keep it short enough to speak comfortably.
        if len(candidate.split()) <= 25:
            return candidate
        if extras and len((message + " " + extras[-1]).split()) <= 25:
            return message + " " + extras[-1]
        return message
