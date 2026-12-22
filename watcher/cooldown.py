"""Greeting cooldown: one wave = one greeting, then quiet for a while."""
from __future__ import annotations

import time


class Cooldown:
    def __init__(self, seconds: float, clock=time.monotonic):
        self.seconds = max(0.0, float(seconds))
        self._clock = clock
        self._last_fired: float | None = None

    def ready(self) -> bool:
        if self._last_fired is None:
            return True
        return (self._clock() - self._last_fired) >= self.seconds

    def remaining(self) -> float:
        if self._last_fired is None:
            return 0.0
        return max(0.0, self.seconds - (self._clock() - self._last_fired))

    def fire(self) -> bool:
        """Record a greeting if allowed. Returns True if it may proceed."""
        if not self.ready():
            return False
        self._last_fired = self._clock()
        return True
