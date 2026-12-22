"""Wave detection from wrist trajectories. Pure logic, no model dependency.

A wave = wrist raised above the shoulder AND horizontal oscillation with
>= min_reversals direction reversals, each swing covering at least
min_amplitude (normalised image coordinates, x/y in 0..1, y grows downward).

This is gesture detection only. No face recognition, no identity templates:
the wave itself is the intentional "it's me" signal.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Sample:
    t: float            # seconds, monotonic
    wrist_x: float      # 0..1
    wrist_y: float      # 0..1, smaller = higher in frame
    shoulder_y: float   # 0..1
    visibility: float = 1.0


@dataclass
class WaveConfig:
    raised_margin: float = 0.05     # wrist must be this far above shoulder
    min_reversals: int = 2          # direction changes in x
    min_amplitude: float = 0.04     # min x travel per swing (fraction of width)
    min_raised_fraction: float = 0.6  # fraction of samples that must be raised
    min_visibility: float = 0.5
    smoothing: int = 2  # low-fps friendly (live starvation fix)              # moving-average window for wrist_x


@dataclass
class WaveResult:
    is_wave: bool
    reversals: int = 0
    raised_fraction: float = 0.0
    max_amplitude: float = 0.0
    reason: str = ""


def _smooth(values: list[float], window: int) -> list[float]:
    if window <= 1 or len(values) < window:
        return list(values)
    out = []
    half = window // 2
    for i in range(len(values)):
        lo = max(0, i - half)
        hi = min(len(values), i + half + 1)
        out.append(sum(values[lo:hi]) / (hi - lo))
    return out


def count_reversals(xs: list[float], min_amplitude: float) -> tuple[int, float]:
    """Count direction reversals where each leg travels >= min_amplitude.

    Uses a hysteresis/extremum approach so jitter smaller than
    min_amplitude never registers as a swing.
    """
    if len(xs) < 3:
        return 0, 0.0
    reversals = 0
    max_amp = 0.0
    direction = 0            # +1 moving right, -1 moving left, 0 undecided
    extreme = xs[0]          # most recent turning point candidate
    anchor = xs[0]           # start of current leg
    for x in xs[1:]:
        if direction == 0:
            if x - anchor >= min_amplitude:
                direction = 1
                extreme = x
                max_amp = max(max_amp, x - anchor)
            elif anchor - x >= min_amplitude:
                direction = -1
                extreme = x
                max_amp = max(max_amp, anchor - x)
            continue
        if direction == 1:
            if x > extreme:
                extreme = x
                max_amp = max(max_amp, extreme - anchor)
            elif extreme - x >= min_amplitude:
                reversals += 1
                direction = -1
                anchor = extreme
                extreme = x
        else:  # direction == -1
            if x < extreme:
                extreme = x
                max_amp = max(max_amp, anchor - extreme)
            elif x - extreme >= min_amplitude:
                reversals += 1
                direction = 1
                anchor = extreme
                extreme = x
    return reversals, max_amp


def detect_wave(samples: list[Sample], cfg: WaveConfig | None = None) -> WaveResult:
    cfg = cfg or WaveConfig()
    usable = [s for s in samples if s.visibility >= cfg.min_visibility]
    if len(usable) < 5:
        return WaveResult(False, reason=f"too few usable samples ({len(usable)})")

    raised = sum(1 for s in usable if s.wrist_y < s.shoulder_y - cfg.raised_margin)
    raised_fraction = raised / len(usable)
    if raised_fraction < cfg.min_raised_fraction:
        return WaveResult(False, raised_fraction=raised_fraction,
                          reason="wrist not raised above shoulder")

    xs = _smooth([s.wrist_x for s in usable], cfg.smoothing)
    reversals, max_amp = count_reversals(xs, cfg.min_amplitude)
    if reversals < cfg.min_reversals:
        return WaveResult(False, reversals=reversals,
                          raised_fraction=raised_fraction, max_amplitude=max_amp,
                          reason=f"only {reversals} reversal(s), need {cfg.min_reversals}")
    return WaveResult(True, reversals=reversals, raised_fraction=raised_fraction,
                      max_amplitude=max_amp, reason="wave detected")


def detect_wave_either_hand(left: list[Sample], right: list[Sample],
                            cfg: WaveConfig | None = None) -> WaveResult:
    """Wave with either hand counts. Returns the first positive, else the
    more informative negative."""
    results = [detect_wave(left, cfg), detect_wave(right, cfg)]
    for r in results:
        if r.is_wave:
            return r
    return max(results, key=lambda r: (r.reversals, r.raised_fraction))


def detect_wave_early(left: list[Sample], right: list[Sample],
                      cfg: WaveConfig | None = None,
                      window_seconds: float = 4.0) -> WaveResult | None:
    """Check the trailing window so a wave can fire the instant its 2nd
    reversal lands, instead of after the full watch window. Trailing (not
    whole-window) so hand-down samples from walking in don't dilute the
    raised fraction. Returns the positive result, else None."""
    latest = max((s.t for s in left + right), default=None)
    if latest is None:
        return None
    cutoff = latest - window_seconds
    cfg = cfg or WaveConfig()

    def trim(samples: list[Sample]) -> list[Sample]:
        # Drop hand-down walk-in samples before the hand first rises;
        # otherwise they dilute raised_fraction and delay the greeting.
        window = [s for s in samples if s.t >= cutoff]
        for i, s in enumerate(window):
            if s.wrist_y < s.shoulder_y - cfg.raised_margin:
                return window[i:]
        return window

    result = detect_wave_either_hand(trim(left), trim(right), cfg)
    return result if result.is_wave else None
