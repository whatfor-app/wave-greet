"""Wave detection from wrist trajectories. Pure logic, no model dependency.

A wave = wrist raised (above shoulder, OR bent-elbow: wrist well above
elbow and not far below shoulder) AND horizontal oscillation with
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
    elbow_y: float | None = None  # same-side elbow, for bent-elbow waves
    shoulder_x: float | None = None  # same-side shoulder x: pan-cancel
    hip_x: float | None = None    # same-side hip: tamper bend/linger cues
    hip_y: float | None = None
    nose_y: float | None = None   # debug geometry only
    visibility: float = 1.0


@dataclass
class WaveConfig:
    # Defaults loosened 2026-12-22 after live logs: a real wave scored
    # raised=0.44 (rejected) and the next only fired at the full 8s
    # (raised=0.67). At his camera angle the wrist hovers just above the
    # shoulder line, so a 0.05 margin + 0.6 fraction made him wave a lot.
    raised_margin: float = 0.02     # wrist this far above shoulder = raised
    # Bent-elbow path (live 2026-12-22: reversals=2 but raised=0.00 — a
    # natural bent-elbow wave at a high/angled door camera never puts
    # wrist_y above shoulder_y; a straight arm should NOT be required).
    # Raised also if wrist is well above the elbow (forearm up) and no
    # more than shoulder_tolerance below the shoulder line. Walking
    # arm-swing has wrist BELOW elbow, so it still fails.
    elbow_margin: float = 0.03      # wrist this far above elbow
    shoulder_tolerance: float = 0.15  # max wrist below shoulder (bent path)
    min_reversals: int = 2          # direction changes in x
    min_amplitude: float = 0.03     # min x travel per swing (fraction of width)
    min_raised_fraction: float = 0.5  # fraction of segment samples raised
    min_visibility: float = 0.5
    smoothing: int = 2  # low-fps friendly (live starvation fix)              # moving-average window for wrist_x


@dataclass
class WaveResult:
    is_wave: bool
    reversals: int = 0
    raised_fraction: float = 0.0
    max_amplitude: float = 0.0
    reason: str = ""
    geometry: str = ""  # debug: best wrist/shoulder/elbow/nose y per hand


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


def _is_raised(s: Sample, cfg: WaveConfig) -> bool:
    if s.wrist_y < s.shoulder_y - cfg.raised_margin:
        return True  # classic straight-arm raise
    # Bent-elbow wave: forearm up (wrist well above elbow), wrist around
    # head/chest height even if image geometry keeps it below shoulder_y.
    return (s.elbow_y is not None
            and s.wrist_y <= s.elbow_y - cfg.elbow_margin
            and s.wrist_y <= s.shoulder_y + cfg.shoulder_tolerance)


def _geometry(samples: list[Sample]) -> str:
    """Best (highest) wrist position + body geometry at that instant."""
    if not samples:
        return "geom[none]"
    best = min(samples, key=lambda s: s.wrist_y)
    def fmt(v):
        return "na" if v is None else f"{v:.2f}"
    return (f"geom[min_wrist_y={best.wrist_y:.2f} "
            f"shoulder_y={best.shoulder_y:.2f} "
            f"elbow_y={fmt(best.elbow_y)} nose_y={fmt(best.nose_y)}]")


def _evaluate_segment(segment: list[Sample], cfg: WaveConfig) -> WaveResult:
    raised_fraction = (sum(1 for s in segment if _is_raised(s, cfg))
                       / len(segment))
    # Pan/tilt tracking cameras shift every landmark together during
    # the wave (real video 2026-12-23); wrist x relative to shoulder
    # x cancels that drift so reversals survive. Fallback absolute.
    if all(s.shoulder_x is not None for s in segment):
        raw_xs = [s.wrist_x - s.shoulder_x for s in segment]
    else:
        raw_xs = [s.wrist_x for s in segment]
    xs = _smooth(raw_xs, cfg.smoothing)
    reversals, max_amp = count_reversals(xs, cfg.min_amplitude)
    if raised_fraction < cfg.min_raised_fraction:
        return WaveResult(False, reversals=reversals,
                          raised_fraction=raised_fraction,
                          max_amplitude=max_amp,
                          reason="wrist not raised (shoulder or bent-elbow)")
    if reversals < cfg.min_reversals:
        return WaveResult(False, reversals=reversals,
                          raised_fraction=raised_fraction,
                          max_amplitude=max_amp,
                          reason=f"only {reversals} reversal(s), "
                                 f"need {cfg.min_reversals}")
    return WaveResult(True, reversals=reversals,
                      raised_fraction=raised_fraction,
                      max_amplitude=max_amp, reason="wave detected")


def detect_wave(samples: list[Sample], cfg: WaveConfig | None = None) -> WaveResult:
    """Detect a wave anywhere in the samples.

    Evaluates candidate segments, not just the whole window: hand-down
    walk-in samples (or an earlier brief raise) must not dilute the
    raised fraction of the actual wave. Candidates are the full window,
    suffixes starting where the hand rises, and trailing 2.5/3.5/5s
    suffixes. Any segment passing raised-fraction + reversals is a wave.
    False-positive guard is unchanged in kind: a segment still needs the
    wrist raised (shoulder or bent-elbow path) for >= min_raised_fraction
    of it AND >= min_reversals swings, so walking arm-swing (wrist below elbow),
    raised-static and jitter still fail (see tests)."""
    cfg = cfg or WaveConfig()
    usable = [s for s in samples if s.visibility >= cfg.min_visibility]
    geom = _geometry(usable)
    if len(usable) < 5:
        return WaveResult(False, reason=f"too few usable samples ({len(usable)})",
                          geometry=geom)

    starts = {0}
    rises = []
    for i, s in enumerate(usable):
        if _is_raised(s, cfg) and (i == 0 or not _is_raised(usable[i - 1], cfg)):
            starts.add(i)
            rises.append(i)
    latest = usable[-1].t
    for window in (2.5, 3.5, 5.0):
        for i, s in enumerate(usable):
            if s.t >= latest - window:
                starts.add(i)
                break
    # Candidate segments: suffixes (above) PLUS each raised burst
    # bounded by the hand coming down. Burst-pause-burst over a long
    # watch (real video: repeated waves ~20s) must not dilute the
    # raised fraction of an individual good burst.
    segments = {(s, len(usable)) for s in starts}
    for start in rises:
        end = start
        while end < len(usable) and _is_raised(usable[end], cfg):
            end += 1
        # Include a couple of samples past the fall: the final swing
        # often completes as the hand starts to lower.
        segments.add((start, min(len(usable), end + 2)))

    best_negative: WaveResult | None = None
    for start, end in sorted(segments):
        segment = usable[start:end]
        if len(segment) < 5:
            continue
        result = _evaluate_segment(segment, cfg)
        result.geometry = geom
        if result.is_wave:
            return result
        if (best_negative is None
                or (result.reversals, result.raised_fraction)
                > (best_negative.reversals, best_negative.raised_fraction)):
            best_negative = result
    return best_negative or WaveResult(
        False, reason=f"too few usable samples ({len(usable)})",
        geometry=geom)


def detect_wave_either_hand(left: list[Sample], right: list[Sample],
                            cfg: WaveConfig | None = None) -> WaveResult:
    """Wave with either hand counts. Returns the first positive, else the
    more informative negative."""
    results = [detect_wave(left, cfg), detect_wave(right, cfg)]
    combined = f"L{results[0].geometry} R{results[1].geometry}"
    for r in results:
        if r.is_wave:
            r.geometry = combined
            return r
    best = max(results, key=lambda r: (r.reversals, r.raised_fraction))
    best.geometry = combined
    return best


def detect_wave_early(left: list[Sample], right: list[Sample],
                      cfg: WaveConfig | None = None,
                      window_seconds: float = 5.0) -> WaveResult | None:
    """Check the trailing window so a wave can fire the instant its 2nd
    reversal lands, instead of after the full watch window.

    detect_wave() segment-searches inside the window (suffix from where
    the hand rises, trailing 2.5/3.5/5s), so hand-down walk-in samples
    no longer dilute the raised fraction and delay the greeting — the
    live failure on 2026-12-22, where a wave only fired at the full 8s.
    Returns the positive result, else None."""
    latest = max((s.t for s in left + right), default=None)
    if latest is None:
        return None
    cutoff = latest - window_seconds
    result = detect_wave_either_hand(
        [s for s in left if s.t >= cutoff],
        [s for s in right if s.t >= cutoff], cfg)
    return result if result.is_wave else None
