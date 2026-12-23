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
    nose_y: float | None = None   # head-height gate + debug geometry
    nose_x: float | None = None
    body_x: float | None = None   # shoulder-centre: continuity/pan gates
    body_y: float | None = None
    shoulder_width: float | None = None  # amplitude scale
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
    # False positive 2026-12-23 14:10 IST: neighbours walking past,
    # nobody waved, passed at raised=0.50 exactly. His real wave the
    # same day scored raised=0.88. Segment search finds the burst, so
    # the fraction can be strict without diluting real waves.
    min_raised_fraction: float = 0.60
    early_min_raised_fraction: float = 0.65  # early exit = stricter
    # Head-height gate: real wave min wrist_y 0.51 vs nose_y 0.50
    # (diff 0.01); false positive 0.35 vs 0.29 (diff 0.06, wrist
    # below chin). Require wrist near nose level for a share of the
    # segment. Skipped only when nose landmarks are absent.
    nose_tolerance: float = 0.045   # wrist_y <= nose_y + this = head height
    min_head_fraction: float = 0.35
    # Swing must be meaningful for body size: at least this fraction
    # of shoulder width per leg (when width known), not just pixels.
    amplitude_shoulder_ratio: float = 0.30
    # Pose identity switch (single-person model jumping between
    # neighbours) / camera whip: body-centre jump between samples
    # splits the segment; sustained body velocity above this is
    # pan/passing traffic, not a stationary waver.
    max_body_jump: float = 0.12
    max_body_velocity: float = 0.35  # frame widths per second, median
    min_visibility: float = 0.5
    smoothing: int = 2  # low-fps friendly (live starvation fix)              # moving-average window for wrist_x


@dataclass
class WaveResult:
    is_wave: bool
    reversals: int = 0
    raised_fraction: float = 0.0
    head_fraction: float = 0.0
    body_velocity: float = 0.0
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


def _body_xy(s: Sample):
    if s.body_x is not None and s.body_y is not None:
        return s.body_x, s.body_y
    if s.shoulder_x is not None:
        return s.shoulder_x, s.shoulder_y
    if s.hip_x is not None and s.hip_y is not None:
        return s.hip_x, s.hip_y
    return None


def _median(values):
    if not values:
        return 0.0
    v = sorted(values)
    return v[len(v) // 2] if len(v) % 2 else (v[len(v)//2 - 1] + v[len(v)//2]) / 2


def _evaluate_segment(segment: list[Sample], cfg: WaveConfig,
                      early: bool = False) -> WaveResult:
    raised_fraction = (sum(1 for s in segment if _is_raised(s, cfg))
                       / len(segment))
    nose_samples = [s for s in segment if s.nose_y is not None]
    head_fraction = (sum(1 for s in nose_samples
                         if s.wrist_y <= s.nose_y + cfg.nose_tolerance)
                     / len(nose_samples)) if nose_samples else 0.0
    # Pan/tilt tracking cameras shift every landmark together during
    # the wave (real video 2026-12-23); wrist x relative to shoulder
    # x cancels that drift so reversals survive. Fallback absolute.
    if all(s.shoulder_x is not None for s in segment):
        raw_xs = [s.wrist_x - s.shoulder_x for s in segment]
    else:
        raw_xs = [s.wrist_x for s in segment]
    xs = _smooth(raw_xs, cfg.smoothing)
    widths = [s.shoulder_width for s in segment
              if s.shoulder_width and s.shoulder_width > 0]
    required_amp = cfg.min_amplitude
    if widths:
        required_amp = max(required_amp,
                           cfg.amplitude_shoulder_ratio * _median(widths))
    reversals, max_amp = count_reversals(xs, required_amp)
    velocities = []
    for a, b in zip(segment, segment[1:]):
        pa, pb = _body_xy(a), _body_xy(b)
        dt = b.t - a.t
        if pa and pb and dt > 0:
            velocities.append(((pb[0]-pa[0])**2 + (pb[1]-pa[1])**2) ** 0.5 / dt)
    body_velocity = _median(velocities)
    base = dict(reversals=reversals, raised_fraction=raised_fraction,
                head_fraction=head_fraction, body_velocity=body_velocity,
                max_amplitude=max_amp)
    threshold = (max(cfg.min_raised_fraction, cfg.early_min_raised_fraction)
                 if early else cfg.min_raised_fraction)
    if raised_fraction < threshold:
        return WaveResult(False, **base,
                          reason="wrist not raised (shoulder or bent-elbow)")
    # Head-height gate only when nose data actually present in most
    # of the segment (production pose always provides it).
    if len(nose_samples) >= max(3, len(segment) // 2) \
            and head_fraction < cfg.min_head_fraction:
        return WaveResult(False, **base,
                          reason="wrist below head height (nose gate)")
    if velocities and body_velocity > cfg.max_body_velocity:
        return WaveResult(False, **base,
                          reason="body/pan velocity too high "
                                 "(passing traffic, not a waver)")
    if reversals < cfg.min_reversals:
        return WaveResult(False, **base,
                          reason=f"only {reversals} reversal(s), "
                                 f"need {cfg.min_reversals}")
    return WaveResult(True, **base, reason="wave detected")


def _continuity_runs(samples: list[Sample],
                     cfg: WaveConfig) -> list[list[Sample]]:
    """Split where body centre jumps: single-person pose switching
    identity between neighbours must not stitch two people's arms
    into one wave. A real wave after the switch still counts."""
    runs, current = [], []
    for s in samples:
        if current:
            prev = current[-1]
            pa, pb = _body_xy(prev), _body_xy(s)
            dt = s.t - prev.t
            if pa and pb and 0 < dt < 1.0:
                jump = ((pb[0]-pa[0])**2 + (pb[1]-pa[1])**2) ** 0.5
                if jump > cfg.max_body_jump:
                    runs.append(current)
                    current = []
        current.append(s)
    if current:
        runs.append(current)
    return runs


def detect_wave(samples: list[Sample], cfg: WaveConfig | None = None,
                early: bool = False) -> WaveResult:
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

    best_negative: WaveResult | None = None
    for usable_run in _continuity_runs(usable, cfg):
        if len(usable_run) < 5:
            continue
        starts = {0}
        rises = []
        for i, s in enumerate(usable_run):
            if _is_raised(s, cfg) and (i == 0 or not _is_raised(usable_run[i - 1], cfg)):
                starts.add(i)
                rises.append(i)
        latest = usable_run[-1].t
        for window in (2.5, 3.5, 5.0):
            for i, s in enumerate(usable_run):
                if s.t >= latest - window:
                    starts.add(i)
                    break
        # Candidate segments: suffixes PLUS each raised burst bounded
        # by the hand coming down (burst-pause-burst not diluted).
        segments = {(s, len(usable_run)) for s in starts}
        for start in rises:
            end = start
            while end < len(usable_run) and _is_raised(usable_run[end], cfg):
                end += 1
            segments.add((start, min(len(usable_run), end + 2)))
        for start, end in sorted(segments):
            segment = usable_run[start:end]
            if len(segment) < 5:
                continue
            result = _evaluate_segment(segment, cfg, early=early)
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
                            cfg: WaveConfig | None = None,
                            early: bool = False) -> WaveResult:
    """Wave with either hand counts. Returns the first positive, else the
    more informative negative."""
    results = [detect_wave(left, cfg, early=early),
               detect_wave(right, cfg, early=early)]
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
        [s for s in right if s.t >= cutoff], cfg, early=True)
    return result if result.is_wave else None
