"""Tamper guard: shoe-rack / dustbin interaction alert (MVP).

What this detects, honestly: a person *interacting* with a configured
zone (wrist reach-in, bend/low-reach at the zone, lingering at the
zone) with NO secret-handshake wave in the same episode or within
+-3 minutes. It does not detect what they did (took vs placed a shoe),
and it does not detect the rack/dustbin having moved — on a pan/tilt
tracking camera that needs a park-position comparison (Phase 2, see
TAMPER_DESIGN.md). The Telegram photo shows the rest; the caption says
"interacting", never "stealing".

Known geometry this is tuned for (his Tapo feed, 2026-12-23): high
angle corridor, camera auto-pans/tilts to keep the person near frame
centre, shoe racks along the wall, dustbin near the door, person
walks the corridor length toward the door. Consequences baked in:

- Absolute pixel zones drift: when the camera pans to follow the
  person, the background (and zones) move opposite. So zone geometry
  is anchored by estimating background shift between sampled frames
  (~2 fps on a 320px grey copy) and translating the zone polygons by
  the accumulated shift. Frames where estimation fails are
  "unanchored": reach-in from them never scores, and pose-relative
  signals from them are capped below the alert threshold.

Camera-motion estimation (general method, not tuned to any one
clip): a pan/tilt tracking camera produces a dominant *translation*
of the background between close samples, so two independent
translation estimators are combined, cheapest trustworthy first:

1. ORB feature matching (primary when the scene has texture): the
   median matched displacement rejects the moving person, who is a
   minority of features. Confidence combines consensus *fraction*
   with *absolute* inlier count (see anchor_confidence) — a low
   fraction with dozens of agreeing features is still evidence, and
   8/8 inliers on a plain wall is not 100% certainty. A lowered FAST
   threshold raises recall in feature-poor scenes; the consensus
   confidence, not the detector, guards precision.
2. Phase correlation (cv2.phaseCorrelate, fallback when ORB is
   weak): a global Fourier method needing no keypoints, so plain
   walls / night IR that starve ORB still yield a shift from floor
   tiles, door edges and other large structure. It is robust to
   global illumination change, and a Hann window downweights frame
   edges (including fixed camera overlays, which otherwise vote for
   zero shift). Its peak response (0..1) is mapped with sqrt onto
   the same confidence scale; response is peak sharpness, not a
   probability. When ORB and phase estimates agree, confidence is
   boosted (two independent estimators concurring); when ORB is
   already strong, phase is not even run (CPU cap on the NAS).

Rejected alternatives: ECC alignment (iterative, convergence-prone,
CPU-heavy for a translation-dominant problem) and sparse optical
flow (needs the same corners whose absence breaks ORB, and tracks
person points happily). CLAHE preprocessing was also skipped: it
amplifies sensor noise and overlays, while phase correlation is
already illumination-robust.

Limits, honestly: translation is an approximation — pan/tilt also
rotates/scales/perspectives the scene, periodic structures (tiles)
can split the phase peak, and a person filling the frame
contaminates both estimators. Those failures mostly show up as low
confidence, which is the point: confidence gates scoring (>=0.45)
and bare-threshold alerting (>=0.60). On estimation failure the
reference frame is refreshed to the current frame (visual-odometry
style) so one bad interval cannot poison the rest of the episode
with ever-growing drift vs a stale reference; the motion lost in
the gap is paid for with a confidence discount on the next success.
- Person-centred framing makes pose-relative cues stable: the person
  is near centre, so "hand at/below hip + body adjacent to zone" and
  "body stationary near zone" survive pan even when anchoring drops.
  Those are the bend/linger signals.
- Walking the corridor past the racks must not score: brief wrist
  entries never alert (live false alerts 2026-12-23: 0.4s reach-in
  x2, zones drawn on empty floor, person far away). Reach needs the
  body adjacent to the shifted zone plus sustained wrist-in-zone, or
  a reach+bend / bend+linger combination; bend needs a low hand held
  at the zone, linger needs near-stationary dwell. The alert photo
  must be an evidence frame with the person adjacent to the zone.
  Anchor confidence then decides by strength: a bare-threshold
  score (4) needs high confidence (>=0.60) or it is log-only
  would-alert, but a *strong* score (>=5, i.e. multiple sustained
  signals combined — reach+bend+linger, sustained reach+bend, ...)
  alerts even at 0% anchor confidence, with the caption saying so.
  Rationale: strong scores cannot be produced by the brief-entry
  false shapes (they score 0), reach points inside a strong score
  were earned while anchoring was proven, bend/linger are
  pose-relative and pan-stable, and the adjacent-person photo lets
  the human verify. A 0% confidence reading late in an episode
  (plain walls, fast pan) must not veto that evidence; equally, a
  bare 4 on untrusted geometry stays log-only.

Alerting: direct Telegram Bot API sendPhoto (bot is standalone, not in
HA). Token + chat_id come from CasaOS env only, are never logged, and
never appear in the repo. No Telegram env = log-only would-alert —
the safe calibration-week default. Dry-run also logs only.

Failure isolation: every leg here is wrapped; a Telegram/ORB/encode
failure logs and never touches greeting / bedroom alert / camera show.
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import datetime

log = logging.getLogger("wave-greet.tamper")

# Scoring, retuned after live false alerts 2026-12-23 15:52/18:16
# (reach-in x2 totalling 0.4s alerted; person far from the drawn
# zone). Brief entries alone NEVER alert: entries award no points.
# Alert needs sustained reach (>=2s wrist in zone, body adjacent),
# or a combination: partial reach (>=0.8s) + bend, or bend + linger.
POINTS_REACH = 2             # partial reach, >= REACH_MIN_SECONDS
POINTS_REACH_SUSTAINED = 2   # extra at >= REACH_SUSTAINED_SECONDS
POINTS_BEND = 2
POINTS_LINGER = 2
ALERT_THRESHOLD = 4
# Pose-relative (unanchored) evidence can contribute but never alert
# alone: cap its total below threshold.
UNANCHORED_CAP = ALERT_THRESHOLD - 1

REACH_MIN_SECONDS = 0.8       # partial-reach points at this total
REACH_SUSTAINED_SECONDS = 2.0  # sustained reach alerts on its own
BEND_MIN_SECONDS = 2.0        # low hand at zone held this long
LINGER_MIN_SECONDS = 8.0      # near-stationary at zone this long
LINGER_MAX_DRIFT = 0.05       # body-centre movement over linger window
ZONE_ADJACENCY_MARGIN = 0.08  # body centre within zone bbox + margin
# Anchor quality: moderate confidence may score reach, but a
# bare-threshold Telegram alert needs high confidence on the
# evidence frame. A strong score (>= STRONG_ALERT_SCORE: multiple
# sustained signals combined) alerts at any confidence, captioned
# as low-confidence — see module docstring. Scoring gate unchanged:
# unanchored / low-confidence reach still never scores.
MIN_ANCHOR_CONFIDENCE = 0.45
ALERT_ANCHOR_CONFIDENCE = 0.60
STRONG_ALERT_SCORE = ALERT_THRESHOLD + 1
# ORB consensus: inliers within this normalised displacement of the
# (refined) median. 0.02 was too tight for pan+tilt perspective
# spread across a corridor (true background displacement varies
# with depth); 0.03 is still small vs zone widths (0.12-0.29).
INLIER_TOLERANCE = 0.03
# Absolute-evidence scale for anchor_confidence: this many agreeing
# features count as full absolute evidence.
FULL_EVIDENCE_INLIERS = 24
HANDSHAKE_WINDOW_SECONDS = 180.0   # +-3 min family exemption
# Pose-relative interaction path (live miss 2026-12-24): a pan/tilt
# tracking camera centres the person, so park-frame zones can be
# perfectly anchored (conf 1.00) yet never adjacent to the tracked
# body — cabinet starts off-frame in park view and lands centre in
# tracked framing. Zone geometry alone therefore starves reach/
# bend/linger. General second path, pan-invariant by construction:
# sustained deep low hand + bent torso + near-stationary body +
# rummaging wrist, all pose-relative. Thresholds separate rummage
# from walk-past arm swing (wrist ~hip+0.08, upright, body moving),
# resting hand at side (wrist just below hip, upright, still wrist)
# and brief brushes/pauses (duration).
# Live short test 2026-12-24 13:13: pose_interaction=4.3s vs a
# 4.5s bar. A real short cabinet/dustbin interaction is ~4s; the
# bar sits at 3.8s effective (span + one sample-coverage credit,
# see _observe_pose_interaction) so ~4s alerts while a 3s pause
# and a 3.5s shape stay silent. Density + wrist-range + stillness
# gates, not duration alone, separate rummage from pauses.
POSE_INTERACTION_MIN_SECONDS = 3.6  # evidence-integrator peak
POSE_SAMPLE_CREDIT_MAX = 0.35    # one frame's coverage at low fps
POSE_DENSITY_MIN = 0.55          # qualifying fraction of run span
POSE_DEEP_HAND_BELOW_HIP = 0.12   # wrist_y >= hip_y + this
POSE_BENT_TORSO_MAX = 0.20        # hip_y - shoulder_y <= this (bent)
POSE_STILL_RADIUS = 0.12          # tracked centre hunts under pan
POSE_GAP_RESET_SECONDS = 2.5      # non-qualifying gap closing a run
POSE_QUALIFYING_MIN_SECONDS = 2.0  # qualifying density within span
POSE_HAND_BELOW_SHOULDER = 0.12   # interaction band top
POSE_HAND_ABOVE_HIP_MAX = 0.25    # wrist_y <= hip_y + this
POSE_WRIST_OFFSET_MIN = 0.08      # |wrist_x-hip_x| reaching sideways
POSE_WRIST_RANGE_MIN = 0.03       # rummaging wrist travel in run
DEFAULT_COOLDOWN_SECONDS = 600.0   # 10 min between tamper alerts

# Default zones recalibrated 2026-12-23 from his alert photos: in
# park-ish framing the shoe-rack cabinet is bottom-LEFT and the
# small green dustbin sits centre-left at the bottom, beside it.
# The old defaults were huge (rack 0.02-0.38 x 0.45-0.95, dustbin
# right-of-centre 0.62-0.86) and covered empty floor/wall, which
# is exactly what the false-alert photos showed. These are still a
# starting point: MUST be calibrated from an empty park snapshot
# (README: Tamper guard calibration); env zones override.
DEFAULT_ZONES = [
    {"name": "shoe_rack",
     "polygon": [[0.01, 0.62], [0.30, 0.62], [0.30, 0.98], [0.01, 0.98]]},
    {"name": "dustbin",
     "polygon": [[0.30, 0.70], [0.42, 0.70], [0.42, 0.98], [0.30, 0.98]]},
]
DEFAULT_ZONES_JSON = json.dumps(DEFAULT_ZONES)


@dataclass(frozen=True)
class Zone:
    name: str
    polygon: tuple  # tuple[(x, y), ...] normalised 0..1, park framing

    def shifted(self, dx: float, dy: float) -> tuple:
        return tuple((x + dx, y + dy) for x, y in self.polygon)

    def bbox(self, dx: float = 0.0, dy: float = 0.0):
        xs = [p[0] + dx for p in self.polygon]
        ys = [p[1] + dy for p in self.polygon]
        return min(xs), min(ys), max(xs), max(ys)


def parse_zones(raw: str) -> list[Zone]:
    """Parse WAVE_GREET_TAMPER_ZONES JSON. Raises ValueError with a
    human message on any problem (config validation surfaces it)."""
    raw = (raw or "").strip()
    if not raw:
        return [Zone(z["name"], tuple(tuple(p) for p in z["polygon"]))
                for z in DEFAULT_ZONES]
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"tamper_zones is not valid JSON: {exc}") from exc
    if not isinstance(data, list) or not data:
        raise ValueError("tamper_zones must be a non-empty JSON list")
    zones = []
    seen = set()
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"tamper_zones[{i}] must be an object")
        name = str(item.get("name", "")).strip()
        if not name:
            raise ValueError(f"tamper_zones[{i}] needs a name")
        if name in seen:
            raise ValueError(f"tamper_zones has duplicate name {name!r}")
        seen.add(name)
        poly_raw = item.get("polygon")
        if not isinstance(poly_raw, list) or len(poly_raw) < 3:
            raise ValueError(
                f"tamper_zones[{i}] ({name}) polygon needs >= 3 points")
        polygon = []
        for j, point in enumerate(poly_raw):
            if (not isinstance(point, (list, tuple)) or len(point) != 2):
                raise ValueError(
                    f"tamper_zones[{i}] point {j} must be [x, y]")
            try:
                x, y = float(point[0]), float(point[1])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"tamper_zones[{i}] point {j} is not numeric") from exc
            if not (math.isfinite(x) and math.isfinite(y)
                    and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(
                    f"tamper_zones[{i}] point {j} must be within 0..1")
            polygon.append((x, y))
        zones.append(Zone(name, tuple(polygon)))
    return zones


def point_in_polygon(x: float, y: float, polygon) -> bool:
    """Ray-casting point-in-polygon, normalised coordinates."""
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


def anchor_confidence(inlier_count: int, total: int) -> float:
    """Confidence from ORB consensus: fraction AND absolute count.

    sqrt(fraction * min(1, inliers / FULL_EVIDENCE_INLIERS)).
    Fraction alone (the old semantics) failed both ways: dozens of
    agreeing features at a low fraction read as ~0 when night-IR /
    fast-pan / person-dominated frames scatter the rest, while 8/8
    inliers on a plain wall read as 1.0. Now e.g. 30/100 -> 0.55
    (scoring-grade), 8/8 -> 0.58 (not alert-grade), 40/50 -> 0.89.
    This is evidence strength on a 0..1 scale, not a probability."""
    if total <= 0 or inlier_count <= 0:
        return 0.0
    fraction = inlier_count / total
    absolute = min(1.0, inlier_count / FULL_EVIDENCE_INLIERS)
    return math.sqrt(fraction * absolute)


def _median(values) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def _shift_estimate(pairs):
    """(dx, dy, confidence, inliers, total) or None if too few pairs.

    Two-pass median: the per-axis median can land between clusters
    (dx median from one subset, dy from another) leaving ~0 inliers
    around a perfectly good shift, so refine once on pairs near the
    first median before counting inliers within INLIER_TOLERANCE."""
    pairs = list(pairs)
    if len(pairs) < 8:
        return None
    displacements = [(p[1][0] - p[0][0], p[1][1] - p[0][1])
                     for p in pairs]
    dx = _median(d[0] for d in displacements)
    dy = _median(d[1] for d in displacements)
    near = [d for d in displacements
            if abs(d[0] - dx) <= 0.05 and abs(d[1] - dy) <= 0.05]
    if len(near) >= 4:
        dx = _median(d[0] for d in near)
        dy = _median(d[1] for d in near)
    inliers = sum(1 for d in displacements
                  if abs(d[0] - dx) <= INLIER_TOLERANCE
                  and abs(d[1] - dy) <= INLIER_TOLERANCE)
    return (dx, dy, anchor_confidence(inliers, len(pairs)),
            inliers, len(pairs))


def median_shift(pairs) -> tuple[float, float, float] | None:
    """Median displacement from matched feature pairs.

    pairs: iterable of ((x1, y1), (x2, y2)) in normalised coords.
    Returns (dx, dy, confidence) — confidence per anchor_confidence,
    not a raw inlier fraction — or None if too few pairs. Median
    (not mean) so the moving person — a minority of features —
    can't drag the background estimate."""
    est = _shift_estimate(pairs)
    if est is None:
        return None
    return est[0], est[1], est[2]


class PanAnchor:
    """Estimate accumulated background shift vs episode start.

    Estimator chain (see module docstring for rationale/limits):
    ORB median consensus primary, phase correlation fallback when
    ORB is weak (feature-poor walls / night IR), agreement boost
    when both concur. Each estimate compares the current frame to
    the previous sampled frame and accumulates; on failure the
    reference refreshes to the current frame so drift vs a stale
    reference cannot poison the rest of the episode (the lost gap
    motion discounts the next success's confidence).
    Anchored=False when estimation fails: caller must not score
    reach-in from such frames. cv2 is imported lazily; if
    unavailable, always unanchored.
    """

    def __init__(self, cv2_module=None, min_interval: float = 0.5,
                 min_confidence: float = MIN_ANCHOR_CONFIDENCE,
                 max_step: float = 0.18, **legacy_kw):
        # min_inlier_fraction was the pre-recalibration name; its
        # value was always compared as a 0..1 gate, so accept it as
        # an alias for min_confidence.
        if "min_inlier_fraction" in legacy_kw:
            min_confidence = legacy_kw.pop("min_inlier_fraction")
        if legacy_kw:
            raise TypeError(f"unexpected kwargs {sorted(legacy_kw)}")
        self._cv2 = cv2_module
        self._cv2_tried = cv2_module is not None
        self.min_interval = min_interval
        self.min_confidence = min_confidence
        self.max_step = max_step  # a bigger jump = bad match, reject
        self.dx = 0.0
        self.dy = 0.0
        self.anchored = False
        self.confidence = 0.0       # last estimate's confidence
        self.matched_updates = 0    # successful shift estimates
        self.last_method = "none"   # orb / phase / orb+phase / ...
        self._prev_gray = None
        self._prev_kp = None
        self._prev_des = None
        self._last_t = None
        self._orb = None
        self._hann = None
        self._hann_shape = None
        self._failed_updates = 0    # consecutive failures (gap)

    def reset(self) -> None:
        self.dx = self.dy = 0.0
        self.anchored = False
        self.confidence = 0.0
        self.matched_updates = 0
        self.last_method = "none"
        self._prev_gray = self._prev_kp = self._prev_des = None
        self._last_t = None
        self._failed_updates = 0

    def _load_cv2(self):
        if not self._cv2_tried:
            self._cv2_tried = True
            try:
                import cv2
                self._cv2 = cv2
            except Exception as exc:
                log.warning("tamper: cv2 unavailable (%s); "
                            "zone anchoring off", exc)
                self._cv2 = None
        return self._cv2

    def _orb_estimate(self, cv2, gray, kp, des):
        """(dx, dy, confidence) from ORB median consensus, or None."""
        if (des is None or kp is None or len(kp) < 8
                or self._prev_des is None or self._prev_kp is None
                or len(self._prev_kp) < 8):
            return None
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = matcher.match(self._prev_des, des)
        gh, gw = gray.shape[0], gray.shape[1]
        pairs = []
        for m in matches:
            if m.distance > 64:
                continue
            p1 = self._prev_kp[m.queryIdx].pt
            p2 = kp[m.trainIdx].pt
            pairs.append(((p1[0] / gw, p1[1] / gh),
                          (p2[0] / gw, p2[1] / gh)))
        est = _shift_estimate(pairs)
        if est is None:
            return None
        return est[0], est[1], est[2]

    def _phase_estimate(self, cv2, gray):
        """(dx, dy, confidence) from phase correlation, or None.

        Global translation estimate needing no keypoints — the
        feature-poor fallback. phaseCorrelate(prev, curr) returns
        the shift of curr's content relative to prev (same sign
        convention as ORB pair displacements) in pixels, plus a
        peak response 0..1 mapped via sqrt onto the confidence
        scale. Hann window downweights edges/overlays."""
        if self._prev_gray is None:
            return None
        gh, gw = gray.shape[0], gray.shape[1]
        if tuple(self._prev_gray.shape[:2]) != (gh, gw):
            return None
        if self._hann_shape != (gw, gh):
            self._hann = cv2.createHanningWindow((gw, gh), cv2.CV_32F)
            self._hann_shape = (gw, gh)
        (px, py), response = cv2.phaseCorrelate(
            self._prev_gray.astype("float32"),
            gray.astype("float32"), self._hann)
        if not (math.isfinite(px) and math.isfinite(py)
                and math.isfinite(response)):
            return None
        confidence = math.sqrt(min(1.0, max(0.0, float(response))))
        return px / gw, py / gh, confidence

    def _plausible(self, step_dx: float, step_dy: float) -> bool:
        return (abs(step_dx) <= self.max_step
                and abs(step_dy) <= self.max_step
                and abs(self.dx + step_dx) <= 0.50
                and abs(self.dy + step_dy) <= 0.40)

    def update(self, frame, t: float) -> bool:
        """Feed a sampled frame (ndarray BGR or None). Returns anchored
        for this frame. First frame of an episode is the reference:
        zones are assumed correct in that framing (calibration limit,
        documented) and shift accumulates from there."""
        if frame is None:
            self.anchored = False
            self.confidence = 0.0
            self.last_method = "none"
            return False
        if self._last_t is not None and t - self._last_t < self.min_interval:
            return self.anchored
        cv2 = self._load_cv2()
        if cv2 is None:
            self.anchored = False
            self.confidence = 0.0
            self.last_method = "none"
            return False
        try:
            h, w = frame.shape[0], frame.shape[1]
            scale = 320.0 / w if w > 320 else 1.0
            small = (cv2.resize(frame, (320, max(1, round(h * scale))))
                     if scale < 1.0 else frame)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if self._orb is None:
                # Lowered FAST threshold: recall on plain walls /
                # IR; consensus confidence guards precision.
                self._orb = cv2.ORB_create(nfeatures=300,
                                           fastThreshold=12)
            kp, des = self._orb.detectAndCompute(gray, None)
            self._last_t = t
            if self._prev_gray is None:
                # Episode reference frame: zones are only *assumed*
                # correct here, so confidence stays 0 until a real
                # background estimate proves the shift.
                self._prev_gray, self._prev_kp, self._prev_des = gray, kp, des
                self.anchored = True
                self.confidence = 0.0
                self.last_method = "reference"
                return True
            orb = self._orb_estimate(cv2, gray, kp, des)
            # Phase correlation only when ORB is not already
            # alert-grade: CPU cap, and ORB's person-outlier
            # rejection is preferred when it is confident.
            phase = None
            if orb is None or orb[2] < ALERT_ANCHOR_CONFIDENCE:
                phase = self._phase_estimate(cv2, gray)
            chosen = None
            method = "none"
            if orb is not None and phase is not None and \
                    abs(orb[0] - phase[0]) <= INLIER_TOLERANCE and \
                    abs(orb[1] - phase[1]) <= INLIER_TOLERANCE:
                # Independent estimators concur: average the shift,
                # combine confidence as 1-(1-a)(1-b).
                combined = min(0.95, 1.0 - (1.0 - orb[2])
                               * (1.0 - phase[2]))
                chosen = ((orb[0] + phase[0]) / 2,
                          (orb[1] + phase[1]) / 2, combined)
                method = "orb+phase"
            elif orb is not None and orb[2] >= self.min_confidence:
                chosen, method = orb, "orb"
            elif phase is not None and phase[2] >= self.min_confidence:
                chosen, method = phase, "phase"
            # Best available confidence, reported even on failure so
            # logs/captions show how close estimation came.
            best_confidence = max(
                [est[2] for est in (orb, phase) if est is not None]
                or [0.0])
            if (chosen is None or chosen[2] < self.min_confidence
                    or not self._plausible(chosen[0], chosen[1])):
                # Weak estimate, implausible jump, or zones drifted
                # so far they are probably off-frame/wrong:
                # unanchored. Refresh the reference to this frame
                # so the next sample estimates a small inter-frame
                # step instead of compounding drift vs a stale
                # reference (which locked anchoring out for the
                # rest of an episode after one fast pan).
                self.anchored = False
                self.confidence = best_confidence
                self.last_method = method if chosen is not None else "none"
                self._failed_updates += 1
                self._prev_gray, self._prev_kp, self._prev_des = gray, kp, des
                return False
            step_dx, step_dy, confidence = chosen
            if self._failed_updates:
                # Motion during the failed gap is unknown; discount
                # (floor 0.70x) rather than pretend the accumulated
                # shift is exact.
                confidence *= max(0.70, 0.90 ** self._failed_updates)
                self._failed_updates = 0
            self.dx += step_dx
            self.dy += step_dy
            self.matched_updates += 1
            self.confidence = confidence
            self.last_method = method
            self._prev_gray, self._prev_kp, self._prev_des = gray, kp, des
            self.anchored = True
            return True
        except Exception as exc:  # anchoring must never break the watch
            log.warning("tamper: pan anchor failed (%s)", exc)
            self.anchored = False
            self.confidence = 0.0
            self.last_method = "none"
            return False


@dataclass
class _ZoneState:
    zone: Zone
    reach_seconds: float = 0.0
    reach_entries: int = 0
    _wrist_inside: bool = False
    bend_seconds: float = 0.0
    linger_seconds: float = 0.0
    _linger_anchor: tuple | None = None
    _linger_since: float | None = None
    anchored_points: int = 0
    unanchored_points: int = 0
    reasons: list = field(default_factory=list)
    _awarded: set = field(default_factory=set)
    rejected_reach_seconds: float = 0.0  # wrist in zone, body far /
    #                                      anchor too weak: never scores
    # Best evidence frame for THIS zone: person adjacent to zone.
    best_jpeg: bytes | None = None
    best_frame: object = None
    best_shift: tuple = (0.0, 0.0)
    best_confidence: float = 0.0
    best_adjacent: bool = False
    best_centre: tuple | None = None
    # (alert-grade-confidence tier, score, reach+bend seconds):
    # a later low-confidence frame must not erase an earlier
    # alert-grade evidence frame just because the score grew.
    _best_rank: tuple = (-1, -1, -1.0)

    @property
    def score(self) -> int:
        return self.anchored_points + min(self.unanchored_points,
                                           UNANCHORED_CAP)


def _body_centre(left, right):
    """Person centre from whichever samples exist (hip preferred —
    stable under arm movement; shoulder fallback)."""
    points = []
    for s in (left, right):
        if s is None:
            continue
        if getattr(s, "hip_x", None) is not None and s.hip_y is not None:
            points.append((s.hip_x, s.hip_y))
        elif s.shoulder_x is not None:
            points.append((s.shoulder_x, s.shoulder_y))
    if not points:
        return None
    return (sum(p[0] for p in points) / len(points),
            sum(p[1] for p in points) / len(points))


def _low_hand(left, right) -> bool:
    """A wrist at/below hip height (reaching down into rack/dustbin).
    Pose-relative, so it survives camera pan. Falls back to wrist
    well below shoulder when hip landmarks are missing."""
    for s in (left, right):
        if s is None:
            continue
        hip_y = getattr(s, "hip_y", None)
        if hip_y is not None:
            if s.wrist_y >= hip_y - 0.02:
                return True
        elif s.wrist_y >= s.shoulder_y + 0.25:
            return True
    return False


class TelegramSender:
    """Direct Bot API sendPhoto. Token/chat_id from env (CasaOS only);
    the token is used in the URL path and is NEVER logged — errors
    are reported without it."""

    def __init__(self, token: str, chat_id: str, timeout: float = 15.0,
                 opener=None):
        self._token = (token or "").strip()
        self._chat_id = (chat_id or "").strip()
        self.timeout = timeout
        self._opener = opener or urllib.request.urlopen

    @property
    def configured(self) -> bool:
        return bool(self._token and self._chat_id)

    def send_photo(self, jpeg: bytes, caption: str) -> None:
        if not self.configured:
            raise RuntimeError("telegram not configured")
        boundary = "wavegreet-" + uuid.uuid4().hex
        body = b"".join([
            f"--{boundary}\r\nContent-Disposition: form-data; "
            f'name="chat_id"\r\n\r\n{self._chat_id}\r\n'.encode(),
            f"--{boundary}\r\nContent-Disposition: form-data; "
            f'name="caption"\r\n\r\n{caption}\r\n'.encode(),
            f"--{boundary}\r\nContent-Disposition: form-data; "
            f'name="photo"; filename="tamper.jpg"\r\n'
            f"Content-Type: image/jpeg\r\n\r\n".encode(),
            jpeg,
            f"\r\n--{boundary}--\r\n".encode(),
        ])
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{self._token}/sendPhoto",
            data=body, method="POST",
            headers={"Content-Type":
                     f"multipart/form-data; boundary={boundary}"})
        try:
            with self._opener(req, timeout=self.timeout) as resp:
                payload = resp.read()
        except urllib.error.HTTPError as exc:
            # Body may echo chat_id; never the token. Truncate anyway.
            try:
                detail = exc.read().decode("utf-8", "replace")[:300]
            except Exception:
                detail = ""
            raise RuntimeError(
                f"telegram sendPhoto HTTP {exc.code}: {detail}") from exc
        except Exception as exc:
            raise RuntimeError(f"telegram sendPhoto failed: {exc}") from exc
        try:
            ok = json.loads(payload).get("ok")
        except Exception:
            ok = None
        if ok is not True:
            raise RuntimeError("telegram sendPhoto not ok: "
                               + payload[:300].decode("utf-8", "replace"))


def annotate_jpeg(jpeg: bytes, zones_shifted, cv2_module=None) -> bytes:
    """Draw shifted zone outlines on the alert photo. Best-effort:
    any failure returns the original bytes."""
    try:
        cv2 = cv2_module
        if cv2 is None:
            import cv2
        import numpy as np
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8),
                             cv2.IMREAD_COLOR)
        if frame is None:
            return jpeg
        h, w = frame.shape[0], frame.shape[1]
        for name, polygon in zones_shifted:
            pts = np.array([[int(x * w), int(y * h)] for x, y in polygon],
                           dtype=np.int32)
            cv2.polylines(frame, [pts], True, (0, 0, 255), 2)
            cv2.putText(frame, name, (int(pts[0][0]), max(12, int(pts[0][1]) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        ok, buf = cv2.imencode(".jpg", frame,
                               [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes() if ok else jpeg
    except Exception as exc:
        log.warning("tamper: photo annotate failed (%s); sending raw", exc)
        return jpeg


def encode_frame_jpeg(frame, cv2_module=None) -> bytes | None:
    try:
        cv2 = cv2_module
        if cv2 is None:
            import cv2
        ok, buf = cv2.imencode(".jpg", frame,
                               [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes() if ok else None
    except Exception as exc:
        log.warning("tamper: frame encode failed (%s)", exc)
        return None


class TamperGuard:
    """Episode-scoped interaction scoring + alert decision.

    Lifecycle (driven by main.run):
      begin_episode() -> observe(...) per sampled frame ->
      finish_episode(wave_detected=...) at watch end.
    note_handshake() whenever a wave is accepted in any episode;
    a handshake within +-3 min of the interaction exempts the alert.
    Alert decision is at episode end so a wave later in the same
    episode (family arrives, handles shoes, then waves — or waves
    first) still exempts. Stranger alert therefore lands at episode
    end (person gone or watch cap), not mid-reach.
    """

    def __init__(self, cfg, state: dict, sender: TelegramSender | None = None,
                 clock=time.monotonic, wall_clock=datetime.now,
                 anchor: PanAnchor | None = None, runner=None):
        self.cfg = cfg
        self.state = state
        self.clock = clock
        self.wall_clock = wall_clock
        self.anchor = anchor if anchor is not None else PanAnchor()
        self.runner = runner or (lambda fn: fn())
        if sender is None:
            sender = TelegramSender(
                getattr(cfg, "telegram_bot_token", ""),
                getattr(cfg, "telegram_chat_id", ""))
        self.sender = sender
        try:
            self.zones = parse_zones(getattr(cfg, "tamper_zones", ""))
            self.zones_error = None
        except ValueError as exc:
            self.zones = []
            self.zones_error = str(exc)
            log.error("tamper guard disabled: %s", exc)
        self.enabled = bool(getattr(cfg, "tamper_enabled", True)) \
            and bool(self.zones)
        self.cooldown_seconds = float(
            getattr(cfg, "tamper_cooldown_seconds",
                    DEFAULT_COOLDOWN_SECONDS))
        self._last_alert_at: float | None = None
        self._last_handshake_at: float | None = None
        self._lock = threading.Lock()
        self._reset_episode()
        state.setdefault("last_tamper_alert", None)
        state.setdefault("last_tamper_would_alert", None)
        state.setdefault("tamper_guard", "log-only" if not sender.configured
                         else "armed")

    # -- lifecycle ---------------------------------------------------
    def _reset_episode(self) -> None:
        self._zone_states = [_ZoneState(z) for z in self.zones]
        self._episode_start: float | None = None
        self._last_observe_t: float | None = None
        self._last_person_t: float | None = None
        self._interaction_t: float | None = None
        self._pose_seconds = 0.0
        self._pose_run_seconds = 0.0
        self._pose_qual_seconds = 0.0
        self._pose_run_start = None
        self._pose_anchor = None
        self._pose_last_qual_t = None
        self._pose_wrist_min = None
        self._pose_wrist_max = None
        self._pose_best_jpeg = None
        self._pose_best_frame = None
        self._pose_best_confidence = 0.0
        self._pose_best_shift = (0.0, 0.0)
        self._evidence = 0.0        # integrator state (seconds-equiv)
        self._hand_ema = 0.0        # smoothed hand-activity signal
        self._prev_centre = None
        self._prev_shift = (0.0, 0.0)
        self._still_seconds = 0.0
        self._last_still = 0.0
        self._last_pose_t = None
        self._last_positive_t = None
        self.anchor.reset()

    def begin_episode(self) -> None:
        with self._lock:
            self._reset_episode()
            self._episode_start = self.clock()

    def note_handshake(self, t: float | None = None) -> None:
        with self._lock:
            self._last_handshake_at = self.clock() if t is None else t

    @property
    def person_seen_recently(self) -> bool:
        if self._last_person_t is None or self._episode_start is None:
            return False
        return self.clock() - self._last_person_t <= 4.0

    def should_extend_watch(self, elapsed: float) -> bool:
        """Main loop asks during the watch: keep watching past the
        wave window only while a person is actually present (motion
        false positives end at the normal window, saving NAS CPU)."""
        if not self.enabled:
            return False
        if elapsed < float(getattr(self.cfg, "watch_window_seconds", 8.0)):
            return True
        return self.person_seen_recently

    # -- observation -------------------------------------------------
    def observe(self, frame, jpeg, left, right, t: float) -> None:
        """One sampled frame. frame=ndarray or None, jpeg=bytes or
        None (whichever the capture source gave us), left/right pose
        Samples or None, t=monotonic seconds."""
        if not self.enabled:
            return
        try:
            with self._lock:
                self._observe(frame, jpeg, left, right, t)
        except Exception as exc:  # never break the watch/greeting
            log.error("tamper observe failed: %s", exc)

    def _anchor_quality(self):
        """(confidence, matched_updates) from the anchor; test fakes
        without the attributes count as proven anchors."""
        confidence = getattr(self.anchor, "confidence", 1.0)
        matched = getattr(self.anchor, "matched_updates", 999)
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            confidence = 0.0
        return confidence, matched

    def _observe(self, frame, jpeg, left, right, t: float) -> None:
        if self._episode_start is None:
            self._episode_start = t
        dt = 0.0 if self._last_observe_t is None else \
            min(max(t - self._last_observe_t, 0.0), 1.0)
        self._last_observe_t = t
        anchored = self.anchor.update(frame, t)
        dx, dy = self.anchor.dx, self.anchor.dy
        confidence, matched = self._anchor_quality()
        # Reach geometry is trusted only with a proven background
        # match; the episode reference frame alone proves nothing.
        anchor_ok = bool(anchored and matched >= 1
                         and confidence >= MIN_ANCHOR_CONFIDENCE)
        person = left is not None or right is not None
        if person:
            self._last_person_t = t
        centre = _body_centre(left, right)
        low = _low_hand(left, right)
        wrists = [(s.wrist_x, s.wrist_y) for s in (left, right)
                  if s is not None]
        self._observe_pose_interaction(frame, jpeg, left, right,
                                       centre, t, dt, confidence,
                                       anchored, dx, dy)

        for zs in self._zone_states:
            polygon = zs.zone.shifted(dx, dy)
            # Body adjacency to the shifted zone (hip centre).
            adjacent = False
            if centre is not None:
                x0, y0, x1, y1 = zs.zone.bbox(dx, dy)
                m = ZONE_ADJACENCY_MARGIN
                adjacent = (x0 - m <= centre[0] <= x1 + m
                            and y0 - m <= centre[1] <= y1 + m)
            wrist_in_zone = any(point_in_polygon(x, y, polygon)
                                for x, y in wrists)
            # Reach-in: anchored geometry AND body at the zone.
            # Wrist-in-zone with the body far away is exactly the
            # 2026-12-23 false alerts (misplaced zone / pose mixing
            # people): track it for the log, never score it.
            inside = bool(anchor_ok and adjacent and wrist_in_zone)
            if wrist_in_zone and not inside:
                zs.rejected_reach_seconds += dt
            if inside:
                if not zs._wrist_inside:
                    zs.reach_entries += 1
                zs.reach_seconds += dt
                if self._interaction_t is None:
                    self._interaction_t = t
            zs._wrist_inside = inside
            # Bend / low reach at zone.
            if adjacent and low:
                zs.bend_seconds += dt
                if self._interaction_t is None:
                    self._interaction_t = t
            # Linger: near-stationary body adjacent to zone.
            if adjacent and centre is not None:
                if (zs._linger_anchor is None
                        or abs(centre[0] - zs._linger_anchor[0])
                        > LINGER_MAX_DRIFT
                        or abs(centre[1] - zs._linger_anchor[1])
                        > LINGER_MAX_DRIFT):
                    zs._linger_anchor = centre
                    zs._linger_since = t
                zs.linger_seconds = max(
                    zs.linger_seconds,
                    t - (t if zs._linger_since is None
                         else zs._linger_since))
            else:
                zs._linger_anchor = None
                zs._linger_since = None
            self._score_zone(zs, anchor_ok)
            # Evidence frame: person adjacent to THIS zone while
            # interacting (wrist in, or low hand at it). The alert
            # photo must show that, never an empty corridor.
            if (person and adjacent and (inside or low)
                    and (jpeg or frame is not None)):
                # Effective confidence of THIS frame: raw estimate
                # confidence when anchored, capped at the scoring
                # gate when not (a rejected estimate must not pass
                # the alert gate, but 0% would misreport a near
                # miss). Alert-grade frames outrank later
                # low-confidence ones regardless of score growth —
                # otherwise confidence collapsing late in a strong
                # interaction overwrites good evidence with 0%.
                effective = confidence if anchored else min(
                    confidence, MIN_ANCHOR_CONFIDENCE)
                rank = (1 if effective >= ALERT_ANCHOR_CONFIDENCE else 0,
                        zs.score, zs.reach_seconds + zs.bend_seconds)
                if rank > zs._best_rank:
                    zs._best_rank = rank
                    zs.best_jpeg = jpeg
                    zs.best_frame = None if jpeg else (
                        frame.copy() if hasattr(frame, "copy") else frame)
                    zs.best_shift = (dx, dy)
                    zs.best_confidence = effective
                    zs.best_adjacent = True
                    zs.best_centre = centre

    def _observe_pose_interaction(self, frame, jpeg, left, right,
                                  centre, t, dt, confidence,
                                  anchored, dx, dy) -> None:
        """Evidence integrator for object interaction (general model).

        Not shape branches: every frame contributes a signed rate
        to one evidence state E (seconds-equivalent), which decays
        when evidence stops. Alert at peak E >= threshold.

          rate = stillness * hand_activity   (positive evidence)
          E   += dt * rate                   (dt capped per frame)
          E   *= exp(-dt / DECAY_TAU)        when rate <= 0
          negatives (walking, phone-at-waist, raised hand) push
          hand_activity / stillness negative or zero, so they
          actively drain E instead of merely failing a gate.

        stillness: body-centre speed AND background-shift speed
        (tracked walking keeps the body centred while the world
        moves — anchor shift rate catches that). Identity jumps
        (centre teleport, second person) zero stillness that frame
        and decay E, they do not reset it: evidence before/after a
        switch is about *someone* interacting at the door.

        hand_activity per hand, max over hands, EMA-smoothed
        (tau 0.5s) so 1-2 dropped/occluded samples at ~4.8fps
        interpolate instead of truncating a run:
          +1.0  hand in interaction band (below shoulder, offset
                sideways from hip — object side) or deep+bent
          +0.8  wrist visibility low (occluded into cabinet/bin)
                while torso bent / hand last in band: disappearance
                into the object is evidence, not absence
          -0.6  hand at waist centre (phone / resting clasp)
          -1.0  hand raised (wave / call at ear)
           0    otherwise / no pose (decay only)
        Wrist stillness discount: a perfectly still visible wrist
        in band counts 0.55 (resting on cabinet edge), a moving
        or occluded wrist counts full (rummaging / inside object).
        """
        credit = min(dt, POSE_SAMPLE_CREDIT_MAX) if dt > 0 else 0.0
        # --- stillness factor ---
        still = 0.0
        if centre is not None and credit > 0:
            speed = 0.0
            if self._prev_centre is not None:
                dist = math.hypot(centre[0] - self._prev_centre[0],
                                  centre[1] - self._prev_centre[1])
                if dist > 0.12:
                    speed = 1.0  # identity switch / teleport
                else:
                    speed = dist / max(dt, 0.01)
            shift_speed = math.hypot(dx - self._prev_shift[0],
                                     dy - self._prev_shift[1]) \
                / max(dt, 0.01) if dt > 0 else 0.0
            motion = max(speed, shift_speed * 0.7)
            still = max(0.0, min(1.0, 1.0 - motion / 0.10))
            if still > 0.6:
                self._still_seconds += credit
            else:
                self._still_seconds = 0.0
        if centre is not None:
            self._prev_centre = centre
            self._last_still = still
            self._last_pose_t = t
        elif self._evidence > 0.5 and self._last_pose_t is not None \
                and t - self._last_pose_t <= 1.0:
            # Pose dropout mid-interaction (occlusion / tracker
            # loss): interpolate stillness, hand handled below.
            still = self._last_still
        self._prev_shift = (dx, dy)
        # --- hand activity ---
        hand = 0.0
        wrist = None
        if centre is not None:
            for smp in (left, right):
                if smp is None:
                    continue
                hip_y = getattr(smp, "hip_y", None)
                if hip_y is None or smp.shoulder_y is None:
                    continue
                offset = abs(smp.wrist_x - smp.hip_x) \
                    if smp.hip_x is not None else 0.0
                deep = smp.wrist_y >= hip_y + POSE_DEEP_HAND_BELOW_HIP
                bent = (hip_y - smp.shoulder_y) <= POSE_BENT_TORSO_MAX
                band = (smp.wrist_y >= smp.shoulder_y
                        + POSE_HAND_BELOW_SHOULDER
                        and smp.wrist_y <= hip_y
                        + POSE_HAND_ABOVE_HIP_MAX
                        and offset >= POSE_WRIST_OFFSET_MIN)
                vis = getattr(smp, "visibility", 1.0)
                if smp.wrist_y < smp.shoulder_y - 0.02:
                    score = -1.0            # raised: wave/call
                elif (deep and bent) or band:
                    score = 1.0
                    if vis < 0.5:
                        score = 0.85        # occluded in object
                elif vis < 0.5 and bent and offset >= 0.05:
                    score = 0.8             # disappeared into object
                elif offset < 0.05 and \
                        smp.shoulder_y + 0.10 <= smp.wrist_y \
                        <= hip_y + 0.10:
                    score = -0.6            # phone / clasp at waist
                else:
                    score = 0.0
                if score > hand or wrist is None:
                    if score >= hand:
                        wrist = (smp.wrist_x, smp.wrist_y)
                    hand = max(hand, score) if score > 0 else \
                        (score if hand == 0.0 else hand)
        if hand > 0:
            self._last_positive_t = t
        elif self._evidence > 0.5 and still > 0.6 and \
                self._last_positive_t is not None and \
                t - self._last_positive_t <= 0.7:
            # Short occlusion/dropout/out-of-band flicker during
            # an established interaction: hold last evidence
            # (interpolation). Sustained negatives (>0.7s) drain.
            hand = 1.0
        # EMA smoothing: gap interpolation, not truncation.
        if credit > 0:
            # Asymmetric: evidence rises fast, a single negative
            # frame (wrist crossing centre mid-rummage) drains
            # slowly; sustained phone/resting still drains fully.
            tau = 0.35 if hand > self._hand_ema else 1.2
            alpha = 1.0 - math.exp(-credit / tau)
            self._hand_ema += alpha * (hand - self._hand_ema)
            rate = still * self._hand_ema
            if rate > 0:
                # Stationary-at-object bonus: stillness sustained
                # >2s is itself object-side evidence, rate +15%.
                if self._still_seconds > 2.0:
                    rate *= 1.15
                self._evidence += credit * rate
            else:
                self._evidence *= math.exp(-credit / 4.0)
                if rate < 0:
                    self._evidence += credit * rate
                self._evidence = max(0.0, self._evidence)
            self._pose_qual_seconds += credit * max(0.0, self._hand_ema)
            self._pose_run_seconds = self._evidence
            if self._hand_ema > 0.4 and still > 0.4:
                self._pose_last_qual_t = t
                if self._interaction_t is None and \
                        self._evidence >= 1.0:
                    self._interaction_t = t
            self._pose_seconds = max(self._pose_seconds,
                                     self._evidence)
            if (jpeg or frame is not None) and self._evidence > 0.8:
                effective = confidence if anchored else min(
                    confidence, MIN_ANCHOR_CONFIDENCE)
                if (self._pose_best_jpeg is None
                        and self._pose_best_frame is None) or \
                        self._evidence >= POSE_INTERACTION_MIN_SECONDS:
                    self._pose_best_jpeg = jpeg
                    self._pose_best_frame = None if jpeg else (
                        frame.copy() if hasattr(frame, "copy") else frame)
                    self._pose_best_confidence = effective
                    self._pose_best_shift = (dx, dy)

    def _score_zone(self, zs: _ZoneState, anchored: bool) -> None:
        """Award points once per signal per zone. Entries award
        nothing; reach points need sustained total time in zone.
        Bend/linger points go to the anchored or unanchored bucket
        depending on anchor quality when they complete."""
        def award(key, points):
            if key in zs._awarded:
                return
            zs._awarded.add(key)
            if anchored or key.startswith("reach"):
                zs.anchored_points += points
            else:
                zs.unanchored_points += points

        if zs.reach_seconds >= REACH_MIN_SECONDS:
            award("reach", POINTS_REACH)
        if zs.reach_seconds >= REACH_SUSTAINED_SECONDS:
            award("reach_sustained", POINTS_REACH_SUSTAINED)
        if zs.bend_seconds >= BEND_MIN_SECONDS:
            award("bend", POINTS_BEND)
        if zs.linger_seconds >= LINGER_MIN_SECONDS:
            award("linger", POINTS_LINGER)
        zs.reasons = self._reason_parts(zs)

    @staticmethod
    def _reason_parts(zs: _ZoneState) -> list:
        parts = []
        if "reach_sustained" in zs._awarded:
            parts.append(
                f"sustained reach-in {zs.reach_seconds:.1f}s in zone "
                f"(x{zs.reach_entries})")
        elif "reach" in zs._awarded:
            parts.append(
                f"reach-in {zs.reach_seconds:.1f}s in zone "
                f"(x{zs.reach_entries})")
        if "bend" in zs._awarded:
            parts.append(f"bend/low-reach {zs.bend_seconds:.1f}s")
        if "linger" in zs._awarded:
            parts.append(f"linger {zs.linger_seconds:.0f}s at zone")
        return parts

    # -- decision ----------------------------------------------------
    def finish_episode(self, wave_detected: bool = False) -> str:
        """Decide at watch end. Returns outcome string for logs/tests:
        disabled / below-threshold / exempt-handshake / cooldown /
        would-alert / alerted / alert-failed. Never raises."""
        try:
            with self._lock:
                return self._finish(wave_detected)
        except Exception as exc:  # isolation from greeting legs
            log.error("tamper finish failed: %s", exc)
            return "alert-failed"

    def _finish(self, wave_detected: bool) -> str:
        if not self.enabled:
            return "disabled"
        now = self.clock()
        if wave_detected:
            self._last_handshake_at = now
        best = max(self._zone_states, key=lambda zs: zs.score,
                   default=None)
        confidence, matched = self._anchor_quality()
        pose_alert = self._pose_seconds >= POSE_INTERACTION_MIN_SECONDS
        if pose_alert and (best is None
                           or best.score < ALERT_THRESHOLD):
            # Synthesise a generic interaction candidate: geometry
            # cannot honestly name the object in tracked framing.
            cand = _ZoneState(Zone("door", ((0.0, 0.0), (1.0, 0.0),
                                            (1.0, 1.0), (0.0, 1.0))))
            cand.anchored_points = ALERT_THRESHOLD + 1
            cand.reasons = [f"sustained low-hand interaction "
                            f"{self._pose_seconds:.1f}s "
                            f"(pose-relative, tracked framing)"]
            cand._awarded = {"reach", "bend"}
            cand.best_jpeg = self._pose_best_jpeg
            cand.best_frame = self._pose_best_frame
            cand.best_confidence = self._pose_best_confidence
            cand.best_shift = self._pose_best_shift
            cand.best_adjacent = True
            log.info("tamper: pose-relative interaction %.1fs "
                     "zone_score=%d anchor_confidence=%.2f matched=%d",
                     self._pose_seconds,
                     best.score if best is not None else 0,
                     confidence, matched)
            best = cand
        if best is None or best.score < ALERT_THRESHOLD:
            if best is not None and (best.score > 0
                                     or best.rejected_reach_seconds > 0
                                     or self._pose_seconds > 0
                                     or self._pose_run_seconds > 0):
                log.info(
                    "tamper: below threshold zone=%s score=%d/%d "
                    "reasons=%s reach=%.1fs entries=%d bend=%.1fs "
                    "linger=%.1fs rejected_reach=%.1fs "
                    "pose_interaction=%.1fs "
                    "anchor_shift=(%.2f,%.2f) anchor_confidence=%.2f "
                    "matched=%d method=%s",
                    best.zone.name, best.score, ALERT_THRESHOLD,
                    "; ".join(best.reasons) or "none",
                    best.reach_seconds, best.reach_entries,
                    best.bend_seconds, best.linger_seconds,
                    best.rejected_reach_seconds, self._pose_seconds,
                    self.anchor.dx, self.anchor.dy, confidence, matched,
                    getattr(self.anchor, "last_method", "unknown"))
            return "below-threshold"
        reason = "; ".join(best.reasons)
        # Family exemption: handshake in same episode (wave_detected
        # or noted) or within +-3 min of the interaction.
        interaction_t = now if self._interaction_t is None else self._interaction_t
        if self._last_handshake_at is not None and abs(
                interaction_t - self._last_handshake_at) \
                <= HANDSHAKE_WINDOW_SECONDS:
            log.info("tamper: %s interaction score=%d (%s) — family "
                     "handshake seen, exempt", best.zone.name,
                     best.score, reason)
            return "exempt-handshake"
        if (self._last_alert_at is not None
                and now - self._last_alert_at < self.cooldown_seconds):
            log.info("tamper: %s score=%d (%s) — cooldown, no alert",
                     best.zone.name, best.score, reason)
            return "cooldown"
        # Evidence gate: a Telegram alert always needs a frame
        # showing the person adjacent to the zone. Anchor confidence
        # then gates by strength (module docstring): bare-threshold
        # scores need high confidence, strong scores alert at any
        # confidence with a low-confidence caption note. The brief
        # false-alert shapes score 0 and never reach this gate.
        strong = self._strong_interaction(best)
        low_confidence = best.best_confidence < ALERT_ANCHOR_CONFIDENCE
        downgrade = None
        if not best.best_adjacent or (best.best_jpeg is None
                                      and best.best_frame is None):
            downgrade = "no person-adjacent evidence frame"
        elif low_confidence and not strong:
            downgrade = (f"anchor confidence "
                         f"{best.best_confidence:.2f} < "
                         f"{ALERT_ANCHOR_CONFIDENCE:.2f} "
                         f"at bare-threshold score {best.score}")
        elif low_confidence and strong:
            log.info("tamper: strong %s score=%d (%s) alerting despite "
                     "low anchor confidence %.2f matched=%d method=%s",
                     best.zone.name, best.score, reason,
                     best.best_confidence, matched,
                     getattr(self.anchor, "last_method", "unknown"))
        caption = self._caption(
            best, reason,
            low_confidence_override=bool(
                low_confidence and strong and downgrade is None))
        if downgrade and not self.cfg.dry_run and self.sender.configured:
            log.info("tamper WOULD-ALERT (downgraded: %s): %s "
                     "anchor_shift=(%.2f,%.2f) matched=%d",
                     downgrade, caption, self.anchor.dx,
                     self.anchor.dy, matched)
            self.state["last_tamper_would_alert"] = \
                self.wall_clock().isoformat(timespec="seconds")
            self._last_alert_at = now
            return "would-alert"
        jpeg = self._best_photo(best)
        if self.cfg.dry_run or not self.sender.configured:
            why = "dry-run" if self.cfg.dry_run else \
                "no telegram env (calibration log-only)"
            log.info("tamper WOULD-ALERT (%s): %s", why, caption)
            self.state["last_tamper_would_alert"] = \
                self.wall_clock().isoformat(timespec="seconds")
            # Log-only still consumes cooldown so calibration logs
            # mirror live alert cadence.
            self._last_alert_at = now
            return "would-alert"
        self._last_alert_at = now

        def send():
            try:
                if jpeg:
                    self.sender.send_photo(jpeg, caption)
                else:
                    # No usable frame: still alert, photo-less via
                    # sendPhoto impossible — log loudly. (Frame is
                    # in-hand in normal operation.)
                    raise RuntimeError("no frame captured for photo")
                log.info("tamper alert sent: %s", caption)
                self.state["last_tamper_alert"] = \
                    self.wall_clock().isoformat(timespec="seconds")
            except Exception as exc:
                log.error("tamper telegram alert failed: %s", exc)

        try:
            self.runner(send)
        except Exception as exc:
            log.error("tamper alert runner failed: %s", exc)
            return "alert-failed"
        return "alerted"

    @staticmethod
    def _strong_interaction(zs: _ZoneState) -> bool:
        """Strong = multiple sustained signals combined, never a
        brief entry: score >= threshold+1, or the explicit
        reach+bend+linger combination (kept explicit so the rule
        survives any future point retuning)."""
        if zs.score >= STRONG_ALERT_SCORE:
            return True
        awarded = zs._awarded
        return (("reach" in awarded or "reach_sustained" in awarded)
                and "bend" in awarded and "linger" in awarded)

    def _caption(self, zs: _ZoneState, reason: str,
                 low_confidence_override: bool = False) -> str:
        when = self.wall_clock().strftime("%d %b, %I:%M %p")
        label = zs.zone.name.replace("_", " ")
        dx, dy = zs.best_shift
        note = ""
        if low_confidence_override:
            note = (f"Low anchor confidence "
                    f"{zs.best_confidence:.0%} — strong sustained "
                    f"interaction, alerting anyway; zone outline "
                    f"may be offset. ")
        return (f"⚠️ {label} interaction — {when}\n"
                f"Score {zs.score}/{ALERT_THRESHOLD}: {reason}. "
                f"Anchor confidence {zs.best_confidence:.0%} "
                f"(shift {dx:+.2f},{dy:+.2f}). "
                f"{note}"
                f"No family handshake seen.")

    def _best_photo(self, zs: _ZoneState) -> bytes | None:
        jpeg = zs.best_jpeg
        if jpeg is None and zs.best_frame is not None:
            jpeg = encode_frame_jpeg(zs.best_frame)
        if jpeg is None:
            return None
        dx, dy = zs.best_shift
        return annotate_jpeg(
            jpeg, [(z.name, z.shifted(dx, dy)) for z in self.zones])
