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
  is anchored by estimating background shift with ORB feature matching
  between sampled frames (~2 fps on a 320px grey copy) and translating
  the zone polygons by the accumulated shift. Frames where matching
  fails are "unanchored": reach-in from them never scores, and
  pose-relative signals from them are capped below the alert
  threshold. Never alert on geometry we couldn't anchor.
- Person-centred framing makes pose-relative cues stable: the person
  is near centre, so "hand at/below hip + body adjacent to zone" and
  "body stationary near zone" survive pan even when anchoring drops.
  Those are the bend/linger signals.
- Walking the corridor past the racks must not score: reach needs a
  wrist *inside* the (shifted) zone sustained or repeated, bend needs
  a low hand held at the zone, linger needs near-stationary dwell.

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

# Scoring (design §1): reach-in is the strong signal, bend/linger are
# supporting. One low-confidence signal alone never alerts.
POINTS_REACH = 3
POINTS_BEND = 2
POINTS_LINGER = 2
ALERT_THRESHOLD = 3
# Pose-relative (unanchored) evidence can contribute but never alert
# alone: cap its total below threshold.
UNANCHORED_CAP = ALERT_THRESHOLD - 1

REACH_MIN_SECONDS = 0.8      # wrist in zone this long, or...
REACH_MIN_ENTRIES = 2        # ...this many separate entries
BEND_MIN_SECONDS = 1.5       # low hand at zone held this long
LINGER_MIN_SECONDS = 8.0     # near-stationary at zone this long
LINGER_MAX_DRIFT = 0.05      # body-centre movement over linger window
ZONE_ADJACENCY_MARGIN = 0.10  # body centre within zone bbox + margin
HANDSHAKE_WINDOW_SECONDS = 180.0   # +-3 min family exemption
DEFAULT_COOLDOWN_SECONDS = 600.0   # 10 min between tamper alerts

# Default zones are a STARTING GUESS from the corridor layout (racks
# along the wall, dustbin near the door) in park/home framing.
# They MUST be calibrated from a park snapshot (README: Tamper guard
# calibration) before Telegram env is set; until then the guard is
# log-only and the would-alert logs show whether defaults are sane.
DEFAULT_ZONES = [
    {"name": "shoe_rack",
     "polygon": [[0.02, 0.45], [0.38, 0.45], [0.38, 0.95], [0.02, 0.95]]},
    {"name": "dustbin",
     "polygon": [[0.62, 0.55], [0.86, 0.55], [0.86, 0.95], [0.62, 0.95]]},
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


def median_shift(pairs) -> tuple[float, float, float] | None:
    """Median displacement from matched feature pairs.

    pairs: iterable of ((x1, y1), (x2, y2)) in normalised coords.
    Returns (dx, dy, inlier_fraction) where inliers agree with the
    median within 0.02, or None if too few pairs. Median (not mean)
    so the moving person — a minority of features — can't drag the
    background estimate."""
    pairs = list(pairs)
    if len(pairs) < 8:
        return None
    dxs = sorted(p[1][0] - p[0][0] for p in pairs)
    dys = sorted(p[1][1] - p[0][1] for p in pairs)
    mid = len(pairs) // 2
    dx = dxs[mid] if len(dxs) % 2 else (dxs[mid - 1] + dxs[mid]) / 2
    dy = dys[mid] if len(dys) % 2 else (dys[mid - 1] + dys[mid]) / 2
    inliers = sum(1 for p in pairs
                  if abs((p[1][0] - p[0][0]) - dx) <= 0.02
                  and abs((p[1][1] - p[0][1]) - dy) <= 0.02)
    return dx, dy, inliers / len(pairs)


class PanAnchor:
    """Estimate accumulated background shift vs episode start via ORB.

    The camera pans to keep the person centred, so zones (fixed in
    the world) translate opposite the pan. Each estimate compares the
    current frame to the previous anchored frame and accumulates.
    Anchored=False when matching fails (blur, person fills frame,
    night IR): caller must not score reach-in from such frames.
    cv2 is imported lazily; if unavailable, always unanchored.
    """

    def __init__(self, cv2_module=None, min_interval: float = 0.5,
                 min_inlier_fraction: float = 0.35,
                 max_step: float = 0.25):
        self._cv2 = cv2_module
        self._cv2_tried = cv2_module is not None
        self.min_interval = min_interval
        self.min_inlier_fraction = min_inlier_fraction
        self.max_step = max_step  # a bigger jump = bad match, reject
        self.dx = 0.0
        self.dy = 0.0
        self.anchored = False
        self._prev_gray = None
        self._prev_kp = None
        self._prev_des = None
        self._last_t = None
        self._orb = None

    def reset(self) -> None:
        self.dx = self.dy = 0.0
        self.anchored = False
        self._prev_gray = self._prev_kp = self._prev_des = None
        self._last_t = None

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

    def update(self, frame, t: float) -> bool:
        """Feed a sampled frame (ndarray BGR or None). Returns anchored
        for this frame. First frame of an episode is the reference:
        zones are assumed correct in that framing (calibration limit,
        documented) and shift accumulates from there."""
        if frame is None:
            self.anchored = False
            return False
        if self._last_t is not None and t - self._last_t < self.min_interval:
            return self.anchored
        cv2 = self._load_cv2()
        if cv2 is None:
            self.anchored = False
            return False
        try:
            h, w = frame.shape[0], frame.shape[1]
            scale = 320.0 / w if w > 320 else 1.0
            small = (cv2.resize(frame, (320, max(1, round(h * scale))))
                     if scale < 1.0 else frame)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if self._orb is None:
                self._orb = cv2.ORB_create(nfeatures=300)
            kp, des = self._orb.detectAndCompute(gray, None)
            self._last_t = t
            if des is None or kp is None or len(kp) < 8:
                self.anchored = False
                return False
            if self._prev_des is None:
                # Episode reference frame.
                self._prev_gray, self._prev_kp, self._prev_des = gray, kp, des
                self.anchored = True
                return True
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
            est = median_shift(pairs)
            if est is None:
                self.anchored = False
                return False
            step_dx, step_dy, inliers = est
            if (inliers < self.min_inlier_fraction
                    or abs(step_dx) > self.max_step
                    or abs(step_dy) > self.max_step):
                self.anchored = False
                return False
            self.dx += step_dx
            self.dy += step_dy
            self._prev_gray, self._prev_kp, self._prev_des = gray, kp, des
            self.anchored = True
            return True
        except Exception as exc:  # anchoring must never break the watch
            log.warning("tamper: pan anchor failed (%s)", exc)
            self.anchored = False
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
        self._best_jpeg: bytes | None = None
        self._best_frame = None
        self._best_score = -1
        self._best_shift = (0.0, 0.0)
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

    def _observe(self, frame, jpeg, left, right, t: float) -> None:
        if self._episode_start is None:
            self._episode_start = t
        dt = 0.0 if self._last_observe_t is None else \
            min(max(t - self._last_observe_t, 0.0), 1.0)
        self._last_observe_t = t
        anchored = self.anchor.update(frame, t)
        dx, dy = self.anchor.dx, self.anchor.dy
        person = left is not None or right is not None
        if person:
            self._last_person_t = t
        centre = _body_centre(left, right)
        low = _low_hand(left, right)
        wrists = [(s.wrist_x, s.wrist_y) for s in (left, right)
                  if s is not None]

        for zs in self._zone_states:
            polygon = zs.zone.shifted(dx, dy)
            # Reach-in: anchored geometry only.
            inside = anchored and any(
                point_in_polygon(x, y, polygon) for x, y in wrists)
            if inside:
                if not zs._wrist_inside:
                    zs.reach_entries += 1
                zs.reach_seconds += dt
                if self._interaction_t is None:
                    self._interaction_t = t
            zs._wrist_inside = inside
            # Body adjacency (pose-relative centre vs shifted zone).
            adjacent = False
            if centre is not None:
                x0, y0, x1, y1 = zs.zone.bbox(dx, dy)
                m = ZONE_ADJACENCY_MARGIN
                adjacent = (x0 - m <= centre[0] <= x1 + m
                            and y0 - m <= centre[1] <= y1 + m)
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
                    zs.linger_seconds, t - (t if zs._linger_since is None else zs._linger_since))
            else:
                zs._linger_anchor = None
                zs._linger_since = None
            self._score_zone(zs, anchored)

        # Best frame = highest current zone score (the reach moment).
        best = max((zs.score for zs in self._zone_states), default=0)
        if person and best >= self._best_score and (jpeg or frame is not None):
            self._best_score = best
            self._best_jpeg = jpeg
            self._best_frame = None if jpeg else (
                frame.copy() if hasattr(frame, "copy") else frame)
            self._best_shift = (dx, dy)

    def _score_zone(self, zs: _ZoneState, anchored: bool) -> None:
        """Award points once per signal per zone. Reach points are
        anchored-only by construction (reach_seconds only accrues on
        anchored frames); bend/linger points go to the anchored or
        unanchored bucket depending on anchoring when they complete."""
        def award(key, points, reason):
            if key in zs._awarded:
                return
            zs._awarded.add(key)
            zs.reasons.append(reason)
            if anchored or key == "reach":
                zs.anchored_points += points
            else:
                zs.unanchored_points += points

        if (zs.reach_seconds >= REACH_MIN_SECONDS
                or zs.reach_entries >= REACH_MIN_ENTRIES):
            award("reach", POINTS_REACH,
                  f"reach-in x{zs.reach_entries} "
                  f"({zs.reach_seconds:.1f}s in zone)")
        if zs.bend_seconds >= BEND_MIN_SECONDS:
            award("bend", POINTS_BEND, f"bend/low-reach {zs.bend_seconds:.1f}s")
        if zs.linger_seconds >= LINGER_MIN_SECONDS:
            award("linger", POINTS_LINGER, f"linger {zs.linger_seconds:.0f}s at zone")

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
        if best is None or best.score < ALERT_THRESHOLD:
            if best is not None and best.score > 0:
                log.info("tamper: below threshold zone=%s score=%d "
                         "reasons=%s", best.zone.name, best.score,
                         "; ".join(best.reasons))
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
        caption = self._caption(best, reason)
        jpeg = self._best_photo()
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

    def _caption(self, zs: _ZoneState, reason: str) -> str:
        when = self.wall_clock().strftime("%d %b, %I:%M %p")
        label = zs.zone.name.replace("_", " ")
        return (f"⚠️ {label} interaction — {when}\n"
                f"{reason}. No family handshake seen.")

    def _best_photo(self) -> bytes | None:
        jpeg = self._best_jpeg
        if jpeg is None and self._best_frame is not None:
            jpeg = encode_frame_jpeg(self._best_frame)
        if jpeg is None:
            return None
        dx, dy = self._best_shift
        return annotate_jpeg(
            jpeg, [(z.name, z.shifted(dx, dy)) for z in self.zones])
