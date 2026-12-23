"""Config loading: YAML file + environment overrides. Placeholders only in
the shipped example; the real token lives in your local .env / config copy."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

from .wave import WaveConfig

PLACEHOLDERS = {"", "CHANGE_ME", "your-long-lived-token", "binary_sensor.CHANGE_ME",
                "notify.CHANGE_ME", "camera.CHANGE_ME"}


@dataclass
class Config:
    # Home Assistant (local only)
    ha_url: str = "http://127.0.0.1:8123"
    ha_token: str = ""
    person_sensor_entity: str = ""       # e.g. binary_sensor.tapo_person
    person_sensor_on_state: str = "on"
    alexa_notify_entity: str = ""        # e.g. notify.alexa_media_echo_dot
    # Optional bedroom/second Echo: IMMEDIATE family alert on an
    # accepted wave ("Secret handshake at the gate — one of us is
    # home!") while main greeting stays delayed. Blank = disabled.
    wave_alert_notify_entity: str = ""   # e.g. notify.bedroom_echo_announce
    # Delayed greeting also on the alert (bedroom) Echo. Opt-in:
    # default main Echo only; tune greeting_delay_seconds instead
    # if timing is the issue (live 2026-12-23).
    greeting_on_alert_entity: bool = False
    presence_entity: str = ""            # optional, e.g. person.you
    presence_required_state: str = "home"
    # Camera frames: exactly one of rtsp_url / use_ha_camera_proxy
    rtsp_url: str = ""                   # rtsp://user:pass@192.168.x.x:554/stream1
    camera_entity: str = ""              # e.g. camera.tapo_living_room
    use_ha_camera_proxy: bool = False
    # Behaviour
    dry_run: bool = True
    cooldown_seconds: int = 600
    # Camera is outside the gate, Echo inside: wait this long after the
    # wave before speaking, so the greeting isn't over before he gets
    # in. 0 = speak immediately.
    greeting_delay_seconds: float = 25.0
    watch_window_seconds: float = 8.0
    sample_fps: float = 6.0
    frame_max_width: int = 640        # downscale before Pose (0 = native)
    use_ha_camera_stream: bool = True  # MJPEG stream; snapshots are fallback
    greeting_name: str = ""              # blank = nameless greeting (anyone may wave)
    greeting_template: str = "Welcome home, {name}. It's {time}."
    smart_greeting: bool = True       # time-of-day; weather morning-first only, indoor temp on arrival
    weather_entity: str = ""          # blank = auto-discover first weather.*
    weather_cache_seconds: int = 1800
    # Sustained-motion camera show (brief motion = false positive, ignored).
    # Set show_camera_media_player to an Echo Show media_player.* to enable.
    show_camera_media_player: str = ""   # e.g. media_player.bedroom_echo_show
    show_camera_command: str = "Show front door"  # as you'd say it to Alexa
    show_after_seconds: int = 30      # continuous motion needed
    show_cooldown_seconds: int = 300  # min gap between camera shows
    show_home_after_seconds: int = 15  # then send Echo home (0 = stay)
    show_home_command: str = "Go home"  # as you'd say it to Alexa
    # Echo command routes: official Alexa Devices uses
    # alexa_devices.send_text_command (device_id auto-resolved from
    # the media_player entity); Alexa Media Player uses play_media
    # custom. Optional overrides if auto-resolution is blocked:
    show_camera_routine_button: str = ""  # button.* Alexa routine (show)
    show_home_routine_button: str = ""    # button.* Alexa routine (home)
    show_camera_device_id: str = ""       # HA device_id override
    # Tamper guard: shoe-rack/dustbin interaction -> Telegram photo.
    # Alert always; secret-handshake wave in same episode/+-3min exempts.
    # No telegram token/chat_id = log-only would-alert (calibration week).
    # Token/chat_id: CasaOS env ONLY, never chat/repo/logs.
    tamper_enabled: bool = True
    tamper_watch_seconds: float = 30.0  # extended episode watch cap
    tamper_cooldown_seconds: float = 600.0
    tamper_zones: str = ""  # JSON polygons; blank = defaults (MUST calibrate)
    telegram_bot_token: str = ""   # WAVE_GREET_TELEGRAM_BOT_TOKEN, CasaOS only
    telegram_chat_id: str = ""     # WAVE_GREET_TELEGRAM_CHAT_ID, CasaOS only
    # Stranger linger: pose present >= linger_seconds with no
    # handshake -> Telegram photo (same bot env as tamper; no env =
    # log-only). Zero new required env. Optional Echo announce:
    # linger_alert_notify_entity blank (default) = Telegram only.
    linger_enabled: bool = True
    linger_seconds: float = 60.0
    linger_cooldown_seconds: float = 600.0
    linger_alert_notify_entity: str = ""  # e.g. notify.bedroom_echo_announce
    # Crowd at gate: crowd_min_people+ faces (Haar count, no identity)
    # sustained crowd_seconds -> Telegram photo + bedroom camera show
    # (crowd_show_camera, reuses show player; go-home included).
    # Handshake crowd = guests: log/Echo note, no Telegram alarm.
    crowd_enabled: bool = True
    crowd_min_people: int = 3
    crowd_seconds: float = 10.0
    crowd_cooldown_seconds: float = 600.0
    crowd_show_camera: bool = True
    crowd_alert_notify_entity: str = ""  # optional Echo announce/guest note
    # Stranger photographing: phone-hold pose proxy sustained
    # photographing_seconds, no handshake -> Telegram "possible
    # photographing/filming" photo. Pose cannot see the phone.
    photographing_enabled: bool = True
    photographing_seconds: float = 5.0
    photographing_cooldown_seconds: float = 600.0
    health_port: int = 8765
    heartbeat_file: str = "/tmp/wave-greet-heartbeat"
    poll_interval_seconds: float = 2.0   # fallback if websocket unavailable
    wave: WaveConfig = field(default_factory=WaveConfig)

    def problems(self) -> list[str]:
        """Config issues that would stop a real (non-dry-run) greeting."""
        out = []
        if self.ha_token in PLACEHOLDERS:
            out.append("ha_token is not set (create a long-lived token in HA)")
        if self.person_sensor_entity in PLACEHOLDERS:
            out.append("person_sensor_entity is not set")
        if self.alexa_notify_entity in PLACEHOLDERS:
            out.append("alexa_notify_entity is not set")
        if self.wave_alert_notify_entity:
            if self.wave_alert_notify_entity in PLACEHOLDERS:
                out.append("wave_alert_notify_entity is a placeholder")
            elif not self.wave_alert_notify_entity.startswith("notify."):
                out.append("wave_alert_notify_entity must be a notify.* entity")
        if not self.rtsp_url and not (self.use_ha_camera_proxy and self.camera_entity):
            out.append("set rtsp_url, or use_ha_camera_proxy + camera_entity")
        if self.cooldown_seconds < 0:
            out.append("cooldown_seconds must be >= 0")
        if self.greeting_delay_seconds < 0:
            out.append("greeting_delay_seconds must be >= 0")
        for field_name in ("greeting_delay_seconds", "cooldown_seconds",
                           "show_after_seconds", "show_cooldown_seconds",
                           "show_home_after_seconds"):
            value = getattr(self, field_name)
            if isinstance(value, float) and not math.isfinite(value):
                out.append(f"{field_name} must be finite")
        if self.sample_fps <= 0 or self.watch_window_seconds <= 0:
            out.append("sample_fps and watch_window_seconds must be > 0")
        if self.tamper_enabled:
            if not math.isfinite(self.tamper_watch_seconds) \
                    or self.tamper_watch_seconds <= 0:
                out.append("tamper_watch_seconds must be finite and > 0")
            if not math.isfinite(self.tamper_cooldown_seconds) \
                    or self.tamper_cooldown_seconds < 0:
                out.append("tamper_cooldown_seconds must be finite and >= 0")
            # Zone JSON validated here so a typo fails --check-config,
            # not silently at 2am. Import is local: tamper imports
            # nothing from config, so no cycle either way.
            from .tamper import parse_zones
            try:
                parse_zones(self.tamper_zones)
            except ValueError as exc:
                out.append(str(exc))
        if self.linger_enabled:
            if not math.isfinite(self.linger_seconds) \
                    or self.linger_seconds <= 0:
                out.append("linger_seconds must be finite and > 0")
            if not math.isfinite(self.linger_cooldown_seconds) \
                    or self.linger_cooldown_seconds < 0:
                out.append("linger_cooldown_seconds must be finite "
                           "and >= 0")
            if self.linger_alert_notify_entity:
                if self.linger_alert_notify_entity in PLACEHOLDERS:
                    out.append("linger_alert_notify_entity is a "
                               "placeholder")
                elif not self.linger_alert_notify_entity.startswith(
                        "notify."):
                    out.append("linger_alert_notify_entity must be a "
                               "notify.* entity")
        if self.crowd_enabled:
            if self.crowd_min_people < 2:
                out.append("crowd_min_people must be >= 2")
            if not math.isfinite(self.crowd_seconds) \
                    or self.crowd_seconds <= 0:
                out.append("crowd_seconds must be finite and > 0")
            if not math.isfinite(self.crowd_cooldown_seconds) \
                    or self.crowd_cooldown_seconds < 0:
                out.append("crowd_cooldown_seconds must be finite "
                           "and >= 0")
            if self.crowd_alert_notify_entity:
                if self.crowd_alert_notify_entity in PLACEHOLDERS:
                    out.append("crowd_alert_notify_entity is a "
                               "placeholder")
                elif not self.crowd_alert_notify_entity.startswith(
                        "notify."):
                    out.append("crowd_alert_notify_entity must be a "
                               "notify.* entity")
        if self.photographing_enabled:
            if not math.isfinite(self.photographing_seconds) \
                    or self.photographing_seconds <= 0:
                out.append("photographing_seconds must be finite "
                           "and > 0")
            if not math.isfinite(self.photographing_cooldown_seconds) \
                    or self.photographing_cooldown_seconds < 0:
                out.append("photographing_cooldown_seconds must be "
                           "finite and >= 0")
        if (self.tamper_enabled or self.linger_enabled
                or self.crowd_enabled or self.photographing_enabled):
            # Half-configured Telegram is a mistake worth surfacing;
            # both blank is the deliberate log-only calibration mode.
            if bool(self.telegram_bot_token.strip()) != \
                    bool(self.telegram_chat_id.strip()):
                out.append("set both telegram_bot_token and "
                           "telegram_chat_id, or neither (log-only)")
        show_enabled = bool(self.show_camera_media_player
                            or self.show_camera_routine_button)
        if show_enabled:
            if self.show_camera_media_player:
                if self.show_camera_media_player in PLACEHOLDERS or \
                        self.show_camera_media_player.endswith(".CHANGE_ME"):
                    out.append("show_camera_media_player is a placeholder")
                elif not self.show_camera_media_player.startswith(
                        "media_player."):
                    out.append("show_camera_media_player must be a "
                               "media_player.* entity")
            for field_name in ("show_camera_routine_button",
                               "show_home_routine_button"):
                value = getattr(self, field_name)
                if value and not value.startswith("button."):
                    out.append(f"{field_name} must be a button.* entity")
            if self.show_camera_device_id in PLACEHOLDERS - {""}:
                out.append("show_camera_device_id is a placeholder")
            if self.show_after_seconds <= 0:
                out.append("show_after_seconds must be > 0")
            if self.show_cooldown_seconds < 0:
                out.append("show_cooldown_seconds must be >= 0")
            if (self.show_camera_media_player
                    and not self.show_camera_command.strip()):
                out.append("show_camera_command must not be empty")
            if self.show_home_after_seconds < 0:
                out.append("show_home_after_seconds must be >= 0")
            if self.show_home_after_seconds > 0:
                if not (self.show_camera_media_player
                        or self.show_home_routine_button):
                    out.append("go-home needs show_camera_media_player "
                               "or show_home_routine_button")
                if (self.show_camera_media_player
                        and not self.show_home_command.strip()):
                    out.append("show_home_command must not be empty")
        return out


def _coerce(value, current):
    if isinstance(current, bool):
        return str(value).strip().lower() in ("1", "true", "yes", "on")
    if isinstance(current, int):
        return int(value)
    if isinstance(current, float):
        return float(value)
    return str(value).strip()


def load_config(path: str | None = None, env: dict | None = None) -> Config:
    env = os.environ if env is None else env
    cfg = Config()
    data: dict = {}
    if path and os.path.exists(path):
        import yaml  # PyYAML, in requirements
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    wave_data = data.pop("wave", {}) or {}
    for key, value in data.items():
        if hasattr(cfg, key) and value is not None:
            setattr(cfg, key, _coerce(value, getattr(cfg, key)))
    for key, value in wave_data.items():
        if hasattr(cfg.wave, key) and value is not None:
            setattr(cfg.wave, key, _coerce(value, getattr(cfg.wave, key)))
    # Environment overrides: WAVE_GREET_<FIELD>, token also plain HA_TOKEN
    for key in list(vars(cfg)):
        env_key = f"WAVE_GREET_{key.upper()}"
        if env_key in env:
            setattr(cfg, key, _coerce(env[env_key], getattr(cfg, key)))
    # Wave thresholds: WAVE_GREET_WAVE_<FIELD> (e.g. ..._RAISED_MARGIN).
    # Added after live bent-elbow miss: no env override existed before.
    for key in list(vars(cfg.wave)):
        env_key = f"WAVE_GREET_WAVE_{key.upper()}"
        if env_key in env:
            setattr(cfg.wave, key, _coerce(env[env_key], getattr(cfg.wave, key)))
    if env.get("HA_TOKEN"):
        cfg.ha_token = env["HA_TOKEN"]
    return cfg
