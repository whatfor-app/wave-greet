"""Config loading: YAML file + environment overrides. Placeholders only in
the shipped example; the real token lives in your local .env / config copy."""
from __future__ import annotations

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
    presence_entity: str = ""            # optional, e.g. person.you
    presence_required_state: str = "home"
    # Camera frames: exactly one of rtsp_url / use_ha_camera_proxy
    rtsp_url: str = ""                   # rtsp://user:pass@192.168.x.x:554/stream1
    camera_entity: str = ""              # e.g. camera.tapo_living_room
    use_ha_camera_proxy: bool = False
    # Behaviour
    dry_run: bool = True
    cooldown_seconds: int = 600
    watch_window_seconds: float = 8.0
    sample_fps: float = 6.0
    frame_max_width: int = 640        # downscale before Pose (0 = native)
    use_ha_camera_stream: bool = True  # MJPEG stream; snapshots are fallback
    greeting_name: str = "friend"
    greeting_template: str = "Welcome home, {name}. It's {time}."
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
        if not self.rtsp_url and not (self.use_ha_camera_proxy and self.camera_entity):
            out.append("set rtsp_url, or use_ha_camera_proxy + camera_entity")
        if self.cooldown_seconds < 0:
            out.append("cooldown_seconds must be >= 0")
        if self.sample_fps <= 0 or self.watch_window_seconds <= 0:
            out.append("sample_fps and watch_window_seconds must be > 0")
        return out


def _coerce(value, current):
    if isinstance(current, bool):
        return str(value).strip().lower() in ("1", "true", "yes", "on")
    if isinstance(current, int):
        return int(value)
    if isinstance(current, float):
        return float(value)
    return str(value)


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
    if env.get("HA_TOKEN"):
        cfg.ha_token = env["HA_TOKEN"]
    return cfg
