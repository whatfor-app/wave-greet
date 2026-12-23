"""Minimal Home Assistant client: REST for states/services, websocket for
state_changed events, polling fallback. Local network only; token from config.
Uses stdlib HTTP so the only extra dependency is websocket-client (optional
at runtime — polling works without it)."""
from __future__ import annotations

import json
import logging
import re
import time
import urllib.error
import urllib.request

log = logging.getLogger("wave-greet.ha")


class HAError(RuntimeError):
    pass


class HAClient:
    def __init__(self, base_url: str, token: str, timeout: float = 10.0):
        self.base = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self._device_id_cache: dict[str, str] = {}
        self._echo_route_cache: dict[tuple[str, str], str] = {}

    def _request(self, method: str, path: str, payload: dict | None = None,
                 timeout: float | None = None):
        req = urllib.request.Request(
            self.base + path,
            method=method,
            data=json.dumps(payload).encode() if payload is not None else None,
            headers={"Authorization": f"Bearer {self.token}",
                     "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                body = resp.read()
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as exc:
            # Include HA's response body (truncated) — a bare "400 Bad
            # Request" is undiagnosable (seen live 2026-12-22). The body
            # never contains our token, but redact defensively anyway.
            try:
                detail = exc.read().decode("utf-8", "replace").strip()
            except Exception:
                detail = ""
            if self.token:
                detail = detail.replace(self.token, "<redacted>")
            detail = detail[:500]
            suffix = f": {detail}" if detail else ""
            raise HAError(f"{method} {path} failed: HTTP {exc.code} "
                          f"{exc.reason}{suffix}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise HAError(f"{method} {path} failed: {exc}") from exc

    def get_state(self, entity_id: str) -> str | None:
        data = self._request("GET", f"/api/states/{entity_id}")
        return data.get("state")

    def get_state_dict(self, entity_id: str,
                       timeout: float | None = None) -> dict:
        """Full state dict (state + attributes) for one entity."""
        return self._request("GET", f"/api/states/{entity_id}",
                             timeout=timeout)

    def get_states(self, timeout: float | None = None) -> list:
        """All entity states; used to auto-discover weather.* ."""
        data = self._request("GET", "/api/states", timeout=timeout)
        return data if isinstance(data, list) else []

    def call_service(self, domain: str, service: str, data: dict) -> None:
        self._request("POST", f"/api/services/{domain}/{service}", data)

    def speak(self, notify_entity: str, message: str) -> None:
        """Speak via a notify entity.

        Modern HA notify entities (e.g. 'notify.<device>_announce' from
        Alexa Media Player) are NOT services: calling
        notify.<device>_announce returns HTTP 400 (seen live 2026-12-22).
        The correct call is the notify.send_message service targeted at
        the entity. Older Alexa Media Player setups expose a legacy
        per-device service (notify.alexa_media_*) taking data.type
        announce/tts, so fall back to that if send_message is rejected.
        """
        attempts = [
            ("send_message", {"entity_id": notify_entity, "message": message}),
        ]
        service = notify_entity.split(".", 1)[1] if "." in notify_entity else notify_entity
        if service and service != "send_message":
            attempts.append((service, {"message": message,
                                        "data": {"type": "announce"}}))
            attempts.append((service, {"message": message,
                                        "data": {"type": "tts"}}))
        errors = []
        for svc, data in attempts:
            try:
                self.call_service("notify", svc, data)
                return
            except HAError as exc:
                errors.append(str(exc))
                log.warning("notify.%s failed (%s); trying fallback", svc, exc)
        raise HAError("all notify attempts failed: " + " | ".join(errors))

    def render_template(self, template: str) -> str:
        """POST /api/template (admin token) -> plain-text result."""
        req = urllib.request.Request(
            self.base + "/api/template", method="POST",
            data=json.dumps({"template": template}).encode(),
            headers={"Authorization": f"Bearer {self.token}",
                     "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read().decode("utf-8", "replace").strip()
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", "replace").strip()
            except Exception:
                detail = ""
            if self.token:
                detail = detail.replace(self.token, "<redacted>")
            raise HAError(f"POST /api/template failed: HTTP {exc.code} "
                          f"{exc.reason}: {detail[:300]}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise HAError(f"POST /api/template failed: {exc}") from exc

    def device_id_for_entity(self, entity_id: str) -> str:
        """HA device-registry id for an entity, via template render.

        alexa_devices.send_text_command targets a device_id, not an
        entity_id, and REST has no device-registry endpoint; the
        documented template function device_id() is the bridge.
        Cached: registry ids are stable for a device's lifetime."""
        if not re.fullmatch(r"[a-z_]+\.[a-z0-9_]+", entity_id or ""):
            raise HAError(f"cannot resolve device_id for {entity_id!r}")
        cached = self._device_id_cache.get(entity_id)
        if cached:
            return cached
        result = self.render_template(
            "{{ device_id('%s') or '' }}" % entity_id)
        if not result or result == "None":
            raise HAError(f"no HA device_id for {entity_id} "
                          "(entity not attached to a device?)")
        self._device_id_cache[entity_id] = result
        return result

    def echo_custom_command(self, media_player_entity: str,
                            command: str, routine_button: str = "",
                            device_id: str = "") -> str:
        """Send Alexa a command as if spoken, e.g. "Show front door".

        Fallback chain (live failure 2026-12-23: play_media
        media_content_type=custom is an Alexa Media Player (HACS)
        feature; the official Alexa Devices integration treats
        "custom" as a music provider and returns HTTP 500):
          1. routine button (button.*) if configured — explicit
             user setup, Alexa Devices exposes routines as buttons;
          2. alexa_devices.send_text_command — official integration,
             text command as if spoken, targets device_id;
          3. media_player.play_media custom — Alexa Media Player.
        Returns the route that worked; the winning route is cached
        per target so later calls don't re-probe failing routes.
        The camera must already be known to Alexa under that name
        ("Alexa, show front door" works by voice)."""
        attempts = []
        if routine_button:
            attempts.append(("routine-button", lambda: self.call_service(
                "button", "press", {"entity_id": routine_button})))
        if media_player_entity:
            def _text_command():
                did = device_id or self.device_id_for_entity(
                    media_player_entity)
                self.call_service("alexa_devices", "send_text_command", {
                    "device_id": did, "text_command": command})
            attempts.append(("alexa-devices-text-command", _text_command))
            attempts.append(("alexa-media-player-custom", lambda:
                             self.call_service("media_player", "play_media", {
                                 "entity_id": media_player_entity,
                                 "media_content_id": command,
                                 "media_content_type": "custom"})))
        if not attempts:
            raise HAError("no Echo command route configured "
                          "(media player / routine button both blank)")
        key = (media_player_entity, routine_button)
        preferred = self._echo_route_cache.get(key)
        if preferred:
            attempts.sort(key=lambda a: a[0] != preferred)
        errors = []
        for route, attempt in attempts:
            try:
                attempt()
                self._echo_route_cache[key] = route
                if errors:
                    log.info("Echo command %r succeeded via %s "
                             "(after %d failed route(s))",
                             command, route, len(errors))
                return route
            except Exception as exc:
                errors.append(f"{route}: {exc}")
                log.warning("Echo command %r via %s failed (%s); "
                            "trying fallback", command, route, exc)
        raise HAError("all Echo command routes failed: "
                      + " | ".join(errors))

    def show_camera(self, media_player_entity: str, command: str,
                    routine_button: str = "",
                    device_id: str = "") -> str:
        return self.echo_custom_command(
            media_player_entity, command,
            routine_button=routine_button, device_id=device_id)

    def camera_snapshot(self, camera_entity: str) -> bytes:
        req = urllib.request.Request(
            f"{self.base}/api/camera_proxy/{camera_entity}",
            headers={"Authorization": f"Bearer {self.token}"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError) as exc:
            raise HAError(f"camera snapshot failed: {exc}") from exc

    def camera_stream(self, camera_entity: str):
        """Open HA's MJPEG stream for a camera entity. Returns the raw
        response (caller reads chunks and closes it). Per-frame
        camera_proxy snapshots proved ~1.5-2s each live (2026-12-22),
        starving pose to 3-4 samples per watch; the stream delivers
        continuous frames instead."""
        req = urllib.request.Request(
            f"{self.base}/api/camera_proxy_stream/{camera_entity}",
            headers={"Authorization": f"Bearer {self.token}"})
        try:
            return urllib.request.urlopen(req, timeout=self.timeout)
        except (urllib.error.URLError, TimeoutError) as exc:
            raise HAError(f"camera stream failed: {exc}") from exc

    def wait_for_person(self, entity_id: str, on_state: str,
                        poll_interval: float = 2.0) -> None:
        """Block until the person sensor turns on. Websocket first (instant,
        near-zero idle CPU), polling fallback with reconnect backoff."""
        while True:
            try:
                self._wait_websocket(entity_id, on_state)
                return
            except Exception as exc:  # websocket lib missing / HA restarted
                log.warning("websocket wait failed (%s); polling fallback", exc)
            try:
                if self._wait_polling(entity_id, on_state, poll_interval):
                    return
            except HAError as exc:
                log.warning("polling failed (%s); retrying in 15s", exc)
                time.sleep(15)

    def _wait_polling(self, entity_id: str, on_state: str, interval: float) -> bool:
        previous = self.get_state(entity_id)
        while True:
            time.sleep(interval)
            state = self.get_state(entity_id)
            if state == on_state and previous != on_state:
                return True
            previous = state

    def _wait_websocket(self, entity_id: str, on_state: str) -> None:
        import websocket  # websocket-client; optional dependency

        ws_url = self.base.replace("http://", "ws://").replace("https://", "wss://")
        ws = websocket.create_connection(f"{ws_url}/api/websocket", timeout=30)
        try:
            ws.recv()  # auth_required
            ws.send(json.dumps({"type": "auth", "access_token": self.token}))
            auth = json.loads(ws.recv())
            if auth.get("type") != "auth_ok":
                raise HAError(f"HA websocket auth failed: {auth.get('type')}")
            ws.send(json.dumps({"id": 1, "type": "subscribe_events",
                                "event_type": "state_changed"}))
            log.info("subscribed to HA state_changed for %s", entity_id)
            # Idle sockets time out (seen live 2026-12-22: dropped to 2s
            # polling). Wake every 20s and ping so the connection stays up
            # and person events arrive instantly.
            ws.settimeout(20)
            while True:
                try:
                    raw = ws.recv()
                except websocket.WebSocketTimeoutException:
                    ws.ping()
                    continue
                msg = json.loads(raw)
                event = (msg.get("event") or {}).get("data") or {}
                if event.get("entity_id") != entity_id:
                    continue
                new = (event.get("new_state") or {}).get("state")
                old = (event.get("old_state") or {}).get("state")
                if new == on_state and old != on_state:
                    return
        finally:
            try:
                ws.close()
            except Exception:
                pass
