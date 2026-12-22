# Home Assistant side — one-time setup (all local, nothing exposed)

HA stays exactly as private as it is today. The watcher runs on the same
NAS/LAN and talks to HA locally. No port forwarding, no cloud, no Nabu Casa
needed for this.

## 1. Find your entity IDs (2 minutes, in the HA UI)
1. HA → **Settings → Devices & Services → Entities**.
2. Search your Tapo camera name. Note:
   - the **camera** entity, e.g. `camera.tapo_living_room`
   - the **person/motion binary sensor**, e.g.
     `binary_sensor.tapo_living_room_person` (name varies by Tapo model and
     integration — TP-Link/Tapo integration usually exposes motion and,
     on AI models, person detection).
   - Tip: wave/walk in front of the camera and watch which binary sensor
     flips to `on`. That's your `person_sensor_entity`.
3. If there is **no person sensor**, only motion: use the motion sensor.
   The watcher then checks for a wave on any motion — still fine, it just
   wakes slightly more often. Tell Muse which one you have.

## 2. Alexa Media Player (so HA can make Alexa speak any text)
1. Install **HACS** if you don't have it (HA → Settings → Add-ons is for
   HA OS; HACS itself is a custom integration — follow hacs.xyz, local only).
2. HACS → Integrations → search **Alexa Media Player** → install → restart HA.
3. Settings → Devices & Services → **Add Integration → Alexa Media Player**,
   sign in with your Amazon account (this is Amazon's own login flow; the
   integration then talks to Amazon like the Alexa app does).
4. Your Echo appears as a media player **and** a notify entity, e.g.
   `notify.alexa_media_echo_dot`. That notify entity is what goes in
   `alexa_notify_entity`.
5. Test it before WaveGreet: HA → Developer Tools → Services →
   `notify.send_message`, target your notify entity, message
   `Testing WaveGreet` → Call Service. She should speak. (Modern
   notify entities like `notify.<device>_announce` are targets of
   `notify.send_message`, not services; calling them directly
   returns HTTP 400. WaveGreet falls back to the legacy per-device
   service with `data.type` announce/tts for older setups.)

> Honest note: Alexa Media Player is a community integration that mimics
> the Alexa app; Amazon occasionally changes things and it needs an update
> or re-login. That's the known trade-off of Route B dynamic greetings.

## 3. Long-lived access token (watcher → HA)
1. HA → click your **profile** (bottom-left) → **Security** tab.
2. **Long-lived access tokens → Create Token**, name it `wave-greet`.
3. Copy it once into `.env` as `HA_TOKEN=...` on the NAS. Never share it,
   never commit it. Revoke anytime from the same screen — rollback lever.

## 4. Optional: presence condition
Settings → People → your person entity, e.g. `person.you`. If the HA
companion app is on your iPhone, it reports `home`/`not_home`. Put it in
config as `presence_entity` and WaveGreet will only greet when you're home
(wave + phone = near-certain it's you). Skip it and wave alone triggers.

## 5. Tapo RTSP (only if not using HA camera proxy)
Tapo app → camera → Settings → Advanced → **Camera Account** → create a
local username/password. Stream URL is typically:
`rtsp://<user>:<pass>@<camera-LAN-IP>:554/stream1` (stream2 = lower res,
actually preferable here — wave detection doesn't need 2K).
If RTSP is unavailable on your model/firmware, use
`use_ha_camera_proxy: true` + `camera_entity` instead — HA serves snapshots
and no camera account is needed.
