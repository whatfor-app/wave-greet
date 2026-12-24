# WaveGreet 👋🔊

Wave at your Tapo camera → Alexa greets you by name.

The wave is a secret handshake: nobody waves at a camera unless they know
the trick, so a wave means "it's me" — no face recognition anywhere.
Home Assistant is thin glue only (person event in, Alexa speech out);
everything runs locally on your NAS, HA stays unreachable from outside
exactly as you have it.

## How it works
1. Tapo detects a person → HA sensor flips on.
2. Watcher (this package, one small container) wakes, grabs ~8 seconds of
   frames at 6 fps from the Tapo RTSP stream or HA's MJPEG camera stream
   (latest frame only; per-frame HA snapshots proved ~2 s each live and
   starved pose to 3-4 samples/watch — snapshots are now fallback only).
   Frames are downscaled to 640px wide before Pose.
3. MediaPipe Pose (lite, CPU) tracks your wrist; raised above shoulder +
   side-to-side oscillation = wave.
4. Wave → HA tells Alexa Media Player to speak the greeting.
   10-minute cooldown: one wave, one greeting.
5. No wave → nothing. Visitor, delivery, you walking past: silence.

Idle cost is near-zero (blocked on HA's websocket). It only works for
~8 seconds after a person event, capped at 512 MB RAM / 1 CPU in compose.

> **Dependency pins are exact on purpose.** `mediapipe==0.10.21` is the
> last 0.10.x with the legacy `mp.solutions.pose` API (removed in
> 0.10.30; a range pin pulling 0.10.35 crashed tracking live on
> 2026-12-22). The container self-checks the pose API at startup and
> logs the mediapipe version. Don't unpin without testing PoseTracker
> against the new version first.

## Install — CasaOS tap route (recommended, no terminal)
Prerequisite: HA side done once — Tapo person sensor + camera entities,
Alexa Media Player notify entity, long-lived token (`ha/SETUP.md`).

1. CasaOS → **Apps → Install a customized app** (top-right menu).
2. Paste this compose, replacing the token and the three `CHANGE_ME`
   entity IDs with yours:
   ```yaml
   services:
     wave-greet:
       image: ghcr.io/whatfor-app/wave-greet:sha-CHANGE_ME  # immutable tag, never :latest
       container_name: wave-greet
       restart: unless-stopped
       network_mode: host
       mem_limit: 512m
       cpus: 1.0
       logging:
         driver: json-file
         options:
           max-size: "5m"
           max-file: "3"
       environment:
         HA_TOKEN: "PASTE_YOUR_TOKEN_HERE"
         WAVE_GREET_HA_URL: "http://127.0.0.1:8123"
         WAVE_GREET_PERSON_SENSOR_ENTITY: "binary_sensor.CHANGE_ME"
         WAVE_GREET_ALEXA_NOTIFY_ENTITY: "notify.CHANGE_ME"
         WAVE_GREET_CAMERA_ENTITY: "camera.CHANGE_ME"
         WAVE_GREET_USE_HA_CAMERA_PROXY: "true"
         WAVE_GREET_DRY_RUN: "true"
         # WAVE_GREET_GREETING_NAME: ""   # optional; blank = nameless
   ```
   (`WAVE_GREET_HA_URL` assumes HA runs on the same NAS; otherwise use
   HA's LAN address.)
3. Tap **Install**. First pull downloads the image (~700 MB–1 GB).
4. Open the app's **logs** in CasaOS. Walk in front of the camera and
   wave. You want: `person detected` → `wave check: is_wave=True` →
   `DRY-RUN would speak...`. Dry-run means Alexa stays silent for now.
5. Happy? Edit the app in CasaOS, set `WAVE_GREET_DRY_RUN` to `false`,
   restart the app, wave again — Alexa greets you for real.

Updates later: change the CasaOS **Tag** to the new immutable
`sha-<short>` tag and Save. Never deploy `:latest` — it is a floating
tag, restart can reuse a cached image, and logs cannot prove which
build ran (live lesson 2026-12-24). Startup logs
`wave-greet version <v> build <v>+<sha> starting`; `/health` carries
`version`/`build` too. Confirm that line before any retest.

## Before you install (read-only headroom check)
If your NAS runs other services, check headroom first — these commands
change nothing:
```bash
free -h
docker stats --no-stream
df -h /
```
You want roughly ≥1 GB RAM free. The image is ~700 MB–1 GB on disk
(MediaPipe + OpenCV wheels); runtime RAM is capped at 512 MB.

## Install — terminal route (build from source, on the NAS)
1. Copy this folder to the NAS, e.g. `/DATA/AppData/wave-greet/`.
2. Do the HA side once: `ha/SETUP.md` (find entity IDs, Alexa Media
   Player, long-lived token).
3. Configure:
   ```bash
   cd /DATA/AppData/wave-greet
   cp config.example.yaml config.yaml   # fill in entity IDs + RTSP/proxy
   cp .env.example .env                 # put HA_TOKEN here
   ```
4. Validate without starting anything:
   ```bash
   docker compose build
   docker compose run --rm wave-greet python -m watcher.main --check-config
   ```
5. Start in **dry-run** (default): it logs "would speak" and never talks.
   ```bash
   docker compose up -d
   docker compose logs -f
   ```
   Walk in front of the camera and wave. You want log lines:
   `person detected` → `wave check: is_wave=True` →
   `DRY-RUN would speak via notify...: 'Welcome home...' (nameless unless WAVE_GREET_GREETING_NAME set)`
6. Happy? Set `dry_run: false` in `config.yaml`, then
   `docker compose restart wave-greet`. Wave again. Alexa should greet you.


## Tuning if it misbehaves
- **Misses your wave / slow to greet:** defaults are already loosened
  for a high camera angle (`raised_margin: 0.02`,
  `min_raised_fraction: 0.60`, early-exit `0.65`, `min_amplitude: 0.03`) and detection
  segment-searches the watch, so hand-down walk-in time doesn't delay
  the greeting. A bent-elbow wave counts too (forearm up, wrist above
  elbow) — no straight arm needed. Face the camera, check you're lit.
  Still missing? Check the `geom[...]` geometry in the wave-check log
  and lower `min_amplitude` to 0.02, or raise
  `WAVE_GREET_WAVE_SHOULDER_TOLERANCE` (default 0.15).
- **False greetings:** wave must now be head-height (wrist near nose
  for >=35% of the burst), mostly raised (>=60%, >=65% for early
  exit), swing >=30% of shoulder width, with no pose identity jump
  or fast pan/passing body velocity — neighbours walking past,
  arm-swing and holding a child's hand should not greet. Still
  false? Raise `min_reversals` to 3 or
  `WAVE_GREET_WAVE_MIN_HEAD_FRACTION`, or enable `presence_entity`.
- **Logs:** `docker compose logs -f` — every decision is logged with its
  reason, plus a `watch stats:` line per watch (source, frames received/
  attempted/dropped, avg fetch/decode/pose ms, frame size, effective fps).
  If `effective_fps` < 4, that line says which stage is slow. Keep
  `cpus: 1.0` unless `avg_pose_ms` > ~150. Health:
  `curl http://127.0.0.1:8765/health` on the NAS.

## Rollback
```bash
docker compose down        # stops WaveGreet completely
```
HA, Tapo, Alexa and your other NAS services: untouched. Revoke the `wave-greet`
token in HA profile → Security if you want it fully gone.

## Safety / privacy
- No face recognition, no identity templates, no frames stored or sent
  anywhere. Frames are processed in memory on your NAS and discarded.
- HA is never exposed; watcher only makes local connections.
- Token lives in `.env` on the NAS; config ships with placeholders only.

## Smart greeting (v2, on by default — zero setup)
The greeting adapts to the time of day (morning/afternoon/evening/night
phrasings, rotating so it never repeats the last one), notes the first
wave of the day in the morning/afternoon, and gets weekend flavour on
Sat/Sun. Context-aware: the camera is outside the main door, so a wave
usually means arriving home — outside weather ("It's 24 degrees and
clear outside", auto-discovered from HA's first `weather.*` entity) is
only spoken on the first wave of a morning, when you're heading out.
Arrival greetings instead mention indoor temperature ("It's 26 degrees
inside") if HA has a `climate.*` entity reporting
`current_temperature`. Both come from one cached HA states fetch
(30 min, 1.5 s timeout, fails silent). Kept under
~25 spoken words. Optional env vars (none required):
`WAVE_GREET_SMART_GREETING=false` restores the plain
`greeting_template`; `WAVE_GREET_WEATHER_ENTITY=weather.x` picks a
specific weather entity instead of auto-discovery.

The greeting is also delayed: the camera is outside the gate and the
Echo is inside, so speaking the instant you wave means it's over
before you get in. `WAVE_GREET_GREETING_DELAY_SECONDS` (default 25,
0 = immediate) schedules the greeting on a timer after the wave —
the watcher keeps working meanwhile (next watch, camera show), a
second wave during the delay doesn't queue a duplicate, and the
10-minute cooldown starts at the wave. The message is rendered when
spoken, so the time it announces is the time you hear it. Dry-run
logs `greeting in 25s` then the usual `DRY-RUN would speak...`.

The wave is the household's secret handshake — only family knows
it — so the greeting is warm and personal but nameless by default
(anyone in the household may wave; set
`WAVE_GREET_GREETING_NAME` only if you want a name spoken).

Want the bedroom Echo to know the moment family is at the gate?
Set one env var and it gets an **immediate** alert on an accepted
wave — "Secret handshake at the gate — one of us is home!"
(rotating variants, never a name) — while the main Echo greeting
stays delayed so it's heard once you're inside. Same
cooldown/duplicate guard, one alert per accepted wave, and either
Echo failing never blocks the other:

```
WAVE_GREET_WAVE_ALERT_NOTIFY_ENTITY=notify.bedroom_echo_announce
```

Use that Echo's announce notify entity (Developer Tools → States,
search `notify.`). Blank/unset = main Echo only, as before.
Dry-run logs `DRY-RUN would alert...` immediately, then the delayed
`DRY-RUN would speak...`.

On that same wave, if the sustained-motion camera show below is
configured (`WAVE_GREET_SHOW_CAMERA_MEDIA_PLAYER`), the bedroom
Echo **also shows the front-door camera immediately** — family
inside sees who is home, no 30 s wait — then goes home after
`WAVE_GREET_SHOW_HOME_AFTER_SECONDS` (default 15) as usual. A wave
show bypasses the motion-show cooldown (family outranks a recent
stranger show; the greeting cooldown already limits waves) but
refreshes it, so sustained motion won't redundantly re-show the
same arrival. Alert, camera show and greeting are
failure-isolated: any one failing never blocks the others.

## Sustained-motion camera show (optional, off by default)
Brief motion at the door is usually a false positive; motion that stays
on is someone actually there. Set one env var and WaveGreet shows the
camera on an Echo Show only after **30 s of continuous motion**:

```
WAVE_GREET_SHOW_CAMERA_MEDIA_PLAYER=media_player.bedroom_echo_show
```

It sends that Echo the command `Show front door` as if spoken — the
camera must already be known to Alexa under that name (i.e. "Alexa,
show front door" works by voice). Route chain, first that works wins
and is then cached (log line `camera show sent ... via <route>`):

1. **Alexa routine button** if `WAVE_GREET_SHOW_CAMERA_ROUTINE_BUTTON`
   is set (see below);
2. **`alexa_devices.send_text_command`** — the official Alexa Devices
   integration's text-command action. It targets an HA `device_id`,
   which WaveGreet resolves automatically from the media_player
   entity (template render; needs an admin long-lived token). If
   resolution is blocked, set `WAVE_GREET_SHOW_CAMERA_DEVICE_ID`
   (find it in HA → Developer Tools → Template:
   `{{ device_id('media_player.bedroom_echo_show') }}`);
3. **`media_player.play_media` with `media_content_type: custom`** —
   Alexa Media Player (HACS) only. On the official integration this
   returns HTTP 500 "custom is not available as a music provider"
   (seen live 2026-12-23), which is why it is last, not first.

Optional routine-button route (only if text command misbehaves):
Alexa app → More → Routines → + → name it e.g. "WaveGreet show front
door" → When: Voice, phrase "wave greet show front door" → Add
action → Custom → type `show front door` → choose the bedroom Echo
as the device → Save. HA then exposes it as a `button.*` entity
(Settings → Devices & services → Alexa Devices → entities); set
`WAVE_GREET_SHOW_CAMERA_ROUTINE_BUTTON=button.<that entity>`. Same
recipe with Custom `go home` for
`WAVE_GREET_SHOW_HOME_ROUTINE_BUTTON`. No routine is needed in the
normal case.

The delayed welcome greeting speaks on the main Echo only by
default. If the timing is off, tune
**`WAVE_GREET_GREETING_DELAY_SECONDS`** (default 25; wave at gate →
speak once inside, 0 = immediate). Optionally,
`WAVE_GREET_GREETING_ON_ALERT_ENTITY=true` also speaks it on the
wave-alert (bedroom) Echo.

Optional overrides:
`WAVE_GREET_SHOW_CAMERA_COMMAND` (default `Show front door`),
`WAVE_GREET_SHOW_AFTER_SECONDS` (default 30),
`WAVE_GREET_SHOW_COOLDOWN_SECONDS` (default 300, min gap between
shows; motion must also clear and re-trigger),
`WAVE_GREET_SHOW_HOME_AFTER_SECONDS` (default 15: after showing the
camera, send the Echo back home with the command `Go home`
(same route chain);
0 = leave the camera up), and `WAVE_GREET_SHOW_HOME_COMMAND`
(default `Go home`). A new show before the timer fires resets it, so
the camera stays up for the full delay after the latest show. Runs on
its own polling
thread, so it works while a wave watch is in progress. If you had an
Alexa routine showing the camera on *any* motion, disable it — this
replaces it. In dry-run it only logs.

## Tamper guard — shoe rack / dustbin interaction alert (Telegram)

Someone handling the shoe racks or dustbin **without** the secret
handshake wave gets a Telegram photo alert. Family wave in the same
visit (or within 3 minutes) exempts — always alert otherwise, day or
night. Caption says "interacting", never "stealing": the photo shows
what happened, pose can't tell taking a shoe from placing one.

How it scores an episode (watch extends to 30 s while a person is
present; motion with nobody there ends at the normal 8 s window):
alert at 4 points — sustained wrist reach-in >=2 s with the body
adjacent to the zone (4), or partial reach >=0.8 s (2) + bend/
low-reach >=2 s (2), or bend (2) + lingering stationary at the zone
8 s+ (2). Brief wrist entries award nothing and never alert alone
(retuned after live false alerts 2026-12-23: 0.4 s reach-in x2 with
zones drawn on empty floor and the person far away). Wrist-in-zone
with the body far from the zone never scores. The camera pans to
keep the person centred, so zones are anchored by background-shift
estimation (~2 fps): ORB feature matching when the scene has texture,
phase correlation (global Fourier, no keypoints) as fallback for
plain walls / night IR that starve ORB; agreement between the two
boosts confidence. Frames that can't be anchored never score
reach-in and pose-relative signals from them are capped below the
alert threshold. A Telegram alert needs an evidence frame with the
person adjacent to the zone; anchor confidence then decides by
strength — a bare-threshold score (4) needs >=60% confidence or it
is a log-only would-alert, but a strong score (>=5, multiple
sustained signals combined) alerts even at 0% anchor confidence,
with the caption saying so (live 2026-12-23: score 5/4 cabinet
interaction was vetoed by 0% confidence on plain walls; brief-entry
false shapes score 0 and can never reach a strong score). Caption
includes score breakdown and anchor confidence. Pause alerts any time with
`WAVE_GREET_TAMPER_ENABLED=false` in CasaOS env (or remove both
Telegram env vars to return to log-only calibration).

**Safe default: log-only.** With no Telegram env set, the guard logs
`tamper WOULD-ALERT ...` and sends nothing — run it that way for a
calibration week and check the logs against real visits. To go live,
add both in CasaOS env (never in chat, never in this repo):

```
WAVE_GREET_TELEGRAM_BOT_TOKEN=<your bot token>
WAVE_GREET_TELEGRAM_CHAT_ID=<your chat id>
```

Bot is standalone (not in HA): the container calls the Telegram Bot
API `sendPhoto` directly with the best in-hand frame, zone outlined.
Token is never logged. 10-minute cooldown between alerts. Dry-run
also logs only. `WAVE_GREET_TAMPER_ENABLED=false` turns it off.

### Calibration (required before going live)

Default zones were recalibrated 2026-12-23 from alert photos (shoe
rack bottom-left, small dustbin centre-left at the bottom, beside
it) and are deliberately tight — the earlier huge defaults covered
empty floor/wall. They still **must** be calibrated to your park
framing:

1. Let the camera settle at its park/home framing, corridor empty
   (nobody triggering pan/track). Take a snapshot (Tapo app or HA
   camera entity). This exact framing is what the polygons mean.
2. Note each zone's corners as fractions of width/height (0..1,
   origin top-left), tight around the object, not the floor in
   front of it: e.g. rack x 0.01-0.30, y 0.62-0.98; dustbin
   x 0.30-0.42, y 0.70-0.98.
3. Set `WAVE_GREET_TAMPER_ZONES` in CasaOS env to JSON, e.g.
   `[{"name":"shoe_rack","polygon":[[0.01,0.62],[0.30,0.62],[0.30,0.98],[0.01,0.98]]},{"name":"dustbin","polygon":[[0.30,0.70],[0.42,0.70],[0.42,0.98],[0.30,0.98]]}]`
4. Walk-test in log-only mode: family arrive+wave+shoes (exempt log),
   no-wave rummage at rack for a few seconds (would-alert with
   person-adjacent evidence frame), delivery walk-past and brief
   shoe touch (nothing / below-threshold log). Check
   `anchor_confidence` and `rejected_reach` in the logs. Tune
   polygons until logs match reality, then add the Telegram env.

Honest limits: zones are anchored relative to the episode's first
frame, so if the camera starts an episode already panned away from
park framing, zone placement is off by that offset (anchoring tracks
*changes* during the episode). Object-moved/toppled detection is not
in this MVP (needs park-position comparison; see TAMPER_DESIGN.md).
Single-person pose: a second person may be missed. Alert lands at
episode end (person gone or 30 s cap) so a wave later in the visit
still exempts.


Pose-relative evidence integrator (2026-12-24, replaces shape
branches): the tracking camera centres the person, so park-frame
zones can be perfectly anchored yet never adjacent to the tracked
body. One signed evidence state E (seconds-equivalent) integrates
stillness x hand-activity per frame and decays when evidence stops;
alert at peak E >= 3.6. Stillness uses body-centre speed AND
background-shift speed (tracked walking keeps the body centred
while the world moves). Hand activity: +1 interaction band
(below shoulder, offset sideways from hip = object side) or
deep+bent; +0.8 wrist occluded/disappeared while bent (hand inside
cabinet/bin is evidence, not absence); -0.6 phone/clasp at waist;
-1 raised hand. EMA smoothing (fast rise, slow drain) plus 0.7s
occlusion hold interpolates dropped samples at ~4.8fps instead of
truncating runs; sustained negatives drain E. This generalises
because it models the physical event (stationary person + hand
working at an object side, over time) rather than enumerating
poses: new cabinet/rack/bin geometries change rates, not branches.
Zone scoring remains as a parallel input naming the object when
geometry allows. Walk-past, neighbours, 3s pause, 3.5s shape,
resting hand, phone-at-waist stay silent; handshake exempts.

## Stranger linger alert (Telegram)

An unknown person who stays in the corridor **60 s+** without the
secret-handshake wave gets a Telegram photo alert — same bot env as
the tamper guard, zero new required env. No Telegram env = log-only
`linger WOULD-ALERT ...`. Caption gives duration and whether they
were mostly still or moving around; walking back and forth for 60 s
still counts. Family handshake in the visit (or within 3 minutes)
exempts. 10-minute cooldown.

Presence is pose-based, tracked in segments: neighbours walking past
(<20 s), a brief delivery stop, and motion-sensor latch with nobody
in frame never alert. A presence gap over 5 s (left and re-entered,
or a second passer-by) starts a fresh timer, and a body-centre jump
(pose switching identity between people) does the same — two
people's timers never stitch together. Short pose dropouts (<=5 s)
don't reset. The episode watch extends to 75 s only while a person
is actually present and ends 8 s after they leave, so motion false
positives still end at the normal window.

Tuning (CasaOS env, all optional): `WAVE_GREET_LINGER_SECONDS`
(default 60), `WAVE_GREET_LINGER_COOLDOWN_SECONDS` (default 600),
`WAVE_GREET_LINGER_ENABLED=false` pauses it. Optional Echo announce:
set `WAVE_GREET_LINGER_ALERT_NOTIFY_ENTITY=notify.bedroom_echo_announce`
to also speak "Someone has been at the gate for N seconds" once per
alert; blank (default) = Telegram only. Health stamps:
`last_linger_alert` / `last_linger_would_alert`. Below-threshold
episodes log `linger: below threshold duration=...` for calibration.

Honest limits: single-person pose — if two people linger together,
the timer follows whichever body pose tracks. Alert lands at episode
end (person gone 8 s, or the 75 s watch cap) so a wave later in the
visit still exempts; someone still standing there at the cap alerts
then. It says "unknown person", never who they are.

## Crowd at gate (Telegram + bedroom camera)

**3+ people** at the gate sustained **10 s+** -> Telegram photo
(count annotated) plus bedroom Echo camera show (go-home after
15 s, same show path as wave/motion). A crowd with a secret
handshake = guests: log / optional Echo "Guests at the gate" note,
no Telegram alarm. Brief family group passing, 2 people, and
flickery counts stay silent (qualifying fraction >= 70% of the
segment). 10-minute cooldown. Zero new required env; no Telegram
env = log-only `crowd WOULD-ALERT ...` (camera show still runs).

Counting method, honestly: pose is single-person, so faces are
counted with OpenCV Haar cascades bundled in the image (~2 fps,
480px grey, frontal+profile merged). Counting boxes only — no
recognition, no identity. Limits: backs of heads, turned faces and
high-angle tops of heads undercount, so a crowd facing away may
stay silent; posters/photos could false-count (the sustained rule
mitigates); far faces under ~28px are ignored.

Tuning: `WAVE_GREET_CROWD_MIN_PEOPLE` (3), `WAVE_GREET_CROWD_SECONDS`
(10), `WAVE_GREET_CROWD_COOLDOWN_SECONDS` (600),
`WAVE_GREET_CROWD_SHOW_CAMERA=false` disables the show,
`WAVE_GREET_CROWD_ALERT_NOTIFY_ENTITY` optional Echo announce/guest
note (blank default), `WAVE_GREET_CROWD_ENABLED=false` pauses.
Health: `last_crowd_alert` / `last_crowd_would_alert`.

## Stranger photographing (Telegram)

A sustained **phone-hold pose 5 s+** with no handshake -> Telegram
photo captioned "possible photographing/filming". Pose proxy: both
wrists up at chest/face height close together (or one wrist centred
in front of torso), elbows bent, facing camera, hands still
(midpoint range <= 0.06). Wave oscillation, phone call (wrist at
ear), waist-level phone check, brief holds and moving/panning
holds stay silent. Handshake exempts. 10-minute cooldown. Zero new
required env; no Telegram env = log-only would-alert.

Honest limits: the pose model cannot see a phone, cannot tell
filming the house from a selfie/video call/reading, and does not
know direction — the photo is the evidence, the caption only claims
"possible". Side-on, far, overhead or moving holds are missed by
design. Tuning: `WAVE_GREET_PHOTOGRAPHING_SECONDS` (5),
`WAVE_GREET_PHOTOGRAPHING_COOLDOWN_SECONDS` (600),
`WAVE_GREET_PHOTOGRAPHING_ENABLED=false` pauses. Health:
`last_photographing_alert` / `last_photographing_would_alert`.
Below-threshold episodes log best candidate duration for calibration.

## Future gestures (not in v1)
Thumbs-up = lights/music scene, palm-out = do-not-disturb, pinch =
AirHarp-style controls. Wave first, prove it on your camera, then cook.

## Alexa speech call
Modern notify entities (e.g. `notify.<device>_announce`) are spoken to
via the `notify.send_message` service with the entity as target — they
are not services themselves. WaveGreet tries that first and falls back
to the legacy per-device notify service (`data.type` announce, then
tts) for older Alexa Media Player setups. Set the container `TZ`
(e.g. `Asia/Kolkata`) so the greeting time is local, not UTC.
