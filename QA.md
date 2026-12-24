# WaveGreet QA — v1.1.1 (prepared locally 2026-12-22, NOT published)

## v1.1.1 — live bug fix: mediapipe solutions API removed
- **Bug (NAS logs 2026-12-22 ~20:04 IST):** motion trigger worked
  ("person detected; watching 6s") but tracking crashed instantly:
  `module 'mediapipe' has no attribute 'solutions'`. Root cause:
  `mediapipe>=0.10,<0.11` range pin pulled 0.10.35; legacy
  `mp.solutions` was removed in 0.10.30 (verified: 0.10.30 wheel has
  zero `solutions` entries; 0.10.21 cp311 wheel has
  `mediapipe/python/solutions/pose.py`).
- **Fix:** exact pins for ALL requirements — `mediapipe==0.10.21`
  (last 0.10.x with solutions.pose), `numpy==1.26.4` (mediapipe 0.10.21
  requires numpy<2), `opencv-contrib-python==4.10.0.84` (pinned
  directly; it's mediapipe's own dependency, single cv2),
  `PyYAML==6.0.2`, `websocket-client==1.8.0`. Dockerfile also bakes
  the Pose lite model at build time (first `Pose()` otherwise tries a
  runtime download into root-owned site-packages) and fails the build
  if the solutions API is absent. Chose pin over Tasks
  PoseLandmarker migration: smallest change, same landmarks/thresholds,
  verifiable here; migration is a later, separately-tested step.
- **Startup self-check:** container now imports mediapipe at start,
  logs `pose API self-check OK: mediapipe <version> ...`, and exits
  fail-fast if the API is missing — never again a silent crash on
  first motion. Import-only, no model load at startup.
- Unit tests: **24/24 pass** (22 + 2 pose_api_check regression tests).

# WaveGreet QA — v1.1

## v1.1 changes (from first live install, same evening)
- **Early wave exit:** wave is checked every frame on a trailing window;
  greeting fires the instant the 2nd reversal lands (~2 s wave) instead of
  after the full 6 s watch. Hand-down walk-in samples are trimmed so they
  don't dilute the raised fraction.
- **Websocket keepalive:** 20 s ping loop. v1 idled out live and dropped
  to 2 s polling; v1.1 stays subscribed so person events arrive instantly.
- Unit tests: **22/22 pass** (18 v1 + 4 new: early fire, no static fire,
  empty, idle-timeout ping). Not yet device/NAS-verified; publishing the
  image update needs the owner's yes, then CasaOS update/reinstall.

# WaveGreet QA — v1

## Results (run here, 2026-12-22)
- Unit tests: **18/18 pass** (`python3 -m unittest discover -s tests -v`)
  - Wave logic TC-01…TC-11: clear wave, either hand, raised-static,
    walking swing below shoulder, jitter, two-hand cases, slow drift,
    low visibility, barely-raised, configurable thresholds.
  - Cooldown TC-12/13, config TC-14…17, greeting render TC-18.
- `--check-config` on the shipped example correctly reports all four
  placeholder problems and exits 2 (fail-safe, no silent half-config).
- Tests use synthetic wrist trajectories only — no model download, no
  camera, no network.

## Resource footprint (estimates, to verify on the NAS)
- Idle: Python process blocked on websocket ≈ 30–60 MB RAM, ~0% CPU.
  MediaPipe/OpenCV are imported lazily on the first person event.
- Active (~6 s per person event): MediaPipe Pose lite + OpenCV decode at
  6 fps ≈ 250–450 MB RAM, well under 1 core on an old x86 CPU.
  Compose hard-caps: `mem_limit: 512m`, `cpus: 1.0`.
- Disk: image ≈ 700 MB–1 GB (mediapipe + opencv-headless wheels are fat;
  that's the main cost). Logs capped 5 MB × 3.
- Why MediaPipe Pose lite: wrist+shoulder in one CPU pass, model bundled
  in the official pip wheel (no runtime model download), works at room
  distance where finger-level hand tracking would fail. Alternatives
  (YOLO-pose, MoveNet) are heavier or need separate model fetches.

## Honest limits — NOT verified
- Not run on your NAS, Tapo, HA, or Alexa. Entity IDs, RTSP availability,
  and Alexa Media Player behaviour are all unconfirmed until he installs.
- MediaPipe install size / wheel availability for your NAS CPU arch
  (assumed x86_64; ARM would need different wheels) — first `docker
  compose build` will tell.
- RTSP auth variants: Tapo camera-account credentials, stream1 vs stream2
  paths, and some models/firmware lacking RTSP — HA camera-proxy fallback
  is built in for that case, but snapshot polling fps may be lower.
- Wave thresholds are tuned on synthetic trajectories, not real footage;
  expect one tuning round with your actual camera angle/lighting/distance.
- Alexa Media Player is a community integration mimicking the Alexa app;
  Amazon changes can break TTS until updated/re-logged-in.
- Person sensor may be motion-only on your Tapo model (watcher still works,
  wakes more often). Unknown until entity list is seen.
- HA install type (OS / Supervised / Container / Core) affects HACS and
  add-on steps in ha/SETUP.md.

## Frame-starvation fix (live bug 2026-12-22 21:10 IST)
- Live evidence: motion triggered repeatedly, each 6 s watch yielded only
  3-4 wrist samples, `is_wave=False reason=too few usable samples`.
  Pose found the person; the serial loop (HA camera_proxy snapshot HTTP
  grab + full-size decode + Pose) cost ~1.5-2 s/frame.
- Fix: HA MJPEG stream (`/api/camera_proxy_stream/<entity>`, auth header)
  via producer thread into a one-slot latest-frame buffer (stale frames
  dropped, never queued); snapshot fallback on stream failure or ~2 s
  mid-watch stall; frames downscaled to <=640px before Pose
  (`frame_max_width`); PoseTracker preloaded+warmed at startup and reused;
  `cv2.setNumThreads(1)`; watch window 8 s counted from first frame;
  wave smoothing 3->2 for low fps; per-watch `watch stats:` timing log
  (source, received/attempted/dropped, avg fetch/decode/pose ms, frame
  size, effective fps). MPLCONFIGDIR=/tmp silences matplotlib warning.
- Tests: 35/35 (10 new in tests/test_frames_stream.py: MJPEG parser
  incl. split markers, latest-frame drop, downscale, stream feeding pose
  at >=8 samples/s-window with slow pose, slow-snapshot fallback,
  mid-watch stall fallback, early exit, config defaults/env).
- Expected: stream frames arrive continuously, pose at 640px lite should
  run well under the 167 ms/sample budget at 6 fps, so ~6 usable
  samples/s (~48/watch) if the camera stream itself is >=6 fps.
- NOT verified on NAS: HA MJPEG stream fps/latency for this camera,
  pose ms on the NAS CPU, Docker build. The `watch stats:` log line is
  the evidence to check first after updating.

## Alexa notify 400 fix (live bug 2026-12-22 21:40 IST)
- Live evidence: dry-run off, TZ correct, wave detected in 2.4 s
  (`is_wave=True`, 6.2 effective fps), then `Alexa speak failed:
  POST /api/services/notify/<device>_announce failed: HTTP 400`.
- Root cause: modern HA notify entities (`notify.<device>_announce`)
  are targets, not services. Correct call is `notify.send_message`
  with `{"entity_id": <notify entity>, "message": ...}`.
- Fix: `speak()` tries `notify.send_message` first, falls back to the
  legacy per-device service with `data.type=announce`, then `tts`.
  HTTP errors now include HA's response body (truncated to 500 chars,
  token redacted) so future 400s are diagnosable from logs alone.
- Tests: 40/40 (5 new in tests/test_speak.py: send_message payload
  shape, announce fallback, tts fallback, all-fail error, error-body
  truncation/redaction).
- NOT yet verified on NAS/Alexa until the updated image is pulled and
  a live wave produces speech.

## Smart greeting v2
- watcher/greeting.py: time bands 5-12/12-17/17-22/22-5 with rotating
  variants (never repeats last), weekend pool additions, first-wave-
  of-day note (morning/afternoon), <=25 spoken words.
  WAVE_GREET_SMART_GREETING=false = old template, no HA fetch.
- Context fix (camera is outside; wave = arriving home): outside
  weather clause only on first wave of a morning; afternoon/evening/
  night arrival greetings never mention outside weather, instead
  indoor temperature from first usable climate.* current_temperature
  if present (fail silent, never invented). Weather + climate come
  from one GET /api/states, 30-min cache, 1.5 s fetch timeout.
- Tests: 98/98 full suite (19 in tests/test_greeting.py incl. 6 new
  arrival-context: evening/afternoon/night no outside weather +
  indoor clause, morning first-wave weather, morning second-wave no
  weather, indoor parse/discover, no-climate no clause).
- NOT yet verified live on NAS/HA until image is pulled.

## Greeting delay (gate outside, Echo inside)
- Live feedback: greeting spoke on the wave outside the main gate
  and was over before he opened the gate and got inside.
- watcher/main.py GreetingAnnouncer: wave accepted -> greeting
  scheduled on a daemon threading.Timer after
  WAVE_GREET_GREETING_DELAY_SECONDS (default 25, 0 = immediate
  synchronous speak as before); main loop returns to waiting at
  once, sustained-motion show thread unaffected.
- Semantics: cooldown starts at the wave (when scheduled), so a
  failed speak still consumes it (no retry spam, as before); a
  second wave while pending is ignored without touching cooldown
  (no duplicates queued, even if cooldown < delay or 0); message
  rendered at speak time so announced time/context is current;
  speak failure logs + clears pending. Health state gains
  greeting_pending; dry-run logs "greeting in 25s" then
  "DRY-RUN would speak...".
- Tests: 107/107 full suite (9 new in tests/test_greeting_delay.py,
  fake timer/clock: delay applied + speak on fire, 0 immediate,
  duplicate during delay = single greeting, cooldown starts at
  wave, cooldown<delay pending still blocks, duplicate doesn't
  extend cooldown, dry-run logs, failure clears pending, config
  default/env/validation).
- NOT yet verified live: needs image pull, wave at gate, greeting
  heard inside ~25s later.

## Sustained-motion camera show
- watcher/show_camera.py: SustainedMotion state machine on its own
  polling thread (main loop blocks waiting/watching up to 8s, so the
  30s check cannot live there). Fires once per episode after >=30s
  continuous on-time; off/unavailable/unknown resets; sensor already
  on at startup starts timer at first poll; 300s cooldown from fire
  time (set even if the HA call fails, so no retry spam); if motion
  is still continuous when cooldown expires, it fires then.
- Action: media_player.play_media {entity_id, media_content_id:
  "Show front door", media_content_type: "custom"} via
  ha_client.show_camera. Disabled unless
  WAVE_GREET_SHOW_CAMERA_MEDIA_PLAYER is set; dry-run logs only.
  Failures logged with HA error body, thread keeps polling.
- Go-home: after a successful show, DelayedHome (resettable
  threading.Timer) sends the same Echo the custom command "Go home"
  after WAVE_GREET_SHOW_HOME_AFTER_SECONDS (default 15, 0 disables;
  WAVE_GREET_SHOW_HOME_COMMAND overrides the phrase). A re-show
  before the timer fires cancels/resets it. Failed show schedules
  nothing; go-home failure is logged, no crash/retry. Dry-run logs
  only. Health state gains last_camera_home.
- Tests: 23 in tests/test_show_camera.py (fake clock: 29s no
  fire / 30s fire once, brief motion, clear+retrigger, cooldown
  block, sustained-past-cooldown, unavailable/unknown reset,
  on-at-startup, config env/disabled/problems, play_media payload,
  thread fire + failure-no-spam; fake timer: home fires at 15s,
  disabled at 0, reset on re-show, home failure safe, dry-run sends
  nothing, failed show schedules no home).
- NOT yet verified live: needs the media_player env var set in
  CasaOS, old instant-motion Alexa routine disabled, then someone
  standing at the door >30s.

## Wave-latency tuning (live 2026-12-22 22:07-22:08 IST)
- Live: 8.0s watch, 41 samples, is_wave=False raised=0.44 "wrist not
  raised"; next watch fired only at full 8.1s (reversals=3
  raised=0.67); then stream stall -> snapshot fallback 0 samples.
  User had to wave a lot / wait long. Not intentional.
- Diagnosis: (1) raised gate too strict for the camera angle —
  wrist hovers just above the shoulder line, so margin 0.05 +
  fraction 0.6 rejected/delayed real waves; (2) raised fraction was
  computed over the whole segment, so hand-down walk-in samples
  diluted it; (3) snapshot fallback bug: consumer stall guard was
  2s but an HA snapshot grab takes ~2s, so it gave up before the
  first fallback frame landed.
- Fix: defaults raised_margin 0.05->0.02, min_raised_fraction
  0.6->0.5, min_amplitude 0.04->0.03 (min_reversals stays 2).
  detect_wave now segment-searches (full window, suffixes from
  hand-rise, trailing 2.5/3.5/5s); early check uses trailing 5s.
  Snapshot source waits for its producer until the watch deadline
  and logs explicitly if no frame arrives in time.
- Tests: 7 new in tests/test_wave_latency.py (hand-down 4s then
  wave fires at 5.33s in simulation, partial-raise raised=0.44
  shape detected / old defaults reject it, raised-static false,
  walking swing false, jitter false, defaults pinned, slow 2.5s
  snapshot fallback produces samples). Existing walking/static/
  jitter/barely-raised tests still pass.
- NOT yet verified live; ships in the next tag after smart/show.

## Bent-elbow raised gate (live 2026-12-22 22:22 IST)
- Live: 44-47 samples, 6.0 fps, reversals=2/1 but raised=0.00/0.09,
  rejected "wrist not raised above shoulder" while user was raising
  his wrist. Natural bent-elbow wave at a high/angled door camera:
  wrist_y never beats shoulder_y in image coordinates. A straight
  arm should not be required.
- Fix: raised = classic (wrist above shoulder by raised_margin)
  OR bent-elbow (wrist >= elbow_margin 0.03 above elbow AND at most
  shoulder_tolerance 0.15 below shoulder). Walking swing has wrist
  below elbow, still rejected; waist-level forearm beyond tolerance
  rejected; bent-elbow static rejected (no reversals).
- Debug: wave-check log now appends per-hand geometry
  Lgeom[min_wrist_y shoulder_y elbow_y nose_y] Rgeom[...].
- Env overrides for wave thresholds added (none existed before):
  WAVE_GREET_WAVE_<FIELD>, e.g. WAVE_GREET_WAVE_SHOULDER_TOLERANCE.
  On the pre-fix image there is NO env workaround; needs this build.
- Tests: 9 new in tests/test_bent_elbow.py; full suite 92/92.
- NOT yet verified live; geometry log will confirm camera geometry.

## Bedroom wave alert + nameless household greeting
- Live ask 2026-12-23 (final design after corrections): bedroom
  Echo = IMMEDIATE alert on accepted wave; main Echo = delayed
  (25s) greeting as before. The wave is the secret handshake —
  only household knows it, waver is family, but no hardcoded name
  (anyone in the household may wave).
- watcher/greeting.py WAVE_ALERT_VARIANTS: "Secret handshake at
  the gate — one of us is home!" / "The wave! One of ours is at
  the gate." / family variants, rotating, no name, no "someone".
  Main greeting variants gained secret-handshake / one-of-us
  flavour, warm household tone.
- watcher/config.py wave_alert_notify_entity (env
  WAVE_GREET_WAVE_ALERT_NOTIFY_ENTITY, blank = disabled, must be
  notify.*); greeting_name default now "" (was "friend") —
  render_template drops {name} cleanly when blank, so default
  greeting is nameless in every band; env name still honoured as
  user's choice. No hardcoded personal name anywhere (grep clean).
- watcher/main.py GreetingAnnouncer._alert: spoken immediately on
  accepted wave (timer started first, so main delay unaffected),
  same cooldown/pending guard = one alert per accepted wave,
  failure isolated both ways, dry-run logs DRY-RUN would alert +
  delayed DRY-RUN would speak, health last_wave_alert, startup
  log wave_alert=<entity|disabled>.
- Tests: 17 new in tests/test_wave_alert.py (alert immediate +
  main delayed, secret-handshake phrasing/no name/no someone,
  rotation, blank disabled, failure isolation both ways,
  duplicate/cooldown single alert, dry-run both, zero-delay
  order, config env/validation; nameless default/render/all
  bands, named unchanged, env name honoured).

## Wave camera show (mega-cook, 2026-12-23)
- On accepted wave, bedroom Echo also shows front-door camera
  IMMEDIATELY (reuse show_camera media player/command), go-home
  after show_home_after_seconds. Sustained-motion 30s show
  unchanged for strangers. watcher/show_camera.py CameraShow
  shared controller (motion thread + announcer, one go-home
  timer, shared cooldown).
- Cooldown decision: wave show BYPASSES motion-show cooldown
  (family arrival outranks recent stranger show; greeting
  cooldown limits waves) but REFRESHES it, so sustained motion
  won't re-show same arrival; failed show still consumes it.
- Failure isolation every leg (alert/show/home/greeting),
  duplicate wave = single set, dry-run logs all legs, health
  last_wave_camera_show.
- Tests: 13 new in tests/test_wave_show.py (order alert->show->
  home->main, blank player/alert combos, each leg failure,
  duplicate single set, dry-run all, cooldown bypass/refresh/
  failed-consumes, go-home reset). Independent QA checklist
  folded in before publish.
- NOT yet verified live: needs publish + CasaOS tag + env, then
  wave: bedroom alert+camera at once, home ~15s, greeting ~25s.

## Real-wave geometry (Tapo video 2026-12-23 12:42) + QA P0 fold-ins
- Geometry assumptions from video: high-angle corridor camera,
  auto pan/tilt tracks him (landmarks shift during wave), right
  hand, elbow bent ~90deg, hand beside/slightly above head,
  moderate left-right amplitude, repeated bursts ~20s waiting for
  feedback, enters ~22s after first wave (25s greeting delay fits
  gate-to-door). Detector: bent-elbow gate passes hand-at-head
  height even below shoulder line; wrist_x now relative to
  shoulder_x (Sample.shoulder_x from frames) cancels pan drift;
  candidate segments include each raised burst bounded by hand
  lowering, so burst-pause-burst over long watch doesn't dilute
  raised fraction; early exit fires on first good burst.
- Tests: 8 new in tests/test_real_geometry.py (bent-elbow head
  height, below-shoulder-line, pan drift relative + fallback,
  burst-pause-burst, early exit, 20s repeated bursts, pan+walking
  rejected).
- Independent QA P0 fixes: double-cooldown stranding
  (SustainedMotion.defer — lingering stranger re-fires after
  shared cooldown), stale go-home generation guard + serialized
  shows, greeting/home timer-failure never wedges pending/thread,
  alert+show legs on daemon thread in production (slow HA legs
  can't block watcher/greeting timer), failure combos + no stamps
  on failure, duplicate lifecycle, config player validation /
  env stripping / non-finite rejection, health last_camera_home
  pre-seeded + dry-run home stamp. Tests: 11 new in
  tests/test_wave_qa.py.
- Residual live unknowns (manual): alert announce vs camera show
  on same bedroom Echo (cut-off/overlay), stream load within 15s
  home window, wife-wave nameless (greeting-name env unset),
  stranger 30s show unchanged, old instant-motion routine off.

## Tamper guard MVP (2026-12-23)
- Decisions: Telegram bot standalone -> direct Bot API sendPhoto
  from docker (token+chat_id CasaOS env only, never logged/repo);
  alert ALWAYS; secret-handshake wave same episode/+-3min exempts.
  No telegram env = log-only would-alert (calibration week default).
- Scoring per zone: reach-in 3 (wrist in anchored zone >=0.8s or
  >=2 entries), bend/low-reach 2 (>=1.5s low hand, body adjacent),
  linger 2 (>=8s near-stationary adjacent); threshold 3. Extended
  watch to tamper_watch_seconds (30) only while person present
  (extend_check ends motion false positives at the 8s wave window).
  Decision at episode end so a later wave in the visit exempts.
- Pan anchoring: ORB background shift (~2fps, 320px grey, median
  displacement, inlier gate) translates zones; unanchored frames
  score no reach and pose-relative points cap at threshold-1.
  Person-centred framing: bend/linger are pose-relative (hip centre
  adjacency, wrist vs hip height) and survive pan.
- Tests: 35 new in tests/test_tamper.py (zone parse/validation,
  point-in-polygon, median shift vs person outliers, reach/walk-past/
  brief-touch/two-entries/bend+linger/linger-alone/unanchored-cap/
  pan-shifted zone/no-person, handshake same-episode/+-3min/expired,
  cooldown, log-only no-env + dry-run, telegram failure isolation,
  disabled/bad-zones, extend-watch, mocked sendPhoto payload +
  token-not-in-body/error, config env/half-telegram/bad zones,
  ORB synthetic pan — skipped where cv2 absent, runs in Docker).
- QA-found bugs fixed during build: signal points awarded repeatedly
  (dedupe by signal key, not reason string); linger timer falsy-zero
  (`since or t` with since=0.0).
- NOT verified live: ORB anchoring on real Tapo pan/night IR (cv2
  absent on dev VM; synthetic test only), default zone placement vs
  real park framing (calibration required), Telegram delivery to his
  bot, family no-wave rack use false-alert rate, CPU cost of 30s
  extended watch on the NAS, episode-start already-panned offset.

## Echo command routes + dual greeting (live failure 2026-12-23 13:25 IST)
- Live: wave seen 1.5s, bedroom alert spoke, camera show failed
  HTTP 500 ValueError('custom is not available as a music
  provider'); main greeting spoke 13:26:03 via main announce but
  user was not at that Echo. Root cause: play_media
  media_content_type=custom is an Alexa Media Player (HACS)
  feature; official Alexa Devices media_player treats the type as
  a music provider. Its documented equivalent is
  alexa_devices.send_text_command {device_id, text_command}
  (HA docs, Alexa Devices integration).
- Fix chain in ha_client.echo_custom_command, first success wins
  and is cached per target: (1) routine button.* press if
  WAVE_GREET_SHOW_CAMERA_ROUTINE_BUTTON / _HOME_ set (Alexa
  Devices exposes routines as buttons); (2) send_text_command,
  device_id auto-resolved from media_player entity via
  POST /api/template device_id() (admin token; override
  WAVE_GREET_SHOW_CAMERA_DEVICE_ID); (3) play_media custom
  (Alexa Media Player). Route logged on show/home; every route
  failure logged, alert/greeting never blocked. Go-home uses the
  same chain. Routine-only config (no media_player) also works.
- Delayed greeting: main Echo only by default (user call
  2026-12-23: delay is the issue, not placement; tune
  WAVE_GREET_GREETING_DELAY_SECONDS). Opt-in
  WAVE_GREET_GREETING_ON_ALERT_ENTITY=true also speaks same
  message on wave-alert notify, failure-isolated per Echo,
  last_greeting stamped if either spoke.
- Tests: 22 new in tests/test_echo_routes.py (route order/payload,
  device_id resolve+cache+override+template-failure fallback,
  route caching, routine first/fallback/only, all-fail reasons,
  config env/validation, dual greeting both/toggle/no-alert/
  failure isolation/dedupe/dry-run) + show payload tests updated;
  wave alert/show/QA expectations updated for dual greeting.
  Full suite 215, 1 skip (cv2 ORB, runs in Docker).
- NOT yet verified live: send_text_command showing the Tapo
  camera on the bedroom Echo Show (camera must be known to Alexa
  as "front door"), template device_id resolution with his token,
  dual greeting heard. No user setup expected; routine button is
  optional fallback only.

## False-positive wave (live 2026-12-23 14:10 IST)
- Live: neighbours walking past (man holding child's hand + others),
  nobody waved, camera panning fast, single-person pose mixing
  people. Log: wave seen early 4.6s, is_wave=True reversals=2
  raised=0.50, Lgeom[min_wrist_y=0.35 shoulder_y=0.36 elbow_y=0.42
  nose_y=0.29], 23L/23R samples 6.1fps.
- Real wave same day 13:25: 1.5s, reversals=2, raised=0.88,
  Rgeom[wrist_y=0.51 shoulder_y=0.57 elbow_y=0.60 nose_y=0.50].
- Fix, tuned from those two points: min_raised_fraction 0.5->0.60,
  early-exit 0.65; head-height gate (wrist_y <= nose_y+0.045 for
  >=35% of segment; real diff 0.01, false 0.06); swing amplitude
  >=30% of shoulder width when known; body-centre continuity split
  on jump >0.12 (identity switch cannot stitch two people; wave
  after a switch still counts); median body/pan velocity >0.35
  frame/s rejected. Chest-height forearm oscillation now rejected
  by nose gate (bent-elbow head-height wave still passes).
- Env overrides WAVE_GREET_WAVE_<FIELD> cover all new thresholds.
- Tests: 11 new in tests/test_false_positive_wave.py (neighbours
  shape full+early rejected, real shape full+early accepted,
  raised-half, below-nose, identity stitch/after-switch, fast pan,
  holding-hand small swing, multi-person arm swing, env, defaults);
  bent-elbow/real-geometry/latency synthetics updated to head-height
  geometry + new defaults.
- NOT yet verified live: needs publish -> new sha tag -> neighbours
  pass + household wave retest.

## Tamper false-alert fix (live 2026-12-23 15:52 / 18:16 IST)
- Live: Telegram shoe_rack alert (bend/low-reach 1.6s, reach-in x2
  totalling 0.4s) and dustbin alert (reach-in x2, 0.4s). Photos
  showed red zones on empty floor/wall, actual rack bottom-left,
  green dustbin centre-left bottom, person far from drawn zone.
  Handshake itself works well (user). Root causes: entries alone
  awarded full reach points; reach did not require body adjacency;
  default zones huge/right-of-centre; best frame had no
  person-near-zone requirement; anchor confidence not gated/logged.
- Fix: threshold 3 -> 4. Brief entries award nothing. Sustained
  reach >=2s body-adjacent = 4 (alerts alone); partial reach
  >=0.8s = 2, bend >=2.0s (was 1.5) = 2, linger >=8s = 2, so
  reach+bend or bend+linger alerts; 0.4s x2 + 1.6s bend scores 0.
  Reach only accrues with body centre adjacent to shifted zone and
  proven anchor (matched ORB update, confidence >=0.45); wrist-in-
  zone/body-far tracked as rejected_reach in logs. PanAnchor now
  reports confidence (inlier fraction) + matched_updates, reference
  frame confidence 0, step cap 0.18, accumulated shift caps.
- Evidence gate: Telegram alert needs best frame for that zone with
  person adjacent + anchor confidence >=0.60, else downgrade to
  log-only would-alert with reason. Caption: score x/4, breakdown,
  anchor confidence + shift. Below-threshold logs include reach/
  entries/bend/linger/rejected_reach/anchor shift+confidence.
- Default zones recalibrated tight/bottom-left from alert photos:
  shoe_rack x0.01-0.30 y0.62-0.98, dustbin x0.30-0.42 y0.70-0.98.
  Env WAVE_GREET_TAMPER_ZONES still overrides; park-snapshot
  calibration still required. Pause: WAVE_GREET_TAMPER_ENABLED=false
  (or remove both Telegram env vars for log-only).
- Tests: tamper suite 43 (8 new/changed: two brief entries, both
  live false shapes, person-far rejected reach, sustained reach,
  partial+bend, low-confidence downgrade, no-evidence downgrade,
  default-zone geometry). NOT verified live yet: real no-wave rack
  rummage alerting, neighbours/family pass staying silent, ORB
  confidence distribution on real pan/night.

## Stranger linger alert (built 2026-12-23, local, not published)
- User chose it from door-native menu. Defaults, zero new required
  env: pose present >=60s, no handshake episode/+-3min -> Telegram
  photo via tamper sender (no env = log-only would-alert), caption
  duration + mostly-still/moving. Optional Echo announce env
  WAVE_GREET_LINGER_ALERT_NOTIFY_ENTITY blank default (Telegram
  only); if set, speaks once per alert, failure-isolated.
  WAVE_GREET_LINGER_ENABLED default true, _SECONDS default 60,
  _COOLDOWN_SECONDS default 600.
- Presence segments (watcher/linger.py): gap >5s closes segment
  (leave/re-enter or second passer-by restarts timer), body-centre
  jump >0.12 near-consecutive closes segment (identity switch can't
  stitch two people), pose dropout <=5s tolerated. Motion latch
  with no pose never counts. Duration primary; stillness caption
  only, corridor back-and-forth 60s alerts.
- Watch: episode cap = linger_seconds+15 (75 default) only while
  pose present, early end person gone 8s; tamper-only keeps 30s/
  gone-4s; wave/tamper unchanged, handshake exempts both. CPU caps
  unchanged (same 6fps sampling, evidence frame refreshed 5s).
  Health last_linger_alert/would_alert + linger_guard state;
  below-threshold duration/segments/gap/jump resets logged.
- Tests: 28 new in tests/test_linger.py (59s silent, 60/61s alert
  +caption/photo/state, neighbours pass, delivery stop, back-forth
  moving caption, latch no pose, gap reset, dropout tolerated,
  identity-jump no stitch, long segment then new person, wave/
  3min/over-3min handshake, cooldown, log-only, dry-run, telegram
  + echo failure isolation, echo once/default-off, disabled, watch
  seconds + extend-gone-8s, config defaults/env/validation).
- NOT verified live: real 60s linger alerting with photo, family
  arrival+shoes under 60s staying silent, neighbours pass, pose
  dropout/jump rates on real pan/night feed.

## Crowd + photographing guards (built 2026-12-23, local, not published)
- Crowd (watcher/crowd.py): Haar frontal+profile face counting
  (cv2.data.haarcascades in opencv-contrib wheel, lazy import,
  <=480px grey, ~2fps cap, minNeighbors=5, minSize~28px, IoU>0.3
  merge). Boxes only, no identity. 3+ sustained >=10s, qualifying
  fraction >=0.7, gaps <=2.5s -> Telegram annotated photo + bedroom
  show (crowd_show_camera default true, bypass_cooldown=False,
  go-home inside CameraShow) + optional Echo announce. Handshake
  = guests (log/Echo note, no Telegram, no cooldown consumed).
  Counter unavailable/None/raising -> never alerts. 34 tests
  tests/test_crowd.py (2 silent, 9s silent, 10/11s alert, brief
  disperses, flicker both ways, guest, cooldown, log-only/dry-run,
  show off/failure, merge, annotate fallback, cadence).
- Photographing (watcher/photographing.py): pose proxy both wrists
  chest/face height close together, elbows bent, shoulder_width
  >=0.08 facing, midpoint stillness range <=0.06, candidate
  fraction >=65%, gap>1.5s/jump splits, sliding restart on range
  exceed; one-hand centred variant stricter geometry same 5s.
  Caption "possible photographing/filming", phone not visible.
  42 tests tests/test_photographing.py (hold alerts, wave/call/
  waist/brief/moving silent, handshake exempt, cooldown, log-only).
- Integration: config fields + env WAVE_GREET_CROWD_* /
  WAVE_GREET_PHOTOGRAPHING_* (zero new required), main fan-out all
  four guards, watch cap max(linger 75, tamper 30, crowd+20,
  photographing+20) extend while any guard/person present gone-8s,
  handshake exempts all. Health stamps for both.
- NOT verified live: Haar count quality on real Tapo frames (cv2
  absent in build env; fake/missing-cascade paths only), crowd
  facing away undercount, real phone-hold vs selfie/call shapes,
  night IR both guards.

## Tamper anchor-confidence fix (built 2026-12-23, local, not published)
- Live bug 21:13 IST: dustbin/cabinet interaction score 5/4 (reach
  1.1s x2, bend 5s, linger 9s, no handshake) downgraded WOULD-ALERT,
  anchor confidence 0.00 < 0.60, shift (+0.16,-0.13) matched=2.
  Plain white walls + hard pan starve ORB; inlier-fraction-only
  confidence read 0 despite a shift estimate.
- General method (not sample-tuned): ORB primary with confidence =
  consensus fraction + absolute inlier count; phase correlation
  (cv2.phaseCorrelate, Hann window, sqrt response) fallback when
  ORB weak; agreement boosts; strong ORB skips phase (CPU cap).
  Reference refresh on failure (visual-odometry style) with
  confidence discount. ECC/optical-flow/CLAHE rejected with reasons
  in tamper.py docstring. Strong score >=5 + person-adjacent
  evidence alerts regardless anchor confidence (caption notes it);
  bare 4 + low confidence stays log-only; 0.4s false shapes score 0.
- Green dustbin + shoe cabinet + grey rack explicit regression
  shapes per object; acceptance cabinet/dustbin rummage no wave =
  Telegram, walk-past silent, wave exempt. Tests in
  tests/test_tamper.py (see full-suite count in build report).
- NOT verified live: phase-correlation confidence distribution on
  real night/pan frames (cv2 absent in build env), next live test
  is acceptance.


## 2026-12-24 tamper miss fix (local, unpublished)
- Acceptance tests written first by independent QA slice:
  tests/test_acceptance_tamper_miss.py (19 tests; 9 pass / 10 fail
  before fix, reproducing live miss; 19/19 after).
- Root cause: tracked framing — park zones anchored perfectly
  (conf 1.00, matched 61) but never adjacent to centred body, so
  reach/bend/linger starved (score 0/4). Pose-relative sustained
  interaction path added (see README); high-angle geometry from
  replay: wrist-hip median -0.07..-0.10, upright torso.
- Replay (actual PoseTracker+TamperGuard, 4.5fps, both user videos,
  no handshake): cabinet example alerted shoe_rack 8/4 reach 14.1s
  (first 40s); 21:13 video alerted shoe_rack 8/4 reach 14.2s.
  Episode starting mid-interaction (t=5s, cabinet): shoe_rack
  score 0 (live-miss shape reproduced), dustbin 4/4 + pose 4.6s,
  alerted. Starts at t=0/5/10s all alerted both videos.
- Linger: centre jump now pending relocation; return within 6s =
  pan jitter, segment continues (live jump_resets=11). Persisted
  one-way relocation still splits.
- Version stamp: watcher/version.py, startup log
  `wave-greet version ... build ... starting`, Dockerfile
  BUILD_SHA arg wired from workflow commit SHA. Deploy immutable
  sha-<short> tag, never latest.
- Snapshot fallback: exponential backoff to 5s, first+every-10th
  failure logged, recovery logged (HA HTTP 500 storm 10:35).
- Full suite: 373 tests, OK, 1 skip (cv2 synthetic-pan; replay
  above exercised real cv2/mediapipe 0.10.21).
- Unverified live: new pose path on NAS framing, linger jitter on
  real pan, snapshot recovery against HA 500s.

## 2026-12-24 short-test miss + evidence integrator (local)
- Live: 13:13 pose_interaction=4.3s vs 4.5s bar missed; 15:59
  two-person cabinet ~6s hand-inside, back to camera, pose=2.5s
  score 0 missed; 15:18 long episode alerted score 8.
- Independent QA acceptance first: tests/test_acceptance_short_tamper.py
  11 tests (4.0/4.3s cabinet+dustbin with gaps/dropout alert;
  3.0/3.5s, walk-past, neighbours, resting, phone-waist silent;
  wave exempt).
- Architecture (user challenge: shapes don't sustain): pose path
  refactored to evidence integrator, see README. E integrates
  stillness (centre+background-shift speed) x hand activity
  (band/deep +1, occluded +0.8, phone -0.6, raised -1), EMA
  fast-rise/slow-drain, 0.7s occlusion hold, decay tau 4s,
  alert peak E>=3.6. Zone path unchanged as parallel input.
- Replay actual PoseTracker+TamperGuard 4.8fps: all 3 user videos
  alerted (evidence 4.06 / 5.55 / 5.14); two-person video starts
  6/8/10/11s all alerted (evidence 4.02/4.09/3.35+zone4/3.02+zone6);
  degraded 3.0/2.5fps alerted. Note replay alerted even pre-fix at
  some offsets — live sampling/phase differs; integrator margins
  are the robustness claim, not replay alone.
- Version 2026.12.24.2. Full suite 384 tests OK, 1 skip.
- Unverified live: integrator on NAS stream phase/fps, second-person
  identity switching, phone/resting negatives at door.
