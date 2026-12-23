# WaveGreet Tamper Guard — shoe racks + dustbin (DESIGN ONLY)

Status: MVP BUILT 2026-12-23 (watcher/tamper.py, log-only until Telegram env set). Decisions: standalone bot direct API, alert always, handshake exempts. Phase 2 object-state still design only.
Date context: 2026-12-23. Camera outside main door, high angle, corridor,
auto pan/tilt tracking. Shoe racks along the wall behind the waver,
dustbin near the door. WaveGreet docker on the 8 GB production NAS,
capped 512 MB / 1 CPU, MediaPipe Pose lite already in use, HA is glue.

## 0. The honest headline

"Someone tampered with the shoe rack / dustbin" is really three different
detections, with very different difficulty on a **moving** camera:

| Detection | Feasibility here | Verdict |
|---|---|---|
| A person **interacting** with the rack/dustbin area (reaching in, bending/crouching there, lingering there) | Good. Pose landmarks + zone geometry, event-triggered. This is the MVP. | **Build this** |
| The rack/dustbin **moved, toppled or vanished** (object state change) | Hard while camera pans/tracks: every pixel moves, so naive frame-diff is useless. Feasible only from a known **park position** snapshot compared to a reference, after the person leaves. | Phase 2, park-preset dependent |
| **What exactly** they did (took a shoe vs placed a shoe vs opened dustbin vs dropped trash) | Not reliably knowable with pose on this CPU/camera. Body occludes the rack at the exact moment of interest. | Don't promise it. Alert says "interacting", photo shows the rest |

Strongest feasible MVP: **interaction alert** — a non-family person
reaches into / bends over / lingers at the rack-or-dustbin zone →
Telegram photo alert within seconds, with the reason. Family exemption
via the secret-handshake wave. Object-moved check comes later, from the
park position, as a second opinion — never as the only trigger.

## 1. What counts as a tamper event

Zones (defined once, see §3): `shoe_rack` polygon, `dustbin` polygon,
in the camera's park/home framing. Events, in rising severity:

1. **Reach-in** — a wrist (either hand) inside a zone for ≥ ~0.8 s, or
   ≥ 2 separate entries into the zone within one episode. (Taking/
   placing shoes, opening dustbin, rummaging.)
2. **Bend/crouch at zone** — torso pitch / hip-height drop with the
   person's ground position adjacent to a zone, held ≥ ~1.5 s.
   (Picking from low rack shelf, lifting dustbin lid, moving rack.)
3. **Linger at zone** — person present and roughly stationary in the
   zone-adjacent floor area ≥ ~8–10 s without entering the door.
   (Casing, waiting, working on something.)
4. **Object state change** (Phase 2) — park-position snapshot after the
   episode differs from reference inside a zone beyond threshold:
   rack shifted/toppled, dustbin missing/moved. Reported as
   "rack/dustbin looks moved", never as certainty.
5. **Camera tamper** (freebie, if HA exposes it) — some Tapo models/
   integrations surface a tamper detection sensor; if present in HA,
   alert on it directly. Zero CPU. Worth checking entity list.

Explicit non-events: walking past the racks to the door, standing at
the door, waving, delivery person at the door not touching zones,
motion with no person pose (curtains/shadows/cat — pose gate kills
most of these).

Scoring, not single-frame triggers: each signal adds points during an
episode; alert at threshold (e.g. reach-in = 3, bend-at-zone = 2,
linger = 2, threshold = 3). One signal alone at low confidence logs
only. This is the main false-positive defence.

## 2. The pan/tilt problem, and the three ways around it

Auto-tracking means the rack is at different image coordinates every
second. A fixed pixel zone is wrong the moment the camera moves.
Options, best first for this setup:

### 2a. Estimate camera shift, move the zone with the world (MVP choice)
- Keep one **park reference frame** (camera at home framing, corridor
  empty) with zones drawn on it.
- During a watch, every ~0.5 s, estimate the pan/tilt shift between
  the current frame and the reference: sparse feature matching
  (OpenCV ORB on a 320-px-wide grayscale copy, background features —
  door frame, wall edges, rack itself) → median feature displacement
  (or a full homography if enough inliers) → transform zone polygons
  into current-frame coordinates.
- Pose landmarks are already in current-frame coordinates, so
  wrist-in-zone becomes a point-in-polygon test against the shifted zone.
- Confidence gate: if matching fails (person fills frame, motion blur,
  night IR), fall back to 2c for that interval and mark the episode
  lower-confidence. Never alert on geometry we couldn't anchor.
- Cost: ORB on 320 px at 2 fps is small next to Pose at 6 fps
  (Pose measured ~14 ms/frame live). Fits the 1-CPU cap because it is
  event-triggered, not continuous (see §7).

### 2b. Park-position snapshots for object state (Phase 2)
- After an episode ends (motion clear + person gone), if HA can recall
  a PTZ preset (Tapo Control / ONVIF PTZ — availability depends on the
  integration in use; **unverified for this install**), command the
  camera to the park preset, wait for settle (~2–3 s), take one
  snapshot, compare zone ROIs against the reference (edge/histogram
  difference, illumination-tolerant; not raw pixel diff — day/night IR
  and auto-exposure will defeat raw diff).
- Then release the camera back to auto-track.
- Risks: fighting the camera's own tracking, preset recall latency,
  reference going stale (shoes legitimately rearranged daily — the
  rack ROI *content* changes constantly; only gross change like
  toppled/missing rack or missing dustbin is detectable, and the
  baseline needs periodic accepted updates, §5).
- If PTZ recall isn't available in HA, Phase 2 is simply dropped;
  MVP doesn't depend on it.

### 2c. Pose-relative geometry (fallback, no anchoring)
When shift estimation fails, use body-relative cues that don't need
zones: wrist below hip/knee height + torso bend + person stationary +
person on the rack side of the corridor. Weaker (can't tell rack from
floor pickup), so it can contribute score but never alert alone.

### Not recommended
- **Tapo app activity zones**: they gate the camera's own motion
  detection, but HA receives an aggregate motion/person sensor — no
  per-zone identity reaches WaveGreet (the existing entity is
  cell-motion). Zones in the Tapo app can't tell us "rack zone fired".
- **Continuous background subtraction**: meaningless on a tracking
  camera, and continuous decode burns the NAS budget for nothing.
- **Object-detection model (YOLO etc.) for shoes/dustbin**: heavy for
  1 CPU / 512 MB alongside Immich/Jellyfin/HA, and "shoe rack" is not
  a class it knows. Pose + geometry is the right-sized tool.

## 3. Calibration (one-time, phone-friendly)

1. One park-position snapshot of the empty corridor (he sends it, or
   WaveGreet grabs it on a config flag).
2. Zones drawn on that snapshot — he marks rack + dustbin roughly
   (screenshot markup), or Muse proposes polygons from the snapshot
   and he confirms. Stored as normalised polygons in config/env:
   `WAVE_GREET_TAMPER_ZONES` (JSON) — no code change to retune.
3. Reference frame stored locally in the container volume/NAS only.
4. Walk-test script (§9) before alerts go live: normal entry, shoe
   removal (family), stranger-simulated rummage, delivery pass-by.

Zero-onboarding rule still applies: defaults sane, one snapshot, one
confirmation, everything else automatic. If zones are unset, feature
is off — current WaveGreet behaviour untouched.

## 4. Family exemption — the secret handshake, reused

The wave already means "family". Tamper guard reuses it:

- **Handshake window**: an accepted wave in the same episode, or
  within ±3 min of the interaction, suppresses the alert (log only:
  "rack interaction, family handshake seen"). Covers: arrive → wave →
  take shoes off at rack. Also leaving: shoes on → wave → go.
- **The gap**: family using the rack *without* waving (wife steps out
  to the rack, no wave) → would alert. Mitigations, layered:
  1. **Mode by presence/time** (§6): when household phones are home
     (HA `person.*` if available) or daytime home hours, interaction
     alerts downgrade to silent log / silent Telegram (no sound);
     away/night = full alert. Configurable; default suggestion:
     full alert only when away OR 23:00–06:00, silent otherwise.
  2. **Feedback button** (Phase 3): Telegram inline buttons
     "That's us — ignore 30 min" / "Alert me anyway next time".
     Needs HA telegram callback handling or direct Bot API polling —
     see §8 trade-off. Even without buttons, a `/ignore30` command to
     the bot can work via HA's telegram_command event if the bot is
     in HA.
  3. **Cooldown**: one alert per episode + 10-min global cooldown,
     same pattern as greeting. A rummage that continues re-alerts
     only if it escalates (new zone, object-moved check fires).
- Guests/deliveries who legitimately touch the dustbin (e.g. dropping
  a parcel bag) will alert in away mode. That's arguably correct —
  he decides from the photo. Caption must say "interacting", not
  "stealing".

## 5. False positives, honestly

| Source | Defence |
|---|---|
| Family normal shoe use | Handshake window + presence/time modes + feedback ignore |
| Delivery/courier at door | Zone geometry (door ≠ rack), linger threshold, photo context |
| Cleaning staff / dustbin collection | Time-window allowlist option (e.g. morning collection hour = silent), feedback ignore |
| Cat / dog / shadow / curtain | Pose-person gate: no person landmarks, no interaction score |
| Camera pan blur / tracking swing | Shift-estimation confidence gate; no alert on unanchored geometry |
| Night IR, headlights, exposure swings | Pose is illumination-tolerant-ish; object-compare uses edges/histograms, separate day/night references if Phase 2 |
| Two people, one occludes other | MediaPipe Pose here is single-person; second person may be missed or landmarks may swap. Known limit, photo still sent on first person's score |
| Person stands between camera and rack | Wrist may be occluded exactly during reach; bend + linger + dwell still score; alert may be "lingering at rack" rather than "reach-in" |
| Shoes rearranged daily | Phase 2 detects only gross object change; baseline re-accepted after family episodes / manual accept, never auto-updated after a stranger episode |

Expected MVP behaviour: occasional "family at rack" silent logs in
home mode; rare full alerts that turn out benign in away mode. Tune
thresholds from a week of log-only dry-run before enabling sound
(§9 Phase 1). If it cries wolf, it gets muted — dry-run first is
non-negotiable, same as the greeting rollout.

## 6. Modes

- `off` — feature disabled (default until zones + Telegram configured).
- `log` — dry-run: score episodes, log would-alert with reason, send
  nothing. First week.
- `home` — silent Telegram (disable_notification) or log-only.
- `away` / `night` — full Telegram alert with photo.
Mode source, in preference order: HA presence (`person.*` home/away)
if configured → time schedule → fixed mode env. Manual override via
HA input_boolean if he wants a switch in the HA app (optional).

## 7. CPU / NAS budget

Production NAS, 8 GB, Immich/Jellyfin/HA/Ollama alongside. Rules:
- **Event-triggered only.** Idle = blocked on HA websocket, as today.
  Motion/person event → extended watch (up to ~30 s while person
  present, vs today's 8 s wave watch), Pose at existing 6 fps on
  640-px frames, ORB shift estimate at ~2 fps on 320-px gray.
- No continuous stream decode, no second model, no clip encoding in
  MVP. Estimated added load during an episode: well under the
  existing 1-CPU cap; memory: reference frame + zones + a small
  in-RAM ring of recent JPEGs (for the alert photo / burst), a few MB.
- Alert photo = a frame already in hand (best-scoring moment), not a
  new HA snapshot grab (snapshots proved ~1.5–2 s each live).
- Everything failure-isolated like the Echo legs: Telegram failure
  logs and never blocks greeting/show; tamper watch never delays the
  wave greeting (wave check runs first / in parallel on same samples).

## 8. Telegram delivery — two routes

He already has a Telegram bot. Token rules either way: **token and
chat_id live only in CasaOS env / HA config on the NAS, never in
chat, never in the public repo, never in logs.**

### Route A — via HA Telegram integration (recommended if bot is in HA)
- HA's Telegram bot integration provides `telegram_bot.send_photo`
  (file or URL + caption, target notify entity / chat IDs) and
  `notify.send_message` to a Telegram notify entity.
- WaveGreet calls HA service like it already does for Alexa: one
  `call_service` POST. No bot token in the WaveGreet container at all.
- Photo file: HA `camera.snapshot` to a path HA can read, then
  `telegram_bot.send_photo` with that file — or WaveGreet writes the
  alert JPEG to a shared folder if one exists. Slight plumbing;
  snapshot timing may miss the best frame (mitigate: send the
  in-hand frame via Route B, or accept HA snapshot).
- Bonus: HA can receive bot commands (`telegram_command` events) →
  `/ignore30`, mode switches, feedback buttons become possible
  without WaveGreet polling Telegram.
- Prerequisite to verify: is his bot actually set up in HA (polling
  or webhook), and what's the notify entity / chat? Unknown today.

### Route B — direct Bot API from the docker
- `POST https://api.telegram.org/bot<token>/sendPhoto` multipart with
  the in-hand JPEG + caption. Stdlib HTTP, no new dependency.
- Env: `WAVE_GREET_TELEGRAM_BOT_TOKEN`, `WAVE_GREET_TELEGRAM_CHAT_ID`
  in CasaOS only. Sending-only does not conflict with HA polling the
  same bot for commands (conflict only arises with multiple
  getUpdates/webhook consumers; pure sendPhoto is fine).
- Simplest photo path, exact best frame, works even if HA Telegram
  isn't set up. Downside: token duplicated into a second place;
  feedback buttons would need WaveGreet to poll getUpdates (don't —
  keep sending-only; use HA for inbound if ever needed).

Recommendation: **Route A if the bot is already in HA** (token stays
in one place, inbound commands possible); **Route B if it isn't**
(don't make him set up HA Telegram just for this — one env pair in
CasaOS, done). Either way the alert content is identical.

### Alert payload
- Photo: best frame of the interaction, zone outline drawn on it
  (shifted polygon), timestamp burned or in caption.
- Caption example:
  `⚠️ Shoe rack interaction — 23 Dec, 2:14 PM IST`
  `Reach-in ×2 + bend, 11s at rack. No family handshake seen. Mode: away.`
- Optional Phase 2 follow-up message: park-compare result
  ("Dustbin looks moved vs reference" + park photo), sent as a
  second message so the first alert is never delayed by PTZ recall.
- Burst instead of clip: 3 photos (before/during/after) from the
  in-RAM ring if one photo is ambiguous. Short MP4 clip is Phase 3
  only if photos prove insufficient — encoding cost + Telegram size
  handling on this NAS isn't worth it up front.
- Cooldown/escalation per §4. Silent vs sound per mode (§6).

## 9. Phased plan

- **Phase 0 — calibrate + verify (no alerts):** park snapshot, zones,
  check HA entity list for: telegram notify entity, `person.*`
  presence, PTZ preset service, tamper sensor. Decide Route A/B.
- **Phase 1 — interaction guard, log-only → silent → live:** extended
  watch on person events, shift-anchored zones, scoring, handshake
  exemption, Telegram photo alert. One week log-only, review
  would-alerts with him, tune thresholds, then enable.
  Acceptance walk-tests: family arrive+wave+shoes (silent), family
  no-wave rack use in home mode (silent/log), simulated stranger
  rummage in away mode (alert + photo < ~10 s), delivery pass-by
  (nothing), cat/shadow motion (nothing), night IR rummage (alert).
- **Phase 2 — object state:** park-preset recall + ROI compare after
  episodes (only if PTZ available in HA), day/night references,
  baseline accept flow. Detects toppled rack / missing dustbin even
  if interaction was missed.
- **Phase 3 — feedback + polish:** Telegram "that's us" ignore,
  presence-driven modes if not already, 3-photo burst, maybe clip.

## 10. Privacy / retention

- No face recognition, no identity — same hard line as WaveGreet.
  "Family" is inferred only from the voluntary handshake/presence.
- Frames processed in memory on the NAS; ring buffer overwritten
  continuously; **only alert photos leave the NAS** (to his own
  Telegram chat). No cloud vision, HA stays off the public internet.
- Local retention: alert JPEGs optionally kept on NAS 7 days for
  tuning review, then auto-deleted; reference frame kept until
  recalibrated. Telegram copy retention is his chat's business.
- Neighbours/passers-by in corridor: they only ever appear in a
  photo if they interact with the zones in away/night mode.

## 11. Open questions for the owner

1. Telegram bot: is it already set up **inside HA** (notify entity
   exists), or standalone? (Decides Route A vs B. Don't paste the
   token in chat either way — CasaOS/HA only.)
2. Alert policy: away/night only, or always (silent at home)?
   Who besides you two counts as exempt — cleaning staff, family
   guests, dustbin collection time window?
3. Camera: does it return to a fixed **park/home position** when idle,
   and can HA recall a preset? Is auto-tracking always on, or would
   you accept tracking-off + fixed framing (makes everything —
   zones and object-compare — much stronger, at the cost of the
   follow-cam view)?
4. Presence: are your phones in HA as `person.*` home/away?
5. Photo only, or photo burst/clip? Alert to just you, or a family
   group chat with your wife?
6. Which matters more: catching **shoes being taken** (interaction,
   MVP) or **rack/dustbin moved/toppled** (object state, Phase 2)?

## 12. Summary

- **Shipped:** this design only. Nothing built, published, or sent to
  the NAS.
- **Pending:** his answers (Telegram-in-HA?, alert modes/exemptions,
  park position/PTZ, presence entities) + one park snapshot for zones.
- **Next:** Phase 0 calibration + log-only interaction guard; alerts
  only after a week of would-alert review.
