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
