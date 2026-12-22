# WaveGreet test cases (written before the build)

## Wave logic (synthetic wrist trajectories, no model needed)
- TC-01 Clear wave, right hand raised, 3 swings → detected.
- TC-02 Wave with left hand only → detected via either-hand check.
- TC-03 Raised hand held static → not a wave (0 reversals).
- TC-04 Walking arm swing (wrist below shoulder, oscillating) → not a wave.
- TC-05 Random small jitter while raised → not a wave (amplitude hysteresis).
- TC-06 Two hands: one static raised, one waving → detected.
- TC-07 Two hands both static → not a wave.
- TC-08 Single slow drift across frame while raised → not a wave (<2 reversals).
- TC-09 Wave but mostly low visibility → rejected (too few usable samples).
- TC-10 Barely-raised wrist (inside margin) waving → not a wave.
- TC-11 Thresholds configurable: stricter min_reversals rejects a 2-reversal wave.

## Cooldown
- TC-12 First fire allowed, immediate second blocked, allowed after window.
- TC-13 Remaining time decreases; zero cooldown always allows.

## Config
- TC-14 Defaults are safe: dry_run on, placeholders reported as problems.
- TC-15 YAML file values + wave sub-config parse with correct types.
- TC-16 Environment overrides win over file; HA_TOKEN env sets token.
- TC-17 Missing camera source reported; RTSP or HA-proxy both satisfy.

## Greeting render
- TC-18 Template renders name + 12h time without leading zero.

## Not covered here (needs real hardware — see QA.md)
- Real Tapo person event → HA websocket → frame capture → MediaPipe pose.
- Alexa Media Player actually speaking; RTSP auth variants; NAS headroom.
