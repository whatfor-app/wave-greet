"""Build identity, logged at startup and exposed in /health.

Live lesson 2026-12-24: the NAS container ran the floating
`latest` tag, so its logs could not prove which build was running
during a failed acceptance test. VERSION is bumped per release;
BUILD_SHA is injected at image build time (Dockerfile ARG ->
ENV WAVE_GREET_BUILD_SHA, wired in .github/workflows/docker.yml
from the commit SHA). Deploy the immutable sha-<short> tag in
CasaOS, never `latest` (restart/latest can reuse a cached image).
"""
import os

VERSION = "2026.12.24.2"
BUILD_SHA = os.environ.get("WAVE_GREET_BUILD_SHA", "").strip() or "local"
BUILD = f"{VERSION}+{BUILD_SHA}"
