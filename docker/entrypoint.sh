#!/usr/bin/env bash
# FoundationStereo entrypoint dispatcher.
#
# First positional arg selects the app; everything after it passes through
# verbatim. A LEADING FLAG keeps the default app (so `docker run IMG --port
# 9310` works), and an UNKNOWN word is a hard error — never silently fed to
# the default binary with the argv unshifted (the OKVIS2-X dispatcher did
# exactly that and burned an hour of debugging).
set -uo pipefail

APP="${FS_APP:-live}"
case "${1:-}" in
  live|stream|demo|selftest) APP="$1"; shift ;;
  ""|-*) : ;;  # no arg / a flag: keep the default app
  *) echo "[entrypoint] ERROR: unknown app '${1}' (expected 'live', 'stream', 'demo' or 'selftest')." >&2
     exit 2 ;;
esac

cd /home/FoundationStereo

case "$APP" in
  live)     BIN=(python3 scripts/run_live_dma.py) ;;
  stream)   BIN=(python3 scripts/stream_queues.py) ;;   # queues -> MJPEG, no model
  demo)     BIN=(python3 scripts/run_demo.py) ;;
  selftest) BIN=(python3 tests/image_selftest.py) ;;
esac

echo "[entrypoint] launching ${APP}: ${BIN[*]} $*"
exec "${BIN[@]}" "$@"
