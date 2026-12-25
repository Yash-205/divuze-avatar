#!/bin/bash
# Double-click on a Mac, or run ./start.command
cd "$(dirname "$0")" || exit 1
PY=""
for p in python3.13 python3.12 python3.11 python3; do
  if command -v "$p" >/dev/null && "$p" -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then PY=$p; break; fi
done
[ -z "$PY" ] && { echo "Install Python 3.11 or newer from python.org, then try again."; read -r; exit 1; }
[ -d .venv ] || { echo "First start: installing. This takes a few minutes."; "$PY" -m venv .venv; }
[ -f .venv/ok ] || { .venv/bin/pip install -q --disable-pip-version-check -e . && touch .venv/ok; } || { echo "The install failed."; read -r; exit 1; }
WEB_PID=""
cleanup() { [ -n "$WEB_PID" ] && kill "$WEB_PID" 2>/dev/null || true; }
trap cleanup EXIT INT TERM
if command -v node >/dev/null && [ -d web/node_modules ]; then
  (cd web && node build.js --watch) &
  WEB_PID=$!
fi
DIVUZE_OPEN=1 DIVUZE_RELOAD=1 .venv/bin/python -m avatar.app
