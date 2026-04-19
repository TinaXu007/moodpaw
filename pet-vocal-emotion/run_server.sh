#!/usr/bin/env bash
# Launch the analyzer server with sensible demo defaults.
# Prints the laptop's LAN IP so you can paste it into the XIAO firmware.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
cd "$here"

if [[ ! -d venv ]]; then
  echo "venv not found. Run ./setup.sh first."
  exit 1
fi

source venv/bin/activate

# find the wifi IP. macOS: en0 is usually wifi, en1 ethernet. Fall back to route.
IP=""
if command -v ipconfig >/dev/null 2>&1; then
  IP="$(ipconfig getifaddr en0 2>/dev/null || true)"
  [[ -z "$IP" ]] && IP="$(ipconfig getifaddr en1 2>/dev/null || true)"
fi
if [[ -z "$IP" ]]; then
  IP="$(route get default 2>/dev/null | awk '/interface/ {print $2}' | head -1 | xargs -I{} ipconfig getifaddr {} 2>/dev/null || true)"
fi

PORT="${PORT:-8000}"

cat <<EOF
==============================================================
 pet-vocal-emotion analyzer server
==============================================================
 Laptop IP   :  ${IP:-unknown}
 Port        :  $PORT
 XIAO URL    :  http://${IP:-<laptop-ip>}:$PORT/analyze?species=dog
 Live table  :  http://${IP:-<laptop-ip>}:$PORT/events.html
 Env file    :  auto-detected (.env / telegram.env / ../telegram.env)
 Stop        :  Ctrl-C
==============================================================

EOF

exec python scripts/server.py --port "$PORT" --species dog
