#!/usr/bin/env bash
# Start/stop the IDTS control plane.
#   scripts/dev.sh start [profile]   profiles: local (stub trainer, no GPU) | dgx
#   scripts/dev.sh stop
#   scripts/dev.sh status
# Override the port with IDTS_PORT=....
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${IDTS_PORT:-8000}"
LOG="$ROOT/idts-api.log"
export PATH="$HOME/.local/bin:$PATH"

# Any listener on the port, ours or not. `|| true` throughout: with pipefail a
# no-match grep would abort the whole script under `set -e`.
port_busy() { ss -ltnH "sport = :$PORT" 2>/dev/null | grep -q . && echo yes || true; }
# pid of the listener, when the kernel lets us see it (not for other users).
listener_pid() { ss -ltnpH "sport = :$PORT" 2>/dev/null | grep -oP 'pid=\K[0-9]+' | head -1 || true; }
# Is the thing on the port actually IDTS? Distinguishes our server from a squatter.
is_idts() { curl -fsS --max-time 3 "localhost:$PORT/healthz" 2>/dev/null | grep -q '"ok"' && echo yes || true; }

case "${1:-status}" in
  start)
    if [ -n "$(is_idts)" ]; then echo "IDTS already on http://127.0.0.1:$PORT"; exit 0; fi
    if [ -n "$(port_busy)" ]; then
      echo "port $PORT is in use by something that is not IDTS." >&2
      echo "pick another:  IDTS_PORT=8421 $0 start ${2:-}" >&2
      exit 1
    fi
    export IDTS_PROFILE_NAME="${2:-${IDTS_PROFILE_NAME:-local}}"
    if [ "$IDTS_PROFILE_NAME" = "local" ]; then export IDTS_TRAINER="${IDTS_TRAINER:-stub}"; fi
    if [ ! -f "$ROOT/profiles/$IDTS_PROFILE_NAME.yaml" ]; then
      echo "no such profile: $IDTS_PROFILE_NAME (have: $(ls "$ROOT/profiles" | sed 's/.yaml//' | tr '\n' ' '))" >&2
      exit 1
    fi
    cd "$ROOT"
    setsid uv run uvicorn idts.api.app:app --host "${IDTS_HOST:-127.0.0.1}" --port "$PORT" \
      > "$LOG" 2>&1 < /dev/null &
    for _ in $(seq 1 60); do sleep 0.5; [ -n "$(is_idts)" ] && break; done
    if [ -z "$(is_idts)" ]; then echo "failed to start; last lines of $LOG:" >&2; tail -20 "$LOG" >&2; exit 1; fi
    echo "IDTS on http://127.0.0.1:$PORT  (profile=$IDTS_PROFILE_NAME trainer=${IDTS_TRAINER:-real})"
    echo "tunnel from your machine:  ssh -L $PORT:localhost:$PORT $(whoami)@$(hostname)"
    if [ "$IDTS_PROFILE_NAME" != "local" ]; then
      echo "first run on a fresh pod:  curl -X POST localhost:$PORT/admin/setup"
    fi
    ;;
  stop)
    if [ -z "$(is_idts)" ]; then echo "IDTS not running on :$PORT"; exit 0; fi
    pid="$(listener_pid)"
    if [ -z "$pid" ]; then echo "IDTS is on :$PORT but its pid is not visible; stop it manually" >&2; exit 1; fi
    kill "$pid"
    for _ in $(seq 1 30); do sleep 0.5; [ -z "$(is_idts)" ] && break; done
    echo "stopped $pid"
    ;;
  status)
    if [ -n "$(is_idts)" ]; then
      pid="$(listener_pid)"
      echo "IDTS running on :$PORT (pid ${pid:-not visible})"
      curl -fsS "localhost:$PORT/healthz"; echo
    elif [ -n "$(port_busy)" ]; then
      echo ":$PORT is in use by another service (not IDTS)"
    else
      echo "IDTS not running on :$PORT"
    fi
    ;;
  *) echo "usage: $0 {start [profile]|stop|status}" >&2; exit 2;;
esac
