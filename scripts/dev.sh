#!/usr/bin/env bash
# Kept for old habits: the real launcher is the `automl` command (automl/cli.py).
#   scripts/dev.sh start [profile] | stop | status   ==   automl start [profile] | stop | status
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.local/bin:$PATH"
cd "$ROOT"
exec uv run python -m automl.cli "${@:-status}"
