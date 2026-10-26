"""Server-Sent Events over the run directory.

Logs come from files rather than `kubectl logs` because ttlSecondsAfterFinished
destroys the Job and its logs, while the run directory is on shared storage and
survives. The same tailer therefore works for a pod and a subprocess.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import AsyncIterator

from automl.core.db import Run, RunState, session

POLL = 0.5
IDLE_GRACE = 3.0  # keep reading briefly after a run ends, to catch final writes


def _state(run_id: int) -> RunState | None:
    with session() as s:
        run = s.get(Run, run_id)
        return run.state if run else None


async def tail_file(path: Path, run_id: int) -> AsyncIterator[str]:
    """Yield appended lines until the run is terminal and the file is drained."""
    offset = 0
    finished_at: float | None = None
    while True:
        try:
            if path.exists():
                with path.open("r", errors="replace") as fh:
                    fh.seek(offset)
                    chunk = fh.read()
                    offset = fh.tell()
                if chunk:
                    for line in chunk.splitlines():
                        yield line
                    finished_at = None
        except OSError:
            pass

        state = _state(run_id)
        if state is None:
            return
        if state.terminal:
            # Give writers a moment to flush summary/final lines, then stop.
            loop = asyncio.get_running_loop()
            if finished_at is None:
                finished_at = loop.time()
            elif loop.time() - finished_at > IDLE_GRACE:
                return
        await asyncio.sleep(POLL)


async def log_events(run_id: int) -> AsyncIterator[dict]:
    with session() as s:
        run = s.get(Run, run_id)
        if not run:
            return
        path = run.log_path
    async for line in tail_file(path, run_id):
        yield {"event": "log", "data": line}
    yield {"event": "end", "data": json.dumps({"run_id": run_id})}


async def metric_events(run_id: int) -> AsyncIterator[dict]:
    with session() as s:
        run = s.get(Run, run_id)
        if not run:
            return
        path = run.events_path
    async for line in tail_file(path, run_id):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue  # a torn final line; the next poll re-reads it whole
        yield {"event": rec.get("kind", "event"), "data": json.dumps(rec)}
    yield {"event": "end", "data": json.dumps({"run_id": run_id})}
