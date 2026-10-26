"""Shared run event stream."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any


class EventWriter:
    """One line per epoch, line-buffered so a reader tailing the file never
    sees a partial record.

    Truncates on open: a fresh trainer invocation is a fresh run, and appending
    to a previous invocation's events double-counts every epoch.
    """

    def __init__(self, path: Path):
        self.path = path
        self.fh = path.open("w", buffering=1)

    def emit(self, kind: str, **fields: Any) -> None:
        rec = {"kind": kind, "ts": time.time(), **fields}
        self.fh.write(json.dumps(rec, default=str) + "\n")
        self.fh.flush()
        os.fsync(self.fh.fileno())

    def close(self) -> None:
        self.fh.close()
