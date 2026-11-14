"""Process-local RSS watchdog shared by the v1.9 experiment entry points."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import threading
import time
from typing import Callable

import psutil


class RSSWatch:
    """Abort cooperatively when RSS exceeds 80% of a supplied hard limit."""

    def __init__(self, stage: str, memory_cap_bytes: int, abort_json: str | Path,
                 state_count: Callable[[], int] | None = None,
                 queue_size: Callable[[], int] | None = None, interval_s: float = 5.0):
        if memory_cap_bytes <= 0 or interval_s <= 0:
            raise ValueError("memory cap and monitor interval must be positive")
        self.stage = str(stage)
        self.memory_cap_bytes = int(memory_cap_bytes)
        self.threshold_bytes = int(self.memory_cap_bytes * 0.80)
        self.abort_json = Path(abort_json)
        self.state_count = state_count
        self.queue_size = queue_size
        self.interval_s = float(interval_s)
        self.process = psutil.Process(os.getpid())
        self.max_rss_bytes = 0
        self.baseline_rss_bytes = 0
        self.abort_event = threading.Event()
        self.stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.abort_record: dict | None = None
        self._state_count = 0
        self._queue_size = 0

    def set_counts(self, *, state_count: int | None = None, queue_size: int | None = None) -> None:
        if state_count is not None:
            self._state_count = int(state_count)
        if queue_size is not None:
            self._queue_size = int(queue_size)

    def mark_baseline(self) -> None:
        """Start a phase-specific RSS delta after fixed inputs are prepared."""
        current = int(self.process.memory_info().rss)
        self.baseline_rss_bytes = current
        self.max_rss_bytes = current

    def __enter__(self) -> "RSSWatch":
        self.baseline_rss_bytes = int(self.process.memory_info().rss)
        self.max_rss_bytes = self.baseline_rss_bytes
        self._thread = threading.Thread(target=self._monitor, name="v19-rss-watch", daemon=True)
        self._thread.start()
        return self

    def _monitor(self) -> None:
        while not self.stop_event.wait(self.interval_s):
            try:
                rss = int(self.process.memory_info().rss)
            except psutil.Error:
                return
            self.max_rss_bytes = max(self.max_rss_bytes, rss)
            if rss > self.threshold_bytes:
                self.abort_record = {
                    "stage": self.stage,
                    "rss_bytes": rss,
                    "rss_gib": rss / (1024 ** 3),
                    "threshold_bytes": self.threshold_bytes,
                    "memory_cap_bytes": self.memory_cap_bytes,
                    "state_count": int(self.state_count() if self.state_count is not None else self._state_count),
                    "queue_size": int(self.queue_size() if self.queue_size is not None else self._queue_size),
                    "timestamp_unix": time.time(),
                    "status": "aborted_rss_over_80_percent_of_cap",
                }
                self.abort_json.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.abort_json.with_suffix(self.abort_json.suffix + ".tmp")
                tmp.write_text(json.dumps(self.abort_record, indent=2, sort_keys=True) + "\n")
                tmp.replace(self.abort_json)
                self.abort_event.set()
                os.kill(os.getpid(), signal.SIGTERM)
                return

    def check(self) -> None:
        if self.abort_event.is_set():
            raise MemoryError(f"{self.stage}: RSS watchdog exceeded 80% of memory cap")
        try:
            self.max_rss_bytes = max(self.max_rss_bytes, int(self.process.memory_info().rss))
        except psutil.Error:
            pass

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_s + 0.5)
