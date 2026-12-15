"""Event bus and lossless JSONL transcript writer.

- ``seq`` starts at 0 and is strictly increasing per run; events are delivered to every subscriber in ``seq``
  order, including events emitted from inside a subscriber callback or from another thread (single-drainer
  queue: whoever is delivering drains everything queued, in order).
- **Lossless** subscribers (the transcript writer, the CLI printer) are called synchronously by the draining
  thread and see every event. An exception in one is logged on the bus (``errors``) and does not stop delivery.
- **Lossy** subscribers (GUI) get events on their own worker thread through a bounded queue. When it is full,
  the oldest ``render`` event is dropped first (renders may be coalesced), else the oldest event.
- Replay subscribers never execute commands (they only receive event objects).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

from point_cloud_skill.contracts import Event, EventType

Subscriber = Callable[[Event], None]
log = logging.getLogger("point_cloud_skill.runtime")


class _LossyWorker:
    def __init__(self, fn: Subscriber, maxlen: int) -> None:
        self.fn = fn
        self.maxlen = maxlen
        self.q: deque[Event] = deque()
        self.cv = threading.Condition()
        self.closed = False
        self.busy = False
        self.dropped = 0
        self.thread = threading.Thread(target=self._run, name="pch-bus-lossy", daemon=True)
        self.thread.start()

    def push(self, ev: Event) -> None:
        with self.cv:
            if len(self.q) >= self.maxlen:
                for i, old in enumerate(self.q):
                    if old.type == EventType.RENDER:
                        del self.q[i]
                        break
                else:
                    self.q.popleft()
                self.dropped += 1
            self.q.append(ev)
            self.cv.notify_all()

    def _run(self) -> None:
        while True:
            with self.cv:
                while not self.q and not self.closed:
                    self.cv.wait()
                if not self.q and self.closed:
                    return
                ev = self.q.popleft()
                self.busy = True
            try:
                self.fn(ev)
            except Exception:  # noqa: BLE001  (a GUI callback must not kill the bus)
                pass
            finally:
                with self.cv:
                    self.busy = False
                    self.cv.notify_all()

    def drain(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        with self.cv:
            while self.q or self.busy:
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self.cv.wait(left)
        return True

    def close(self) -> None:
        with self.cv:
            self.closed = True
            self.cv.notify_all()


class EventBus:
    """Per-run event bus. ``clock`` supplies ``Event.t`` (seconds); inject one for deterministic tests.

    ``history`` keeps the last ``keep`` events in memory (for the message API's ``events`` request); the
    transcript is the durable record.
    """

    def __init__(self, run_id: str, clock: Callable[[], float] = time.time, keep: int = 10000) -> None:
        self.run_id = run_id
        self._clock = clock
        self._seq = 0
        self._lock = threading.Lock()
        self._pending: deque[Event] = deque()
        self._draining = False
        self._idle = threading.Condition(self._lock)
        self._lossless: list[Subscriber] = []
        self._lossy: list[_LossyWorker] = []
        self.history: deque[Event] = deque(maxlen=keep)
        self.errors: list[str] = []

    @property
    def next_seq(self) -> int:
        """The ``seq`` the next event will get."""
        return self._seq

    def subscribe(self, fn: Subscriber, lossless: bool = True, maxlen: int = 256) -> Callable[[], None]:
        """Register ``fn``. Lossless subscribers are called synchronously in ``seq`` order; lossy ones on a worker
        thread with a queue of ``maxlen`` events. Returns an unsubscribe function."""
        if lossless:
            with self._lock:
                self._lossless.append(fn)

            def _unsub() -> None:
                with self._lock:
                    if fn in self._lossless:
                        self._lossless.remove(fn)
            return _unsub
        w = _LossyWorker(fn, maxlen)
        with self._lock:
            self._lossy.append(w)

        def _unsub_lossy() -> None:
            with self._lock:
                if w in self._lossy:
                    self._lossy.remove(w)
            w.close()
        return _unsub_lossy

    def emit(self, type: EventType | str, payload: dict[str, Any] | None = None,
             action_id: str | None = None) -> Event:
        """Assign the next ``seq``, queue the event and deliver everything queued (unless another call on the
        stack or another thread is already delivering, in which case it will deliver this one in order)."""
        with self._lock:
            ev = Event(seq=self._seq, run_id=self.run_id, t=self._clock(), type=EventType(type),
                       action_id=action_id, payload=dict(payload or {}))
            self._seq += 1
            self._pending.append(ev)
            self.history.append(ev)
            if self._draining:
                return ev
            self._draining = True
        self._drain()
        return ev

    def _drain(self) -> None:
        while True:
            with self._lock:
                if not self._pending:
                    self._draining = False
                    self._idle.notify_all()
                    return
                ev = self._pending.popleft()
                lossless = list(self._lossless)
                lossy = list(self._lossy)
            for fn in lossless:
                try:
                    fn(ev)
                except Exception as e:  # noqa: BLE001
                    self.errors.append(f"seq {ev.seq}: subscriber {getattr(fn, '__name__', fn)!r} raised {e!r}")
            for w in lossy:
                w.push(ev)

    def flush(self, timeout: float = 5.0) -> bool:
        """Wait until every queued event was delivered to lossless subscribers and lossy queues are empty.
        Returns False on timeout. Must not be called from inside a subscriber."""
        deadline = time.monotonic() + timeout
        with self._lock:
            while self._draining or self._pending:
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self._idle.wait(left)
            lossy = list(self._lossy)
        return all(w.drain(max(0.0, deadline - time.monotonic())) for w in lossy)

    def events_since(self, seq: int) -> list[Event]:
        """In-memory events with ``seq >= seq`` (bounded by ``keep``)."""
        with self._lock:
            return [e for e in self.history if e.seq >= seq]

    def close(self) -> None:
        """Flush, then stop lossy workers."""
        self.flush()
        with self._lock:
            lossy, self._lossy = self._lossy, []
        for w in lossy:
            w.close()


def event_line(ev: Event) -> str:
    """One ``events.jsonl`` line (compact JSON, no trailing newline)."""
    return json.dumps(ev.to_dict(), separators=(",", ":"), ensure_ascii=False, allow_nan=False, default=_default)


def _default(o: Any) -> Any:
    import numpy as np

    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)


class TranscriptWriter:
    """Lossless subscriber appending one JSON line per event to ``path`` (``events.jsonl``).

    Each event is written with a single ``write`` on an append-mode file and flushed (``fsync=True`` also
    fsyncs), so a crash loses at most the line being written and never interleaves lines.
    """

    def __init__(self, path: Path, fsync: bool = False) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a", encoding="utf-8")
        self._fsync = fsync
        self._lock = threading.Lock()
        self.last_seq = -1
        #: Events that could not be written (serialisation or I/O error). The first is logged as a warning; the
        #: engine records the count in ``run.json`` (``transcript_errors``).
        self.errors = 0

    def __call__(self, ev: Event) -> None:
        with self._lock:
            if self._f.closed:
                return
            if ev.seq <= self.last_seq:
                raise ValueError(f"transcript seq not increasing: {ev.seq} after {self.last_seq}")
            try:
                line = event_line(ev) + "\n"
                self._f.write(line)
                self._f.flush()
                if self._fsync:
                    os.fsync(self._f.fileno())
            except Exception as e:  # noqa: BLE001  (counted and logged once, never silent)
                self.errors += 1
                if self.errors == 1:
                    log.warning("transcript %s: event seq %d (%s) not written: %r (further errors are only counted)",
                                self.path, ev.seq, ev.type.value if hasattr(ev.type, "value") else ev.type, e)
                return
            self.last_seq = ev.seq

    def close(self) -> None:
        """Close the file (idempotent)."""
        with self._lock:
            if not self._f.closed:
                self._f.close()
