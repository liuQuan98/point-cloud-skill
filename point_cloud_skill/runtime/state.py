"""Run-state machine and cancel token.

Legal transitions (anything else raises :class:`~point_cloud_skill.runtime.errors.IllegalTransition`)::

    IDLE                 -> RUNNING | CANCEL_REQUESTED | FAILED
    RUNNING              -> PAUSE_REQUESTED | WAITING_FOR_APPROVAL | CANCEL_REQUESTED | FINISHED | FAILED
    PAUSE_REQUESTED      -> PAUSED | RUNNING | WAITING_FOR_APPROVAL | CANCEL_REQUESTED | FINISHED | FAILED
    PAUSED               -> RUNNING | CANCEL_REQUESTED | FINISHED | FAILED
    WAITING_FOR_APPROVAL -> RUNNING | PAUSE_REQUESTED | CANCEL_REQUESTED | FAILED
    CANCEL_REQUESTED     -> CANCELLED | FAILED
    CANCELLED, FINISHED, FAILED: terminal

``RUNNING`` means the run is live (an action may or may not be executing). Pause takes effect between actions:
``PAUSE_REQUESTED`` becomes ``PAUSED`` when the current action completes.
"""

from __future__ import annotations

import threading
from typing import Callable

from point_cloud_skill.contracts import RunState
from point_cloud_skill.runtime.errors import Cancelled, IllegalTransition

S = RunState
TERMINAL: frozenset[RunState] = frozenset({S.CANCELLED, S.FINISHED, S.FAILED})

TRANSITIONS: dict[RunState, frozenset[RunState]] = {
    S.IDLE: frozenset({S.RUNNING, S.CANCEL_REQUESTED, S.FAILED}),
    S.RUNNING: frozenset({S.PAUSE_REQUESTED, S.WAITING_FOR_APPROVAL, S.CANCEL_REQUESTED, S.FINISHED, S.FAILED}),
    S.PAUSE_REQUESTED: frozenset({S.PAUSED, S.RUNNING, S.WAITING_FOR_APPROVAL, S.CANCEL_REQUESTED, S.FINISHED,
                                  S.FAILED}),
    S.PAUSED: frozenset({S.RUNNING, S.CANCEL_REQUESTED, S.FINISHED, S.FAILED}),
    S.WAITING_FOR_APPROVAL: frozenset({S.RUNNING, S.PAUSE_REQUESTED, S.CANCEL_REQUESTED, S.FAILED}),
    S.CANCEL_REQUESTED: frozenset({S.CANCELLED, S.FAILED}),
    S.CANCELLED: frozenset(),
    S.FINISHED: frozenset(),
    S.FAILED: frozenset(),
}


class RunStateMachine:
    """Thread-safe holder of the current :class:`RunState`. ``on_change(old, new)`` is called after each
    transition (outside the lock)."""

    def __init__(self, on_change: Callable[[RunState, RunState], None] | None = None) -> None:
        self._state = S.IDLE
        self._lock = threading.RLock()
        self._on_change = on_change

    @property
    def state(self) -> RunState:
        """The current state."""
        return self._state

    @property
    def terminal(self) -> bool:
        """True in CANCELLED, FINISHED or FAILED."""
        return self._state in TERMINAL

    def can(self, new: RunState) -> bool:
        """Whether ``new`` is a legal next state."""
        return RunState(new) in TRANSITIONS[self._state]

    def to(self, new: RunState) -> RunState:
        """Transition to ``new``; raises :class:`IllegalTransition` if not allowed. Returns the old state."""
        new = RunState(new)
        with self._lock:
            old = self._state
            if new not in TRANSITIONS[old]:
                raise IllegalTransition(f"illegal run-state transition {old.value} -> {new.value}")
            self._state = new
        if self._on_change is not None:
            self._on_change(old, new)
        return old


class CancelToken:
    """Set once by ``Engine.request_cancel``; checked before a tool starts and immediately before each commit.
    Tools doing long work may poll :meth:`is_set` or call :meth:`raise_if_cancelled`."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def set(self) -> None:
        """Request cancellation (idempotent)."""
        self._event.set()

    def is_set(self) -> bool:
        """True once cancellation was requested."""
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        """Raise :class:`~point_cloud_skill.runtime.errors.Cancelled` if set."""
        if self._event.is_set():
            raise Cancelled()

    def wait(self, timeout: float | None = None) -> bool:
        """Block until set or ``timeout`` seconds pass; returns :meth:`is_set`."""
        return self._event.wait(timeout)
