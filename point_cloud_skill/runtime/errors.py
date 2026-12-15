"""Exceptions used inside the runtime.

Agent-facing failures never escape :meth:`Engine.execute` as exceptions: they become error observations with a
contract :class:`~point_cloud_skill.contracts.ErrorCode`. The exceptions here carry those codes between layers. Only
programming errors (calling the engine out of order, illegal state transitions) raise to the caller.
"""

from __future__ import annotations

from point_cloud_skill.contracts import ErrorCode, ErrorInfo

#: Stages of action validation, in evaluation order (point_cloud_skill/testing/golden_cases format).
STAGES: tuple[str, ...] = ("text", "envelope", "args", "resolve")

#: Tools suggested to the actor for a given error code.
SUGGESTED_TOOLS: dict[str, list[str]] = {
    "STALE_RENDER": ["view.preset", "view.set"],
    "STALE_PROPOSAL": ["candidate.propose"],
}


class ProtocolError(Exception):
    """A rejected action. ``stage`` is one of :data:`STAGES`; ``code`` is a contract error code."""

    def __init__(self, code: ErrorCode | str, stage: str, message: str,
                 suggested_tools: list[str] | None = None) -> None:
        super().__init__(message)
        if stage not in STAGES:
            raise ValueError(f"unknown stage {stage!r}")
        self.code = ErrorCode(code)
        self.stage = stage
        self.message = message
        self.suggested_tools = list(suggested_tools if suggested_tools is not None
                                    else SUGGESTED_TOOLS.get(self.code.value, []))

    def to_error_info(self) -> ErrorInfo:
        """As an ``ErrorInfo``. Protocol errors are retryable: a corrected action can succeed."""
        return ErrorInfo(self.code, self.message, retryable=True, suggested_tools=list(self.suggested_tools))

    def __repr__(self) -> str:
        return f"ProtocolError({self.code.value}, stage={self.stage!r}, {self.message!r})"


class ActionAborted(Exception):
    """Raised inside a tool (usually by ``ToolContext.submit``) to end the action with ``error``.

    Nothing has been committed by the failing step. Tools may let it propagate; the engine turns it into an
    error observation.
    """

    def __init__(self, error: ErrorInfo) -> None:
        super().__init__(f"{error.code.value}: {error.message}")
        self.error = error


class Cancelled(ActionAborted):
    """The run's cancel token was set. Raised before a tool starts or immediately before a commit."""

    def __init__(self, message: str = "cancelled by request") -> None:
        super().__init__(ErrorInfo(ErrorCode.CANCELLED, message, retryable=False))


class EngineError(RuntimeError):
    """Programming error in how the engine is driven (e.g. ``execute`` before ``initial_observation``)."""


class IllegalTransition(EngineError):
    """A run-state transition not allowed by the state machine."""
