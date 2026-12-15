"""Exit codes of ``pcs`` and the exceptions that carry them.

======  ===========================================================================================
code    meaning
======  ===========================================================================================
0       ok (an ``empty`` result included)
1       the input was not valid JSON, not a valid action, or the command line was wrong
2       an action failed on the scene (the observation says why)
3       the session is unknown or closed
4       environment problem (renderer, files, runs folder, changed source scan); ``pcs check`` helps
5       internal error (details in the session's ``errors.log``)
======  ===========================================================================================
"""

from __future__ import annotations

EXIT_OK, EXIT_INPUT, EXIT_ACTION, EXIT_SESSION, EXIT_ENV, EXIT_INTERNAL = 0, 1, 2, 3, 4, 5

#: Engine error codes that mean "not a valid action" (exit 1); every other error code is a scene failure (exit 2),
#: except ``INTERNAL`` (exit 5).
INPUT_ERROR_CODES: frozenset[str] = frozenset({
    "INVALID_JSON", "INVALID_ENVELOPE", "MULTIPLE_ACTIONS", "PROSE_OUTSIDE_JSON", "UNKNOWN_TOOL",
    "TOOL_NOT_IN_TRACK", "INVALID_ARGS", "BATCH_TOO_LONG", "FINAL_IN_BATCH"})


class PcsError(Exception):
    """A failure reported as one line on stderr with :attr:`exit_code`."""

    exit_code = EXIT_INTERNAL

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class InputError(PcsError):
    """Bad command line or stdin that never reached the engine (exit 1)."""

    exit_code = EXIT_INPUT


class SessionError(PcsError):
    """Unknown or closed session (exit 3)."""

    exit_code = EXIT_SESSION


class EnvironmentProblem(PcsError):
    """Missing files, a foreign runs folder, a changed source scan, no renderer (exit 4)."""

    exit_code = EXIT_ENV


def exit_code_for(status: str, error_code: str | None) -> int:
    """The exit code of an observation with ``status`` and (when it failed) ``error_code``."""
    if status != "error":
        return EXIT_OK
    if error_code == "INTERNAL":
        return EXIT_INTERNAL
    if error_code in INPUT_ERROR_CODES:
        return EXIT_INPUT
    return EXIT_ACTION


__all__ = ["EXIT_ACTION", "EXIT_ENV", "EXIT_INPUT", "EXIT_INTERNAL", "EXIT_OK", "EXIT_SESSION", "EnvironmentProblem",
           "INPUT_ERROR_CODES", "InputError", "PcsError", "SessionError", "exit_code_for"]
