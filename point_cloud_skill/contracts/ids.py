"""Handles and per-run handle counters.

Handles are the only identifiers that cross the wire for selections, objects, previews, proposal
sets, candidates, renders and observations. Point IDs are plain ``np.int64`` indices and are not handles; action
IDs are free strings chosen by the actor and are not handles either.

Wire form: ``kind:n`` or, for a candidate, ``ps:n/c:k``. Numbers are decimal without sign or leading zeros, so
``Handle.parse(str(h)) == h`` and ``str(Handle.parse(s)) == s`` for every valid ``s``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: Top-level handle kinds. ``c`` exists only as the sub-kind of ``ps``.
HANDLE_KINDS: tuple[str, ...] = ("sel", "obj", "prev", "ps", "r", "o")
#: Kinds whose first counter value is 0 instead of 1 (the initial observation ``o:0``).
_ZERO_BASED_KINDS = frozenset({"o"})

_NUM = r"(0|[1-9][0-9]*)"
_HANDLE_RE = re.compile(rf"^(?P<kind>[a-z]+):(?P<n>{_NUM})(?:/(?P<sub>[a-z]+):(?P<k>{_NUM}))?$")

#: JSON Schema ``pattern`` that accepts exactly the strings ``Handle.parse`` accepts. ``o:0`` is the only
#: zero-numbered handle; candidate numbers ``k`` start at 1.
HANDLE_PATTERN = r"^(sel|obj|prev|ps|r):[1-9][0-9]*$|^o:(0|[1-9][0-9]*)$|^ps:[1-9][0-9]*/c:[1-9][0-9]*$"

#: JSON Schema ``format`` name for handle-typed tool args. A failure of this format, like
#: an unresolvable handle, maps to ``UNKNOWN_HANDLE`` rather than ``INVALID_ARGS``.
HANDLE_FORMAT = "pch-handle"
#: The ``args_schema`` fragment every handle-typed tool arg uses.
HANDLE_ARG_SCHEMA: dict = {"type": "string", "format": HANDLE_FORMAT}


class HandleError(ValueError):
    """A malformed or out-of-range handle. Maps to error code ``UNKNOWN_HANDLE``."""

    code = "UNKNOWN_HANDLE"  # == ErrorCode.UNKNOWN_HANDLE (str enum); kept as str to avoid an import cycle


@dataclass(frozen=True, order=True)
class Handle:
    """An immutable, hashable, ordered handle such as ``sel:3`` or ``ps:4/c:12``.

    ``Handle("ps", 4, "c", 12)`` is candidate 12 of proposal set 4. Numbers are per-run counters starting at 1 and
    never reused; the only 0 allowed is the initial observation ``o:0``. Construction validates and raises
    :class:`HandleError` for anything else.
    """

    kind: str
    n: int
    sub_kind: str | None = None
    sub_n: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in HANDLE_KINDS:
            raise HandleError(f"unknown handle kind {self.kind!r}")
        if not _is_int(self.n):
            raise HandleError(f"handle number must be an int, got {self.n!r}")
        lowest = 0 if self.kind in _ZERO_BASED_KINDS else 1
        if self.n < lowest:
            raise HandleError(f"handle number for {self.kind!r} must be >= {lowest}, got {self.n}")
        if (self.sub_kind is None) != (self.sub_n is None):
            raise HandleError("sub_kind and sub_n must be given together")
        if self.sub_kind is not None:
            if self.kind != "ps" or self.sub_kind != "c":
                raise HandleError(f"only ps handles take a sub-handle, and only 'c': {self.kind}/{self.sub_kind}")
            if not _is_int(self.sub_n) or self.sub_n < 1:
                raise HandleError(f"candidate number must be an int >= 1, got {self.sub_n!r}")

    @classmethod
    def parse(cls, s: str) -> "Handle":
        """Parse the wire form. Raises :class:`HandleError` on anything malformed (whitespace, case, zeros...)."""
        if not isinstance(s, str):
            raise HandleError(f"handle must be a string, got {type(s).__name__}")
        m = _HANDLE_RE.fullmatch(s)
        if m is None:
            raise HandleError(f"malformed handle {s!r}")
        sub = m.group("sub")
        return cls(m.group("kind"), int(m.group("n")), sub, int(m.group("k")) if sub is not None else None)

    def __str__(self) -> str:
        base = f"{self.kind}:{self.n}"
        return base if self.sub_kind is None else f"{base}/{self.sub_kind}:{self.sub_n}"

    def to_json(self) -> str:
        """Wire form (a JSON string value)."""
        return str(self)

    @classmethod
    def from_json(cls, s: str) -> "Handle":
        """Inverse of :meth:`to_json`."""
        return cls.parse(s)

    @property
    def is_candidate(self) -> bool:
        """True for ``ps:n/c:k``."""
        return self.sub_kind == "c"

    @property
    def parent(self) -> "Handle | None":
        """The proposal set ``ps:n`` of a candidate, else None."""
        return Handle(self.kind, self.n) if self.is_candidate else None


def is_handle_string(s: object) -> bool:
    """True iff ``s`` is a well-formed handle string (the ``pch-handle`` format check)."""
    try:
        Handle.parse(s)  # type: ignore[arg-type]
    except HandleError:
        return False
    return True


def _is_int(x: object) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


class HandleCounters:
    """Per-run counters that issue fresh top-level handles.

    Every kind starts at 1 except ``o``, which starts at 0 so the first observation is ``o:0``. Numbers are never
    reused within a run. Candidate numbers (``ps:n/c:k``) belong to the proposal set and are not issued here.
    Ownership: the runtime holds one instance per run; ``sel``/``obj`` numbers may be delegated to the store.
    """

    def __init__(self, last: dict[str, int] | None = None) -> None:
        self._last: dict[str, int] = {}
        for kind, value in (last or {}).items():
            if kind not in HANDLE_KINDS:
                raise HandleError(f"unknown handle kind {kind!r}")
            self._last[kind] = int(value)

    def next(self, kind: str) -> Handle:
        """Issue the next handle of ``kind`` and advance the counter."""
        if kind not in HANDLE_KINDS:
            raise HandleError(f"unknown handle kind {kind!r}")
        first = 0 if kind in _ZERO_BASED_KINDS else 1
        n = self._last[kind] + 1 if kind in self._last else first
        self._last[kind] = n
        return Handle(kind, n)

    def peek(self, kind: str) -> Handle:
        """The handle :meth:`next` would issue, without advancing."""
        if kind not in HANDLE_KINDS:
            raise HandleError(f"unknown handle kind {kind!r}")
        first = 0 if kind in _ZERO_BASED_KINDS else 1
        return Handle(kind, self._last[kind] + 1 if kind in self._last else first)

    def to_dict(self) -> dict[str, int]:
        """Last issued number per kind (kinds never issued are absent). JSON-serialisable."""
        return dict(sorted(self._last.items()))

    @classmethod
    def from_dict(cls, d: dict[str, int]) -> "HandleCounters":
        """Inverse of :meth:`to_dict`."""
        return cls(d)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, HandleCounters) and self._last == other._last

    def __repr__(self) -> str:
        return f"HandleCounters({self.to_dict()!r})"
