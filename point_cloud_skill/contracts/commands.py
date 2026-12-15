"""Commands, commit results and the canonical payload hash.

``SceneStore.commit`` executes commands; the runtime gates destructive kinds with approval tokens bound to
``payload_hash + expected_rev``.

Canonical JSON (used for ``payload_hash``): the object ``{"expected_rev":…,"kind":…,"payload":…}`` serialised with
sorted keys, no whitespace, ASCII-only string escapes, integers in decimal, floats via ``repr(float(x))``. Tuples
and NumPy arrays serialise as lists, NumPy scalars as their Python equivalents. NaN/inf, non-string keys and other
types raise TypeError/ValueError. The hash is ``sha256(canonical_json.encode("ascii")).hexdigest()``.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from point_cloud_skill.contracts._util import check_keys, is_int
from point_cloud_skill.contracts.ids import Handle
from point_cloud_skill.contracts.results import ErrorInfo

#: Command kinds.
COMMAND_KINDS: tuple[str, ...] = (
    "selection.create",
    "selection.delete",
    "selection.rename",
    "object.label",
    "points.transform",
    "points.delete",
    "undo",
)
#: Kinds the runtime gates behind approval.
DESTRUCTIVE_KINDS: frozenset[str] = frozenset({"points.transform", "points.delete"})


def _canon(x: Any) -> str:
    if x is None:
        return "null"
    if isinstance(x, (bool, np.bool_)):
        return "true" if x else "false"
    if is_int(x):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        f = float(x)
        if not math.isfinite(f):
            raise ValueError(f"canonical JSON does not allow {f!r}")
        return repr(f)
    if isinstance(x, str):
        return json.dumps(x, ensure_ascii=True)
    if isinstance(x, Handle):
        return json.dumps(str(x))
    if isinstance(x, np.ndarray):
        return _canon(x.tolist())
    if isinstance(x, (list, tuple)):
        return "[" + ",".join(_canon(v) for v in x) + "]"
    if isinstance(x, dict):
        if not all(isinstance(k, str) for k in x):
            raise TypeError("canonical JSON object keys must be strings")
        return "{" + ",".join(json.dumps(k, ensure_ascii=True) + ":" + _canon(x[k]) for k in sorted(x)) + "}"
    raise TypeError(f"type {type(x).__name__} is not canonical-JSON serialisable")


def canonical_json(obj: Any) -> str:
    """Serialise ``obj`` to canonical JSON (see module docstring). Deterministic across processes and platforms."""
    return _canon(obj)


def payload_hash(kind: str, payload: dict[str, Any], expected_rev: int) -> str:
    """sha256 hex digest of ``canonical_json({"kind": kind, "payload": payload, "expected_rev": expected_rev})``."""
    doc = {"kind": kind, "payload": payload, "expected_rev": expected_rev}
    return hashlib.sha256(canonical_json(doc).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class Command:
    """One atomic, revision-checked scene mutation. ``payload_hash`` must equal
    ``payload_hash(kind, payload, expected_rev)``; use :meth:`create` to compute it."""

    command_id: str
    kind: str
    payload: dict[str, Any]
    expected_rev: int
    payload_hash: str

    def __post_init__(self) -> None:
        if self.kind not in COMMAND_KINDS:
            raise ValueError(f"unknown command kind {self.kind!r}; expected one of {COMMAND_KINDS}")
        if not is_int(self.expected_rev) or self.expected_rev < 0:
            raise ValueError("expected_rev must be an int >= 0")
        want = payload_hash(self.kind, self.payload, self.expected_rev)
        if self.payload_hash != want:
            raise ValueError("payload_hash does not match kind/payload/expected_rev")

    __hash__ = None  # type: ignore[assignment]

    @classmethod
    def create(cls, command_id: str, kind: str, payload: dict[str, Any], expected_rev: int) -> "Command":
        """Build a command and compute its hash."""
        return cls(command_id, kind, payload, expected_rev, payload_hash(kind, payload, expected_rev))

    @property
    def destructive(self) -> bool:
        """True for kinds that need approval."""
        return self.kind in DESTRUCTIVE_KINDS

    def to_dict(self) -> dict[str, Any]:
        """JSON form. ``payload`` must already be JSON-serialisable for a lossless round trip."""
        return {"command_id": self.command_id, "kind": self.kind, "payload": self.payload,
                "expected_rev": self.expected_rev, "payload_hash": self.payload_hash}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Command":
        """Inverse of :meth:`to_dict`; re-verifies the hash."""
        check_keys(d, ("command_id", "kind", "payload", "expected_rev", "payload_hash"), (), "Command")
        return cls(**d)


@dataclass(frozen=True)
class CommitResult:
    """Outcome of ``SceneStore.commit``. On success ``new_rev`` is the new revision and ``inverse`` the command
    that undoes it (None for undo itself or non-undoable kinds). On failure ``ok`` is False, ``error`` is set (e.g.
    ``STALE_STATE``) and ``new_rev`` is the unchanged current revision. ``affected_selections`` lists every
    selection/object whose membership intersects moved or deleted point IDs."""

    ok: bool
    new_rev: int
    inverse: Command | None = None
    created: list[Handle] = field(default_factory=list)
    affected_selections: list[Handle] = field(default_factory=list)
    error: ErrorInfo | None = None

    def __post_init__(self) -> None:
        if self.ok == (self.error is not None):
            raise ValueError("CommitResult.error must be set iff ok is False")

    __hash__ = None  # type: ignore[assignment]

    def to_dict(self) -> dict[str, Any]:
        """JSON form."""
        return {"ok": self.ok, "new_rev": self.new_rev,
                "inverse": None if self.inverse is None else self.inverse.to_dict(),
                "created": [str(h) for h in self.created],
                "affected_selections": [str(h) for h in self.affected_selections],
                "error": None if self.error is None else self.error.to_dict()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CommitResult":
        """Inverse of :meth:`to_dict`."""
        check_keys(d, ("ok", "new_rev"), ("inverse", "created", "affected_selections", "error"), "CommitResult")
        return cls(ok=d["ok"], new_rev=d["new_rev"],
                   inverse=None if d.get("inverse") is None else Command.from_dict(d["inverse"]),
                   created=[Handle.parse(h) for h in d.get("created", [])],
                   affected_selections=[Handle.parse(h) for h in d.get("affected_selections", [])],
                   error=None if d.get("error") is None else ErrorInfo.from_dict(d["error"]))
