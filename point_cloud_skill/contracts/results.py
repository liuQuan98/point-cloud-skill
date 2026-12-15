"""Tool specs, tool results, errors and warnings.

:mod:`point_cloud_skill.tools` writes the ToolSpecs and tools; the runtime validates against them and turns ToolResults into
observations. The error and warning code sets are **closed**: extend only with a contract version bump.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

from point_cloud_skill.contracts._util import check_keys, literal
from point_cloud_skill.contracts.ids import Handle
from point_cloud_skill.contracts.records import RenderRecord


class ErrorCode(str, Enum):
    """Closed set of error codes. Members compare equal to their string value."""

    INVALID_JSON = "INVALID_JSON"
    INVALID_ENVELOPE = "INVALID_ENVELOPE"
    MULTIPLE_ACTIONS = "MULTIPLE_ACTIONS"
    PROSE_OUTSIDE_JSON = "PROSE_OUTSIDE_JSON"
    UNKNOWN_TOOL = "UNKNOWN_TOOL"
    TOOL_NOT_IN_TRACK = "TOOL_NOT_IN_TRACK"
    INVALID_ARGS = "INVALID_ARGS"
    UNKNOWN_HANDLE = "UNKNOWN_HANDLE"
    STALE_RENDER = "STALE_RENDER"
    STALE_PROPOSAL = "STALE_PROPOSAL"
    STALE_OBSERVATION = "STALE_OBSERVATION"
    STALE_STATE = "STALE_STATE"
    PRECONDITION_FAILED = "PRECONDITION_FAILED"
    APPROVAL_REQUIRED = "APPROVAL_REQUIRED"
    APPROVAL_DENIED = "APPROVAL_DENIED"
    CANCELLED = "CANCELLED"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    TOOL_TIMEOUT = "TOOL_TIMEOUT"
    REPEATED_FAILURE = "REPEATED_FAILURE"
    INTERNAL = "INTERNAL"
    BATCH_TOO_LONG = "BATCH_TOO_LONG"  # more action objects in one reply than max_batch
    FINAL_IN_BATCH = "FINAL_IN_BATCH"  # answer.final must be sent alone
    NO_POSE = "NO_POSE"  # an "ego" operand in a run without an observer pose

    def __str__(self) -> str:
        return self.value


class WarningCode(str, Enum):
    """Closed set of warning codes."""

    AMBIGUOUS_PICK = "AMBIGUOUS_PICK"
    PARTIAL_VISIBILITY = "PARTIAL_VISIBILITY"
    LARGE_MEMBERSHIP = "LARGE_MEMBERSHIP"
    CROP_ACTIVE = "CROP_ACTIVE"
    PROPOSAL_REGENERATED = "PROPOSAL_REGENERATED"
    FINALIZATION_RESERVE = "FINALIZATION_RESERVE"
    LOW_BUDGET = "LOW_BUDGET"

    def __str__(self) -> str:
        return self.value


ERROR_CODES: tuple[str, ...] = tuple(c.value for c in ErrorCode)
WARNING_CODES: tuple[str, ...] = tuple(c.value for c in WarningCode)
#: Codes that appear only in bus ``warning`` events, never in an agent-facing observation.
BUS_WARNING_CODES: tuple[str, ...] = ("STALE_OBSERVATION", "DUPLICATE_ACTION", "INITIAL_VIEW_FAILED", "ROLLBACK",
                                      "LATE_RESPONSE_DISCARDED", "LLM_TRUNCATED", "LLM_REFUSAL", "FINAL_EXTRACTED")


@dataclass(frozen=True)
class ErrorInfo:
    """A typed error: ``code`` (closed set), human-readable ``message``, whether retrying with changed input can
    succeed (``retryable``), and tool names that would help (``suggested_tools``)."""

    code: ErrorCode
    message: str
    retryable: bool = False
    suggested_tools: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        object.__setattr__(self, "code", ErrorCode(self.code))

    def to_dict(self) -> dict[str, Any]:
        """Wire form ``{code, message, retryable, suggested_tools}``."""
        return {"code": self.code.value, "message": self.message, "retryable": self.retryable,
                "suggested_tools": list(self.suggested_tools)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ErrorInfo":
        """Inverse of :meth:`to_dict`."""
        check_keys(d, ("code", "message", "retryable", "suggested_tools"), (), "ErrorInfo")
        return cls(**d)


@dataclass(frozen=True)
class ToolWarning:
    """A warning attached to a result. The narrowest form,
    ``{code, message}``. Exported as ``Warning`` too (shadows the builtin only where imported by that name)."""

    code: WarningCode
    message: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "code", WarningCode(self.code))

    def to_dict(self) -> dict[str, str]:
        """Wire form ``{code, message}``."""
        return {"code": self.code.value, "message": self.message}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ToolWarning":
        """Inverse of :meth:`to_dict`."""
        check_keys(d, ("code",), ("message",), "Warning")
        return cls(**d)


Warning = ToolWarning  # noqa: A001


@dataclass(frozen=True)
class ArtifactRef:
    """A file written by a tool. ``path`` is relative to the run directory (e.g. ``artifacts/sel_2.npy``), ``kind`` is
    a free tag, ``sha256`` is the hex digest of the file contents."""

    path: str
    kind: str
    sha256: str

    def to_dict(self) -> dict[str, str]:
        """JSON form."""
        return {"path": self.path, "kind": self.kind, "sha256": self.sha256}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ArtifactRef":
        """Inverse of :meth:`to_dict`."""
        check_keys(d, ("path", "kind", "sha256"), (), "ArtifactRef")
        return cls(**d)


#: ``storage``: manages the session's files (render PNGs, the scan copy) through the host; never changes the scene.
Effects = Literal["read", "view", "selection", "destructive", "final", "storage"]
EFFECTS: tuple[str, ...] = ("read", "view", "selection", "destructive", "final", "storage")
RENDERS: tuple[str, ...] = ("never", "default", "always")
COSTS: tuple[str, ...] = ("cheap", "medium", "heavy")
TRACKS: tuple[str, ...] = ("T0", "T1", "T2")


@dataclass(frozen=True)
class ToolSpec:
    """Static description of one tool. ``args_schema`` (JSON Schema) is the validator's source of truth; the prompt
    reference is generated from ``summary``/``semantics``. ``tracks`` lists the tracks where it is enabled;
    destructive tools additionally need the ``edit`` flag."""

    name: str
    summary: str
    semantics: str
    args_schema: dict[str, Any]
    effects: Effects
    renders: Literal["never", "default", "always"]
    cost: Literal["cheap", "medium", "heavy"]
    tracks: frozenset[str]
    errors: tuple[str, ...]

    def __post_init__(self) -> None:
        literal(self.effects, EFFECTS, "ToolSpec.effects")
        literal(self.renders, RENDERS, "ToolSpec.renders")
        literal(self.cost, COSTS, "ToolSpec.cost")
        tracks = frozenset(self.tracks)
        for t in tracks:
            literal(t, TRACKS, "ToolSpec.tracks")
        object.__setattr__(self, "tracks", tracks)
        errors = tuple(ErrorCode(e).value for e in self.errors)
        object.__setattr__(self, "errors", errors)
        if len(self.semantics.splitlines()) > 4:
            raise ValueError(f"{self.name}: semantics must be at most 4 lines")

    __hash__ = None  # type: ignore[assignment]  # args_schema is a dict

    def to_dict(self) -> dict[str, Any]:
        """JSON form (tracks sorted)."""
        return {"name": self.name, "summary": self.summary, "semantics": self.semantics,
                "args_schema": self.args_schema, "effects": self.effects, "renders": self.renders,
                "cost": self.cost, "tracks": sorted(self.tracks), "errors": list(self.errors)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ToolSpec":
        """Inverse of :meth:`to_dict`."""
        check_keys(d, ("name", "summary", "semantics", "args_schema", "effects", "renders", "cost", "tracks",
                       "errors"), (), "ToolSpec")
        d = dict(d)
        d["tracks"] = frozenset(d["tracks"])
        d["errors"] = tuple(d["errors"])
        return cls(**d)


ResultStatus = Literal["ok", "empty", "error"]


@dataclass
class ToolResult:
    """What a tool returns to the runtime. ``empty`` is a valid query with no hits, not an error. ``data`` holds
    small JSON-serialisable results only (never bulk point IDs). ``error`` is set iff ``status == "error"``."""

    status: ResultStatus
    data: dict[str, Any] = field(default_factory=dict)
    created: list[Handle] = field(default_factory=list)
    warnings: list[ToolWarning] = field(default_factory=list)
    renders: list[RenderRecord] = field(default_factory=list)
    artifacts: list[ArtifactRef] = field(default_factory=list)
    state_changed: bool = False
    error: ErrorInfo | None = None

    def __post_init__(self) -> None:
        literal(self.status, ("ok", "empty", "error"), "ToolResult.status")
        if (self.status == "error") != (self.error is not None):
            raise ValueError("ToolResult.error must be set iff status == 'error'")

    def to_dict(self) -> dict[str, Any]:
        """JSON form."""
        return {
            "status": self.status,
            "data": self.data,
            "created": [str(h) for h in self.created],
            "warnings": [w.to_dict() for w in self.warnings],
            "renders": [r.to_dict() for r in self.renders],
            "artifacts": [a.to_dict() for a in self.artifacts],
            "state_changed": self.state_changed,
            "error": None if self.error is None else self.error.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ToolResult":
        """Inverse of :meth:`to_dict`."""
        check_keys(d, ("status",), ("data", "created", "warnings", "renders", "artifacts", "state_changed", "error"),
                   "ToolResult")
        return cls(
            status=d["status"],
            data=dict(d.get("data", {})),
            created=[Handle.parse(h) for h in d.get("created", [])],
            warnings=[ToolWarning.from_dict(w) for w in d.get("warnings", [])],
            renders=[RenderRecord.from_dict(r) for r in d.get("renders", [])],
            artifacts=[ArtifactRef.from_dict(a) for a in d.get("artifacts", [])],
            state_changed=bool(d.get("state_changed", False)),
            error=None if d.get("error") is None else ErrorInfo.from_dict(d["error"]),
        )
