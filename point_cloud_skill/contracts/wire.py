"""``pch/1`` wire types: the action envelope and the observation.

The runtime (:mod:`point_cloud_skill.runtime.protocol`) owns the full text parser (fences, multiple objects, prose, handle
resolution, staleness); this module only validates **one already-extracted JSON object** against the envelope or
observation schema. It never repairs values.

Layering of action errors (the ``stage`` field of the golden fixtures in ``point_cloud_skill/testing/golden_cases``):

- ``text``: raw model text → one JSON object (``INVALID_JSON``, ``MULTIPLE_ACTIONS``, ``PROSE_OUTSIDE_JSON``).
- ``envelope``: :data:`ACTION_SCHEMA` (``ActionEnvelope.from_json``); violations raise :class:`WireError` with
  code ``INVALID_ENVELOPE``.
- ``args``: the tool's ``ToolSpec.args_schema`` (``INVALID_ARGS``).
- ``resolve``: registry, track, handles and freshness (``UNKNOWN_TOOL``, ``TOOL_NOT_IN_TRACK``, ``UNKNOWN_HANDLE``,
  ``STALE_*``).

The ``text``, ``args`` and ``resolve`` stages run in the runtime; this module covers ``envelope``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import jsonschema

from point_cloud_skill.contracts._util import check_keys
from point_cloud_skill.contracts.events import RunState
from point_cloud_skill.contracts.geometry import Box, Camera, CutawaySpec
from point_cloud_skill.contracts.ids import HANDLE_FORMAT, HANDLE_PATTERN, Handle, is_handle_string
from point_cloud_skill.contracts.results import ERROR_CODES, WARNING_CODES, ErrorCode, ErrorInfo, ToolWarning

PROTOCOL_VERSION = "pch/1"
MEMO_MAX_CHARS = 200
#: A stored memo is at most this long: an over-long memo is truncated to its first :data:`MEMO_MAX_CHARS` characters
#: plus "…" by the parser, never rejected. The action schema keeps ``maxLength 200``.
MEMO_STORED_MAX_CHARS = MEMO_MAX_CHARS + 1
#: No image cap on the wire: an observation carries every attachment of every action it answers
#: (the per-observation cap of 2 and the per-batch cap of 4 are gone); ``budget.images_left`` may be null (no budget).
#: ``status`` of one ``batch`` entry: the action's own status, or ``not_run``.
BATCH_ENTRY_STATUSES: tuple[str, ...] = ("ok", "empty", "error", "not_run")
IMAGE_VARIANTS: tuple[str, ...] = ("clean", "marked", "highlight", "before", "after")


class WireError(ValueError):
    """A wire-level validation failure carrying an error ``code``."""

    def __init__(self, code: ErrorCode | str, message: str) -> None:
        super().__init__(message)
        self.code = ErrorCode(code)
        self.message = message

    def to_error_info(self) -> ErrorInfo:
        """As an ``ErrorInfo`` (retryable: the actor can send a corrected action)."""
        return ErrorInfo(self.code, self.message, retryable=True, suggested_tools=[])


# ----------------------------------------------------------------------------------------------------------------
# JSON Schemas (Draft 2020-12)

_VEC3 = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
_HANDLE = {"type": "string", "pattern": HANDLE_PATTERN}
_OBS_ID = {"type": "string", "pattern": r"^o:(0|[1-9][0-9]*)$"}

ACTION_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "pch/1/action",
    "type": "object",
    "properties": {
        "protocol": {"const": PROTOCOL_VERSION},
        "tool": {"type": "string", "minLength": 1},
        "args": {"type": "object"},
        "memo": {"type": "string", "maxLength": MEMO_MAX_CHARS},
    },
    "required": ["tool", "args"],
    "additionalProperties": False,
}
#: Envelope fields the engine fills in itself; a client that sends them gets ``INVALID_ENVELOPE``.
ENGINE_ASSIGNED_FIELDS: tuple[str, ...] = ("action_id", "observation_id")

_BOX = {
    "type": "object",
    "properties": {"min": _VEC3, "max": _VEC3},
    "required": ["min", "max"],
    "additionalProperties": False,
}

_DEFS: dict[str, Any] = {
    "vec3": _VEC3,
    "handle": _HANDLE,
    "box": _BOX,
    "camera": {
        "type": "object",
        "properties": {
            "projection": {"enum": ["perspective", "ortho"]},
            "eye": _VEC3,
            "target": _VEC3,
            "up": _VEC3,
            "fov_v_deg": {"type": ["number", "null"]},
            "ortho_height_m": {"type": ["number", "null"]},
            "width": {"type": "integer", "minimum": 1},
            "height": {"type": "integer", "minimum": 1},
            "near": {"type": "number"},
            "far": {"type": "number"},
        },
        "required": ["projection", "eye", "target", "up", "fov_v_deg", "ortho_height_m", "width", "height",
                     "near", "far"],
        "additionalProperties": False,
    },
    "marks": {
        "type": "object",
        "propertyNames": {"pattern": r"^[1-9][0-9]*$"},
        "additionalProperties": {"type": "string", "pattern": r"^ps:[1-9][0-9]*/c:[1-9][0-9]*$"},
    },
    "cutaway": {
        "type": "object",
        "properties": {
            "mode": {"enum": ["auto", "none"]},
            "hidden_handles": {"type": "array", "items": _HANDLE},
            "note": {"type": "string"},
        },
        "required": ["mode", "hidden_handles", "note"],
        "additionalProperties": False,
    },
    # The o:0 scene card. ``frames`` items, ``track``, ``edit`` and ``budget`` are filled by the runtime.
    "scene_card": {
        "type": "object",
        "properties": {
            "scene_id": {"type": "string"},
            "adapter": {"type": "string"},
            "units": {"const": "m"},
            "up": {"const": "+Z"},
            "extent": _BOX,
            "n_points": {"type": "integer", "minimum": 0},
            "frames": {"type": "array"},
            "track": {"type": "string"},
            "edit": {"type": "boolean"},
            "tools_enabled": {"type": "array", "items": {"type": "string"}},
            "image_policy": {
                "type": "object",
                "properties": {
                    # optional caps (none by default; present only when a run sets one)
                    "max_per_obs": {"type": "integer", "minimum": 0},
                    "max_per_batch": {"type": "integer", "minimum": 0},
                    "size": {"type": "array", "items": {"type": "integer", "minimum": 1},
                             "minItems": 2, "maxItems": 2},
                },
                "required": ["size"],
                "additionalProperties": False,
            },
            "budget": {"type": "object"},
        },
        "required": ["scene_id", "adapter", "units", "up", "extent", "n_points", "frames", "track", "edit",
                     "tools_enabled", "image_policy", "budget"],
        "additionalProperties": False,
    },
    "human_input": {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "t": {"type": "number"},
            "hint": {
                "type": "object",
                "properties": {
                    "view_record": {"type": "object"},
                    "point_ids_artifact": {"type": "string"},
                    "n_points": {"type": "integer", "minimum": 0},
                    "xyz_centroid": _VEC3,
                },
                "required": ["view_record", "point_ids_artifact", "n_points", "xyz_centroid"],
                "additionalProperties": False,
            },
        },
        "required": ["text", "t"],
        "additionalProperties": False,
    },
    "error": {
        "type": "object",
        "properties": {
            "code": {"enum": list(ERROR_CODES)},
            "message": {"type": "string"},
            "retryable": {"type": "boolean"},
            "suggested_tools": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["code", "message", "retryable", "suggested_tools"],
        "additionalProperties": False,
    },
    # one entry per action of a batch reply, in order
    "batch_entry": {
        "type": "object",
        "properties": {
            "action_id": {"type": ["string", "null"]},
            "tool": {"type": ["string", "null"]},
            "status": {"enum": list(BATCH_ENTRY_STATUSES)},
            "result": {"type": "object"},
            "error": {"$ref": "#/$defs/error"},
            "created": {"type": "array", "items": _HANDLE},
            "not_shown": {"type": "array", "items": {"type": "string", "pattern": r"^r:[1-9][0-9]*$"}},
            "reason": {"type": "string"},
            "code": {"enum": list(ERROR_CODES)},
        },
        "required": ["action_id", "tool", "status"],
        "additionalProperties": False,
        "allOf": [
            {"if": {"properties": {"status": {"const": "not_run"}}},
             "then": {"required": ["reason"], "not": {"anyOf": [{"required": ["result"]}, {"required": ["error"]}]}}},
            {"if": {"properties": {"status": {"const": "error"}}}, "then": {"required": ["error"]}},
        ],
    },
}

OBSERVATION_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "pch/1/observation",
    "$defs": _DEFS,
    "type": "object",
    "properties": {
        "observation_id": _OBS_ID,
        "action_id": {"type": ["string", "null"]},
        "run_status": {"enum": [s.value for s in RunState]},
        "status": {"enum": ["ok", "empty", "error"]},
        "scene_rev": {"type": "integer", "minimum": 0},
        "state_changed": {"type": "boolean"},
        "result": {"type": "object"},
        "created": {"type": "array", "items": {"$ref": "#/$defs/handle"}},
        "warnings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"code": {"enum": list(WARNING_CODES)}, "message": {"type": "string"}},
                "required": ["code"],
                "additionalProperties": False,
            },
        },
        "error": {"oneOf": [{"type": "null"}, {"$ref": "#/$defs/error"}]},
        "images": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer", "minimum": 1},
                    "render_id": {"type": "string", "pattern": r"^r:[1-9][0-9]*$"},
                    "variant": {"enum": list(IMAGE_VARIANTS)},
                    "width": {"type": "integer", "minimum": 1},
                    "height": {"type": "integer", "minimum": 1},
                    "scene_rev": {"type": "integer", "minimum": 0},
                    "projection": {"enum": ["perspective", "ortho"]},
                    "camera": {"$ref": "#/$defs/camera"},
                    "marks": {"$ref": "#/$defs/marks"},
                },
                "required": ["index", "render_id", "variant", "width", "height", "scene_rev", "projection",
                             "camera", "marks"],
                "additionalProperties": False,
            },
        },
        "view_state": {
            "type": "object",
            "properties": {
                "camera": {"$ref": "#/$defs/camera"},
                "crop": {"oneOf": [{"type": "null"}, {"$ref": "#/$defs/box"}]},
                "cutaway": {"oneOf": [{"type": "null"}, {"$ref": "#/$defs/cutaway"}]},
                "proposal_set": {"oneOf": [{"type": "null"}, {"type": "string", "pattern": r"^ps:[1-9][0-9]*$"}]},
            },
            "required": ["camera", "crop", "cutaway", "proposal_set"],
            "additionalProperties": False,
        },
        "ledger": {
            "type": "object",
            "properties": {
                "handles": {
                    "type": "object",
                    "propertyNames": {"pattern": HANDLE_PATTERN},
                    "additionalProperties": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "n_active": {"type": "integer", "minimum": 0},
                            "n_total": {"type": "integer", "minimum": 0},
                            "bbox": {"oneOf": [{"type": "null"}, {"$ref": "#/$defs/box"}]},
                            "valid": {"type": "boolean"},
                        },
                        "required": ["name", "n_active", "n_total", "bbox", "valid"],
                        "additionalProperties": False,
                    },
                },
                "memos": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"text": {"type": "string", "maxLength": MEMO_STORED_MAX_CHARS}, "source": _OBS_ID,
                                       "not_run": {"const": True}},
                        "required": ["text", "source"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["handles", "memos"],
            "additionalProperties": False,
        },
        "budget": {
            "type": "object",
            "properties": {
                "requests_left": {"type": "integer", "minimum": 0},
                "images_left": {"oneOf": [{"type": "null"}, {"type": "integer", "minimum": 0}]},
                "must_finalize": {"type": "boolean"},
                "warn": {"oneOf": [{"type": "null"}, {"enum": list(WARNING_CODES)}]},
            },
            "required": ["requests_left", "images_left", "must_finalize", "warn"],
            "additionalProperties": False,
        },
        "scene_card": {"$ref": "#/$defs/scene_card"},
        "human_input": {"type": "array", "items": {"$ref": "#/$defs/human_input"}},
        "batch": {"type": "array", "minItems": 2, "items": {"$ref": "#/$defs/batch_entry"}},
    },
    "required": ["observation_id", "action_id", "run_status", "status", "scene_rev", "state_changed", "result",
                 "created", "warnings", "error", "images", "view_state", "ledger", "budget"],
    "additionalProperties": False,
    "allOf": [
        {
            "if": {"properties": {"status": {"const": "error"}}},
            "then": {"properties": {"error": {"type": "object"}}},
            "else": {"properties": {"error": {"type": "null"}}},
        },
        {   # an observation answering a batch has an empty top-level result
            "if": {"required": ["batch"]},
            "then": {"properties": {"result": {"maxProperties": 0}}},
        },
    ],
}

#: ``jsonschema`` format checker for tool ``args_schema`` validation: asserts the ``pch-handle`` format (ruling 3).
#: Use as ``Draft202012Validator(spec.args_schema, format_checker=ARGS_FORMAT_CHECKER)``; errors whose
#: ``validator == "format"`` map to ``UNKNOWN_HANDLE``, all others to ``INVALID_ARGS``.
ARGS_FORMAT_CHECKER = jsonschema.FormatChecker(formats=())
ARGS_FORMAT_CHECKER.checks(HANDLE_FORMAT)(lambda s: not isinstance(s, str) or is_handle_string(s))

_ACTION_VALIDATOR = jsonschema.Draft202012Validator(ACTION_SCHEMA)
_OBSERVATION_VALIDATOR = jsonschema.Draft202012Validator(OBSERVATION_SCHEMA)


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-standard JSON constant {name}")


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    d: dict[str, Any] = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"duplicate key {k!r}")
        d[k] = v
    return d


def loads_strict(text: str) -> Any:
    """``json.loads`` that rejects NaN/Infinity and duplicate object keys. Raises WireError(INVALID_JSON)."""
    try:
        return json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_no_duplicates)
    except (ValueError, TypeError) as e:
        raise WireError(ErrorCode.INVALID_JSON, f"invalid JSON: {e}") from None


def _dumps(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _validate(validator: jsonschema.Draft202012Validator, obj: Any, what: str) -> None:
    errors = sorted(validator.iter_errors(obj), key=lambda e: (list(e.absolute_path), e.message))
    if errors:
        e = errors[0]
        where = "/".join(str(p) for p in e.absolute_path) or "<root>"
        raise WireError(ErrorCode.INVALID_ENVELOPE, f"{what} invalid at {where}: {e.message}")


def validate_action_dict(obj: Any) -> None:
    """Validate one parsed object against :data:`ACTION_SCHEMA`; raise WireError(INVALID_ENVELOPE) on failure."""
    _validate(_ACTION_VALIDATOR, obj, "action envelope")


def validate_observation_dict(obj: Any) -> None:
    """Validate one parsed object against :data:`OBSERVATION_SCHEMA`; raise WireError(INVALID_ENVELOPE) on failure."""
    _validate(_OBSERVATION_VALIDATOR, obj, "observation")


# ----------------------------------------------------------------------------------------------------------------
# Action envelope


@dataclass(frozen=True)
class ActionEnvelope:
    """One ``pch/1`` action: ``tool``, ``args``, optional ``memo`` (<= 200 chars, not a reasoning field) and optional
    ``protocol`` (only ``"pch/1"``; the default). ``args`` stays raw JSON (handles as strings); the runtime validates
    it against the tool's ``args_schema`` and resolves handles.

    ``action_id`` (``a:n``) and ``observation_id`` (the observation the action answers, always the latest) are
    assigned by the engine when it runs the action; they are never part of the client's wire form, and
    :meth:`from_dict` rejects them."""

    tool: str
    args: dict[str, Any]
    memo: str | None = None
    protocol: str = PROTOCOL_VERSION
    action_id: str | None = None
    observation_id: str | None = None

    __hash__ = None  # type: ignore[assignment]

    def to_dict(self) -> dict[str, Any]:
        """Client wire form ``{"tool", "args"}`` plus ``memo`` when set (``protocol`` is implied: there is one)."""
        d: dict[str, Any] = {"tool": self.tool, "args": self.args}
        if self.memo is not None:
            d["memo"] = self.memo
        return d

    def to_json(self) -> str:
        """Compact JSON text (one line)."""
        return _dumps(self.to_dict())

    @classmethod
    def from_dict(cls, d: Any) -> "ActionEnvelope":
        """Validate against :data:`ACTION_SCHEMA` and build. Raises WireError(INVALID_ENVELOPE); an engine-assigned
        field (``action_id``, ``observation_id``) gets a message saying so."""
        if isinstance(d, dict):
            sent = [k for k in ENGINE_ASSIGNED_FIELDS if k in d]
            if sent:
                raise WireError(ErrorCode.INVALID_ENVELOPE,
                                f"{' and '.join(sent)} must not be sent: pcs numbers actions itself and every action "
                                f"answers the latest observation; send only tool, args and optionally memo")
        validate_action_dict(d)
        return cls(tool=d["tool"], args=d["args"], memo=d.get("memo"), protocol=d.get("protocol", PROTOCOL_VERSION))

    @classmethod
    def from_json(cls, text: str | dict[str, Any]) -> "ActionEnvelope":
        """Parse exactly one JSON object (no fences or prose; that is the runtime's text stage) and validate it."""
        obj = loads_strict(text) if isinstance(text, str) else text
        return cls.from_dict(obj)


# ----------------------------------------------------------------------------------------------------------------
# Observation parts


def _marks_to_json(marks: dict[int, Handle]) -> dict[str, str]:
    return {str(k): str(v) for k, v in sorted(marks.items())}


def _marks_from_json(d: dict[str, str]) -> dict[int, Handle]:
    return {int(k): Handle.parse(v) for k, v in d.items()}


@dataclass(frozen=True)
class ImageRef:
    """Metadata of one image attached to an observation (images follow the text part in ``index`` order)."""

    index: int
    render_id: Handle
    variant: str
    width: int
    height: int
    scene_rev: int
    projection: str
    camera: Camera
    marks: dict[int, Handle] = field(default_factory=dict)

    __hash__ = None  # type: ignore[assignment]

    def to_dict(self) -> dict[str, Any]:
        """Wire form."""
        return {"index": self.index, "render_id": str(self.render_id), "variant": self.variant,
                "width": self.width, "height": self.height, "scene_rev": self.scene_rev,
                "projection": self.projection, "camera": self.camera.to_dict(), "marks": _marks_to_json(self.marks)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ImageRef":
        """Inverse of :meth:`to_dict` (no schema check; use Observation.from_json for that)."""
        check_keys(d, ("index", "render_id", "variant", "width", "height", "scene_rev", "projection", "camera",
                       "marks"), (), "ImageRef")
        return cls(index=d["index"], render_id=Handle.parse(d["render_id"]), variant=d["variant"],
                   width=d["width"], height=d["height"], scene_rev=d["scene_rev"], projection=d["projection"],
                   camera=Camera.from_dict(d["camera"]), marks=_marks_from_json(d["marks"]))


@dataclass(frozen=True)
class ViewState:
    """The **agent** view state: camera, persistent crop/cutaway and the active proposal set."""

    camera: Camera
    crop: Box | None = None
    cutaway: CutawaySpec | None = None
    proposal_set: Handle | None = None

    def to_dict(self) -> dict[str, Any]:
        """Wire form."""
        return {"camera": self.camera.to_dict(), "crop": None if self.crop is None else self.crop.to_dict(),
                "cutaway": None if self.cutaway is None else self.cutaway.to_dict(),
                "proposal_set": None if self.proposal_set is None else str(self.proposal_set)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ViewState":
        """Inverse of :meth:`to_dict`."""
        check_keys(d, ("camera", "crop", "cutaway", "proposal_set"), (), "ViewState")
        return cls(camera=Camera.from_dict(d["camera"]),
                   crop=None if d["crop"] is None else Box.from_dict(d["crop"]),
                   cutaway=None if d["cutaway"] is None else CutawaySpec.from_dict(d["cutaway"]),
                   proposal_set=None if d["proposal_set"] is None else Handle.parse(d["proposal_set"]))


@dataclass(frozen=True)
class LedgerEntry:
    """Compact ledger line for one persistent handle. ``bbox`` (world, metres) is None when no point is active."""

    name: str
    n_active: int
    n_total: int
    bbox: Box | None
    valid: bool

    def to_dict(self) -> dict[str, Any]:
        """Wire form."""
        return {"name": self.name, "n_active": self.n_active, "n_total": self.n_total,
                "bbox": None if self.bbox is None else self.bbox.to_dict(), "valid": self.valid}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LedgerEntry":
        """Inverse of :meth:`to_dict`."""
        check_keys(d, ("name", "n_active", "n_total", "bbox", "valid"), (), "LedgerEntry")
        return cls(name=d["name"], n_active=d["n_active"], n_total=d["n_total"],
                   bbox=None if d["bbox"] is None else Box.from_dict(d["bbox"]), valid=d["valid"])


@dataclass(frozen=True)
class Memo:
    """An agent memo (≤ 200 chars, or 200 + "…" when the parser truncated it) tagged with its source observation
    ``o:n``. ``not_run``: the memo came with a batch action that was not run (the wire form
    carries ``"not_run": true`` only then)."""

    text: str
    source: Handle
    not_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Wire form."""
        d: dict[str, Any] = {"text": self.text, "source": str(self.source)}
        if self.not_run:
            d["not_run"] = True
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Memo":
        """Inverse of :meth:`to_dict`."""
        check_keys(d, ("text", "source"), ("not_run",), "Memo")
        return cls(text=d["text"], source=Handle.parse(d["source"]), not_run=bool(d.get("not_run", False)))


@dataclass(frozen=True)
class Ledger:
    """Usable persistent handles with counts/boxes/validity, plus memos. Durable across image eviction."""

    handles: dict[Handle, LedgerEntry] = field(default_factory=dict)
    memos: list[Memo] = field(default_factory=list)

    __hash__ = None  # type: ignore[assignment]

    def to_dict(self) -> dict[str, Any]:
        """Wire form (handles sorted)."""
        return {"handles": {str(h): e.to_dict() for h, e in sorted(self.handles.items())},
                "memos": [m.to_dict() for m in self.memos]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Ledger":
        """Inverse of :meth:`to_dict`."""
        check_keys(d, ("handles", "memos"), (), "Ledger")
        return cls(handles={Handle.parse(h): LedgerEntry.from_dict(e) for h, e in d["handles"].items()},
                   memos=[Memo.from_dict(m) for m in d["memos"]])


@dataclass(frozen=True)
class Budget:
    """Budget block. ``requests_left`` counts model responses still allowed *including the next one* (within the
    model-visible budget; 0 past it under a soft cap); ``must_finalize`` is true at the
    last allowed reply. ``images_left`` is None when the run has no image cap (section 28.1). ``warn`` is a warning
    code (e.g. ``LOW_BUDGET``) or None."""

    requests_left: int
    images_left: int | None
    must_finalize: bool
    warn: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Wire form."""
        return {"requests_left": self.requests_left, "images_left": self.images_left,
                "must_finalize": self.must_finalize, "warn": self.warn}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Budget":
        """Inverse of :meth:`to_dict`."""
        check_keys(d, ("requests_left", "images_left", "must_finalize", "warn"), (), "Budget")
        return cls(**d)


@dataclass(frozen=True)
class Observation:
    """One ``pch/1`` observation (text part; images are sent after it). ``action_id`` is None for unsolicited
    observations. ``error`` is set iff ``status == "error"``. ``scene_card`` (``o:0`` only) and ``human_input`` are
    opaque optional objects, omitted from the JSON when None. ``batch`` is set only on the
    observation that answers a reply of several actions: one entry per action in order (``action_id``, ``tool``,
    ``status`` ok|empty|error|not_run, ``result`` or ``error``, ``created``, ``not_shown`` render IDs, ``reason`` and
    ``code`` of a ``not_run``); ``result`` is then ``{}``. There is no image cap."""

    observation_id: Handle
    action_id: str | None
    run_status: RunState
    status: str
    scene_rev: int
    state_changed: bool
    result: dict[str, Any]
    created: list[Handle]
    warnings: list[ToolWarning]
    error: ErrorInfo | None
    images: list[ImageRef]
    view_state: ViewState
    ledger: Ledger
    budget: Budget
    scene_card: dict[str, Any] | None = None
    human_input: list[dict[str, Any]] | None = None
    batch: list[dict[str, Any]] | None = None

    __hash__ = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        object.__setattr__(self, "run_status", RunState(self.run_status))

    def to_dict(self) -> dict[str, Any]:
        """Wire form, keys in the canonical observation order."""
        d: dict[str, Any] = {
            "observation_id": str(self.observation_id),
            "action_id": self.action_id,
            "run_status": self.run_status.value,
            "status": self.status,
            "scene_rev": self.scene_rev,
            "state_changed": self.state_changed,
            "result": self.result,
            "created": [str(h) for h in self.created],
            "warnings": [w.to_dict() for w in self.warnings],
            "error": None if self.error is None else self.error.to_dict(),
            "images": [i.to_dict() for i in self.images],
            "view_state": self.view_state.to_dict(),
            "ledger": self.ledger.to_dict(),
            "budget": self.budget.to_dict(),
        }
        if self.scene_card is not None:
            d["scene_card"] = self.scene_card
        if self.human_input is not None:
            d["human_input"] = self.human_input
        if self.batch is not None:
            d["batch"] = self.batch
        return d

    def to_json(self) -> str:
        """Compact JSON text; validated against :data:`OBSERVATION_SCHEMA` before returning."""
        d = self.to_dict()
        validate_observation_dict(d)
        return _dumps(d)

    @classmethod
    def from_dict(cls, d: Any) -> "Observation":
        """Validate against :data:`OBSERVATION_SCHEMA` and build. Raises WireError."""
        validate_observation_dict(d)
        return cls(
            observation_id=Handle.parse(d["observation_id"]),
            action_id=d["action_id"],
            run_status=RunState(d["run_status"]),
            status=d["status"],
            scene_rev=d["scene_rev"],
            state_changed=d["state_changed"],
            result=d["result"],
            created=[Handle.parse(h) for h in d["created"]],
            warnings=[ToolWarning.from_dict(w) for w in d["warnings"]],
            error=None if d["error"] is None else ErrorInfo.from_dict(d["error"]),
            images=[ImageRef.from_dict(i) for i in d["images"]],
            view_state=ViewState.from_dict(d["view_state"]),
            ledger=Ledger.from_dict(d["ledger"]),
            budget=Budget.from_dict(d["budget"]),
            scene_card=d.get("scene_card"),
            human_input=d.get("human_input"),
            batch=d.get("batch"),
        )

    @classmethod
    def from_json(cls, text: str | dict[str, Any]) -> "Observation":
        """Parse and validate one observation JSON text (or dict)."""
        obj = loads_strict(text) if isinstance(text, str) else text
        return cls.from_dict(obj)
