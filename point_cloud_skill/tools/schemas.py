"""JSON Schema fragments shared by the tool specs.

Handle-typed args use :data:`point_cloud_skill.contracts.HANDLE_ARG_SCHEMA` unchanged, so the runtime
validator maps a malformed handle to ``UNKNOWN_HANDLE``. Which handle *kinds* a tool accepts is checked by the tool
(with a message naming the accepted kinds) and documented through the registry's prompt notes.
"""

from __future__ import annotations

from typing import Any

from point_cloud_skill.contracts import HANDLE_ARG_SCHEMA

H: dict[str, Any] = HANDLE_ARG_SCHEMA
#: ``[x, y, z]`` in metres.
VEC3: dict[str, Any] = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
#: ``{"min": vec, "max": vec}`` (world, metres).
BOX: dict[str, Any] = {"type": "object", "properties": {"min": VEC3, "max": VEC3}, "required": ["min", "max"],
                       "additionalProperties": False}
#: ``[x, y]`` zero-based pixel (the upper bound is the image size, checked by the tool).
PIXEL: dict[str, Any] = {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 2, "maxItems": 2}
#: ``[x0, y0, x1, y1]`` image-space box, zero-based pixels, inclusive (``x0 < x1``, ``y0 < y1`` and the upper bounds are
#: checked by the tool against the render size).
PIXEL_BOX: dict[str, Any] = {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 4,
                             "maxItems": 4}
#: ``[[x, y], ...]``: 3-16 pixel vertices of an image-space polygon (even-odd fill).
PIXEL_POLYGON: dict[str, Any] = {"type": "array", "items": PIXEL, "minItems": 3, "maxItems": 16}
#: ``"world"`` | ``"ego"`` (the run's observer pose) | ``"camera:r:n"`` |
#: ``{"ego": {"position": vec, "yaw_deg": θ}}``.
FRAME: dict[str, Any] = {"oneOf": [
    {"type": "string", "pattern": r"^(world|ego|camera:r:[1-9][0-9]*)$"},
    {"type": "object", "properties": {"ego": {"type": "object", "properties": {
        "position": VEC3, "yaw_deg": {"type": "number", "minimum": -360, "maximum": 360}},
        "required": ["position", "yaw_deg"], "additionalProperties": False}},
     "required": ["ego"], "additionalProperties": False}]}
#: ``a``/``b`` of ``measure.distance`` and ``relation.query``: a handle, ``"ego"`` (the
#: observer's eye in a run with a pose) or a world point ``[x, y, z]`` (metres).
OPERAND: dict[str, Any] = {"oneOf": [H, {"const": "ego"}, VEC3]}
#: At most this many ``markers`` per view render.
MAX_MARKERS = 8
#: ``markers`` of the view tools: world points ``[[x, y, z], ...]`` drawn as numbered crosshairs ``m1``.. .
MARKERS: dict[str, Any] = {"type": "array", "items": VEC3, "minItems": 1, "maxItems": MAX_MARKERS}
HANDLES6: dict[str, Any] = {"type": "array", "items": H, "minItems": 1, "maxItems": 6}
MARKS6: dict[str, Any] = {"type": "array", "items": {"type": "integer", "minimum": 1}, "minItems": 1, "maxItems": 6,
                          "uniqueItems": True}
PRESET: dict[str, Any] = {"enum": ["top", "front", "back", "left", "right", "oblique"]}
#: Image variants of the view tools.
VIEW_VARIANTS: dict[str, Any] = {"type": "array", "items": {"enum": ["clean", "marked"]}, "minItems": 1,
                                 "maxItems": 2, "uniqueItems": True}
#: Image variants of ``edit.transform``.
EDIT_VARIANTS: dict[str, Any] = {"type": "array", "items": {"enum": ["before", "after"]}, "minItems": 1,
                                 "maxItems": 2, "uniqueItems": True}


def num(lo: float | None = None, hi: float | None = None) -> dict[str, Any]:
    """A number schema with inclusive bounds."""
    d: dict[str, Any] = {"type": "number"}
    if lo is not None:
        d["minimum"] = lo
    if hi is not None:
        d["maximum"] = hi
    return d


def obj(props: dict[str, Any], required: tuple[str, ...] = (), **extra: Any) -> dict[str, Any]:
    """A closed object schema (unknown args are rejected)."""
    return {"type": "object", "properties": props, "required": list(required), "additionalProperties": False,
            **extra}


#: ``render_id + marks`` or ``handles`` (exactly one form).
BY_RENDER_OR_HANDLES: list[dict[str, Any]] = [
    {"required": ["render_id", "marks"], "not": {"required": ["handles"]}},
    {"required": ["handles"], "not": {"anyOf": [{"required": ["render_id"]}, {"required": ["marks"]}]}},
]
