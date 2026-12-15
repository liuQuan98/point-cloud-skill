"""Test-only ToolSpecs for all 25 tools of the protocol tool table, so the golden fixtures can be validated end to end.

Not the real tool schemas; just faithful enough to the tool table for the args stage: names,
required args, ranges and handle-typed args (``HANDLE_ARG_SCHEMA``). Tracks: T0 tools are enabled in T0-T2, T1
tools in T1-T2, edit tools in every track behind the edit flag (``effects="destructive"``).
"""

from __future__ import annotations

from point_cloud_skill.contracts import HANDLE_ARG_SCHEMA as H
from point_cloud_skill.contracts import ToolSpec

VEC3 = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
BOX = {"type": "object", "properties": {"min": VEC3, "max": VEC3}, "required": ["min", "max"],
       "additionalProperties": False}
VARIANTS = {"type": "array", "items": {"enum": ["clean", "marked", "before", "after"]}, "minItems": 1, "maxItems": 2,
            "uniqueItems": True}
HANDLES6 = {"type": "array", "items": H, "minItems": 1, "maxItems": 6}
MARKS6 = {"type": "array", "items": {"type": "integer", "minimum": 1}, "minItems": 1, "maxItems": 6}
FRAME = {"oneOf": [
    {"type": "string", "pattern": r"^(world|ego|camera:r:[1-9][0-9]*)$"},
    {"type": "object", "properties": {"ego": {"type": "object", "properties": {"position": VEC3,
                                                                                  "yaw_deg": {"type": "number"}},
                                              "required": ["position", "yaw_deg"], "additionalProperties": False}},
     "required": ["ego"], "additionalProperties": False}]}
T0 = frozenset({"T0", "T1", "T2"})
T1 = frozenset({"T1", "T2"})


def _obj(props: dict, required: tuple = (), **extra) -> dict:
    return {"type": "object", "properties": props, "required": list(required), "additionalProperties": False,
            **extra}


def _spec(name: str, schema: dict, effects: str = "read", tracks=T0, renders: str = "never") -> ToolSpec:
    return ToolSpec(name=name, summary=name, semantics="", args_schema=schema, effects=effects, renders=renders,
                    cost="cheap", tracks=tracks, errors=("INVALID_ARGS", "UNKNOWN_HANDLE"))


_BY_RENDER_OR_HANDLES = [{"required": ["render_id", "marks"], "not": {"required": ["handles"]}},
                         {"required": ["handles"], "not": {"anyOf": [{"required": ["render_id"]},
                                                                     {"required": ["marks"]}]}}]

GM = {"type": "boolean"}  # given_mark
MK = {"type": "array", "items": VEC3, "minItems": 1, "maxItems": 8}  # markers
OP = {"oneOf": [H, {"const": "ego"}, VEC3]}  # measure/relation operands
RIDS = {"type": "array", "minItems": 1, "items": {"type": "string", "pattern": r"^r:[1-9][0-9]*$"}}  # storage.*
STUB_SPECS: dict[str, ToolSpec] = {s.name: s for s in [
    _spec("view.preset", _obj({"preset": {"enum": ["top", "front", "back", "left", "right", "oblique"]},
                               "projection": {"enum": ["ortho", "perspective"]}, "focus": {"oneOf": [H, VEC3]},
                               "radius_m": {"type": "number", "minimum": 0.2, "maximum": 50}, "variants": VARIANTS,
                               "markers": MK, "given_mark": GM}, ("preset",)), "view", renders="always"),
    _spec("view.set", _obj({"eye": VEC3, "target": VEC3, "up": VEC3,
                            "fov_v_deg": {"type": "number", "minimum": 20, "maximum": 90},
                            "ortho_height_m": {"type": "number", "minimum": 0.2, "maximum": 50},
                            "variants": VARIANTS, "markers": MK, "given_mark": GM}, ("eye", "target"),
                           oneOf=[{"required": ["fov_v_deg"]}, {"required": ["ortho_height_m"]}]),
          "view", renders="always"),
    _spec("view.orbit", _obj({"d_yaw_deg": {"type": "number", "minimum": -180, "maximum": 180},
                              "d_pitch_deg": {"type": "number", "minimum": -80, "maximum": 80},
                              "zoom": {"type": "number", "minimum": 0.25, "maximum": 4}, "variants": VARIANTS,
                              "markers": MK, "given_mark": GM}),
          "view", renders="always"),
    _spec("view.ego", _obj({"d_yaw_deg": {"type": "number", "minimum": -180, "maximum": 180},
                            "d_pitch_deg": {"type": "number", "minimum": -60, "maximum": 60},
                            "fov_v_deg": {"type": "number", "minimum": 30, "maximum": 100}, "variants": VARIANTS,
                            "markers": MK, "given_mark": GM}),
          "view", renders="always"),
    _spec("view.crop", _obj({"box": BOX, "clear": {"const": True}, "cutaway": {"enum": ["auto", "none"]}},
                            oneOf=[{"required": ["box"]}, {"required": ["clear"]}]), "view", renders="default"),
    _spec("select.pick", _obj({"render_id": H, "pixel": {"type": "array", "items": {"type": "integer", "minimum": 0},
                                                         "minItems": 2, "maxItems": 2},
                               "radius_px": {"type": "integer", "minimum": 0, "maximum": 16}},
                              ("render_id", "pixel")), "selection"),
    _spec("select.save", _obj({"source": H, "name": {"type": "string", "minLength": 1},
                               "label": {"type": "string"}, "confidence": {"type": "number", "minimum": 0,
                                                                           "maximum": 1}}, ("source", "name")),
          "selection"),
    _spec("select.show", _obj({"handles": HANDLES6, "preset": {"enum": ["top", "front", "back", "left", "right",
                                                                        "oblique"]}}, ("handles",)),
          "view", renders="always"),
    _spec("candidate.propose", _obj({"scale": {"enum": ["planes", "fine", "coarse"]}, "region": {"oneOf": [BOX, H]}},
                                    ("scale",)), "view", T1, renders="always"),
    _spec("candidate.inspect", _obj({"render_id": H, "marks": MARKS6, "handles": HANDLES6,
                                     "mode": {"enum": ["context", "isolated"]}}, oneOf=_BY_RENDER_OR_HANDLES),
          "view", T1, renders="always"),
    _spec("candidate.children", _obj({"handle": H}, ("handle",)), "read", T1),
    _spec("select.from_candidates", _obj({"render_id": H, "marks": MARKS6, "handles": HANDLES6},
                                         oneOf=_BY_RENDER_OR_HANDLES), "selection", T1),
    _spec("select.grow", _obj({"seeds": HANDLES6, "negative": HANDLES6,
                               "max_radius_m": {"type": "number", "minimum": 0.05, "maximum": 5}}, ("seeds",)),
          "selection", T1),
    _spec("select.combine", _obj({"op": {"enum": ["union", "intersect", "subtract"]}, "a": H, "b": H},
                                 ("op", "a", "b")), "selection", T1),
    _spec("select.region", _obj({"render_id": H,
                                 "box": {"type": "array", "items": {"type": "integer", "minimum": 0},
                                         "minItems": 4, "maxItems": 4},
                                 "polygon": {"type": "array", "minItems": 3, "maxItems": 16,
                                             "items": {"type": "array", "items": {"type": "integer", "minimum": 0},
                                                       "minItems": 2, "maxItems": 2}},
                                 "snap": {"enum": ["none", "candidates"]}}, ("render_id",),
                                oneOf=[{"required": ["box"]}, {"required": ["polygon"]}]), "selection", T1),
    _spec("measure.distance", _obj({"a": OP, "b": OP, "definition": {"enum": ["centroid", "nearest", "box_gap"]}},
                                   ("a", "b", "definition")), "read", T1),
    _spec("measure.box", _obj({"handle": H}, ("handle",)), "read", T1),
    _spec("measure.height", _obj({"handle": H, "reference": {"enum": ["floor_fit", "z0"]}}, ("handle",)), "read", T1),
    _spec("relation.query", _obj({"a": OP, "b": OP, "predicate": {"enum": ["left_of", "right_of", "in_front_of",
                                                                         "behind", "above", "below", "near",
                                                                         "along"]},
                                  "frame": FRAME, "definition": {"enum": ["centroid", "box"]},
                                  "threshold_m": {"type": "number", "minimum": 0},
                                  "axis": {"enum": ["+x", "-x", "+y", "-y"]}}, ("a", "b", "predicate", "frame")),
          "read", T1),
    _spec("edit.transform", _obj({"handle": H, "translate": VEC3, "rotate_z_deg": {"type": "number"}, "frame": FRAME,
                                  "pivot": VEC3, "variants": VARIANTS}, ("handle",)), "destructive",
          renders="default"),
    _spec("edit.delete", _obj({"handle": H}, ("handle",)), "destructive"),
    _spec("edit.undo", _obj({}), "destructive"),
    _spec("storage.delete", _obj({"renders": {"oneOf": [RIDS, {"const": "all"}]}, "scene_copy": {"type": "boolean"},
                                  "force": {"type": "boolean"}}), "storage"),
    _spec("storage.regenerate", _obj({"renders": RIDS}, ("renders",)), "storage"),
    _spec("answer.final", _obj({"answer": {"type": "string"},
                                "grounding": {"type": "array", "items": _obj({"handle": H, "role": {
                                    "enum": ["target", "reference", "other"]}}, ("handle", "role"))},
                                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                "limitations": {"type": "string"}, "abstain": {"type": "boolean"},
                                "cleanup": {"type": "boolean"}},
                               ("answer", "grounding", "confidence", "limitations")), "final"),
]}
