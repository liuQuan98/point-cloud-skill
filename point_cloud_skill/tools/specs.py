"""The v1 tool specs.

``TOOL_SPECS`` holds every tool of every track; the engine gates by track and edit flag.
``PROMPT_META`` carries what the prompt reference needs beyond the schema: the display form of handle-typed args
(which kinds a tool accepts), short arg notes (defaults), args hidden from the tool table (explained elsewhere), and
tools left out of the prompt entirely. Everything else in the prompt is generated from the specs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from point_cloud_skill.contracts import ToolSpec
from point_cloud_skill.tools.schemas import (
    BOX,
    BY_RENDER_OR_HANDLES,
    EDIT_VARIANTS,
    FRAME,
    HANDLES6,
    MARKERS,
    MARKS6,
    OPERAND,
    PIXEL,
    PIXEL_BOX,
    PIXEL_POLYGON,
    PRESET,
    VEC3,
    VIEW_VARIANTS,
    H,
    num,
    obj,
)

T0 = frozenset({"T0", "T1", "T2"})
T1 = frozenset({"T1", "T2"})
ALL = frozenset({"T0", "T1", "T2"})

_STALE = ("STALE_PROPOSAL", "STALE_STATE")
_HANDLE_ERRS = ("UNKNOWN_HANDLE",) + _STALE
_APPROVAL = ("APPROVAL_REQUIRED", "APPROVAL_DENIED", "STALE_STATE", "CANCELLED")

#: One or more render IDs ``r:n`` (no handle format: storage tools accept stale renders too).
RENDER_IDS = {"type": "array", "minItems": 1, "items": {"type": "string", "pattern": r"^r:[1-9][0-9]*$"}}

_NEAR_ALONG = [
    {"if": {"properties": {"predicate": {"const": "near"}}, "required": ["predicate"]},
     "then": {"required": ["threshold_m"]}},
    {"if": {"properties": {"predicate": {"const": "along"}}, "required": ["predicate"]},
     "then": {"required": ["axis"], "properties": {"frame": {"const": "world"}}},
     "else": {"not": {"required": ["axis"]}}},
    {"if": {"properties": {"predicate": {"enum": ["left_of", "right_of", "in_front_of", "behind"]}},
            "required": ["predicate"]},
     "then": {"properties": {"frame": {"not": {"const": "world"}}}}},
]


def _spec(name: str, summary: str, schema: dict, effects: str, tracks: frozenset[str], errors: tuple[str, ...],
          renders: str = "never", cost: str = "cheap", semantics: str = "") -> ToolSpec:
    return ToolSpec(name=name, summary=summary, semantics=semantics, args_schema=schema, effects=effects,
                    renders=renders, cost=cost, tracks=tracks, errors=tuple(dict.fromkeys(errors)))


#: ``given_mark: false`` on a view tool: an unmarked render (a task's given object is outlined in cyan on every view
#: render). Accepted in every run; a hidden arg in the tool table, explained in the ``o:0`` ``given`` note of runs that
#: have a given object (no system-prompt tokens).
GIVEN_MARK = {"type": "boolean"}

SPECS: list[ToolSpec] = [
    # ------------------------------------------------------------------------------------------------ view.*
    _spec("view.preset",
          "Tightly framed view of the scene or the focus. top+ortho: plan view, +X right, +Y up, scale bar. front "
          "looks along +Y, left along +X.",
          obj({"preset": PRESET, "projection": {"enum": ["ortho", "perspective"]},
               "focus": {"oneOf": [H, VEC3]}, "radius_m": num(0.2, 50), "variants": VIEW_VARIANTS,
               "markers": MARKERS, "given_mark": GIVEN_MARK}, ("preset",)),
          "view", T0, ("INVALID_ARGS", "PRECONDITION_FAILED", "BUDGET_EXHAUSTED") + _HANDLE_ERRS, "always"),
    _spec("view.set", "Absolute agent camera.",
          obj({"eye": VEC3, "target": VEC3, "up": VEC3, "fov_v_deg": num(20, 90), "ortho_height_m": num(0.2, 50),
               "variants": VIEW_VARIANTS, "markers": MARKERS, "given_mark": GIVEN_MARK}, ("eye", "target"),
              oneOf=[{"required": ["fov_v_deg"], "not": {"required": ["ortho_height_m"]}},
                     {"required": ["ortho_height_m"], "not": {"required": ["fov_v_deg"]}}]),
          "view", T0, ("INVALID_ARGS", "BUDGET_EXHAUSTED"), "always"),
    _spec("view.orbit",
          "Orbits the agent camera about its target.",
          obj({"d_yaw_deg": num(-180, 180), "d_pitch_deg": num(-80, 80), "zoom": num(0.25, 4),
               "variants": VIEW_VARIANTS, "markers": MARKERS, "given_mark": GIVEN_MARK}),
          "view", T0, ("INVALID_ARGS", "BUDGET_EXHAUSTED"), "always"),
    # view.ego needs the run's ego_pose; listed only under the prompt option ego_pose
    _spec("view.ego",
          "Observer's view from the task pose, eye 1.6 m above the floor.",
          obj({"d_yaw_deg": num(-180, 180), "d_pitch_deg": num(-60, 60), "fov_v_deg": num(30, 100),
               "variants": VIEW_VARIANTS, "markers": MARKERS, "given_mark": GIVEN_MARK}),
          "view", T0, ("INVALID_ARGS", "PRECONDITION_FAILED", "BUDGET_EXHAUSTED"), "always"),
    _spec("view.crop",
          "Render-only: points outside are hidden and unpickable until cleared.",
          obj({"box": BOX, "clear": {"const": True}, "cutaway": {"enum": ["auto", "none"]}},
              oneOf=[{"required": ["box"], "not": {"required": ["clear"]}},
                     {"required": ["clear"], "not": {"required": ["box"]}}]),
          "view", T0, ("INVALID_ARGS", "BUDGET_EXHAUSTED"), "always"),
    # ------------------------------------------------------------------------------------------------ select.*
    _spec("select.pick",
          "One visible point -> prev:n with its world xyz: the hit nearest the pixel centre within the radius. No "
          "hit -> empty.",
          obj({"render_id": H, "pixel": PIXEL, "radius_px": {"type": "integer", "minimum": 0, "maximum": 16}},
              ("render_id", "pixel")),
          "selection", T0, ("INVALID_ARGS", "UNKNOWN_HANDLE", "STALE_RENDER")),
    _spec("select.save", "Persists as sel:n (obj:n with label).",
          obj({"source": H, "name": {"type": "string", "minLength": 1, "maxLength": 80},
               "label": {"type": "string", "minLength": 1, "maxLength": 80}, "confidence": num(0, 1)},
              ("source", "name")),
          "selection", T0, ("INVALID_ARGS",) + _HANDLE_ERRS),
    _spec("select.show",
          "One render with these memberships in distinct tints, the rest dimmed. Keeps the agent camera; "
          "preset frames the union.",
          obj({"handles": HANDLES6, "preset": PRESET}, ("handles",)),
          "view", T0, ("INVALID_ARGS", "PRECONDITION_FAILED", "BUDGET_EXHAUSTED") + _HANDLE_ERRS, "always"),
    # ------------------------------------------------------------------------------------------------ candidate.*
    _spec("candidate.propose",
          "New immutable set ps:n (in region if given), active for marks; renders the agent view.",
          obj({"scale": {"enum": ["planes", "fine", "coarse", "components", "mask3d"]}, "region": {"oneOf": [BOX, H]}},
              ("scale",)),
          "view", T1, ("INVALID_ARGS", "PRECONDITION_FAILED", "BUDGET_EXHAUSTED", "CANCELLED") + _HANDLE_ERRS,
          "always", "heavy",
          semantics="fine: small patches; coarse: merges with children; components: connected non-planar "
                    "clusters. Marks: <=12 candidates (>=50 points, >=30 visible px), most visible first."),
    _spec("candidate.inspect",
          "Stats (n, size, z-range, planarity, visible fraction) + 1 highlighted close-up framing the union.",
          obj({"render_id": H, "marks": MARKS6, "handles": HANDLES6, "mode": {"enum": ["context", "isolated"]}},
              oneOf=BY_RENDER_OR_HANDLES),
          "read", T1, ("INVALID_ARGS", "STALE_RENDER", "PRECONDITION_FAILED", "BUDGET_EXHAUSTED") + _HANDLE_ERRS,
          "always", "medium"),
    _spec("candidate.children", "Finer candidates (a wall's flush parts: boards, panels); no render.",
          obj({"handle": H}, ("handle",)),
          "read", T1, ("INVALID_ARGS", "UNKNOWN_HANDLE", "STALE_PROPOSAL")),
    _spec("select.from_candidates", "Union -> prev:n.",
          obj({"render_id": H, "marks": MARKS6, "handles": HANDLES6}, oneOf=BY_RENDER_OR_HANDLES),
          "selection", T1, ("INVALID_ARGS", "UNKNOWN_HANDLE", "STALE_RENDER", "STALE_PROPOSAL")),
    _spec("select.grow",
          "Grows seeds against negatives over geometry and colour -> prev:n; may include occluded points (reported).",
          obj({"seeds": HANDLES6, "negative": HANDLES6, "max_radius_m": num(0.05, 5)}, ("seeds",)),
          "selection", T1, ("INVALID_ARGS", "PRECONDITION_FAILED") + _HANDLE_ERRS, cost="medium"),
    _spec("select.combine", "-> prev:n (a op b) or status empty.",
          obj({"op": {"enum": ["union", "intersect", "subtract"]}, "a": H, "b": H}, ("op", "a", "b")),
          "selection", T1, _HANDLE_ERRS),
    _spec("select.region",
          "Visible points in the shape -> prev:n. snap candidates: whole fine candidates >=60% inside (may add "
          "occluded points).",
          obj({"render_id": H, "box": PIXEL_BOX, "polygon": PIXEL_POLYGON, "snap": {"enum": ["none", "candidates"]}},
              ("render_id",), oneOf=[{"required": ["box"], "not": {"required": ["polygon"]}},
                                     {"required": ["polygon"], "not": {"required": ["box"]}}]),
          "selection", T1, ("INVALID_ARGS", "UNKNOWN_HANDLE", "STALE_RENDER", "CANCELLED"), cost="medium"),
    # ------------------------------------------------------------------------------------------------ measure.*
    # a and b are operands (handle, "ego" or a world point; a point is one point for every definition)
    _spec("measure.distance", "Metres between active points (centroids, nearest pair or AABB gap).",
          obj({"a": OPERAND, "b": OPERAND, "definition": {"enum": ["centroid", "nearest", "box_gap"]}},
              ("a", "b", "definition")),
          "read", T1, ("PRECONDITION_FAILED", "NO_POSE") + _HANDLE_ERRS),
    _spec("measure.box", "World AABB, size, centroid, n_active/n_total.",
          obj({"handle": H}, ("handle",)),
          "read", T1, ("PRECONDITION_FAILED",) + _HANDLE_ERRS),
    _spec("measure.height",
          "Height range above floor_fit (lowest large horizontal plane) or world z.",
          obj({"handle": H, "reference": {"enum": ["floor_fit", "z0"]}}, ("handle",)),
          "read", T1, ("PRECONDITION_FAILED",) + _HANDLE_ERRS, cost="medium"),
    _spec("relation.query",
          "holds and a signed margin_m along the predicate axis (>0 iff holds).",
          obj({"a": OPERAND, "b": OPERAND,
               "predicate": {"enum": ["left_of", "right_of", "in_front_of", "behind", "above", "below", "near",
                                      "along"]},
               "frame": FRAME, "definition": {"enum": ["centroid", "box"]}, "threshold_m": num(0, 50),
               "axis": {"enum": ["+x", "-x", "+y", "-y"]}}, ("a", "b", "predicate", "frame"), allOf=_NEAR_ALONG),
          "read", T1, ("INVALID_ARGS", "STALE_RENDER", "PRECONDITION_FAILED", "NO_POSE") + _HANDLE_ERRS,
          semantics="box: point extents along the axis (gap for near). along: a further along axis than b."),
    # ------------------------------------------------------------------------------------------------ edit.*
    _spec("edit.transform",
          "Rotates about the pivot, then translates (in frame). Needs approval. 1 after image + "
          "affected_selections.",
          obj({"handle": H, "translate": VEC3, "rotate_z_deg": num(-360, 360), "frame": FRAME, "pivot": VEC3,
               "variants": EDIT_VARIANTS}, ("handle",), anyOf=[{"required": ["translate"]},
                                                              {"required": ["rotate_z_deg"]}]),
          "destructive", ALL,
          ("INVALID_ARGS", "UNKNOWN_HANDLE", "STALE_RENDER", "PRECONDITION_FAILED", "BUDGET_EXHAUSTED") + _APPROVAL,
          "default", "medium"),
    _spec("edit.delete", "Deactivates the points (undoable). Needs approval.",
          obj({"handle": H}, ("handle",)),
          "destructive", ALL, ("UNKNOWN_HANDLE", "PRECONDITION_FAILED") + _APPROVAL),
    _spec("edit.undo", "Reverts the last geometry edit.",
          obj({}),
          "destructive", ALL, ("PRECONDITION_FAILED", "STALE_STATE", "CANCELLED")),
    # ------------------------------------------------------------------------------------------------ storage.*
    # render IDs here are plain strings (not handle-typed): a render made before an edit is stale for picking but
    # its file can still be deleted or regenerated, so the resolver's freshness check does not apply
    _spec("storage.delete",
          "Deletes render PNG files and/or the session's copy of the scan to save space; handles stay usable.",
          obj({"renders": {"oneOf": [RENDER_IDS, {"const": "all"}]}, "scene_copy": {"type": "boolean"},
               "force": {"type": "boolean"}},
              anyOf=[{"required": ["renders"]},
                     {"required": ["scene_copy"], "properties": {"scene_copy": {"const": True}}}]),
          "storage", ALL, ("INVALID_ARGS", "UNKNOWN_HANDLE", "PRECONDITION_FAILED"),
          semantics="Only files pcs wrote and recorded. The scan copy is compared with its source first; a missing "
                    "or different source refuses the delete unless force is true."),
    _spec("storage.regenerate", "Renders deleted render files again from their records; reports each path.",
          obj({"renders": RENDER_IDS}, ("renders",)),
          "storage", ALL, ("INVALID_ARGS", "UNKNOWN_HANDLE", "PRECONDITION_FAILED"),
          semantics="identical: whether the new PNG's sha256 equals the recorded one."),
    # ------------------------------------------------------------------------------------------------ answer
    _spec("answer.final",
          "Saves prev/candidate handles as sel:n. Empty grounding: limitations say why. Closes the session.",
          obj({"answer": {"type": "string", "minLength": 1, "maxLength": 2000},
               "grounding": {"type": "array", "maxItems": 12, "items": obj(
                   {"handle": H, "role": {"enum": ["target", "reference", "other"]}}, ("handle", "role"))},
               "confidence": num(0, 1), "limitations": {"type": "string", "maxLength": 1000},
               "abstain": {"type": "boolean"}, "cleanup": {"type": "boolean"}},
              ("answer", "grounding", "confidence", "limitations")),
          "final", ALL, ("INVALID_ARGS", "UNKNOWN_HANDLE", "PRECONDITION_FAILED"),
          semantics="cleanup true: after recording, the session's renders and its scan copy are deleted (logs "
                    "kept)."),
]

TOOL_SPECS: dict[str, ToolSpec] = {s.name: s for s in SPECS}


@dataclass(frozen=True)
class PromptMeta:
    """Prompt-only presentation of one tool.

    - ``listed``: False leaves the tool out of the prompt (its backend is not available yet).
    - ``hidden_args``: args accepted by the schema but left out of the tool table (``given_mark``: explained by the
      ``o:0`` given note only in runs with a given object, so the system prompt spends no tokens on it).
    - ``arg_types``: display type of an arg, replacing the generated one (e.g. the accepted handle kinds).
    - ``arg_notes``: a short note after an arg (defaults).
    - ``track``: the protocol table's track column.
    - ``opt_arg_types``: per prompt option flag (e.g. ``mask3d``), ``arg_types`` overrides applied when the run
      has that option (e.g. the mask3d scale is offered only in a Mask3D condition).
    - ``requires_option``: the tool is listed only when the run has this prompt option flag (e.g. ``view.ego``
      needs ``ego_pose``); the schema accepts it in every run (the tool then answers ``PRECONDITION_FAILED``).
    """

    track: str
    listed: bool = True
    hidden_args: tuple[str, ...] = ()
    arg_types: dict[str, str] = field(default_factory=dict)
    arg_notes: dict[str, str] = field(default_factory=dict)
    opt_arg_types: dict[str, dict[str, str]] = field(default_factory=dict)
    requires_option: str | None = None


_SELOBJ = '"sel:n"|"obj:n"'
_SCALES = '"planes"|"fine"|"coarse"|"components"'
_VIEW_TYPES = {"variants": "", "markers": ""}
#: Display type of measure.distance / relation.query ``a``/``b`` (defined once in prompt section C).
_OPERANDS = {"a": "operand", "b": "operand"}
PROMPT_META: dict[str, PromptMeta] = {
    # markers: listed bare in each view row; the table header states its form once
    "view.preset": PromptMeta("T0", arg_types=_VIEW_TYPES, hidden_args=("given_mark",),
                              arg_notes={"projection": "default ortho if top"}),
    "view.set": PromptMeta("T0", arg_types=_VIEW_TYPES, arg_notes={"up": "default [0,0,1]"},
                           hidden_args=("given_mark",)),
    "view.orbit": PromptMeta("T0", arg_types=_VIEW_TYPES, arg_notes={"zoom": ">1 moves closer"},
                             hidden_args=("given_mark",)),
    "view.ego": PromptMeta("T0", arg_types=_VIEW_TYPES, arg_notes={"d_yaw_deg": "+ left", "d_pitch_deg": "+ up"},
                           requires_option="ego_pose", hidden_args=("given_mark",)),
    "view.crop": PromptMeta("T0"),
    "select.pick": PromptMeta("T0", arg_notes={"radius_px": "default 0"}),
    "select.save": PromptMeta("T0", arg_types={"source": '"prev:n"|"ps:n/c:k"'}),
    "select.show": PromptMeta("T0", arg_types={"preset": "as view.preset"}),
    # mask3d is in the schema for every run but shown only under the prompt option
    "candidate.propose": PromptMeta("T1", arg_types={"scale": _SCALES, "region": "box|handle"},
                                    opt_arg_types={"mask3d": {"scale": _SCALES + '|"mask3d"'}}),
    "candidate.inspect": PromptMeta("T1", arg_notes={"mode": "default context"}),
    "candidate.children": PromptMeta("T1", arg_types={"handle": '"ps:n/c:k"'}),
    "select.from_candidates": PromptMeta("T1", arg_types={"handles": '["ps:n/c:k"] (1-6)'}),
    "select.grow": PromptMeta("T1", arg_types={"seeds": "[handle]", "negative": "[handle]"},
                              arg_notes={"max_radius_m": "default 1"}),
    "select.combine": PromptMeta("T1"),
    "select.region": PromptMeta("T1", arg_types={"box": "[x0,y0,x1,y1]"}, arg_notes={"snap": "default none"}),
    "measure.distance": PromptMeta("T1", arg_types=_OPERANDS),
    "measure.box": PromptMeta("T1", arg_types={"handle": ""}),
    "measure.height": PromptMeta("T1", arg_types={"handle": ""}, arg_notes={"reference": "default floor_fit"}),
    "relation.query": PromptMeta("T1", arg_types=_OPERANDS,
                                 arg_notes={"definition": "default centroid", "axis": "along only"}),
    "edit.transform": PromptMeta("edit", arg_types={"handle": _SELOBJ, "variants": '["before","after"]'},
                                 arg_notes={"frame": "default world", "pivot": "default membership centroid",
                                            "rotate_z_deg": "CCW from above"}),
    "edit.delete": PromptMeta("edit", arg_types={"handle": _SELOBJ}),
    "edit.undo": PromptMeta("edit"),
    "storage.delete": PromptMeta("all", arg_types={"renders": '["r:n"] (1+)|"all"'},
                                 arg_notes={"scene_copy": "default false", "force": "default false"}),
    "storage.regenerate": PromptMeta("all", arg_types={"renders": '["r:n"] (1+)'}),
    "answer.final": PromptMeta("all", arg_types={
        "grounding": '[{"handle":handle,"role":"target"|"reference"|"other"}] (0..12)'},
                               arg_notes={"cleanup": "default false"}),
}

assert set(PROMPT_META) == set(TOOL_SPECS), "every tool needs prompt metadata"
