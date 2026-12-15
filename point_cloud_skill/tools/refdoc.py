"""The skill's per-family tool references (``references/<family>.md``), generated from the tool specs.

Each tool section lists its arguments straight from the tool's ``args_schema`` (names, which are required, types,
enums, ranges, combination rules), so the references and the validator cannot diverge. The prose (what the tool
does, what each argument means, what the result holds, a usage hint and one example action) is kept here in
:data:`DOCS`; the staleness test checks that every schema argument is described, that no description names an
argument the schema does not have, and that every example passes the validator.

SKILL.md's tool list (between :data:`LIST_BEGIN` and :data:`LIST_END`) is generated too: each tool's purpose
(:data:`BRIEF`) and its arguments, the latter from the schema alone (:func:`signature`), never from the display types
in :data:`DOCS`.

::

    python -m point_cloud_skill.tools.refdoc            # rewrite the reference files and SKILL.md's tool list
    python -m point_cloud_skill.tools.refdoc --check    # exit 1 when a file is missing or stale
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from point_cloud_skill.contracts import HANDLE_FORMAT
from point_cloud_skill.tools.promptdoc import _frame_text, type_text
from point_cloud_skill.tools.specs import TOOL_SPECS

#: Families in the order the skill lists them, with a one-line purpose.
FAMILIES: dict[str, str] = {
    "view": "move the camera and make renders",
    "candidate": "split the scene into candidate objects and inspect them",
    "select": "build, save and show sets of points",
    "measure": "sizes, heights and distances",
    "relation": "spatial relations between point sets",
    "edit": "change the scene's geometry (undoable)",
    "storage": "delete and regenerate the session's files",
    "answer": "record the answer and close the session",
}

#: The skill folder, relative to the repository root.
SKILL_DIR = Path(".agents/skills/point-cloud-skill")


@dataclass(frozen=True)
class ToolDoc:
    """Prose of one tool's reference section."""

    about: str
    args: dict[str, str]
    result: str
    hint: str
    example: dict[str, Any]
    types: dict[str, str] = field(default_factory=dict)


_VARIANTS = ('`clean` (the plain image) or `marked` (with the active candidate set\'s marks); default: `marked` when '
             'a candidate set is active, else `clean`. Both: two images of the same camera.')
_MARKERS = ('world points `[[x, y, z], ...]` drawn as numbered magenta crosshairs `m1`, `m2`, ...; the result gives '
            'each one\'s `pixel` (null when off-screen) and whether it is `occluded`.')
_GIVEN_MARK = ('false: no cyan outline of the object the question hands you (only in sessions that have one); '
               'default true.')
_VIEW_RESULT = ('`render_id` and the image (see "Reading the output" in SKILL.md); `cutaway` says what the view '
                'hides; `marks` notes when more candidates are visible than marked.')

DOCS: dict[str, ToolDoc] = {
    # ------------------------------------------------------------------------------------------------ view
    "view.preset": ToolDoc(
        about="Frames the whole scene, or a target, tightly from a fixed direction and makes one render. `top` looks "
              "down with +X to the right and +Y up in the image (with a scale bar); `front` looks along +Y, `back` "
              "along -Y, `left` along +X, `right` along -X; `oblique` looks from (-X, -Y), 35 degrees down. The new "
              "camera becomes the current camera (used by `view.orbit` and `candidate.propose`).",
        args={"preset": "the direction.",
              "projection": "default `ortho` for `top`, `perspective` otherwise.",
              "focus": "what to frame: a handle (its points) or a point `[x, y, z]`; default the whole scene.",
              "radius_m": "frame a cube of this half-size around the focus (default 1 m around a point).",
              "variants": _VARIANTS, "markers": _MARKERS, "given_mark": _GIVEN_MARK},
        result=_VIEW_RESULT + " `preset`, `projection`.",
        hint="Start with `top` for a floor plan; use `focus` with a handle or a point to move close before picking "
             "or inspecting.",
        example={"tool": "view.preset", "args": {"preset": "oblique", "focus": "sel:1", "radius_m": 1.5}},
        types={"focus": "handle \\| vector", "variants": '["clean"\\|"marked"] (1..2)', "markers": "[vector] (1..8)"}),
    "view.set": ToolDoc(
        about="Places the camera exactly: it sits at `eye` and looks at `target`. Give exactly one of `fov_v_deg` "
              "(perspective) and `ortho_height_m` (orthographic). The new camera becomes the current camera.",
        args={"eye": "camera position (world, metres).", "target": "the point looked at.",
              "up": "image up direction; default `[0, 0, 1]`.",
              "fov_v_deg": "vertical field of view in degrees (perspective).",
              "ortho_height_m": "height of the view in metres (orthographic).",
              "variants": _VARIANTS, "markers": _MARKERS, "given_mark": _GIVEN_MARK},
        result=_VIEW_RESULT,
        hint="Use it to face an object squarely from a chosen distance, e.g. 2 m in front of a point you picked.",
        example={"tool": "view.set", "args": {"eye": [-0.6, 3.2, 1.3], "target": [1.34, 3.2, 1.3], "fov_v_deg": 70}},
        types={"variants": '["clean"\\|"marked"] (1..2)', "markers": "[vector] (1..8)"}),
    "view.orbit": ToolDoc(
        about="Turns the current camera around its target and/or moves it closer or further. Every argument is "
              "optional; the defaults leave that part unchanged.",
        args={"d_yaw_deg": "move the camera around the target about the vertical axis, in degrees (positive = "
                           "counter-clockwise seen from above).",
              "d_pitch_deg": "positive raises the camera (it looks down more steeply), negative lowers it; degrees.",
              "zoom": "greater than 1 moves closer (2 = half the distance; an orthographic view shows half the "
                      "height), less than 1 moves away.",
              "variants": _VARIANTS, "markers": _MARKERS, "given_mark": _GIVEN_MARK},
        result=_VIEW_RESULT,
        hint="Look at the far side of an object, or zoom in on the current target, without computing a camera.",
        example={"tool": "view.orbit", "args": {"d_yaw_deg": 90, "zoom": 1.5}},
        types={"variants": '["clean"\\|"marked"] (1..2)', "markers": "[vector] (1..8)"}),
    "view.ego": ToolDoc(
        about="Shows what the observer of a benchmark question sees: the eye 1.6 m above the floor at the "
              "question's observer position, looking along its facing direction. Only in sessions started with a "
              "question that has an observer position; otherwise it fails with `PRECONDITION_FAILED`.",
        args={"d_yaw_deg": "look left (positive) or right (negative) of the facing direction, in degrees.",
              "d_pitch_deg": "look up (positive) or down (negative), in degrees.",
              "fov_v_deg": "vertical field of view in degrees; default 70.",
              "variants": _VARIANTS, "markers": _MARKERS, "given_mark": _GIVEN_MARK},
        result=_VIEW_RESULT + " `ego`: the pose, the eye position and the heading actually used.",
        hint="With no offsets, image right is the observer's right. `\"d_yaw_deg\": 90` shows what is on the "
             "observer's left, 180 what is behind. The `ego` frame always uses the pose itself, not these offsets.",
        example={"tool": "view.ego", "args": {"d_yaw_deg": 90}},
        types={"variants": '["clean"\\|"marked"] (1..2)', "markers": "[vector] (1..8)"}),
    "view.crop": ToolDoc(
        about="Hides every point outside a world box in the following renders until cleared; hidden points cannot "
              "be picked either. Nothing is deleted. Makes one render of the current camera.",
        args={"box": "the box to keep (world, metres).", "clear": "`true` removes the crop.",
              "cutaway": "`auto` also hides, per render, the walls and ceiling facing the camera; default `none`."},
        result=_VIEW_RESULT + " `crop`, `drawn_points`, `hidden_points`.",
        hint="Crop to one corner of a cluttered room before proposing candidates or picking there.",
        example={"tool": "view.crop", "args": {"box": {"min": [0.5, 2.0, 0.0], "max": [2.0, 3.8, 2.5]},
                                               "cutaway": "auto"}},
        types={"clear": "true"}),
    # ------------------------------------------------------------------------------------------------ candidate
    "candidate.propose": ToolDoc(
        about="Splits the scene (or only a region) into candidate objects, registers them as a new candidate set "
              "`ps:N`, makes it the active set, and renders the current camera with up to 12 marks (candidates with "
              "at least 50 points and 30 visible pixels, most visible first). The set never changes afterwards.",
        args={"scale": "`planes`: large flat surfaces (walls, floor, table tops); `fine`: small patches; `coarse`: "
                       "patches merged into object-sized pieces; `components`: connected clusters that are not "
                       "planes; `mask3d`: Mask3D instance masks with predicted class names (needs the Mask3D setup, "
                       "see `pcs check`).",
              "region": "only points inside a world box, or inside a handle's points; points outside are in no "
                        "candidate."},
        result="`proposal_set`, `n_candidates`, `n_marked`, `render_id` and the marked image with its `marks` map "
               "(mark number to candidate handle).",
        hint="Looking for a kind of object (\"the black chair\")? Try `mask3d` first if `pcs check` lists it as "
             "available: it is the only scale that names what its candidates are; the others know shape and colour only. "
             "Move the camera close first: in a whole-room view the marks are tiny. If one candidate covers several "
             "objects, propose again with `region` set to that candidate.",
        example={"tool": "candidate.propose", "args": {"scale": "coarse", "region": "ps:1/c:1"}},
        types={"region": "box \\| handle"}),
    "candidate.inspect": ToolDoc(
        about="Reports, for each candidate (or any other handle), its point count, size, centre, height range, "
              "planarity and the fraction visible in the render the marks came from, and makes one close-up that "
              "highlights them in distinct tints from the same direction. The close-up does not move the current "
              "camera. Name the candidates either by `render_id` + `marks`, or by `handles`.",
        args={"render_id": "the render whose marks you mean.", "marks": "mark numbers on that render.",
              "handles": "handles instead of marks (candidates, selections, temporary selections).",
              "mode": "`context` shows the surroundings dimmed (default); `isolated` draws only these points (one "
                      "handle: in its true colours)."},
        result="`stats` per handle (`n`, `size_m`, `centroid`, `z_range`, `planarity`, `visible_fraction`, `tint`), "
               "`render_id` and the highlight image.",
        hint="Always look at the highlight before trusting a candidate: it shows exactly which points it holds.",
        example={"tool": "candidate.inspect", "args": {"render_id": "r:6", "marks": [4, 2, 8]}},
        types={"render_id": '"r:N"', "marks": "[int] (1..6)", "handles": "[handle] (1..6)"}),
    "candidate.children": ToolDoc(
        about="Lists the finer candidates a candidate was built from (a `coarse` candidate's pieces; a wall plane's "
              "flush parts such as boards or panels). Sets without a hierarchy (`fine`, `components`) have none, "
              "which is `empty`. No render.",
        args={"handle": "the candidate to split."},
        result="`n_children` and `children`: their handles (usable like any candidate).",
        hint="Use it when a candidate covers an object together with what it touches; inspect the children.",
        example={"tool": "candidate.children", "args": {"handle": "ps:1/c:12"}},
        types={"handle": '"ps:N/c:K"'}),
    # ------------------------------------------------------------------------------------------------ select
    "select.pick": ToolDoc(
        about="Takes the visible point under a pixel of a render as a one-point temporary selection `prev:N` and "
              "reports its world position. Nothing under the pixel is `empty`.",
        args={"render_id": "the render you clicked on (an overview tile counts: use the tile's `render_id` and "
                           "pixels from the tile's top-left corner).",
              "pixel": "`[x, y]` in that render.",
              "radius_px": "accept the hit nearest the pixel within this radius; default 0 (exact pixel)."},
        result="`preview`, `xyz`, `point_id`, `depth_m`, `pick_status`.",
        hint="A picked point is a good `focus` for `view.preset` and a good seed for `select.grow`.",
        example={"tool": "select.pick", "args": {"render_id": "r:4", "pixel": [120, 150]}},
        types={"render_id": '"r:N"'}),
    "select.region": ToolDoc(
        about="Takes the visible points inside a box or polygon drawn on a render as a temporary selection. "
              "Points hidden behind others in that render are not included (except with `snap`).",
        args={"render_id": "the render you drew on.", "box": "`[x0, y0, x1, y1]` in pixels, corners inclusive.",
              "polygon": "3 to 16 pixel corners.",
              "snap": "`candidates`: instead take every whole fine candidate with at least 60% of its visible pixels "
                      "inside the shape (may add points hidden in this render); default `none`."},
        result="`preview`, `n_active`, `bbox`, `center`; `fallback: true` when `snap` found no candidate.",
        hint="Draw just inside an object's edges; intersect the result with a candidate (`select.combine`) to "
             "drop what lies behind it.",
        example={"tool": "select.region", "args": {"render_id": "r:6", "box": [255, 100, 405, 440]}},
        types={"render_id": '"r:N"', "box": "[x0, y0, x1, y1]", "polygon": "[pixel] (3..16)"}),
    "select.from_candidates": ToolDoc(
        about="Joins candidates into one temporary selection. Name them by `render_id` + `marks`, or by `handles`.",
        args={"render_id": "the render whose marks you mean.", "marks": "mark numbers on that render.",
              "handles": "candidate handles instead of marks."},
        result="`preview`, `candidates`, `n_active`, `bbox`, `center`.",
        hint="Use it when an object came out as several candidates (a fridge's upper and lower doors).",
        example={"tool": "select.from_candidates", "args": {"handles": ["ps:1/c:356", "ps:1/c:267"]}},
        types={"render_id": '"r:N"', "marks": "[int] (1..6)", "handles": '["ps:N/c:K"] (1..6)'}),
    "select.grow": ToolDoc(
        about="Grows a temporary selection from seed point sets over nearby points of similar geometry and "
              "colour, without crossing into the negative point sets. The result may include points hidden in "
              "every render (reported). Nothing grown is `empty`.",
        args={"seeds": "handles to grow from (e.g. a picked point).",
              "negative": "handles the growth must not take (e.g. the table under a vase).",
              "max_radius_m": "stay within this distance of the seeds; default 1 m."},
        result="`preview`, `n_active`, `bbox`, `n_not_visible_in_last_render`.",
        hint="Pick one point on the object, grow from it, then check the result with `select.show`.",
        example={"tool": "select.grow", "args": {"seeds": ["prev:1"], "negative": ["sel:2"], "max_radius_m": 0.8}},
        types={"seeds": "[handle] (1..6)", "negative": "[handle] (1..6)"}),
    "select.combine": ToolDoc(
        about="Union, intersection or difference (`a` minus `b`) of two point sets, as a temporary selection. An "
              "empty result is `empty` and creates nothing.",
        args={"op": "the operation.", "a": "first point set (any handle with points).", "b": "second point set."},
        result="`preview`, `n_active`, `bbox`, `center`.",
        hint="`intersect` a candidate with a drawn region to cut off what does not belong to the object.",
        example={"tool": "select.combine", "args": {"op": "intersect", "a": "prev:2", "b": "prev:3"}}),
    "select.save": ToolDoc(
        about="Saves a temporary selection or a candidate as a selection `sel:N` that lasts the whole session, or "
              "as a labelled selection `obj:N` when you give a `label`.",
        args={"source": "the temporary selection or candidate to save.", "name": "your name for it.",
              "label": "what the object is (e.g. `fridge`); makes it `obj:N`.",
              "confidence": "how sure you are, 0 to 1; default 0.5."},
        result="`saved` (the new handle), `n_active`, `bbox`, `center`.",
        hint="Save anything you will need more than three calls later: temporary selections expire.",
        example={"tool": "select.save", "args": {"source": "prev:4", "name": "fridge", "label": "fridge"}},
        types={"source": '"prev:N" \\| "ps:N/c:K"'}),
    "select.show": ToolDoc(
        about="One render with up to six point sets in distinct tints and everything else dimmed, from the current "
              "camera (or framing them with `preset`). Does not move the current camera.",
        args={"handles": "the point sets to show.",
              "preset": "frame them from this direction instead of the current camera."},
        result="`render_id`, the highlight image, and per handle its `tint`, `n_active`, `n_visible`.",
        hint="Check a selection before you measure it or answer with it.",
        example={"tool": "select.show", "args": {"handles": ["obj:1", "prev:2"]}},
        types={"handles": "[handle] (1..6)", "preset": "as view.preset"}),
    # ------------------------------------------------------------------------------------------------ measure
    "measure.box": ToolDoc(
        about="Axis-aligned bounding box (world), size and centre of a point set.",
        args={"handle": "the point set."},
        result="`box` (`min`, `max`), `size_m` (x, y, z extents), `centroid`, `n_active`.",
        hint="Sizes are along the world axes: a rotated object's box is larger than the object.",
        example={"tool": "measure.box", "args": {"handle": "obj:1"}}),
    "measure.height": ToolDoc(
        about="Height range of a point set above the floor, or above z = 0.",
        args={"handle": "the point set.",
              "reference": "`floor_fit`: the lowest large horizontal plane of the scene (default); `z0`: world "
                           "z = 0."},
        result="`bottom_m`, `top_m`, `height_m` (top minus bottom) and, for `floor_fit`, the fitted `floor`.",
        hint="\"How tall\" usually means `top_m` for an object standing on the floor, `height_m` for the object's "
             "own extent; say which you report.",
        example={"tool": "measure.height", "args": {"handle": "obj:1"}}),
    "measure.distance": ToolDoc(
        about="Distance in metres between two point sets or points.",
        args={"a": "first operand: a handle, `\"ego\"` (the observer's eye) or a point `[x, y, z]`.",
              "b": "second operand.",
              "definition": "`centroid`: between the centres; `nearest`: the closest pair of points (0 when they "
                            "touch); `box_gap`: between the bounding boxes (0 when they overlap)."},
        result="`distance_m` and the points or boxes it was measured between.",
        hint="Use `nearest` or `box_gap` for \"how far apart\", `centroid` for \"where are they relative to each "
             "other\".",
        example={"tool": "measure.distance", "args": {"a": "ps:2/c:1", "b": "ps:2/c:2", "definition": "box_gap"}},
        types={"a": "operand", "b": "operand"}),
    # ------------------------------------------------------------------------------------------------ relation
    "relation.query": ToolDoc(
        about="Whether `a` is `predicate` of `b` in a frame, with a signed margin in metres (positive exactly when "
              "it holds). `left_of`, `right_of`, `in_front_of` and `behind` need a camera or ego frame (world has "
              "no left or front); in a camera frame `in_front_of` means closer to the camera. `above`/`below` use "
              "up. `along` (world frame only) means further along `axis`. `near` needs `threshold_m`.",
        args={"a": "first operand: a handle, `\"ego\"` or a point.", "b": "second operand.",
              "predicate": "the relation.",
              "frame": "`\"world\"`, `\"camera:r:N\"`, `\"ego\"` (the question's observer) or "
                       "`{\"ego\": {\"position\": [x, y, z], \"yaw_deg\": θ}}`.",
              "definition": "`centroid`: compare the centres (default); `box`: compare the extents (the gap "
                            "between them along the axis; for `near`, the gap between boxes).",
              "threshold_m": "the distance that counts as near (required for `near`).",
              "axis": "the world axis for `along` (only there)."},
        result="`holds`, `margin_m`, the resolved `frame` and `axis_world`.",
        hint="Decide the frame first: \"left of me\" is the `ego` frame, \"left in this picture\" is "
             "`camera:r:N`.",
        example={"tool": "relation.query", "args": {"a": "ps:1/c:48", "b": "ego", "predicate": "left_of",
                                                    "frame": "ego"}},
        types={"a": "operand", "b": "operand", "frame": "frame"}),
    # ------------------------------------------------------------------------------------------------ edit
    "edit.transform": ToolDoc(
        about="Rotates a saved selection's points about a pivot, then moves them; increases `scene_rev`. Every "
              "selection sharing those points follows them. Makes an image of the current camera after (and, if "
              "asked, before) the edit. Undo with `edit.undo`.",
        args={"handle": "the saved selection to move.", "translate": "the move, in metres, in `frame`.",
              "rotate_z_deg": "rotation about the vertical axis, counter-clockwise seen from above.",
              "frame": "the frame of `translate`; default `world`.",
              "pivot": "the rotation centre; default the selection's centre.",
              "variants": "`before` and/or `after`; default `after`."},
        result="`moved`, `n_moved`, `scene_rev`, `affected_selections`, the image(s).",
        hint="Renders and candidate sets made before the edit are stale afterwards: render or propose again.",
        example={"tool": "edit.transform", "args": {"handle": "sel:1", "translate": [0.5, 0, 0]}},
        types={"handle": '"sel:N" \\| "obj:N"', "variants": '["before"\\|"after"] (1..2)', "frame": "frame"}),
    "edit.delete": ToolDoc(
        about="Removes a saved selection's points from the scene (they stop being drawn, picked or measured); "
              "increases `scene_rev`. Undo with `edit.undo`.",
        args={"handle": "the saved selection to remove."},
        result="`deleted`, `n_deleted`, `scene_rev`, `affected_selections`. No image.",
        hint="Delete clutter that hides what you need to see; renders made before are stale afterwards.",
        example={"tool": "edit.delete", "args": {"handle": "obj:1"}},
        types={"handle": '"sel:N" \\| "obj:N"'}),
    "edit.undo": ToolDoc(
        about="Reverts the last geometry edit and increases `scene_rev` again. Refuses when the most recent change "
              "was saving a selection (so an undo never drops a selection).",
        args={},
        result="`reverted`, `scene_rev`, `affected_selections`.",
        hint="Renders from before the undo are stale too.",
        example={"tool": "edit.undo", "args": {}}),
    # ------------------------------------------------------------------------------------------------ storage
    "storage.delete": ToolDoc(
        about="Deletes render files and/or the session's copy of the scan, to save space. Only files pcs wrote and "
              "recorded, and only while they are unchanged. The handles stay usable (picks and marks work on a "
              "deleted render). The overview image goes once all four of its tiles are deleted. Before deleting the "
              "scan copy, pcs compares it with the original file: if the original is missing or different, it "
              "refuses (nothing is deleted) unless `force` is true. Once the copy is gone, later calls load the "
              "original after checking that it is unchanged.",
        args={"renders": "render ids, or `\"all\"` (every render of the session, the overview tiles included).",
              "scene_copy": "`true` also deletes the session's copy of the scan; default false.",
              "force": "delete the copy even if the original is missing or different; default false."},
        result="`deleted`, `already_deleted`, `files_deleted`, `freed_bytes`, `overview`, `scene_copy`; "
               "`not_deleted` lists files kept because they changed.",
        hint="Give `renders` or `\"scene_copy\": true` (or both). Renders made before an edit can be deleted too.",
        example={"tool": "storage.delete", "args": {"renders": "all", "scene_copy": True}},
        types={"renders": '["r:N"] (1..) \\| "all"'}),
    "storage.regenerate": ToolDoc(
        about="Renders deleted images again from their records and writes them back to their paths. Regenerating "
              "an overview tile also restores the overview image.",
        args={"renders": "the render ids to regenerate."},
        result="`renders`: per image its `path` and `identical` (whether the new file equals the first one byte "
               "for byte); `overview` when it was restored.",
        hint="Regenerate only to look at an image again: picks and marks work on a deleted render too.",
        example={"tool": "storage.regenerate", "args": {"renders": ["r:6"]}},
        types={"renders": '["r:N"] (1..)'}),
    # ------------------------------------------------------------------------------------------------ answer
    "answer.final": ToolDoc(
        about="Records your answer and the points it refers to, and closes the session (`run_status: FINISHED`; "
              "later `pcs act` calls get exit code 3). A grounded temporary selection or candidate is saved as a "
              "new `sel:N` first (`saved_as`). Must be sent alone, not in a batch.",
        args={"answer": "the answer in words.",
              "grounding": "the point sets the answer refers to, each with a role; may be empty only with "
                           "`limitations` saying why.",
              "confidence": "0 to 1.",
              "limitations": "what is uncertain or missing (may be empty when the grounding is complete).",
              "abstain": "true when the question cannot be answered.",
              "cleanup": "true: after recording, delete the session's renders, overview and scan copy (the copy "
                         "is kept, with the reason, if the original file is missing or changed); default false."},
        result="`grounding` (with `saved_as` where a new selection was made), `confidence`, `cleanup_result` when "
               "cleaning up.",
        hint="Send it in a `pcs act` call of its own, after reading the results it relies on. Ground what you can and "
             "say what is missing in `limitations`.",
        example={"tool": "answer.final", "args": {"answer": "The fridge is about 2.1 m tall.",
                                                  "grounding": [{"handle": "obj:1", "role": "target"}],
                                                  "confidence": 0.75, "limitations": ""}},
        types={"grounding": '[{"handle": handle, "role": "target"\\|"reference"\\|"other"}] (0..12)'}),
}


def family_of(tool: str) -> str:
    return tool.split(".", 1)[0]


def _type(name: str, s: dict[str, Any], doc: ToolDoc) -> str:
    if name in doc.types:
        return doc.types[name]
    return (_frame_text(s) or type_text(s)).replace("|", " \\| ")


def _rules(schema: dict[str, Any]) -> list[str]:
    """Combination rules of a schema (exactly one of / at least one of), in words."""
    out = []
    for key, word in (("oneOf", "Give exactly one of"), ("anyOf", "Give at least one of")):
        alts = schema.get(key)
        if alts and all("required" in a for a in alts):
            out.append(word + " " + " or ".join(" + ".join(f"`{n}`" for n in a["required"]) for a in alts) + ".")
    return out


def example_line(doc: ToolDoc) -> str:
    return json.dumps(doc.example, ensure_ascii=False)


def tool_section(name: str) -> str:
    spec, doc = TOOL_SPECS[name], DOCS[name]
    schema = spec.args_schema
    req = set(schema.get("required", []))
    lines = [f"## {name}", "", doc.about, ""]
    props = schema.get("properties", {})
    if props:
        lines += ["| Argument | Type | Required | Meaning |", "|---|---|---|---|"]
        for arg, s in props.items():
            lines.append(f"| `{arg}` | `{_type(arg, s, doc)}` | {'yes' if arg in req else 'no'} | {doc.args[arg]} |")
        rules = _rules(schema)
        if rules:
            lines += [""] + rules
    else:
        lines.append("No arguments: send `\"args\": {}`.")
    lines += ["", f"**Result:** {doc.result}", "", f"**Hint:** {doc.hint}", "", "```json", example_line(doc), "```"]
    return "\n".join(lines)


def render_family(family: str) -> str:
    """The Markdown text of ``references/<family>.md``."""
    tools = [n for n in TOOL_SPECS if family_of(n) == family]
    head = [f"# {family} tools", "",
            f"Tools of the `{family}` family of [point-cloud-skill](../SKILL.md): {FAMILIES[family]}. Terms (render, "
            "handle, candidate, temporary selection, frame, ...) are defined in SKILL.md; the types vector, box, "
            "pixel, frame and operand are in its section \"Values and frames\". A type `a..b` is an inclusive "
            "range; `[T] (1..6)` is a list of 1 to 6 items. Arguments with \"no\" under Required may be left "
            "out.", "",
            "<!-- Generated by `python -m point_cloud_skill.tools.refdoc` from the tool schemas; edit the generator, "
            "not this file. -->", ""]
    body = "\n\n".join(tool_section(n) for n in tools)
    return "\n".join(head) + "\n" + body + "\n"


def render_all() -> dict[str, str]:
    """``{file name: text}`` for every family."""
    return {f"{fam}.md": render_family(fam) for fam in FAMILIES}


# ---------------------------------------------------------------------------------------------- SKILL.md's tool list
#: What each tool does, in SKILL.md's list.
BRIEF: dict[str, str] = {
    "view.preset": "frames the scene or a target from one side",
    "view.set": "places the camera exactly",
    "view.orbit": "turns or zooms the current camera around its target",
    "view.ego": "the observer's own view (only for a question with an observer position)",
    "view.crop": "hides everything outside a box until cleared",
    "candidate.propose": "splits the scene (or a region) into candidates and marks them in a render",
    "candidate.inspect": "highlights candidates in a close-up; reports size, height range, visibility",
    "candidate.children": "lists the finer parts of one candidate",
    "select.pick": "the visible point under a pixel, as a temporary selection",
    "select.region": "the visible points inside a box `[x0, y0, x1, y1]` or a polygon drawn on a render",
    "select.from_candidates": "joins candidates into one temporary selection",
    "select.grow": "grows a set of points over similar nearby geometry and colour",
    "select.combine": "union, intersection or difference of two point sets",
    "select.save": "saves a temporary selection or a candidate (with `label`: as `obj:N`)",
    "select.show": "one render with up to six point sets in distinct colours",
    "measure.box": "bounding box, size and centre",
    "measure.height": "height above the floor (or above z = 0)",
    "measure.distance": "distance between two point sets or points",
    "relation.query": "whether a spatial relation holds, and by how much",
    "edit.transform": "moves or rotates a selection's points (undoable)",
    "edit.delete": "hides a selection's points from the scene (undoable)",
    "edit.undo": "reverts the last edit",
    "storage.delete": "deletes render files and/or the session's copy of the scan",
    "storage.regenerate": "renders deleted images again",
    "answer.final": "records the answer and its points, and closes the session",
}

LIST_BEGIN = ("<!-- tools: generated by `python -m point_cloud_skill.tools.refdoc` from the tool schemas; "
              "do not edit by hand -->")
LIST_END = "<!-- /tools -->"


def schema_type(s: dict[str, Any]) -> str:
    """Compact type of an argument, from its schema alone."""
    if _frame_text(s):
        return "frame"
    if "oneOf" in s:
        parts = [schema_type(o) for o in s["oneOf"]]
        return "operand" if parts == ["handle", "ego", "vector"] else "|".join(parts)
    if "enum" in s:
        return "|".join(map(str, s["enum"]))
    if "const" in s:
        return "true" if s["const"] is True else str(s["const"])
    if s.get("type") == "string":
        if s.get("format") == HANDLE_FORMAT:
            return "handle"
        return "r:N" if s.get("pattern", "").startswith("^r:") else "string"
    if s.get("type") == "object" and type_text(s) != "box":
        req = s.get("required", [])
        return "{" + ", ".join(f"{k}{'' if k in req else '?'}: {schema_type(v)}"
                               for k, v in s.get("properties", {}).items()) + "}"
    if s.get("type") == "array" and type_text(s) not in ("vector", "pixel"):
        item, lo, hi = s.get("items", {}), s.get("minItems", 0), s.get("maxItems")
        if lo == hi:
            return "[" + ", ".join(["int" if item.get("type") == "integer" else schema_type(item)] * lo) + "]"
        inner = "int" if item.get("type") == "integer" else schema_type(item)
        return f"[{inner}] ({lo}..{hi})" if hi else f"[{inner}]"
    return type_text(s)


def _arg(name: str, schema: dict[str, Any]) -> str:
    s = schema["properties"][name]
    kind = "r:N" if name == "render_id" else schema_type(s)
    return f"{name}{'' if name in schema.get('required', []) else '?'}: {kind}"


def shared_args() -> dict[tuple[str, ...], list[str]]:
    """Optional arguments that three or more tools take with the same schema: ``{tools: [names]}``. The list states
    them once instead of on every line."""
    where: dict[tuple[str, str], list[str]] = {}
    for tool, spec in TOOL_SPECS.items():
        for name, s in spec.args_schema.get("properties", {}).items():
            if name not in spec.args_schema.get("required", []):
                where.setdefault((name, json.dumps(s, sort_keys=True)), []).append(tool)
    out: dict[tuple[str, ...], list[str]] = {}
    for (name, _), tools in where.items():
        if len(tools) >= 3:
            out.setdefault(tuple(tools), []).append(name)
    return out


def _needs(schema: dict[str, Any]) -> list[str]:
    """The combination rules of a schema, in a few words each."""
    out = []
    for key, word in (("oneOf", "exactly one of"), ("anyOf", "at least one of")):
        alts = schema.get(key)
        if alts and all("required" in a for a in alts):
            out.append(f"{word} " + " / ".join(" + ".join(a["required"]) for a in alts))
    for rule in schema.get("allOf", []):
        for name, cond in rule.get("if", {}).get("properties", {}).items():
            need = rule.get("then", {}).get("required")
            if need and "const" in cond:
                out.append(f"{name} {cond['const']} needs {' + '.join(need)}")
    return out


def signature(tool: str) -> str:
    """``{name: type, name?: type}`` of a tool, with its combination rules; shared arguments left out."""
    schema = TOOL_SPECS[tool].args_schema
    shared = {n for tools, names in shared_args().items() if tool in tools for n in names}
    args = "{" + ", ".join(_arg(n, schema) for n in schema.get("properties", {}) if n not in shared) + "}"
    rules = _needs(schema)
    return f"`{args}`" + (f" ({'; '.join(rules)})" if rules else "")


def tool_list() -> str:
    """The generated block of SKILL.md, without its two marker comments."""
    lines = [f"- `{t}`: {BRIEF[t]}. {signature(t)}" for fam in FAMILIES for t in TOOL_SPECS if family_of(t) == fam]
    for tools, names in shared_args().items():
        schema = TOOL_SPECS[tools[0]].args_schema
        lines += ["", f"{', '.join(f'`{t}`' for t in tools)} also take "
                      f"`{{{', '.join(_arg(n, schema) for n in names)}}}`."]
    return "\n".join(lines)


def with_tool_list(text: str) -> str:
    """SKILL.md's ``text`` with its generated block brought up to date. ``ValueError`` without the markers."""
    head, begin, rest = text.partition(LIST_BEGIN)
    _, end, tail = rest.partition(LIST_END)
    if not begin or not end:
        raise ValueError("SKILL.md lacks the markers of the generated tool list")
    return f"{head}{LIST_BEGIN}\n{tool_list()}\n{LIST_END}{tail}"


def references_dir(repo_root: Path) -> Path:
    return Path(repo_root) / SKILL_DIR / "references"


def stale_files(repo_root: Path) -> list[str]:
    """The generated files (the references, and SKILL.md for its tool list) that are missing or out of date."""
    skill = Path(repo_root) / SKILL_DIR / "SKILL.md"
    text = skill.read_text(encoding="utf-8")
    out = [] if with_tool_list(text) == text else [skill.name]
    ref = references_dir(repo_root)
    for name, text in render_all().items():
        p = ref / name
        if not p.is_file() or p.read_text(encoding="utf-8") != text:
            out.append(name)
    return out


def write_all(repo_root: Path) -> list[Path]:
    ref = references_dir(repo_root)
    ref.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, text in render_all().items():
        p = ref / name
        p.write_text(text, encoding="utf-8", newline="\n")
        paths.append(p)
    skill = Path(repo_root) / SKILL_DIR / "SKILL.md"
    skill.write_text(with_tool_list(skill.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
    return [*paths, skill]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m point_cloud_skill.tools.refdoc", description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="exit 1 when a generated file is missing or stale")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]), help="repository root")
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.check:
        stale = stale_files(root)
        for name in stale:
            print(f"stale: {name}", file=sys.stderr)
        return 1 if stale else 0
    for p in write_all(root):
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
