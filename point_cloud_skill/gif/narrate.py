"""Plain-English step captions for the GIF: one sentence per step card from a per-tool template, plus the
error, warning and session-outcome wording.

Pure functions over :class:`~point_cloud_skill.gif.viewmodel.StepCard` records and ``handle_info`` dicts; no Open3D,
no engine. Every registered tool except the ``storage.*`` family (never shown as a step) has a template
(:data:`TEMPLATES`, tested), and an unknown tool gets :func:`_fallback`.

``info`` (handle -> ``{"name", "label", "n_active", "n_total", "source"}``) comes from the view-model's
``handle_info`` (ledger entries of observations plus ``select.save`` arguments), so a sentence can say
``obj:1 ('board', 4,004 points)`` instead of a bare handle.
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Mapping

Info = Mapping[str, Mapping[str, Any]]

#: Error codes in words.
ERROR_WORDS: dict[str, str] = {
    "INVALID_JSON": "the action was not valid JSON",
    "INVALID_ENVELOPE": "the action had a field pcs does not accept",
    "UNKNOWN_TOOL": "it asked for a tool that does not exist",
    "TOOL_NOT_IN_TRACK": "that tool is not enabled in this session",
    "INVALID_ARGS": "the arguments were invalid",
    "UNKNOWN_HANDLE": "it used a handle that does not exist",
    "STALE_RENDER": "it referred to an image from before the scene changed",
    "STALE_PROPOSAL": "its candidate set is out of date (the scene changed)",
    "STALE_STATE": "the scene changed in the meantime",
    "PRECONDITION_FAILED": "a precondition was not met",
    "CANCELLED": "the session was cancelled",
    "TOOL_TIMEOUT": "the tool took too long",
    "INTERNAL": "an internal error occurred",
    "FINAL_IN_BATCH": "the final answer must be sent alone, after the agent has seen the results it relies on",
    "NO_POSE": "it measured from the observer, but this session has no observer pose",
}

#: Warning codes (agent-facing and bus-only) in words. ``CROP_ACTIVE`` is on every
#: render of a run that starts with a cutaway, so it is not repeated in each sentence (:data:`QUIET_WARNINGS`).
WARNING_WORDS: dict[str, str] = {
    "AMBIGUOUS_PICK": "the pick was ambiguous",
    "PARTIAL_VISIBILITY": "part of it is hidden in this view",
    "LARGE_MEMBERSHIP": "the selection is very large",
    "CROP_ACTIVE": "the view is cropped",
    "PROPOSAL_REGENERATED": "the candidate set was recomputed",
    "INITIAL_VIEW_FAILED": "an initial view could not be rendered",
    "ROLLBACK": "a partial change was rolled back",
}
QUIET_WARNINGS = frozenset({"CROP_ACTIVE"})

PRESET_WORDS = {"top": "from the top", "front": "from the front", "back": "from the back", "left": "from the left",
                "right": "from the right", "oblique": "from an oblique angle"}
DISTANCE_WORDS = {"centroid": "centroids", "nearest": "nearest points", "box_gap": "gap between their boxes"}
PREDICATE_WORDS = {"left_of": "left of", "right_of": "right of", "in_front_of": "in front of", "behind": "behind",
                   "above": "above", "below": "below", "near": "near", "along": "along"}


# ------------------------------------------------------------------------------------------------ formatting
def fmt_n(n: Any) -> str:
    """Integer with thousands separators (``4,004``); ``?`` if not a number."""
    try:
        return f"{int(n):,}"
    except (TypeError, ValueError):
        return "?"


def fmt_pts(n: Any) -> str:
    """``1 point`` / ``4,004 points``."""
    try:
        return "1 point" if int(n) == 1 else f"{fmt_n(n)} points"
    except (TypeError, ValueError):
        return "? points"


def fmt_m(x: Any, nd: int = 2) -> str:
    """Metres as ``2.31 m``."""
    try:
        return f"{float(x):.{nd}f} m"
    except (TypeError, ValueError):
        return "? m"


def fmt_dims(size: Any) -> str:
    """``1.60 × 0.90 × 0.73 m`` from a size triple (metres)."""
    try:
        return " × ".join(f"{float(v):.2f}" for v in size) + " m"
    except (TypeError, ValueError):
        return "? m"


def fmt_pct(x: Any) -> str:
    """Fraction as a percentage (``92%``)."""
    try:
        return f"{100 * float(x):.0f}%"
    except (TypeError, ValueError):
        return "?%"


def fmt_xyz(v: Any) -> str:
    """``(2.50, 2.00, 0.61)``."""
    try:
        return "(" + ", ".join(f"{float(x):.2f}" for x in v) + ")"
    except (TypeError, ValueError):
        return "(?)"


def handle_name(h: Any, info: Info | None = None, points: bool = False) -> str:
    """``obj:1 ('board')`` (label, else a non-automatic name), with ``, 4,004 points`` when ``points``."""
    h = str(h)
    e = (info or {}).get(h) or {}
    name = e.get("label") or e.get("name")
    bits = []
    if name and not str(name).startswith("answer_"):
        bits.append(f"'{name}'")
    n = e.get("n_active", e.get("n_total"))
    if points and n is not None:
        bits.append(fmt_pts(n))
    return f"{h} ({', '.join(bits)})" if bits else h


def operand_name(v: Any, info: Info | None = None) -> str:
    """An ``a``/``b`` operand of ``measure.distance`` / ``relation.query`` in words: ``the
    observer`` for ``"ego"``, ``the point (1.00, 2.00, 0.50)`` for a world point, else :func:`handle_name`."""
    if v == "ego":
        return "the observer"
    if isinstance(v, (list, tuple)):
        return f"the point {fmt_xyz(v)}"
    return handle_name(v, info)


def markers_note(result: Mapping[str, Any] | None) -> str:
    """The coordinate markers a view drew: ``Marked 2 points (m1, m2); m2 was off-screen.``
    Empty when the view had none. Starts with a space when not empty."""
    mk = [m for m in (dict(result or {}).get("markers") or []) if isinstance(m, Mapping)]
    if not mk:
        return ""
    ids = [str(m.get("id", "?")) for m in mk]
    s = f" Marked {len(mk)} point{'s' if len(mk) != 1 else ''} with magenta crosshairs ({', '.join(ids)})"
    off = [str(m.get("id", "?")) for m in mk if m.get("pixel") is None]
    hid = [str(m.get("id", "?")) for m in mk if m.get("pixel") is not None and m.get("occluded")]
    tails = []
    if off:
        tails.append(f"{', '.join(off)} {'was' if len(off) == 1 else 'were'} outside the picture")
    if hid:
        tails.append(f"{', '.join(hid)} {'was' if len(hid) == 1 else 'were'} hidden behind something")
    return s + ("; " + " and ".join(tails) if tails else "") + "."


def translation_text(t: Any, frame: Any = "world") -> str:
    """``0.50 m along +x`` for a one-axis translation, else ``0.54 m (+0.50 x, -0.20 y)``; non-world frames are
    named (``in the camera frame of r:3``)."""
    try:
        v = [float(x) for x in t]
    except (TypeError, ValueError):
        return "by an unknown amount"
    nz = [(i, x) for i, x in enumerate(v) if abs(x) > 1e-9]
    norm = math.sqrt(sum(x * x for x in v))
    if not nz:
        s = "0 m (no translation)"
    elif len(nz) == 1:
        i, x = nz[0]
        s = f"{abs(x):.2f} m along {'+' if x > 0 else '-'}{'xyz'[i]}"
    else:
        s = f"{norm:.2f} m (" + ", ".join(f"{x:+.2f} {'xyz'[i]}" for i, x in nz) + ")"
    return s + frame_text(frame)


def frame_text(frame: Any) -> str:
    """`` in the world frame`` style suffix for an edit/relation frame."""
    if frame in (None, "world"):
        return " (world frame)"
    if isinstance(frame, str) and frame.startswith("camera:"):
        return f" (in the camera frame of {frame[7:]})"
    if isinstance(frame, dict) and "ego" in frame:
        return " (in the ego frame given in the task)"
    return f" (frame {frame})"


def warning_text(code: str) -> str:
    """One warning code in words (unknown codes are shown as is)."""
    return WARNING_WORDS.get(str(code), str(code))


def error_reason(code: str | None, message: str | None = None) -> str:
    """The reason of an error in words, with the useful bit of the message (the handle, the bad argument)."""
    base = ERROR_WORDS.get(str(code), f"error {code}" if code else "an error occurred")
    msg = str(message or "")
    if code == "UNKNOWN_HANDLE":
        m = re.search(r"\b((?:sel|obj|prev|ps|r|o):\d+(?:/c:\d+)?)", msg)
        if m:
            base += f" ({m.group(1)})"
    elif code == "INVALID_ARGS" and msg:
        tail = msg.split("args:", 1)[-1].split("; arguments:", 1)[0].strip()
        if tail:
            base += f" ({tail[:90]})"
    elif code in ("PRECONDITION_FAILED", "STALE_STATE", "INTERNAL") and msg:
        base += f": {msg[:90]}"
    return base


# ------------------------------------------------------------------------------------------------ templates
def _args(card: Any) -> dict[str, Any]:
    return dict(card.args or {})


def _res(card: Any) -> dict[str, Any]:
    return dict(getattr(card, "result", None) or {})


def given_view_note(result: Mapping[str, Any] | None) -> str:
    """What a view render showed of the task's given object: the cyan outline and
    ``given_visible_px``, or the one-off unmarked render (``given_mark: false``). Empty when the session has no given
    object (the result then has neither key). Starts with a space when not empty."""
    r = dict(result or {})
    if r.get("given_mark") is False:
        return " Drawn once without the cyan outline of the given object (the agent asked for an unmarked view)."
    if "given_visible_px" not in r:
        return ""
    try:
        px = int(r["given_visible_px"])
    except (TypeError, ValueError):
        return ""
    if px > 0:
        return f" The given object was in view, outlined in cyan ({fmt_n(px)} px)."
    return " The given object was not in view."


def _view_preset(card: Any, info: Info) -> str:
    a, r = _args(card), _res(card)
    preset = a.get("preset") or r.get("preset") or "top"
    proj = a.get("projection") or r.get("projection")
    where = "the room"
    if a.get("focus") is not None:
        f = a["focus"]
        where = handle_name(f, info) if isinstance(f, str) else f"the point {fmt_xyz(f)}"
    if preset == "top" and proj in (None, "ortho"):
        s = f"Looked at {where} from the top (plan view)"
    else:
        s = f"Looked at {where} {PRESET_WORDS.get(preset, preset)}"
        if proj == "ortho":
            s += " (orthographic)"
    if a.get("radius_m") is not None:
        s += f", about {float(a['radius_m']):.1f} m around it"
    return s + "." + given_view_note(r) + markers_note(r)


def _view_set(card: Any, info: Info) -> str:
    a = _args(card)
    s = f"Moved the camera to {fmt_xyz(a.get('eye'))}, looking at {fmt_xyz(a.get('target'))}"
    if a.get("ortho_height_m") is not None:
        s += f" (orthographic, {float(a['ortho_height_m']):.1f} m tall view)"
    elif a.get("fov_v_deg") is not None:
        s += f" ({float(a['fov_v_deg']):.0f}° field of view)"
    return s + "." + given_view_note(_res(card)) + markers_note(_res(card))


def _view_ego(card: Any, info: Info) -> str:
    a = _args(card)
    yaw, pitch = float(a.get("d_yaw_deg", 0) or 0), float(a.get("d_pitch_deg", 0) or 0)
    s = "Looked through the observer's eyes (the pose given with the task)"
    turns = []
    if yaw:
        turns.append(f"turned {abs(yaw):.0f}° to the {'left' if yaw > 0 else 'right'}")
    if pitch:
        turns.append(f"looked {abs(pitch):.0f}° {'up' if pitch > 0 else 'down'}")
    r = _res(card)
    return s + (", " + " and ".join(turns) if turns else "") + "." + given_view_note(r) + markers_note(r)


def _view_orbit(card: Any, info: Info) -> str:
    a = _args(card)
    parts = []
    yaw, pitch, zoom = float(a.get("d_yaw_deg", 0) or 0), float(a.get("d_pitch_deg", 0) or 0), a.get("zoom")
    if yaw:
        parts.append(f"rotated the view {abs(yaw):.0f}° {'counter-clockwise' if yaw > 0 else 'clockwise'} "
                     f"(seen from above)")
    if pitch:
        parts.append(f"tilted it {abs(pitch):.0f}° {'down' if pitch > 0 else 'up'}")
    if zoom is not None and abs(float(zoom) - 1.0) > 1e-9:
        z = float(zoom)
        parts.append(f"zoomed in {z:.1f}×" if z > 1 else f"zoomed out {1 / z:.1f}×")
    note = given_view_note(_res(card)) + markers_note(_res(card))
    if not parts:
        return "Re-rendered the same view." + note
    s = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    return s[0].upper() + s[1:] + "." + note


def _view_crop(card: Any, info: Info) -> str:
    a, r = _args(card), _res(card)
    if a.get("clear"):
        return "Removed the crop: the whole scene is visible again."
    if a.get("box"):
        b = a["box"]
        try:
            size = [float(hi) - float(lo) for lo, hi in zip(b["min"], b["max"])]
            s = f"Cropped the view to a {fmt_dims(size)} box (points outside are hidden, not deleted)"
        except (KeyError, TypeError, ValueError):
            s = "Cropped the view to a box (points outside are hidden, not deleted)"
    else:
        s = "Changed the crop"
    if a.get("cutaway") == "auto":
        s += "; walls and ceiling facing the camera are cut away"
    if r.get("hidden_points"):
        s += f" ({fmt_pts(r['hidden_points'])} hidden)"
    return s + "."


def _select_pick(card: Any, info: Info) -> str:
    a, r = _args(card), _res(card)
    px = a.get("pixel") or ["?", "?"]
    where = f"pixel ({px[0]}, {px[1]}) of image {a.get('render_id', '?')}"
    if card.status == "empty":
        return f"Clicked {where} but hit no point."
    if r.get("point_id") is not None:
        return f"Picked point {r['point_id']} at {where} → {', '.join(card.created) or 'a preview'}."
    return f"Picked a point at {where}."


def _select_save(card: Any, info: Info) -> str:
    a, r = _args(card), _res(card)
    src = a.get("source", "?")
    what = (f"candidate {src}" if "/c:" in str(src) else f"the preview {src}" if str(src).startswith("prev:")
            else str(src))
    new = (card.created or [r.get("saved")] or ["?"])[0]
    name = a.get("label") or a.get("name") or ""
    n = r.get("n_active", r.get("n_total"))
    tail = f" ({new}, {fmt_pts(n)})" if n is not None else (f" ({new})" if new else "")
    kind = f" with label '{a['label']}'" if a.get("label") and a.get("label") != name else ""
    return f"Saved {what} as '{name}'{kind}{tail}."


def _select_show(card: Any, info: Info) -> str:
    a, r = _args(card), _res(card)
    hs = a.get("handles") or []
    shown = r.get("handles") or {}
    parts = []
    for h in hs:
        e = shown.get(h) or {}
        vis = f", {fmt_pct(e['visible_fraction'])} visible" if e.get("visible_fraction") is not None else ""
        parts.append(handle_name(h, info) + vis)
    return f"Highlighted {', '.join(parts) or 'the selection'} in the view."


def _candidate_propose(card: Any, info: Info) -> str:
    a, r = _args(card), _res(card)
    scale = a.get("scale") or r.get("scale") or "?"
    where = ""
    if a.get("region") is not None:
        reg = a["region"]
        where = f" inside {handle_name(reg, info)}" if isinstance(reg, str) else " inside a box"
    if scale == "mask3d":  # learned proposals, said in plain words
        s = f"Asked the learned segmenter (Mask3D) for object masks{where}"
        if r.get("n_candidates") is not None:
            s += f": {fmt_n(r['n_candidates'])} candidate{'' if r['n_candidates'] == 1 else 's'}"
            if r.get("n_marked"):
                s += f"; {fmt_n(r['n_marked'])} are numbered in the image"
        return s + "."
    if r.get("n_candidates") is not None:
        s = f"Split the scene{where} into {fmt_n(r['n_candidates'])} candidate parts ({scale})"
        if r.get("n_marked"):
            s += f"; {fmt_n(r['n_marked'])} are numbered in the image"
        return s + "."
    return f"Split the scene{where} into candidate parts ({scale})."


def _cand_stat_text(label: str, st: Mapping[str, Any]) -> str:
    size = st.get("size_m") or []
    flat = st.get("planarity") is not None and float(st["planarity"]) >= 0.7
    dims = sorted((float(v) for v in size), reverse=True)[:2] if flat and len(size) == 3 else size
    bits = [f"about {fmt_dims(dims)}"] if size else []
    if flat:
        bits.append("flat")
    if st.get("visible_fraction") is not None:
        bits.append(f"{fmt_pct(st['visible_fraction'])} visible")
    return f"{label}: {', '.join(bits)}" if bits else label


def _candidate_inspect(card: Any, info: Info) -> str:
    a, r = _args(card), _res(card)
    stats = r.get("stats") or {}
    marks = a.get("marks") or []
    handles = list(stats) or list(a.get("handles") or [])
    labels = ([f"candidate {m}" for m in marks] if marks and len(marks) == len(handles) else
              [f"candidate {h}" if "/c:" in str(h) else handle_name(h, info) for h in handles])
    if not stats:
        return f"Inspected {', '.join(labels) or 'candidates'} up close."
    texts = [_cand_stat_text(lab, stats[h]) for lab, h in zip(labels, handles)]
    return "Inspected " + "; ".join(texts) + "."


def _candidate_children(card: Any, info: Info) -> str:
    a, r = _args(card), _res(card)
    h = a.get("handle", "?")
    kids = r.get("children") or []
    if card.status == "empty" or (r and not kids):
        return f"Candidate {h} has no finer parts."
    if not kids:
        return f"Looked for the finer parts of candidate {h}."
    big = max(kids, key=lambda k: int(k.get("n") or 0))
    return (f"Candidate {h} splits into {len(kids)} finer parts (largest: {big.get('handle')}, "
            f"{fmt_pts(big.get('n'))}).")


def _select_from_candidates(card: Any, info: Info) -> str:
    a, r = _args(card), _res(card)
    cands = r.get("candidates") or a.get("handles") or []
    marks = a.get("marks") or []
    if marks:
        what = f"numbered candidate{'s' if len(marks) > 1 else ''} {', '.join(map(str, marks))}"
        if cands:
            what += f" ({', '.join(cands)})"
    else:
        what = f"candidate{'s' if len(cands) > 1 else ''} {', '.join(cands) or '?'}"
    prev = (card.created or [r.get("preview")] or ["a preview"])[0]
    n = r.get("n_active")
    return f"Took {what} as a preview ({prev}{', ' + fmt_pts(n) if n is not None else ''})."


def _select_grow(card: Any, info: Info) -> str:
    a, r = _args(card), _res(card)
    seeds = ", ".join(handle_name(h, info) for h in a.get("seeds") or [])
    s = f"Grew {seeds or 'the seeds'} into nearby similar points"
    if a.get("max_radius_m") is not None:
        s += f" (up to {fmt_m(a['max_radius_m'], 1)})"
    if a.get("negative"):
        s += f", avoiding {', '.join(a['negative'])}"
    if r.get("n_active") is not None:
        s += f": {(card.created or ['a preview'])[0]}, {fmt_pts(r['n_active'])}"
    return s + "."


def _select_combine(card: Any, info: Info) -> str:
    a, r = _args(card), _res(card)
    op = a.get("op", "union")
    word = {"union": "Joined", "intersect": "Intersected", "subtract": "Subtracted"}.get(op, op)
    x, y = handle_name(a.get("a", "?"), info), handle_name(a.get("b", "?"), info)
    s = f"Subtracted {y} from {x}" if op == "subtract" else f"{word} {x} and {y}"
    if card.status == "empty":
        return s + ": the result is empty."
    if r.get("n_active") is not None:
        s += f" → {(card.created or ['a preview'])[0]}, {fmt_pts(r['n_active'])}"
    return s + "."


def _region_shape(a: Mapping[str, Any]) -> str:
    """``a 76×75-pixel box`` / ``a 5-corner outline`` for ``select.region`` args (no coordinate tuples, so the plain
    variant keeps the sentence)."""
    box, poly = a.get("box"), a.get("polygon")
    try:
        if box is not None:
            return f"a {int(box[2]) - int(box[0]) + 1}×{int(box[3]) - int(box[1]) + 1}-pixel box"
        if poly is not None:
            return f"a {len(poly)}-corner outline"
    except (TypeError, ValueError, IndexError):
        pass
    return "a box" if box is not None else "an outline"


def _select_region(card: Any, info: Info) -> str:
    """``select.region``: what was drawn, on which image, and what was selected."""
    a, r = _args(card), _res(card)
    s = f"Drew {_region_shape(a)} on image {a.get('render_id', '?')}"
    if card.status == "empty":
        return s + " but it covered no visible point."
    n = r.get("n_active")
    if n is None:
        return s + " to select what is inside it."
    prev = (card.created or [r.get("preview")] or ["a preview"])[0]
    if a.get("snap") == "candidates" and r.get("fallback") is False:
        k = len(r.get("candidates") or r.get("candidate_ids") or [])
        what = "the one candidate part" if k == 1 else f"the {k} candidate parts"
        s += f" and took {what} mostly inside it, whole: {fmt_pts(n)} ({prev})"
        hidden = r.get("n_not_visible_in_last_render")
        if hidden:
            s += f", {fmt_n(hidden)} of them hidden in that view"
        return s + "."
    if r.get("fallback"):
        return (s + f"; no candidate part was mostly inside it, so it selected the {fmt_pts(n)} visible inside it "
                f"({prev}).")
    return s + f" and selected the {fmt_pts(n)} visible inside it ({prev})."


def _measure_distance(card: Any, info: Info) -> str:
    a, r = _args(card), _res(card)
    x, y = operand_name(a.get("a", "?"), info), operand_name(a.get("b", "?"), info)
    how = DISTANCE_WORDS.get(a.get("definition") or r.get("definition"), a.get("definition") or "")
    if r.get("distance_m") is not None:
        return f"Measured the distance between {x} and {y}: {fmt_m(r['distance_m'])} ({how})."
    return f"Measured the distance between {x} and {y} ({how})."


def _measure_box(card: Any, info: Info) -> str:
    a, r = _args(card), _res(card)
    h = handle_name(a.get("handle", "?"), info)
    if r.get("size_m"):
        return f"Measured {h}: {fmt_dims(r['size_m'])}, centre at {fmt_xyz(r.get('centroid'))}."
    return f"Measured the box around {h}."


def _measure_height(card: Any, info: Info) -> str:
    a, r = _args(card), _res(card)
    h = handle_name(a.get("handle", "?"), info)
    ref = "above the floor" if (a.get("reference") or r.get("reference") or "floor_fit") == "floor_fit" \
        else "above z = 0"
    if r.get("height_m") is not None:
        return (f"Measured the height of {h}: from {fmt_m(r.get('bottom_m'))} to {fmt_m(r.get('top_m'))} {ref} "
                f"({fmt_m(r['height_m'])} tall).")
    return f"Measured the height of {h} {ref}."


def _relation_query(card: Any, info: Info) -> str:
    a, r = _args(card), _res(card)
    x, y = operand_name(a.get("a", "?"), info), operand_name(a.get("b", "?"), info)
    pred = PREDICATE_WORDS.get(a.get("predicate"), a.get("predicate", "?"))
    s = f"Checked whether {x} is {pred} {y}"
    if r.get("holds") is not None:
        s += f": {'yes' if r['holds'] else 'no'}"
        if r.get("margin_m") is not None:
            s += f" (margin {fmt_m(r['margin_m'])})"
    return s + "."


def edit_phrase(tool_or_kind: str, args: Mapping[str, Any], info: Info | None = None,
                points: bool = False) -> str:
    """``MOVE obj:1 ('board') 0.50 m along +x (world frame)``, ``ROTATE ...``, ``DELETE ...``: the edit in words
    (used by the edit captions)."""
    h = handle_name(args.get("handle", "?"), info, points=points)
    if tool_or_kind in ("edit.delete", "points.delete"):
        return f"DELETE {h}"
    if tool_or_kind == "edit.undo":
        return "UNDO the last edit"
    t = args.get("translate") or [0, 0, 0]
    rot = float(args.get("rotate_z_deg", 0) or 0)
    moving = any(abs(float(x)) > 1e-9 for x in t)
    parts = []
    if rot:
        parts.append(f"ROTATE {h} by {abs(rot):.0f}° {'counter-clockwise' if rot > 0 else 'clockwise'} "
                     f"about the vertical axis")
    if moving or not rot:
        parts.append(f"MOVE {h} {translation_text(t, args.get('frame'))}" if not parts else
                     f"then MOVE it {translation_text(t, args.get('frame'))}")
    elif args.get("frame") not in (None, "world"):
        parts[-1] += frame_text(args.get("frame"))
    return ", ".join(parts)


def _edit(card: Any, info: Info) -> str:
    a, r = _args(card), _res(card)
    phrase = edit_phrase(card.tool, a, info)
    if card.status in ("ok", "empty"):
        if card.tool == "edit.delete":
            n = r.get("n_deleted")
            return (f"Deleted {handle_name(a.get('handle', '?'), info)}: "
                    f"{fmt_pts(n) if n is not None else 'its points'} hidden from the scene "
                    f"(undoable).")
        verb = phrase.replace("MOVE", "Moved", 1).replace("ROTATE", "Rotated", 1).replace("then MOVE", "then moved")
        n = r.get("n_moved")
        return f"{verb}{' (' + fmt_pts(n) + ')' if n is not None else ''}."
    return f"Asked to {phrase}."


def _edit_undo(card: Any, info: Info) -> str:
    r = _res(card)
    what = {"points.transform": "the move", "points.delete": "the delete"}.get(r.get("reverted"), "the last edit")
    if card.status in ("ok", "empty") and r:
        return f"Undid {what} (scene revision {r.get('scene_rev', '?')})."
    return "Asked to undo the last edit."


def _answer_final(card: Any, info: Info) -> str:
    a = _args(card)
    if a.get("abstain"):
        return f"Abstained: {a.get('limitations') or 'no reason given'}."
    text = str(a.get("answer", "")).strip()
    if len(text) > 120:
        text = text[:117] + "..."
    conf = a.get("confidence")
    g = a.get("grounding") or []
    s = f"Gave the final answer: “{text}”"
    if conf is not None:
        s += f" (confidence {fmt_pct(conf)})"
    if g:
        # " and " between entries: never a comma before a handle, which the plain variant would drop with it
        s += ", pointing at " + " and ".join(
            f"{handle_name(x.get('handle'), info)} as the {x.get('role') or 'target'}" for x in g)
    return s + "."


def _initial(card: Any, info: Info) -> str:
    crop = "CROP_ACTIVE" in (card.warnings or [])
    r = _res(card)
    fv = r.get("first_view") if isinstance(r.get("first_view"), dict) else None
    tiles = list((fv or {}).get("tiles") or [])
    what = f"a {len(tiles)}-view overview of the scene" if fv is not None and tiles else "its first view of the scene"
    s = f"Started: gave the agent the task and {what}" + (" (walls and ceiling cut away)" if crop else "") + "."
    given = r.get("given") if isinstance(r.get("given"), dict) else None
    if given is not None:   # the task's given object, outlined in cyan in every view render
        n = given.get("n_points")
        s += (" The task gave an object to describe" + (f" ({fmt_pts(n)})" if n is not None else "")
              + ", outlined in cyan in the views")
        seen = [str(t.get("tile")) for t in tiles if (t.get("given_visible_px") or 0) > 0]
        if seen:
            s += f"; it is in view in tile{'s' if len(seen) > 1 else ''} {', '.join(seen)}"
        elif any("given_visible_px" in t for t in tiles):
            s += "; it is not in view in any tile"
        s += "."
    return s


def _unsolicited(card: Any, info: Info) -> str:
    return "Passed new information to the agent."


#: Per-tool sentence templates (one for every registered tool; tested against ``ToolRegistry.default``).
TEMPLATES: dict[str, Callable[[Any, Info], str]] = {
    "view.preset": _view_preset, "view.set": _view_set, "view.orbit": _view_orbit, "view.ego": _view_ego,
    "view.crop": _view_crop,
    "select.pick": _select_pick, "select.save": _select_save, "select.show": _select_show,
    "candidate.propose": _candidate_propose, "candidate.inspect": _candidate_inspect,
    "candidate.children": _candidate_children, "select.from_candidates": _select_from_candidates,
    "select.grow": _select_grow, "select.combine": _select_combine, "select.region": _select_region,
    "measure.distance": _measure_distance,
    "measure.box": _measure_box, "measure.height": _measure_height, "relation.query": _relation_query,
    "edit.transform": _edit, "edit.delete": _edit, "edit.undo": _edit_undo, "answer.final": _answer_final,
    "initial view": _initial, "unsolicited observation": _unsolicited,
}


def _fallback(card: Any, info: Info) -> str:
    made = f", created {', '.join(card.created)}" if card.created else ""
    return f"Ran {card.tool or 'an unknown action'} ({card.status}{made})."


def describe_card(card: Any, info: Info | None = None, run_over: bool = False) -> str:
    """The one-line plain-English sentence of a timeline card.

    - Rejected or failed actions: ``Rejected: <reason in words> — the agent will retry.`` (``— the session
      ended.`` once the session is over).
    - Otherwise the tool's template (:data:`TEMPLATES`), or :func:`_fallback` for an unknown tool; ``(running...)``
      while it runs; notable warnings are appended as ``Note: ...``.
    - Initial views made by the script (``init:n``) start with ``Initial view:``.
    - Actions of a batch are numbered ``(i/n)``; the first card says ``The agent sent n actions in one
      call:``; a ``not_run`` action says ``Not run (<tool>): <reason>.``"""
    s = _describe(card, info or {}, run_over)
    n = getattr(card, "batch_len", None)
    if isinstance(n, int) and n > 1:
        i = getattr(card, "batch_index", None) or "?"
        s = (f"The agent sent {n} actions in one call: " if i == 1 else "") + f"({i}/{n}) {s}"
    return s


def not_run_reason(code: Any, reason: Any) -> str:
    """Why a batch action was not run, in words (``FINAL_IN_BATCH``, a duplicate, a stop after a failure, ...)."""
    if code == "FINAL_IN_BATCH":
        return ERROR_WORDS["FINAL_IN_BATCH"]
    r = str(reason or "the batch stopped")
    r = re.sub(r"^stopped after (\S+) failed$", r"the batch stopped because \1 failed", r)
    r = re.sub(r"^stopped: ", "the batch stopped: ", r)
    return r


def _describe(card: Any, info: Info, run_over: bool) -> str:
    tail = "the session ended" if run_over else "the agent will retry"
    if card.status == "not_run":
        return f"Not run ({card.tool}): {not_run_reason(card.error_code, getattr(card, 'reason', None))}."
    if card.status in ("rejected", "error"):
        reason = error_reason(card.error_code, card.error_message)
        if card.tool is None:
            return f"Could not read the agent's action: {reason} — {tail}."
        return f"Rejected ({card.tool}): {reason} — {tail}."
    fn = TEMPLATES.get(card.tool or "", _fallback)
    try:
        s = fn(card, info)
    except Exception:  # noqa: BLE001  (a malformed record must never break the timeline)
        s = _fallback(card, info)
    if card.actor == "script" and str(card.key).startswith("init:"):
        s = "Initial view: " + s[0].lower() + s[1:]
    if card.status in ("proposed", "running") and card.tool not in ("initial view",):
        s = s.rstrip(".") + " (running...)"
    notes = [warning_text(w) for w in card.warnings or [] if w not in QUIET_WARNINGS]
    hidden = list(getattr(card, "not_shown", None) or [])
    if hidden:
        notes.append(f"{len(hidden)} of its images were not shown to the agent"
                     if len(hidden) > 1 else "its image was not shown to the agent")
    if notes:
        s += " Note: " + "; ".join(notes) + "."
    return s


# ------------------------------------------------------------------------------------------------ outcome
def outcome_sentence(outcome: Mapping[str, Any]) -> str:
    """The closing sentence of a ``run_finished`` payload."""
    o = str(outcome.get("outcome") or "failed")
    reason = str(outcome.get("reason") or "")
    if o == "answer":
        return "Session finished: the agent gave its final answer."
    if o == "no_answer":
        return f"Session ended without an answer ({reason or 'no reason given'})."
    if o == "cancelled":
        return "Session cancelled" + (f" ({reason})." if reason else ".")
    return f"Session failed: {reason or 'unknown error'}."


# ------------------------------------------------------------------------------------------------ plain variant

#: A workspace handle as it appears in sentences (``obj:1``, ``ps:1/c:220``, ``prev:3``, ``r:5``, ``a:7``, ...).
HANDLE_RE = re.compile(r"\b(?:ps|sel|obj|prev|apr|init|r|a|o)\s*:\s*\d+(?:\s*/\s*c\s*:\s*\d+)*\b")
#: Machine error codes (``E_PARSE``, ``UNKNOWN_HANDLE``, ``CROP_ACTIVE``, ...).
CODE_RE = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")
_NUM = r"-?\d+(?:\.\d+)?"
_TUPLE = rf"\(\s*{_NUM}(?:\s*,\s*{_NUM}){{1,2}}\s*\)"
_H = HANDLE_RE.pattern
_NOUN = {"ps": "a candidate", "sel": "a selection", "obj": "an object", "prev": "a preview", "r": "the image",
         "apr": "the request", "init": "a step", "a": "a step", "o": "a step"}


def _noun(m: "re.Match[str]") -> str:
    return _NOUN.get(m.group(0).split(":")[0].strip(), "it")


def plain_text(text: Any) -> str:
    """``text`` (a step sentence or an answer) without structured data, for people who do not know the protocol:
    no handles (``obj:1 ('board')`` -> ``'board'``; other handles dropped or replaced by a plain noun),
    no JSON (``{...}``), no tool names (``(measure.box)``), no error codes or ``#n`` / ``[E]`` markers, no point IDs,
    pixel or coordinate tuples, no scene revisions. ASCII (:func:`point_cloud_skill.gif.viewmodel.ascii_text`)."""
    from point_cloud_skill.gif.viewmodel import ascii_text

    s = ascii_text(text)
    prev = None
    while prev != s:                                           # nested JSON
        prev, s = s, re.sub(r"\{[^{}]*\}", "", s)
    s = s.replace("{", "").replace("}", "")
    s = re.sub(rf"{_H}\s*\(('[^']*')\)", r"\1", s)            # obj:1 ('board') -> 'board'
    s = re.sub(rf"{_H}\s*\(('[^']*'),\s*", r"\1 (", s)       # obj:1 ('board', 4 points) -> 'board' (4 points)
    s = re.sub(rf"\s*->\s*{_H}", "", s)                        # ... -> prev:2
    s = re.sub(rf"(?i)^candidate\s+{_H}", "A candidate", s)
    s = re.sub(rf"(?i)\b(preview|candidate|selection|object|image|request)\s+{_H}", r"\1", s)
    s = re.sub(rf"{_H}\s*,\s*", "", s)                         # (prev:1, 2,391 points) -> (2,391 points)
    s = re.sub(rf"\s*,\s*{_H}", "", s)
    s = re.sub(rf"\(\s*(?:largest:\s*)?{_H}\s*\)", "", s)      # (ps:1/c:1)
    s = HANDLE_RE.sub(_noun, s)
    s = re.sub(r"\s*\([a-z_]+\.[a-z_]+\)", "", s)               # (measure.box)
    s = re.sub(r"\b[a-z_]+\.[a-z_]+(?:\.[a-z_]+)*\b", "an action", s)  # any other tool / command name
    s = re.sub(r"\bPicked point \d+", "Picked a point", s)
    s = re.sub(rf"\bpixel\s+{_TUPLE}", "a pixel", s)
    s = re.sub(rf",?\s*centre at\s+{_TUPLE}", "", s)
    s = re.sub(rf"\bthe point\s+{_TUPLE}", "a chosen point", s)        # never "the point a new point"
    s = re.sub(rf"\bcamera to\s+{_TUPLE}", "camera to a new position", s)
    s = re.sub(rf"\blooking at\s+{_TUPLE}", "looking at a chosen point", s)
    s = re.sub(_TUPLE, "a chosen point", s)
    s = re.sub(r"\s*\(scene revision \d+\)", "", s)
    s = CODE_RE.sub("", s)
    s = re.sub(r"#\d+", "", s)
    s = re.sub(r"\[[A-Z!?]{1,3}\]", "", s)
    s = re.sub(r"\(\s*\)", "", s)
    s = re.sub(r"\s+([,.;:)])", r"\1", s)
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r":\s*\.", ".", s)
    s = re.sub(r":(\s*:)+", ":", s)
    s = re.sub(r"\b(of|on) image\b", r"\1 the image", s)
    return s.strip()


def plain_card(card: Any, info: Info | None = None, run_over: bool = False) -> str:
    """The caption sentence of a card: :func:`describe_card` through :func:`plain_text`."""
    return plain_text(describe_card(card, info, run_over))


__all__ = ["CODE_RE", "ERROR_WORDS", "HANDLE_RE", "TEMPLATES", "WARNING_WORDS", "describe_card", "edit_phrase",
           "error_reason", "fmt_dims", "fmt_m", "fmt_n", "fmt_pct", "given_view_note", "handle_name",
           "markers_note", "not_run_reason", "operand_name", "outcome_sentence", "plain_card", "plain_text",
           "translation_text", "warning_text"]
