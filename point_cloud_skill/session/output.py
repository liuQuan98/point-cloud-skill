"""What ``pcs`` prints: one compact JSON object per observation (format B), and its full-precision file.

:func:`record` turns an engine observation into the session's observation record (``obs/o_NNNN.json``: full precision,
image paths relative to the session folder). :func:`stdout_form` trims that record for stdout:

- numbers rounded (metres to 3 decimals, degrees, i.e. keys ending in ``_deg``, to 1);
- image paths absolute; each image keeps its own camera (projection, eye, target, up, ``fov_v_deg`` or
  ``ortho_height_m``); a tool result's copy of the camera of an image in the same observation is dropped;
- ``full``: the absolute path of the observation file.

Both forms leave out empty fields (null, empty lists/objects/strings, ``state_changed: false``). Fields: ``obs``,
``tool`` (single actions), ``status``, ``scene_rev``, ``state_changed``, ``result``, ``created``, ``warnings``,
``error`` (``code``, ``message``, ``suggested_tools``), ``images`` (``render_id``, ``variant``, ``size``, ``camera``,
``marks``, ``path``), ``view`` (the active candidate set, crop or cutaway, only when it changed), ``run_status`` (only
when the session is no longer running), ``batch`` (one entry per action: 1-based ``index``, ``tool``, ``status`` and its
own ``result`` / ``error`` / ``created`` / ``images``, or ``reason`` when not run). ``o:0`` adds ``session``, ``scene``,
``task`` and ``question`` (benchmark questions), ``notes`` (unfinished sessions) and the overview image with its
``tiles``. ``answer.final`` reports ``grounding`` with ``saved_as`` only where the answer saved a temporary selection or
candidate as a new selection.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

#: Camera keys kept on stdout.
CAMERA_KEYS = ("projection", "eye", "target", "up", "fov_v_deg", "ortho_height_m")


def _empty(v: Any) -> bool:
    return v is None or (isinstance(v, (list, dict, str, tuple)) and len(v) == 0)


def compact(d: dict[str, Any]) -> dict[str, Any]:
    """``d`` without empty values and without ``state_changed: false`` (top level only)."""
    return {k: v for k, v in d.items() if not _empty(v) and not (k == "state_changed" and v is False)}


def round_numbers(obj: Any, key: str = "") -> Any:
    """Floats rounded: 1 decimal under keys ending in ``_deg``, else 3 decimals (``-0.0`` becomes ``0.0``)."""
    if isinstance(obj, bool) or obj is None:
        return obj
    if isinstance(obj, float):
        r = round(obj, 1 if key.endswith("_deg") else 3)
        return 0.0 if r == 0 else r
    if isinstance(obj, dict):
        return {k: round_numbers(v, str(k)) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round_numbers(v, key) for v in obj]
    return obj


def trim_camera(cam: Any) -> Any:
    if not isinstance(cam, dict):
        return cam
    return {k: cam[k] for k in CAMERA_KEYS if cam.get(k) is not None}


def _error(err: Any) -> dict[str, Any] | None:
    if not err:
        return None
    return compact({"code": err.get("code"), "message": err.get("message"),
                    "suggested_tools": err.get("suggested_tools") or None})


def tile_position(origin: Any) -> str:
    x, y = (list(origin or (0, 0)) + [0, 0])[:2]
    return f"{'top' if int(y) == 0 else 'bottom'}-{'left' if int(x) == 0 else 'right'}"


def _cutaway(c: Any) -> Any:
    if not c:
        return None
    hidden = list(c.get("hidden_handles") or [])
    return {"mode": c.get("mode"), "hidden": hidden} if hidden else c.get("mode")


def view_delta(cur: dict[str, Any] | None, prev: dict[str, Any] | None) -> dict[str, Any]:
    """The view parts (active candidate set, crop, cutaway) that differ from ``prev``; cleared ones as ``"none"``."""
    cur, prev = cur or {}, prev or {}
    out: dict[str, Any] = {}
    for key, name, form in (("proposal_set", "active", lambda v: v), ("crop", "crop", lambda v: v),
                            ("cutaway", "cutaway", _cutaway)):
        c, p = form(cur.get(key)), form(prev.get(key))
        if c != p:
            out[name] = c if c is not None else "none"
    return out


def _answer_result(res: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in res.items() if k not in ("resolved_grounding", "final", "n_grounding")}
    grounding = []
    for g in res.get("resolved_grounding") or []:
        e = {"handle": g.get("source") or g.get("handle"), "role": g.get("role")}
        if g.get("source") and g.get("source") != g.get("handle"):
            e["saved_as"] = g.get("handle")
        grounding.append(e)
    if grounding:
        out = {"grounding": grounding, **out}
    if out.get("abstain") is False:
        out.pop("abstain")
    if out.get("cleanup") is False:
        out.pop("cleanup")
    return out


def _result(tool: str | None, res: Any) -> Any:
    if not isinstance(res, dict):
        return res
    if tool == "answer.final" and "resolved_grounding" in res:
        return _answer_result(res)
    return res


def _image(img: dict[str, Any], renders: dict[str, dict[str, Any]], scene_rev: int) -> dict[str, Any]:
    rid = img.get("render_id")
    info = renders.get(str(rid), {})
    e: dict[str, Any] = {"render_id": rid, "variant": img.get("variant"),
                         "size": [img.get("width"), img.get("height")],
                         "camera": img.get("camera") or info.get("camera"),
                         "marks": img.get("marks") or None,
                         "path": (info.get("paths") or {}).get(img.get("variant"))}
    if img.get("scene_rev") is not None and img.get("scene_rev") != scene_rev:
        e["scene_rev"] = img.get("scene_rev")
    return compact(e)


def record(obs: dict[str, Any], *, tool: str | None, renders: dict[str, dict[str, Any]],
           prev_view: dict[str, Any] | None = None, initial: dict[str, Any] | None = None) -> dict[str, Any]:
    """The observation record of ``obs`` (``Observation.to_dict()``), full precision, relative paths.

    ``tool``: the tool of a single-action call (None for a batch and for ``o:0``). ``renders``: ``{render_id:
    {"paths": {variant: relative path}, "camera": {...}, "action_id": ...}}`` of the session's renders.
    ``prev_view``: the previous observation's ``view_state`` (for ``view``). ``initial`` (``o:0`` only):
    ``{"session", "overview" (relative path), "overview_size", "task", "question", "notes"}``."""
    scene_rev = obs.get("scene_rev")
    rec: dict[str, Any] = {"obs": obs.get("observation_id")}
    if initial is not None:
        rec["session"] = initial.get("session")
    if tool and not obs.get("batch"):
        rec["tool"] = tool
    rec.update({"status": obs.get("status"), "scene_rev": scene_rev, "state_changed": obs.get("state_changed")})
    images = [_image(i, renders, scene_rev) for i in obs.get("images") or []]
    result = _result(tool, obs.get("result"))
    if initial is not None:
        card = obs.get("scene_card") or {}
        ext = card.get("extent") or {}
        lo, hi = ext.get("min"), ext.get("max")
        rec["scene"] = compact({"id": card.get("scene_id"), "n_points": card.get("n_points"),
                                "extent_m": [h - l for l, h in zip(lo, hi)] if lo and hi else None,
                                "box": ext or None, "units": card.get("units"), "up": card.get("up")})
        rec["task"] = initial.get("task") or None
        rec["question"] = initial.get("question") or None
        result = dict(result or {})
        fv = result.pop("first_view", None) or {}
        for k in ("agent_camera", "cutaway"):
            if fv.get(k):
                result[k] = fv[k]
        if initial.get("overview"):
            tiles = []
            for t in fv.get("tiles") or []:
                rid = str(t.get("render_id"))
                tiles.append(compact({"render_id": rid, "position": tile_position(t.get("origin")),
                                      "origin": t.get("origin"),
                                      "camera": (renders.get(rid) or {}).get("camera") or t.get("camera"),
                                      "camera_at": t.get("camera_at"), "looking": t.get("looking"),
                                      "hidden": t.get("hidden")}))
            images = [compact({"variant": "overview_2x2", "size": initial.get("overview_size"),
                               "path": initial["overview"], "tiles": tiles})]
    rec["result"] = result
    rec["created"] = obs.get("created")
    rec["warnings"] = obs.get("warnings")
    rec["error"] = _error(obs.get("error"))
    batch = obs.get("batch")
    if batch:
        by_action: dict[str, list[dict[str, Any]]] = {}
        for img in images:
            aid = (renders.get(str(img.get("render_id"))) or {}).get("action_id")
            by_action.setdefault(str(aid), []).append(img)
        entries = []
        for i, e in enumerate(batch, 1):
            t = e.get("tool")
            entries.append(compact({"index": i, "tool": t, "status": e.get("status"),
                                    "result": _result(t, e.get("result")), "error": _error(e.get("error")),
                                    "created": e.get("created"),
                                    "images": by_action.get(str(e.get("action_id"))) if e.get("action_id") else None,
                                    "reason": e.get("reason"), "code": e.get("code"),
                                    "not_shown": e.get("not_shown")}))
        rec["batch"] = entries
        rec.pop("created", None)   # each entry lists its own
    else:
        rec["images"] = images
    if initial is None:
        rec["view"] = view_delta(obs.get("view_state"), prev_view)
    else:
        rec["notes"] = initial.get("notes") or None
    if obs.get("run_status") not in (None, "RUNNING"):
        rec["run_status"] = obs.get("run_status")
    return compact(rec)


def _abs_paths(rec: dict[str, Any], root: Path) -> None:
    def fix(img: dict[str, Any]) -> None:
        if isinstance(img.get("path"), str):
            img["path"] = str((root / img["path"]).resolve())
        tiles = img.get("tiles")
        if isinstance(tiles, list):
            for t in tiles:
                if isinstance(t, dict) and isinstance(t.get("camera"), dict):
                    t["camera"] = trim_camera(t["camera"])

    def fix_entry(e: dict[str, Any], tool: str | None) -> None:
        shown = set()
        for img in e.get("images") or []:
            fix(img)
            if isinstance(img.get("camera"), dict):
                img["camera"] = trim_camera(img["camera"])
            if img.get("render_id"):
                shown.add(img["render_id"])
        res = e.get("result")
        if isinstance(res, dict):
            if "camera" in res and res.get("render_id") in shown:
                res.pop("camera")
            if tool == "storage.regenerate":
                for r in res.get("renders") or []:
                    fix(r)
                if isinstance(res.get("overview"), dict):
                    fix(res["overview"])
            if tool == "answer.final":
                res.pop("answer_path", None)

    fix_entry(rec, rec.get("tool"))
    for e in rec.get("batch") or []:
        fix_entry(e, e.get("tool"))


def stdout_form(rec: dict[str, Any], session_root: Path, full_path: Path) -> dict[str, Any]:
    """The stdout form of an observation record (module docstring)."""
    out = json.loads(json.dumps(rec))
    _abs_paths(out, Path(session_root))
    out = round_numbers(out)
    out["full"] = str(Path(full_path).resolve())
    return out


def dumps(obj: Any) -> str:
    """One line of compact JSON."""
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


__all__ = ["CAMERA_KEYS", "compact", "dumps", "record", "round_numbers", "stdout_form", "tile_position",
           "trim_camera", "view_delta"]
