"""``edit.*`` (destructive; edit flag only) and ``answer.final``.

Edits are single commands through ``ctx.submit``, which asks for approval (``points.transform``/``points.delete``),
checks cancellation right before the commit and commits atomically. A failed or denied edit commits nothing.
``answer.final`` validates the grounding handles; the engine then writes the grounding artifacts and ``answer.json``
and ends the run.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from point_cloud_skill.contracts import ErrorCode, Handle, ToolResult
from point_cloud_skill.tools.common import (
    fail,
    member,
    parse_handle,
    r3,
    require_active,
    require_kind,
    resolve_frame,
    translate_to_world,
    v3,
)
from point_cloud_skill.tools.rendering import check_images, fresh_state, produce, register

MEMBERSHIP_KINDS = frozenset({"selection.create", "selection.delete", "selection.rename", "object.label"})
UNDO_BOUND = 32


def _saved(ctx: Any, raw: str, what: str = "handle") -> Handle:
    """The ``sel``/``obj`` handle an edit acts on. The task's given selection is read-only: an edit naming
    it directly is ``PRECONDITION_FAILED``."""
    h = parse_handle(raw)
    require_kind(h, ("sel", "obj"), what, ErrorCode.PRECONDITION_FAILED, suggested=["select.save"])
    given = getattr(ctx, "given", None)
    if given is not None and h == given[0]:
        raise fail(ErrorCode.PRECONDITION_FAILED, f"{h} is given by the task and read-only; save your own "
                                                  f"selection to edit", False, ["select.save"])
    return h


def edit_transform(args: dict[str, Any], ctx: Any, env: Any) -> ToolResult:
    """``edit.transform``: rotate the active points of a saved selection about ``pivot`` (world; default their
    centroid) by ``rotate_z_deg`` (counter-clockwise seen from above), then translate by ``translate`` expressed
    in ``frame`` (camera frames are converted to world here; metres). One approved ``points.transform`` command;
    ``before``/``after`` renders come from the same agent camera. Every selection sharing the moved points follows
    them (``affected_selections``)."""
    h = _saved(ctx, args["handle"])
    m = member(ctx, h)
    require_active(m)
    want = list(args.get("variants") or ["after"])
    check_images(ctx, len(want))
    fr = resolve_frame(ctx, args.get("frame", "world"))
    t = translate_to_world(fr, args.get("translate", (0.0, 0.0, 0.0)))
    rot = float(args.get("rotate_z_deg", 0.0))
    if not np.any(np.abs(t) > 0) and rot % 360.0 == 0.0:
        raise fail(ErrorCode.INVALID_ARGS, "the transform is a no-op (zero translation and rotation)", False)
    pivot = (np.asarray(args["pivot"], dtype=np.float64) if "pivot" in args
             else np.asarray(ctx.state.xyz)[m.active].mean(axis=0))
    cam = ctx.view.camera
    session = env.session(ctx)
    before = produce(ctx, cam, main="before", use_marks=False, seed=env.seed) if "before" in want else None
    payload = {"handle": str(h), "translate": [float(v) for v in t], "rotate_z_deg": rot,
               "pivot": [float(v) for v in pivot], "frame": "world"}
    res = ctx.submit("points.transform", payload)
    renders = []
    if before is not None:
        renders.append(register(ctx, session, before, ["before"]).record)
    after = None
    if "after" in want:
        after = register(ctx, session, produce(ctx, cam, main="after", use_marks=False, state=fresh_state(ctx), seed=env.seed),
                         ["after"])
        renders.append(after.record)
    data = {"moved": str(h), "n_moved": m.n_active, "scene_rev": res.new_rev,
            "affected_selections": [str(a) for a in res.affected_selections], "translate_world": v3(t),
            "rotate_z_deg": rot, "pivot": v3(pivot), "frame": fr.wire,
            "render_ids": [str(r.render_id) for r in renders]}
    return ToolResult("ok", data=data, renders=renders, state_changed=True)


def edit_delete(args: dict[str, Any], ctx: Any, env: Any) -> ToolResult:
    """``edit.delete``: deactivate the active points of a saved selection (undoable; IDs are never renumbered).
    One approved ``points.delete`` command."""
    h = _saved(ctx, args["handle"])
    m = member(ctx, h)
    require_active(m)
    res = ctx.submit("points.delete", {"handle": str(h)})
    return ToolResult("ok", data={"deleted": str(h), "n_deleted": m.n_active, "scene_rev": res.new_rev,
                                  "affected_selections": [str(a) for a in res.affected_selections]},
                      state_changed=True)


def _undo_top(ctx: Any) -> tuple[bool, str | None]:
    """``(known, kind)`` of the store's most recent undoable command, via ``ToolContext.undo_top``. ``known`` is
    False when the store cannot report it."""
    return getattr(ctx, "undo_top", (False, None))


def edit_undo(args: dict[str, Any], ctx: Any, env: Any) -> ToolResult:
    """``edit.undo``: revert the most recent geometry edit (``points.transform``/``points.delete``); increments
    ``scene_rev``. Refuses (``PRECONDITION_FAILED``) when the most recent undoable change is a selection command,
    so an undo never silently drops a saved selection."""
    known, top = _undo_top(ctx)
    if known and top is None:
        raise fail(ErrorCode.PRECONDITION_FAILED, "nothing to undo", False)
    if known and top in MEMBERSHIP_KINDS:
        raise fail(ErrorCode.PRECONDITION_FAILED, f"the most recent change is a selection command ({top}), not a "
                                                  f"geometry edit; nothing to undo", False)
    res = ctx.submit("undo", {})
    return ToolResult("ok", data={"reverted": top, "scene_rev": res.new_rev,
                                  "affected_selections": [str(a) for a in res.affected_selections]},
                      state_changed=True)


def answer_final(args: dict[str, Any], ctx: Any, env: Any) -> ToolResult:
    """``answer.final``: check the grounding handles and that an empty grounding comes with ``limitations``. A saved
    ``sel``/``obj`` grounds as is; a preview ``prev:n`` or candidate ``ps:n/c:k`` is first saved as ``sel:n`` (one
    ``selection.create`` command each, provenance ``answer.final``). The engine finalises with
    the resolved handles (``data["resolved_grounding"]``) and rolls the saves back if finalisation fails.
    ``cleanup`` (default false) is echoed in the result: the host deletes the session's files after recording."""
    grounding = args["grounding"]
    if not grounding and not args["limitations"].strip():
        raise fail(ErrorCode.INVALID_ARGS, "an answer without grounding needs limitations saying why", True)
    resolved: list[dict[str, Any]] = []
    created: list[Handle] = []
    for i, g in enumerate(grounding, 1):
        h = parse_handle(g["handle"])
        require_kind(h, ("sel", "obj", "prev", "cand"), f"grounding {i} handle", ErrorCode.PRECONDITION_FAILED,
                     suggested=["select.save"])
        m = member(ctx, h)
        if h.kind in ("sel", "obj"):
            resolved.append({"handle": str(h), "role": g["role"]})
            continue
        res = ctx.submit("selection.create", {
            "kind": "sel", "ids": [int(x) for x in m.ids], "name": f"answer_{g['role']}_{i}",
            "provenance": {"tool": "answer.final", "args": {"source": str(h)}, "action_id": ctx.action_id,
                           "render_ids": []}})
        new = res.created[0]
        created.append(new)
        resolved.append({"handle": str(new), "role": g["role"], "source": str(h)})
    return ToolResult("ok", data={"final": True, "abstain": bool(args.get("abstain", False)),
                                  "n_grounding": len(grounding), "confidence": r3(args["confidence"]),
                                  "cleanup": bool(args.get("cleanup", False)), "resolved_grounding": resolved},
                      created=created, state_changed=bool(created))
