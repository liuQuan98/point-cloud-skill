"""Composite first view (experimental): the tiles of ``o:0`` as normal renders.

Called by the engine for ``o:0`` when the run option ``first_view`` is ``composite_a`` or
``composite_b`` (through :meth:`point_cloud_skill.tools.ToolRegistry.first_view`); never an agent tool.

- Every tile is a normal render made by the tool layer's pipeline (agent view crop and ``cutaway: auto``, overlays)
  and registered with its own ``r:n``, camera, ID and depth buffers, so ``select.pick``, ``candidate.inspect`` and
  ``select.region`` accept it with tile-local pixels (the tile render's own pixels). No tile is attached to the
  observation on its own.
- Each view is framed by :func:`point_cloud_skill.render.framing.frame_view` (pan + dolly to 89% fill, re-measured once,
  backed off 15% if it still touches an edge). The direction never changes: layout A yaws the standard ``oblique``
  preset by 0/90/180/270 degrees about the room centre, layout B by 0/120/240 and adds the top-ortho plan tile.
- The composite (:mod:`point_cloud_skill.render.composite`) is written as the artifact ``artifacts/first_view_o0.png``
  (kind :data:`COMPOSITE_KIND`); the engine attaches it to ``o:0`` as the one image. It has no render ID.
- The agent camera becomes View 1's camera, so ``view.orbit`` continues from there.
- A task's given object (``ctx.given``) is outlined in ``overlays.GIVEN_COLOR`` (cyan, true colours inside) in
  every tile, as in every view render (:func:`~point_cloud_skill.tools.rendering.produce`); each tile reports
  ``given_visible_px`` and the result names the tiles that show it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from point_cloud_skill.contracts import Box, ErrorCode, ToolResult
from point_cloud_skill.render import cameras
from point_cloud_skill.render import composite as comp
from point_cloud_skill.render.framing import frame_view
from point_cloud_skill.render.renderer import drawable_mask
from point_cloud_skill.tools.common import camera_dict, fail
from point_cloud_skill.tools.rendering import produce, register
from point_cloud_skill.tools.view import observer_entry, observer_overlay

LAYOUTS = comp.LAYOUTS
#: Artifact kind of the composite PNG (the engine looks it up by this kind).
COMPOSITE_KIND = "first_view_composite"
COMPOSITE_NAME = "first_view_o0.png"
#: Yaw step (degrees) and number of obliques per layout.
_YAW = {"composite_a": (90.0, 4), "composite_b": (120.0, 3)}


def _hidden(r: Any) -> str:
    sides = list(r.cutaway_sides)
    parts = []
    if sides:
        parts.append(" and ".join(sides) + (" wall" if len(sides) == 1 else " walls"))
    if r.cutaway_ceiling:
        parts.append("ceiling")
    return ", ".join(parts) or "nothing"


def first_view(layout: str, ctx: Any, env: Any) -> ToolResult:
    """Render, frame and register the tiles of ``layout`` and write the composite. Returns a ``ToolResult``
    whose ``data["first_view"]`` describes the composite for the agent (tiles, render IDs, roles, bearings,
    origins, what each view hid). Raises ``ActionAborted`` (``INVALID_ARGS`` for an unknown layout,
    ``BUDGET_EXHAUSTED`` without room for one image, ``PRECONDITION_FAILED`` with nothing to draw)."""
    if layout not in _YAW:
        raise fail(ErrorCode.INVALID_ARGS, f"first_view must be one of {LAYOUTS}, got {layout!r}", False)
    if ctx.images_allowed < 1:
        raise fail(ErrorCode.BUDGET_EXHAUSTED, "no image left for the composite first view", False)
    st = ctx.state
    mask = drawable_mask(st, ctx.view.crop)
    if not mask.any():
        raise fail(ErrorCode.PRECONDITION_FAILED, "no drawable points for the first view", False)
    pts = np.asarray(st.xyz)[mask]
    box = Box(tuple(pts.min(axis=0)), tuple(pts.max(axis=0)))
    w, h = (int(v) for v in ctx.image_policy.size)
    if (w, h) != (comp.TILE_W, comp.TILE_H):
        raise fail(ErrorCode.PRECONDITION_FAILED, f"the composite needs {comp.TILE_W}x{comp.TILE_H} renders, "
                                                  f"the image policy is {w}x{h}", False)
    session = env.session(ctx)
    xyz = np.asarray(st.xyz)
    given = getattr(ctx, "given", None)
    hl = given  # the given object is outlined by produce() on every view render
    # in a run with a pose the plan views (layout B's plan tile, layout A's floor-plan locator,
    # drawn wider for its 0.4 scale) show the observer as a cyan arrow. Not the obliques: an arrow drawn on top of a
    # perspective view looks as if it stood on whatever hides the floor there. None without a pose (nothing changes).
    observer = observer_overlay(ctx, env)
    observer_loc = observer_overlay(ctx, env, scale=1.0 / comp.LOCATOR_SCALE) if observer is not None else None

    def render(cam: Any, obs: Any = None) -> tuple[np.ndarray, Any]:
        r = produce(ctx, cam, seed=env.seed, observer=obs)
        return r.images["ids"], r

    def render_plan(cam: Any) -> tuple[np.ndarray, Any]:
        return render(cam, observer)

    def render_locator(cam: Any) -> tuple[np.ndarray, Any]:
        return render(cam, observer_loc)

    def given_px(r: Any) -> int:
        return int(r.info.get("given_visible_px", 0))

    step, n = _YAW[layout]
    plan = None
    if layout == "composite_b":
        fr = frame_view(cameras.preset(st, "top", "ortho", box, width=w, height=h), render_plan, xyz)
        plan = register(ctx, session, fr.payload, [])
    base = cameras.preset(st, "oblique", None, box, width=w, height=h)
    views = []
    for k in range(n):
        fr = frame_view(cameras.orbit(base, d_yaw_deg=k * step) if k else base, render, xyz)
        views.append((fr, register(ctx, session, fr.payload, [])))
    locator = None
    if layout == "composite_a":  # not registered: shown at 0.4 scale only, never pickable
        locator = frame_view(cameras.preset(st, "top", "ortho", box, width=w, height=h), render_locator,
                             xyz).payload
    vdicts = [{"rgb": r.images["clean"], "render_id": str(r.record.render_id), "eye": r.record.camera.eye,
               "target": r.record.camera.target} for _, r in views]
    if layout == "composite_a":
        img, slots = comp.compose_a(vdicts, locator.images["clean"])
    else:
        img, slots = comp.compose_b({"rgb": plan.images["clean"], "render_id": str(plan.record.render_id)}, vdicts)
    from point_cloud_skill.runtime.artifacts import png_bytes

    ctx.write_artifact(COMPOSITE_NAME, png_bytes(img), COMPOSITE_KIND)
    v1 = views[0][1]
    ctx.set_view(camera=v1.record.camera)
    session.last_render = session.last_view = v1.record.render_id
    tiles: list[dict[str, Any]] = []
    if plan is not None:
        tiles.append({"tile": 1, "render_id": str(plan.record.render_id), "plan": True,
                      "origin": list(comp.SLOT_ORIGINS[0]), "camera": camera_dict(plan.record.camera)})
    for k, ((fr, r), s) in enumerate(zip(views, slots), 1):
        cam = r.record.camera
        tiles.append({"tile": s + 1, "render_id": str(r.record.render_id), "plan": False, "view": k,
                      "origin": list(comp.SLOT_ORIGINS[s]), **comp.view_words(cam.eye, cam.target),
                      "hidden": _hidden(r), "camera": camera_dict(cam)})
    tiles.sort(key=lambda t: t["tile"])
    if hl is not None:
        by_rid = {str(r.record.render_id): r for r in ([plan] if plan is not None else []) + [r for _, r in views]}
        for t in tiles:
            t["given_visible_px"] = given_px(by_rid[t["render_id"]])
    nt = len(tiles)
    text = (f"o:0 shows one {comp.COMPOSITE_W}x{comp.COMPOSITE_H} overview of {nt} tiles "
            f"({comp.TILE_W}x{comp.TILE_H} each), labelled with their render_id. The overview itself has no "
            f"render_id, so nothing can be picked on overview pixels: to pick, inspect or draw a region, use a "
            f"tile's render_id with tile-local pixels (overview pixel minus the tile's origin).")
    if layout == "composite_a":
        text += " The small floor plan in the centre only shows the view directions; it is not a render."
    fv_given = None
    if hl is not None:
        shown = [t["tile"] for t in tiles if t["given_visible_px"] > 0]
        fv_given = (f"{given[0]} ({given[2]}) is outlined in cyan where visible (as in every view): "
                    + (f"tiles {', '.join(str(k) for k in shown)}" if shown else "in no tile (hidden or cut away)")
                    + "; given_visible_px per tile.")
    data = {"first_view": {
        "layout": layout, "image": text, "tiles": tiles,
        "agent_camera": f"View 1 ({v1.record.render_id}); view.orbit continues from it",
        "cutaway": ("Each oblique view hides the walls nearest its camera and the ceiling ('hidden'); anything "
                    "mounted on a hidden wall is hidden with it but shows in a view from another side."),
    }}
    if fv_given is not None:
        data["first_view"]["given"] = fv_given
    if observer is not None:
        where = ""
        if plan is not None and plan.observer_drawn:
            where = f"the floor plan (tile 1, {plan.record.render_id})"
        elif locator is not None and locator.observer_drawn:
            where = "the small floor plan in the centre"
        data["observer"] = observer_entry(ctx, bool(where), where)
    renders = ([plan.record] if plan is not None else []) + [r.record for _, r in views]
    return ToolResult("ok", data=data, renders=renders)


__all__ = ["COMPOSITE_KIND", "COMPOSITE_NAME", "LAYOUTS", "first_view"]
