"""``select.*`` (except ``select.show``): previews (``prev:n``) and saved selections (``sel:n``/``obj:n``).

Previews are registered in the engine (bound to ``scene_rev``, expiring 3 observations after creation);
saving goes through a ``selection.create`` command, and the store allocates the handle.
Results report ``n_total``, ``n_active``, ``n_visible_in_last_render`` and the active points' world AABB; point
IDs are never listed in results.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from point_cloud_skill import segment
from point_cloud_skill.contracts import ErrorCode, Handle, ToolResult, WarningCode
from point_cloud_skill.render import StaleRenderError, ambiguous_pick_warning, pick
from point_cloud_skill.runtime.errors import ActionAborted
from point_cloud_skill.tools.common import (
    PARTIAL_VISIBILITY_FRACTION,
    Member,
    active_of,
    fail,
    large_membership_warning,
    member,
    membership_summary,
    parse_handle,
    r3,
    require_kind,
    v3,
    visible_mask,
)
from point_cloud_skill.tools.rendering import Session, visible_in


def selection_data(ctx: Any, session: Session, m: Member, render_id: Handle | None = None) -> dict[str, Any]:
    """Counts, AABB and visibility of a membership, plus ``PARTIAL_VISIBILITY``/``LARGE_MEMBERSHIP`` warnings.
    Visibility is measured in ``render_id`` (default: the agent's last plain view render; a highlight or isolated
    close-up shows only some memberships, so it is never the reference)."""
    ref = render_id if render_id is not None else session.last_view
    vis = visible_in(ctx, session, m.active, ref)
    data = membership_summary(ctx.state, m)
    data["n_visible_in_last_render"] = vis
    data["visibility_render"] = None if vis is None else str(ref)
    if vis is not None and m.n_active and vis < PARTIAL_VISIBILITY_FRACTION * m.n_active:
        # same form as select.grow / select.region (): what is not visible, in which render
        ctx.warn(WarningCode.PARTIAL_VISIBILITY, f"{m.handle}: {m.n_active - vis} of {m.n_active} active points are "
                                                 f"not visible in {ref} (occluded or out of view)")
    large_membership_warning(ctx, m)
    return data


def select_pick(args: dict[str, Any], ctx: Any, env: Any) -> ToolResult:
    """``select.pick``: the visible point at ``pixel`` of render ``render_id`` (exact via the ID buffer) -> a
    one-point preview. Miss -> ``empty``; an ambiguous approximate pick -> ``empty`` with ``AMBIGUOUS_PICK``."""
    rid = parse_handle(args["render_id"])
    entry = ctx.render(rid)
    ids = entry.images.get("ids") if entry.images else None
    try:
        res = pick(entry.record, ids, entry.images["depth"], list(args["pixel"]), int(args.get("radius_px", 0)),
                   state=ctx.state)
    except StaleRenderError as e:
        raise ActionAborted(e.error_info) from None
    except ValueError as e:
        raise fail(ErrorCode.INVALID_ARGS, str(e)) from None
    w = ambiguous_pick_warning(res)
    if w is not None:
        ctx.warn(w.code, w.message)
    base = {"render_id": str(rid), "pixel": list(args["pixel"]), "pick_status": res.status}
    if res.status == "miss" or res.point_id is None:
        return ToolResult("empty", data=base)
    session = env.session(ctx)
    prev = ctx.add_preview([res.point_id], {"tool": "select.pick", "args": args, "action_id": ctx.action_id,
                                            "render_ids": [str(rid)]})
    session.preview_renders[prev] = [rid]
    m = Member(prev, np.array([res.point_id], dtype=np.int64), active_of(ctx.state, np.array([res.point_id])))
    data = {"preview": str(prev), **base, "point_id": int(res.point_id), "xyz": v3(res.xyz),
            "depth_m": r3(res.depth), **selection_data(ctx, session, m, rid)}
    if res.status == "approximate":
        data["ambiguity"] = round(float(res.ambiguity), 3)
    return ToolResult("ok", data=data, created=[prev])


def _candidates(args: dict[str, Any], ctx: Any) -> tuple[list[Handle], Handle | None]:
    """``render_id + marks`` -> candidate handles (render-scoped), or ``handles`` (must be candidates)."""
    if "marks" in args:
        rid = parse_handle(args["render_id"])
        return list(ctx.resolve_marks(rid, args["marks"])), rid
    hs = [parse_handle(h) for h in args["handles"]]
    for h in hs:
        require_kind(h, ("cand",), "each handle")
    return hs, None


def select_from_candidates(args: dict[str, Any], ctx: Any, env: Any) -> ToolResult:
    """``select.from_candidates``: union of candidates (by render-scoped marks or handles) -> ``prev:n``."""
    hs, rid = _candidates(args, ctx)
    ids = np.unique(np.concatenate([np.asarray(ctx.membership(h), dtype=np.int64) for h in hs]))
    session = env.session(ctx)
    renders = [rid] if rid is not None else []
    prev = ctx.add_preview(ids, {"tool": "select.from_candidates", "args": args, "action_id": ctx.action_id,
                                 "render_ids": [str(r) for r in renders], "candidates": [str(h) for h in hs]})
    session.preview_renders[prev] = renders
    m = Member(prev, ids, active_of(ctx.state, ids))
    return ToolResult("ok", data={"preview": str(prev), "candidates": [str(h) for h in hs],
                                  **selection_data(ctx, session, m, rid)}, created=[prev])


def select_combine(args: dict[str, Any], ctx: Any, env: Any) -> ToolResult:
    """``select.combine``: ``a op b`` over all member point IDs (union/intersect/subtract) -> ``prev:n``; an empty
    result is ``status: "empty"`` and creates nothing."""
    a, b = member(ctx, args["a"]), member(ctx, args["b"])
    op = args["op"]
    fn = {"union": np.union1d, "intersect": np.intersect1d, "subtract": np.setdiff1d}[op]
    ids = fn(a.ids, b.ids).astype(np.int64)
    base = {"op": op, "a": str(a.handle), "b": str(b.handle)}
    if ids.size == 0:
        return ToolResult("empty", data={**base, "n_total": 0})
    session = env.session(ctx)
    renders = list(dict.fromkeys(session.preview_renders.get(a.handle, []) + session.preview_renders.get(b.handle, [])))
    prev = ctx.add_preview(ids, {"tool": "select.combine", "args": args, "action_id": ctx.action_id,
                                 "render_ids": [str(r) for r in renders]})
    session.preview_renders[prev] = renders
    m = Member(prev, ids, active_of(ctx.state, ids))
    return ToolResult("ok", data={"preview": str(prev), **base, **selection_data(ctx, session, m)}, created=[prev])


#: ``select.grow`` default radius (metres).
GROW_DEFAULT_RADIUS_M = 1.0
_MEMBER_KINDS = ("sel", "obj", "prev", "cand")


def _union(ctx: Any, raw: list[Any], what: str) -> tuple[list[Member], np.ndarray]:
    hs = list(dict.fromkeys(parse_handle(h) for h in raw))
    for h in hs:
        require_kind(h, _MEMBER_KINDS, f"each {what} handle")
    ms = [member(ctx, h) for h in hs]
    ids = np.unique(np.concatenate([m.ids for m in ms])).astype(np.int64) if ms else np.zeros(0, np.int64)
    return ms, ids


def select_grow(args: dict[str, Any], ctx: Any, env: Any) -> ToolResult:
    """``select.grow``: seeded region growing from the union of the ``seeds`` memberships, competing with the
    union of the ``negative`` memberships, within ``max_radius_m`` (default 1 m) of the seeds -> ``prev:n``. The
    result is geometric, so it may include points occluded in every render: ``n_not_visible_in_last_render`` reports
    them and ``PARTIAL_VISIBILITY`` fires whenever any are not visible. Seeds without active points ->
    ``PRECONDITION_FAILED``; nothing grown beyond the negatives -> ``empty``."""
    seeds_m, seeds = _union(ctx, args["seeds"], "seeds")
    neg_m, neg = _union(ctx, args.get("negative", []), "negative")
    seeds_active = active_of(ctx.state, seeds)
    if seeds_active.size == 0:
        raise fail(ErrorCode.PRECONDITION_FAILED, "the seeds have no active points (all deleted)", retryable=False)
    radius = float(args.get("max_radius_m", GROW_DEFAULT_RADIUS_M))
    ctx.check_cancel()
    ids = segment.grow(ctx.state, seeds_active, neg if neg.size else None, radius, seed=env.seed)
    ctx.check_cancel()
    base = {"seeds": [str(m.handle) for m in seeds_m], "negative": [str(m.handle) for m in neg_m],
            "max_radius_m": radius, "n_seed_points": int(seeds_active.size)}
    if ids.size == 0:
        return ToolResult("empty", data={**base, "n_total": 0})
    session = env.session(ctx)
    renders = list(dict.fromkeys(r for m in seeds_m for r in session.preview_renders.get(m.handle, [])))
    prev = ctx.add_preview(ids, {"tool": "select.grow", "args": args, "action_id": ctx.action_id,
                                 "render_ids": [str(r) for r in renders]})
    session.preview_renders[prev] = renders
    m = Member(prev, ids, active_of(ctx.state, ids))
    data = {"preview": str(prev), **base, **selection_data(ctx, session, m)}
    vis = data["n_visible_in_last_render"]
    data["n_not_visible_in_last_render"] = None if vis is None else m.n_active - vis
    if vis is not None and PARTIAL_VISIBILITY_FRACTION * m.n_active <= vis < m.n_active:
        ctx.warn(WarningCode.PARTIAL_VISIBILITY, f"{prev}: {m.n_active - vis} of {m.n_active} grown points are not "
                                                 f"visible in {data['visibility_render']} (occluded or out of view)")
    return ToolResult("ok", data=data, created=[prev])


#: ``select.region snap: "candidates"``: a candidate qualifies when at least this fraction of its visible pixels in
#: the render lie inside the region ...
REGION_SNAP_FRACTION = 0.6
#: ... and it has at least this many visible pixels in the render.
REGION_SNAP_MIN_PIXELS = 20


def _in_bounds(xy: list[int], w: int, h: int, what: str) -> None:
    x, y = int(xy[0]), int(xy[1])
    if not (0 <= x < w and 0 <= y < h):
        raise fail(ErrorCode.INVALID_ARGS, f"{what} {[x, y]} outside the {w}x{h} image")


def region_mask(width: int, height: int, box: list[int] | None = None,
                polygon: list[list[int]] | None = None) -> np.ndarray:
    """bool[height, width]: the pixels of an image-space region (``select.region``).

    Pixels are zero-based ``[x, y]`` (origin top-left, the ``select.pick`` convention). ``box = [x0, y0, x1, y1]``
    covers pixels ``x0..x1`` and ``y0..y1`` inclusive (``x0 < x1``, ``y0 < y1``). ``polygon`` (3-16 vertices, may
    self-intersect) covers the pixels whose index lies inside it by the even-odd rule, plus the pixels exactly on an
    edge, so a polygon through a box's four corners covers exactly that box. Every vertex/corner must lie inside the
    image. Raises ``ActionAborted(INVALID_ARGS)`` for a degenerate box, a polygon whose vertices are all collinear,
    or out-of-bounds pixels."""
    if (box is None) == (polygon is None):
        raise fail(ErrorCode.INVALID_ARGS, "give exactly one of box or polygon")
    out = np.zeros((height, width), dtype=bool)
    if box is not None:
        x0, y0, x1, y1 = (int(v) for v in box)
        if not (x0 < x1 and y0 < y1):
            raise fail(ErrorCode.INVALID_ARGS, f"box needs x0 < x1 and y0 < y1, got {[x0, y0, x1, y1]}")
        _in_bounds([x0, y0], width, height, "box corner")
        _in_bounds([x1, y1], width, height, "box corner")
        out[y0:y1 + 1, x0:x1 + 1] = True
        return out
    v = np.asarray(polygon, dtype=np.int64).reshape(-1, 2)
    if not 3 <= len(v) <= 16:
        raise fail(ErrorCode.INVALID_ARGS, f"polygon needs 3-16 vertices, got {len(v)}")
    for p in v.tolist():
        _in_bounds(p, width, height, "polygon vertex")
    d = v[1:] - v[0]
    if not np.any(d[:, None, 0] * d[None, :, 1] - d[:, None, 1] * d[None, :, 0] != 0):
        raise fail(ErrorCode.INVALID_ARGS, "polygon vertices are all collinear (no area)")
    lo, hi = v.min(axis=0), v.max(axis=0)
    ys, xs = np.mgrid[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1]
    X, Y = xs.astype(np.float64), ys.astype(np.float64)
    inside = np.zeros(X.shape, dtype=bool)
    edge = np.zeros(X.shape, dtype=bool)
    for (xi, yi), (xj, yj) in zip(v.tolist(), np.roll(v, -1, axis=0).tolist()):
        if yi != yj:  # even-odd crossing of a ray towards +x (half-open in y)
            cross = (yi > Y) != (yj > Y)
            x_at = xi + (xj - xi) * (Y - yi) / (yj - yi)
            inside ^= cross & (X < x_at)
        on = ((xj - xi) * (ys - yi) - (yj - yi) * (xs - xi) == 0) & \
             (xs >= min(xi, xj)) & (xs <= max(xi, xj)) & (ys >= min(yi, yj)) & (ys <= max(yi, yj))
        edge |= on
    out[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1] = inside | edge
    return out


def _snap_candidates(ctx: Any, env: Any, ids_buf: np.ndarray, hit: np.ndarray) -> tuple[list[Any], np.ndarray]:
    """Fine candidates (``candidate.propose`` scale ``fine``, whole scene, same seed and caches) whose visible pixels
    in this render lie >= 60% inside the region (>= 20 visible pixels). Returns (the qualifying fine-set indices, or
    their ``ps:n/c:k`` handles when the agent view's active set is that same fine set; the union of their active
    point IDs)."""
    st = ctx.state
    ctx.check_cancel()
    ps = segment.propose(st, "fine", seed=env.seed, cache=env.disk_cache())
    ctx.check_cancel()
    n = len(np.asarray(st.xyz))
    shown = ids_buf[ids_buf >= 0]
    cnt_all = np.bincount(shown, minlength=n)
    cnt_in = np.bincount(hit, minlength=n)
    keep = []
    for c in ps.candidates:
        tot = int(cnt_all[c.ids].sum()) if c.ids.size else 0
        if tot >= REGION_SNAP_MIN_PIXELS and int(cnt_in[c.ids].sum()) >= REGION_SNAP_FRACTION * tot:
            keep.append(c)
    if not keep:
        return [], np.zeros(0, np.int64)
    ids = active_of(st, np.unique(np.concatenate([c.ids for c in keep])))
    labels: list[Any] = [int(c.index) for c in keep]
    active_set = ctx.view.proposal_set
    if active_set is not None:
        try:
            entry = ctx.proposal_set(active_set)
        except ActionAborted:
            entry = None
        if entry is not None and entry.cache_key == ps.cache_key:
            labels = [str(Handle("ps", entry.handle.n, "c", k)) for k in labels]
    return labels, ids


def select_region(args: dict[str, Any], ctx: Any, env: Any) -> ToolResult:
    """``select.region``: an image-space ``box`` or ``polygon`` on render ``render_id`` ->
    ``prev:n``.

    - ``snap: "none"`` (default): every point that is the visible hit (the render's ID buffer) of a pixel inside the
      region. Occluded points are never included.
    - ``snap: "candidates"``: the fine candidates (``candidate.propose`` scale ``fine``, incl. object-sized plane
      parts) with >= 20 visible pixels in the render, >= 60% of them inside the region; the selection is the union of
      their full (active) point sets, so it may include points occluded in this render
      (``n_not_visible_in_last_render``, ``PARTIAL_VISIBILITY``). No candidate qualifies -> the snap-none result,
      ``fallback: true``.

    No visible pixel inside the region -> ``empty``. Point IDs are never listed in the result."""
    rid = parse_handle(args["render_id"])
    entry = ctx.render(rid)  # UNKNOWN_HANDLE / STALE_RENDER
    ids_buf = entry.images.get("ids") if entry.images else None
    cam = entry.record.camera
    if ids_buf is None or ids_buf.shape != (cam.height, cam.width):  # never for engine renders
        raise fail(ErrorCode.INTERNAL, f"{rid}: no ID buffer matching its camera", False, ["view.preset"])
    kind = "box" if "box" in args else "polygon"
    mask = region_mask(cam.width, cam.height, args.get("box"), args.get("polygon"))
    snap = args.get("snap", "none")
    sub = ids_buf[mask]
    hit = sub[sub >= 0].astype(np.int64)
    where = f"the {kind} on {rid}"
    base: dict[str, Any] = {"render_id": str(rid), "region": kind, "snap": snap, "n_visible_px": int(hit.size)}
    if hit.size == 0:
        return ToolResult("empty", data={**base, "n_total": 0, "text": f"No visible point inside {where}."})
    visible_ids = np.unique(hit)
    session = env.session(ctx)
    prov: dict[str, Any] = {"tool": "select.region", "args": args, "action_id": ctx.action_id,
                            "render_ids": [str(rid)]}
    labels: list[Any] = []
    fallback = False
    ids = visible_ids
    if snap == "candidates":
        labels, snapped = _snap_candidates(ctx, env, ids_buf, hit)
        if snapped.size:
            ids = snapped
            prov["candidates"] = [str(x) for x in labels]
        else:
            fallback = True
    prev = ctx.add_preview(ids, prov)
    session.preview_renders[prev] = [rid]
    m = Member(prev, ids, active_of(ctx.state, ids))
    n = m.n_active
    # visible in this render: an ID-buffer hit anywhere in it (every snap-none point is one), or visible by the
    # shared depth-tolerance test (points behind a splat on the same surface)
    shown = np.isin(m.active, np.unique(ids_buf[ids_buf >= 0]))
    vis_mask = visible_mask(ctx.state, entry.record, ids_buf, entry.images["depth"], m.active,
                            session.restricted.get(rid)) if "depth" in entry.images else np.zeros(n, bool)
    vis = int(np.count_nonzero(shown | vis_mask))
    hidden = n - vis
    data: dict[str, Any] = {"preview": str(prev), **base, **membership_summary(ctx.state, m),
                            "n_visible_in_last_render": vis, "visibility_render": str(rid)}
    large_membership_warning(ctx, m)
    if snap == "candidates":
        data["fallback"] = fallback
    if snap == "candidates" and not fallback:
        key = "candidates" if isinstance(labels[0], str) else "candidate_ids"
        data[key] = labels
        data["n_not_visible_in_last_render"] = hidden
        if hidden:
            ctx.warn(WarningCode.PARTIAL_VISIBILITY, f"{prev}: {hidden} of {n} snapped points are not visible in "
                                                     f"{rid} (occluded or out of view)")
        k = len(labels)
        what = f"{k} fine candidate{'s' if k != 1 else ''}"
        if key == "candidate_ids":
            what += " (fine-set ids; candidate.propose fine gives them as ps:n/c:k)"
        data["text"] = (f"Selected {n} points: the whole of {what} lying >=60% inside {where}"
                        + (f"; {hidden} of them not visible in {rid}." if hidden else "."))
    elif fallback:
        data["text"] = (f"No fine candidate lies >=60% inside {where}, so the selection is the {n} visible points "
                        f"inside it ({hit.size} pixels).")
    else:
        data["text"] = f"Selected the {n} visible points inside {where} ({hit.size} pixels)."
    return ToolResult("ok", data=data, created=[prev])


def select_save(args: dict[str, Any], ctx: Any, env: Any) -> ToolResult:
    """``select.save``: a preview or candidate -> ``sel:n`` (or ``obj:n`` with ``label``; confidence default 0.5)
    through one ``selection.create`` command. Saving bumps ``membership_rev`` only, so renders stay fresh."""
    src = parse_handle(args["source"])
    require_kind(src, ("prev", "cand"), "source")
    m = member(ctx, src)
    session = env.session(ctx)
    renders = session.preview_renders.get(src, [])
    labelled = "label" in args
    payload: dict[str, Any] = {"kind": "obj" if labelled else "sel", "ids": [int(i) for i in m.ids],
                               "name": args["name"],
                               "provenance": {"tool": "select.save", "args": dict(args), "action_id": ctx.action_id,
                                              "render_ids": [str(r) for r in renders]}}
    notes: dict[str, Any] = {}
    if labelled:
        payload.update(label=args["label"], confidence=float(args.get("confidence", 0.5)),
                       evidence=[str(r) for r in renders])
    elif "confidence" in args:
        notes["note"] = "confidence is ignored without a label (sel:n has no confidence)"
    res = ctx.submit("selection.create", payload)
    h = res.created[0]
    saved = Member(h, m.ids, m.active)
    data = {"saved": str(h), "source": str(src), "name": args["name"], **selection_data(ctx, session, saved)}
    if labelled:
        data.update(label=args["label"], confidence=payload["confidence"])
    data.update(notes)
    return ToolResult("ok", data=data, created=list(res.created), state_changed=True)
