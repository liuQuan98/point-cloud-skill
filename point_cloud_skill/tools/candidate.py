"""``candidate.*``: proposal sets registered as ``ps:n``, inspection close-ups and the hierarchy.

A proposal set is immutable and bound to the ``scene_rev`` it was made in (the engine checks freshness). Its
engine entry carries ``meta``: ``primary`` (the candidates marked by default), ``children`` links (coarse, planes),
algorithm, version, seed and membership hash; the memberships are written to ``artifacts/ps_<n>.npz`` by the
engine. Candidate ``k`` starts at 1.

``scale: "mask3d"`` registers the session's Mask3D instance masks (cached, computed on a miss) as a
flat set instead (``ToolEnv.mask3d``, a :class:`point_cloud_skill.segment.mask3d_proposals.Mask3DSource`); its meta adds
``mask3d`` (scores, file rows, and the predicted classes in the ``labels`` mode).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from point_cloud_skill import segment
from point_cloud_skill.contracts import Box, ErrorCode, Handle, ToolResult
from point_cloud_skill.runtime.context import membership_hash
from point_cloud_skill.tools.common import (
    bbox_of,
    camera_dict,
    fail,
    frame_camera,
    member,
    parse_handle,
    planarity,
    r3,
    require_kind,
    v3,
)
from point_cloud_skill.tools.rendering import render, tint_name, visible_in

#: ``candidate.children`` lists at most this many children.
MAX_CHILDREN_LISTED = 24


def _region(args: dict[str, Any], ctx: Any) -> tuple[Any, dict[str, Any] | None]:
    """``region`` arg -> (``segment.propose`` region, result description). A box is ``world`` metres with
    ``min <= max``; a handle is a membership (``sel``/``obj``/``prev``/``ps:n/c:k``) whose active points bound the
    run."""
    if "region" not in args:
        return None, None
    r = args["region"]
    if isinstance(r, dict):
        lo, hi = np.asarray(r["min"], float), np.asarray(r["max"], float)
        if np.any(lo > hi):
            raise fail(ErrorCode.INVALID_ARGS, f"region box needs min <= max on every axis, got {r}")
        return Box(tuple(lo), tuple(hi)), {"box": {"min": v3(lo), "max": v3(hi)}}
    h = parse_handle(r)
    require_kind(h, ("sel", "obj", "prev", "cand"), "region handle")
    m = member(ctx, h)
    if m.n_active == 0:
        raise fail(ErrorCode.PRECONDITION_FAILED, f"region {h} has no active points (all deleted)", False)
    return m.active, {"handle": str(h), "n_active": m.n_active}


def candidate_propose(args: dict[str, Any], ctx: Any, env: Any) -> ToolResult:
    """``candidate.propose``: run the proposal pipeline at ``scale`` on the active points (deterministic for the
    geometry, colour, parameters, region and seed), register the set as ``ps:n``, make it the view's active set and
    return one marked render of the current agent camera. ``region`` (a world box or a membership handle) restricts the
    whole run to the active points inside it, for local zoom-ins; points outside are in no candidate.
    ``scale: "mask3d"`` uses the run's cached Mask3D masks instead of the pipeline (:func:`_propose_mask3d`)."""
    if ctx.images_allowed < 1:
        raise fail(ErrorCode.BUDGET_EXHAUSTED, "no image left for this observation", False)
    st = ctx.state
    if not np.asarray(st.active).any():
        raise fail(ErrorCode.PRECONDITION_FAILED, "no active points to propose on", False)
    region, region_info = _region(args, ctx)
    scale = args["scale"]
    if scale == "mask3d":
        return _propose_mask3d(ctx, env, region, region_info)
    ctx.check_cancel()
    ps = segment.propose(st, scale, region=region, seed=env.seed, cache=env.disk_cache())
    ctx.check_cancel()
    if len(ps) == 0:
        data: dict[str, Any] = {"scale": scale, "n_candidates": 0}
        if region_info is not None:
            data["region"] = region_info
            data["note"] = "no active points inside the region"
        return ToolResult("empty", data=data)
    cands = {c.index: c.ids for c in ps.candidates}
    cached = ctx.proposal_cache.get(ps.cache_key)  # raises INTERNAL on a corrupt entry
    if cached is None:
        ctx.proposal_cache.put(ps.cache_key, cands)
    elif any(membership_hash(cached[k]) != membership_hash(v) for k, v in cands.items()) or len(cached) != len(cands):
        raise fail(ErrorCode.INTERNAL, f"proposal cache {ps.cache_key[:12]}: recomputed memberships differ from "
                                       f"the cached ones", False)
    meta = {"algorithm": ps.algorithm, "version": ps.version, "scale": ps.scale, "seed": ps.seed,
            "membership_hash": ps.membership_hash, "primary": list(ps.primary),
            "children": {str(c.index): list(c.children) for c in ps.candidates if c.children},
            "levels": {c.index: c.level for c in ps.candidates} if scale == "coarse" else {}}
    if region_info is not None:
        meta["region"] = ps.params.get("region")
    h = ctx.register_proposal_set(cands, cache_key=ps.cache_key, meta=meta)
    ctx.set_view(proposal_set=h)
    r = render(ctx, env.session(ctx), ctx.view.camera, show=["marked"], seed=env.seed)
    data = {"proposal_set": str(h), "scale": scale, "n_candidates": len(ps), "n_primary": len(ps.primary),
            "render_id": str(r.record.render_id), **r.info}
    if region_info is not None:
        data["region"] = {**region_info, "n_points": ps.n_points}
    return ToolResult("ok", data=data, created=[h], renders=[r.record])


#: ``candidate.propose scale:"mask3d"`` lists at most this many candidates (score order) in its result.
MAX_MASK3D_LISTED = 24


def _propose_mask3d(ctx: Any, env: Any, region: Any, region_info: dict[str, Any] | None) -> ToolResult:
    """``scale: "mask3d"``: the run's cached Mask3D masks above the score
    threshold, mapped to the active point IDs (through the scene intervention's ``id_map`` if any), restricted to
    ``region``, ordered by score (``c:1`` = highest). Registered and marked like every proposal set; a flat set
    (``candidate.children`` is empty). Predicted class names appear only in the ``labels`` condition."""
    from point_cloud_skill.segment.mask3d_proposals import Mask3DError, mask3d_candidates

    from point_cloud_skill.segment.mask3d import CHECK_HINT

    src = getattr(env, "mask3d", None)
    if src is None or src.mode == "off":
        raise fail(ErrorCode.PRECONDITION_FAILED, f"scale mask3d is not set up for this session ({CHECK_HINT}); use "
                                                  f"planes, fine, coarse or components", False, ["candidate.propose"])
    if hasattr(src, "ensure"):
        ctx.check_cancel()
        src.ensure()  # a lazy source finds or computes its masks now (once)
    if src.masks is None:
        why = src.reason or "no masks"
        if CHECK_HINT not in why:
            why = f"{why}; {CHECK_HINT}"
        raise fail(ErrorCode.PRECONDITION_FAILED, f"scale mask3d is unavailable: {why}; use planes, fine, coarse or "
                                                  f"components", False, ["candidate.propose"])
    st = ctx.state
    try:
        rkey, rmask = segment.resolve_region(st, region)
    except ValueError as e:
        raise fail(ErrorCode.INVALID_ARGS, str(e)) from None
    ctx.check_cancel()
    try:
        mc = mask3d_candidates(src.masks, st, score_min=src.score_min, region_mask=rmask, region_key=rkey,
                               id_map=src.id_map)
    except Mask3DError as e:
        raise fail(ErrorCode.PRECONDITION_FAILED, f"scale mask3d is unavailable: {e}", False) from None
    labels = src.labels_visible
    base: dict[str, Any] = {"scale": "mask3d", "score_min": round(mc.score_min, 3)}
    if not mc.candidates:
        data = {**base, "n_candidates": 0,
                "note": f"no Mask3D mask with score >= {mc.score_min:g} has active points"
                        + (" inside the region" if region_info is not None else "")}
        if region_info is not None:
            data["region"] = region_info
        return ToolResult("empty", data=data)
    cached = ctx.proposal_cache.get(mc.cache_key)
    if cached is None:
        ctx.proposal_cache.put(mc.cache_key, mc.candidates)
    elif len(cached) != len(mc.candidates) or any(membership_hash(cached[k]) != membership_hash(v)
                                                  for k, v in mc.candidates.items()):
        raise fail(ErrorCode.INTERNAL, f"proposal cache {mc.cache_key[:12]}: recomputed memberships differ from "
                                       f"the cached ones", False)
    # bundle proposal files carry no scores: no score is shown then
    scored = bool(src.masks.meta.get("scores_known", True))
    m3d: dict[str, Any] = {"scores": {str(k): s for k, s in mc.scores.items()} if scored else {},
                           "rows": {str(k): r for k, r in mc.rows.items()}, "labels_visible": labels}
    if labels:
        m3d["classes"] = {str(k): src.masks.label_name(mc.rows[k]) for k in mc.candidates}
    meta = {"algorithm": "mask3d", "version": src.masks.meta.get("format"), "scale": "mask3d", "seed": None,
            "checkpoint_id": src.masks.checkpoint_id, "score_min": mc.score_min, "primary": list(mc.primary),
            "children": {}, "levels": {}, "mask3d": m3d}
    if rkey is not None:
        meta["region"] = rkey
    h = ctx.register_proposal_set(mc.candidates, cache_key=mc.cache_key, meta=meta)
    ctx.set_view(proposal_set=h)
    r = render(ctx, env.session(ctx), ctx.view.camera, show=["marked"], seed=env.seed)
    listed = []
    for k in sorted(mc.candidates)[:MAX_MASK3D_LISTED]:
        e: dict[str, Any] = {"handle": str(Handle("ps", h.n, "c", k)), "n": int(mc.candidates[k].size)}
        if scored:
            e["score"] = round(mc.scores[k], 3)
        if labels:
            e["predicted_class"] = m3d["classes"][str(k)]
        listed.append(e)
    n = len(mc.candidates)
    if scored:
        what = "score and predicted_class are" if labels else "scores are"
        text = (f"The learned segmenter Mask3D proposed {n} candidate masks (score >= {mc.score_min:g}), numbered "
                f"by score. Each {what} a model prediction, not ground truth; masks can be wrong or merge objects, "
                f"so inspect before trusting them.")
    else:
        base.pop("score_min", None)
        what = " (predicted_class is a model prediction too)" if labels else ""
        text = (f"The learned segmenter Mask3D proposed {n} candidate masks (precomputed, no scores), numbered in "
                f"file order. They are model predictions{what}, not ground truth; masks can be wrong or merge "
                f"objects, so inspect before trusting them.")
    data = {"proposal_set": str(h), **base, "n_candidates": n, "n_primary": len(mc.primary),
            "render_id": str(r.record.render_id), **r.info, "candidates": listed, "text": text}
    if n > MAX_MASK3D_LISTED:
        data["candidates_note"] = (f"first {MAX_MASK3D_LISTED} of {n} candidates listed"
                                   + (" (by score)" if scored else ""))
    if region_info is not None:
        data["region"] = {**region_info, "n_points": int(np.count_nonzero(np.asarray(st.active) & rmask))}
    return ToolResult("ok", data=data, created=[h], renders=[r.record])


def _mask3d_extra(ctx: Any, h: Handle) -> dict[str, Any]:
    """``score`` (and ``predicted_class`` in the labels condition) of a Mask3D candidate; {} for anything else."""
    if not (h.kind == "ps" and h.is_candidate):
        return {}
    m3d = ctx.proposal_set(h).meta.get("mask3d")
    if not m3d:
        return {}
    k = str(h.sub_n)
    out: dict[str, Any] = {}
    if k in m3d.get("scores", {}):
        out["score"] = round(float(m3d["scores"][k]), 3)
    if m3d.get("labels_visible") and k in m3d.get("classes", {}):
        out["predicted_class"] = m3d["classes"][k]
    return out


def _stats(ctx: Any, ids: np.ndarray, n_total: int) -> dict[str, Any]:
    pts = np.asarray(ctx.state.xyz)[ids]
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    return {"n": int(ids.size), "n_total": n_total, "size_m": v3(hi - lo), "centroid": v3(pts.mean(axis=0)),
            "z_range": [r3(lo[2]), r3(hi[2])], "planarity": round(planarity(pts), 3)}


#: ``stats[h].tint`` of an isolated close-up of one membership (drawn without tint).
TRUE_COLOURS = "none (true colours)"


def candidate_inspect(args: dict[str, Any], ctx: Any, env: Any) -> ToolResult:
    """``candidate.inspect``: per handle ``n`` (active), size, centroid, z-range, planarity and the visible fraction
    in the render the marks came from (else the agent's last plain view render); plus one highlighted close-up framing the
    union of active points, from the same viewing direction (``mode: isolated`` draws only the members; with one
    handle it is drawn in its true colours, ``tint`` "none (true colours)"). The close-up does not move the agent
    camera."""
    session = env.session(ctx)
    if "marks" in args:
        ref: Handle | None = parse_handle(args["render_id"])
        handles = list(ctx.resolve_marks(ref, args["marks"]))
        base = ctx.render(ref).record.camera
    else:
        handles = [parse_handle(h) for h in args["handles"]]
        ref = session.last_view   # never a highlight / isolated close-up ()
        base = ctx.view.camera
    handles = list(dict.fromkeys(handles))
    members = [member(ctx, h) for h in handles]
    union = np.unique(np.concatenate([m.active for m in members]))
    if union.size == 0:
        raise fail(ErrorCode.PRECONDITION_FAILED, "the inspected memberships have no active points", False)
    mode = args.get("mode", "context")
    # an isolated close-up of one membership draws it alone in its true colours (the tint only distorts them)
    true_colours = mode == "isolated" and len(members) == 1
    stats: dict[str, Any] = {}
    for i, m in enumerate(members):
        tint = TRUE_COLOURS if true_colours else tint_name(i)
        if m.n_active == 0:
            stats[str(m.handle)] = {"n": 0, "n_total": m.n_total, "tint": tint}
            continue
        s = _stats(ctx, m.active, m.n_total)
        vis = visible_in(ctx, session, m.active, ref)
        s["visible_fraction"] = None if vis is None else r3(vis / m.n_active)
        s["tint"] = tint
        s.update(_mask3d_extra(ctx, m.handle))
        stats[str(m.handle)] = s
    lo, hi = bbox_of(ctx.state, union)
    cam = frame_camera(base, lo, hi)
    r = render(ctx, session, cam, show=["highlight"], main="highlight",
               highlight=[(m.handle, m.active) for m in members],
               isolated=mode == "isolated", seed=env.seed, tint=not true_colours)
    return ToolResult("ok", data={"stats": stats, "visible_in": None if ref is None else str(ref), "mode": mode,
                                  "render_id": str(r.record.render_id), "camera": camera_dict(cam), **r.info},
                      renders=[r.record])


def candidate_children(args: dict[str, Any], ctx: Any, env: Any) -> ToolResult:
    """``candidate.children``: the direct children of ``ps:n/c:k`` in its set's hierarchy (planes sets: a vertical
    plane's flush parts such as boards or panels; coarse sets: merge_loose
    -> merge_tight -> fine). Flat sets have none (``empty``). No render."""
    h = parse_handle(args["handle"])
    require_kind(h, ("cand",), "handle")
    entry = ctx.proposal_set(h)
    if h.sub_n not in entry.candidates:
        raise fail(ErrorCode.UNKNOWN_HANDLE, f"{h.parent} has no candidate c:{h.sub_n}")
    kids = [int(k) for k in entry.meta.get("children", {}).get(str(h.sub_n), [])]
    if not kids:
        return ToolResult("empty", data={"handle": str(h), "n_children": 0, "children": []})
    out = []
    active = np.asarray(ctx.state.active)
    for k in kids[:MAX_CHILDREN_LISTED]:
        ids = entry.candidates[k]
        act = ids[active[ids]] if ids.size else ids
        bb = bbox_of(ctx.state, act)
        out.append({"handle": str(Handle("ps", h.n, "c", k)), "n": int(act.size),
                    "size_m": None if bb is None else v3(bb[1] - bb[0])})
    data = {"handle": str(h), "n_children": len(kids), "children": out}
    if len(kids) > MAX_CHILDREN_LISTED:
        data["note"] = f"first {MAX_CHILDREN_LISTED} of {len(kids)} children listed (largest first)"
    return ToolResult("ok", data=data)
