"""``measure.*`` and ``relation.query``: metric answers over active points, with explicit definitions and frames.

Units are metres. Every result echoes the definition (and, for relations, the frame) it used. The
floor is never assumed to be z = 0: ``measure.height`` fits it from plane proposals and reports where the fit
came from and how good it is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from point_cloud_skill import segment
from point_cloud_skill.contracts import ErrorCode, ToolResult
from point_cloud_skill.tools.common import (
    Frame,
    Member,
    box_dict,
    fail,
    member,
    r3,
    require_active,
    resolve_frame,
    v3,
)

#: A horizontal plane counts as "large" for the floor fit when its area is at least this many m^2 ...
FLOOR_MIN_AREA_M2 = 1.0
#: ... and at least this fraction of the largest horizontal plane's area.
FLOOR_MIN_AREA_FRACTION = 0.25


def _pts(ctx: Any, ids: np.ndarray) -> np.ndarray:
    return np.asarray(ctx.state.xyz, dtype=np.float64)[ids]


@dataclass
class Operand:
    """A resolved ``a``/``b`` operand: its world points (float64[n, 3]; one row for a point
    or ``"ego"``), its echo in the result (the handle string, ``{"ego": [x, y, z]}`` or ``{"point": [x, y, z]}``)
    and the membership when it is a handle."""

    pts: np.ndarray
    echo: Any
    member: Member | None = None


def resolve_operand(ctx: Any, env: Any, value: Any) -> Operand:
    """A handle (its active points; ``PRECONDITION_FAILED`` when none is active), ``"ego"`` (the observer's eye,
    placed as ``view.ego`` places it; ``NO_POSE`` without a pose) or a world point ``[x, y, z]`` (metres)."""
    if isinstance(value, str) and value == "ego":
        from point_cloud_skill.tools.view import ego_eye

        p = ego_eye(ctx, env)
        return Operand(p[None, :], {"ego": v3(p)})
    if isinstance(value, (list, tuple)):
        p = np.asarray([float(v) for v in value], dtype=np.float64)
        return Operand(p[None, :], {"point": v3(p)})
    m = member(ctx, value)
    require_active(m)
    return Operand(_pts(ctx, m.active), str(m.handle), m)


def _operand_counts(a: Operand, b: Operand) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if a.member is not None:
        out["n_active_a"] = a.member.n_active
    if b.member is not None:
        out["n_active_b"] = b.member.n_active
    return out


def measure_distance(args: dict[str, Any], ctx: Any, env: Any) -> ToolResult:
    """``measure.distance`` between operands ``a`` and ``b`` (the active points of a handle, the observer's eye or
    a world point; a point is a set of one): ``centroid`` (distance of the means), ``nearest`` (closest pair,
    KD-tree; 0 when they share points) or ``box_gap`` (gap between world AABBs, 0 when they overlap; a point's box
    is the point). Returns the two witness points."""
    oa, ob = resolve_operand(ctx, env, args["a"]), resolve_operand(ctx, env, args["b"])
    A, B = oa.pts, ob.pts
    definition = args["definition"]
    data: dict[str, Any] = {"definition": definition, "a": oa.echo, "b": ob.echo, **_operand_counts(oa, ob)}
    if definition == "centroid":
        pa, pb = A.mean(axis=0), B.mean(axis=0)
        d = float(np.linalg.norm(pa - pb))
    elif definition == "nearest":
        small, big, swap = (A, B, False) if len(A) <= len(B) else (B, A, True)
        dist, idx = cKDTree(big).query(small, k=1)
        i = int(np.argmin(dist))
        ps_, pb_ = small[i], big[int(idx[i])]
        pa, pb = (pb_, ps_) if swap else (ps_, pb_)
        d = float(dist[i])
    else:
        gap = np.maximum(0.0, np.maximum(A.min(axis=0) - B.max(axis=0), B.min(axis=0) - A.max(axis=0)))
        d = float(np.linalg.norm(gap))
        data["gap_xyz_m"] = v3(gap)
        if oa.member is not None:
            data["box_a"] = box_dict(A.min(axis=0), A.max(axis=0))
        if ob.member is not None:
            data["box_b"] = box_dict(B.min(axis=0), B.max(axis=0))
        return ToolResult("ok", data={"distance_m": r3(d), **data})
    return ToolResult("ok", data={"distance_m": r3(d), **data, "point_a": v3(pa), "point_b": v3(pb)})


def measure_box(args: dict[str, Any], ctx: Any, env: Any) -> ToolResult:
    """``measure.box``: world AABB, size and centroid (mean) of the active points, plus ``n_active``/``n_total``."""
    m = member(ctx, args["handle"])
    require_active(m)
    P = _pts(ctx, m.active)
    lo, hi = P.min(axis=0), P.max(axis=0)
    return ToolResult("ok", data={"handle": str(m.handle), "box": box_dict(lo, hi), "size_m": v3(hi - lo),
                                  "centroid": v3(P.mean(axis=0)), "n_active": m.n_active, "n_total": m.n_total,
                                  "frame": "world"})


def floor_fit(ctx: Any, env: Any) -> dict[str, Any]:
    """The lowest large horizontal plane among ``planes`` proposals (area >= ``FLOOR_MIN_AREA_M2`` and >=
    ``FLOOR_MIN_AREA_FRACTION`` of the largest horizontal plane). Returns the plane ``(n, d)`` with ``n_z > 0`` and
    its provenance: algorithm, version, seed, cache key, candidate index, area, point count and RMS residual (m).
    ``PRECONDITION_FAILED`` when no such plane exists."""
    ps = segment.propose(ctx.state, "planes", seed=env.seed, cache=env.disk_cache())
    horiz = [c for c in ps.candidates if c.stats.orientation == "horizontal" and c.stats.plane is not None
             and c.stats.area_m2 is not None]
    if not horiz:
        raise fail(ErrorCode.PRECONDITION_FAILED, "no horizontal plane proposal to fit a floor; use reference z0 "
                                                  "and say so", False)
    amax = max(c.stats.area_m2 for c in horiz)
    large = [c for c in horiz if c.stats.area_m2 >= max(FLOOR_MIN_AREA_M2, FLOOR_MIN_AREA_FRACTION * amax)]
    if not large:
        raise fail(ErrorCode.PRECONDITION_FAILED, f"no large horizontal plane (largest {amax:.2f} m^2); use "
                                                  f"reference z0 and say so", False)
    best = min(large, key=lambda c: (c.stats.centroid[2], c.index))
    n = np.asarray(best.stats.plane[:3], dtype=np.float64)
    d = float(best.stats.plane[3])
    if n[2] < 0:
        n, d = -n, -d
    norm = float(np.linalg.norm(n))
    n, d = n / norm, d / norm
    act = best.ids[np.asarray(ctx.state.active)[best.ids]]
    res = _pts(ctx, act) @ n + d
    return {"normal": n, "d": d, "provenance": {
        "method": "lowest large horizontal plane proposal", "algorithm": ps.algorithm, "version": ps.version,
        "seed": ps.seed, "cache_key": ps.cache_key[:16], "candidate": best.index,
        "area_m2": round(float(best.stats.area_m2), 2), "n_points": int(act.size),
        "residual_rms_m": r3(np.sqrt(np.mean(res ** 2))) if res.size else None,
        "plane": [round(float(v), 4) + 0.0 for v in (*n, d)]}}


def measure_height(args: dict[str, Any], ctx: Any, env: Any) -> ToolResult:
    """``measure.height``: the range of signed heights of the active points above the reference: the fitted floor
    plane (``floor_fit``, default; perpendicular distance to the plane) or raw world z (``z0``)."""
    m = member(ctx, args["handle"])
    require_active(m)
    P = _pts(ctx, m.active)
    ref = args.get("reference", "floor_fit")
    data: dict[str, Any] = {"handle": str(m.handle), "reference": ref}
    if ref == "z0":
        h = P[:, 2]
        data["floor"] = {"note": "raw world z; z=0 is not a floor estimate"}
    else:
        fit = floor_fit(ctx, env)
        h = P @ fit["normal"] + fit["d"]
        c = P.mean(axis=0)
        n, d = fit["normal"], fit["d"]
        z_floor = -(n[0] * c[0] + n[1] * c[1] + d) / n[2]
        data["floor"] = {"z_at_object": r3(z_floor), **fit["provenance"]}
    data.update(bottom_m=r3(h.min()), top_m=r3(h.max()), height_m=r3(h.max() - h.min()), n_active=m.n_active)
    return ToolResult("ok", data=data)


# ------------------------------------------------------------------------------------------------ relations

def predicate_axis(pred: str, fr: Frame, axis: str | None) -> np.ndarray:
    """World unit vector ``u`` such that ``pred(a, b)`` means "a is further along ``u`` than b".

    camera: left_of along -right, right_of along +right, in_front_of along -forward (closer to the camera), behind
    along +forward; ego: left_of along left, right_of along -left, in_front_of along forward, behind along
    -forward; above/below along +-up (world/ego +Z, camera image up); along: the world axis (world frame only).
    """
    if pred in ("above", "below"):
        return fr.up if pred == "above" else -fr.up
    if pred == "along":
        if fr.kind != "world" or axis is None:
            raise fail(ErrorCode.INVALID_ARGS, "along needs frame world and axis +x|-x|+y|-y")
        v = {"x": np.array([1.0, 0.0, 0.0]), "y": np.array([0.0, 1.0, 0.0])}[axis[1]]
        return v if axis[0] == "+" else -v
    if fr.kind == "world":
        raise fail(ErrorCode.INVALID_ARGS, f"{pred} needs a camera or ego frame (world has no left/front); use "
                                           f"along with world")
    if pred in ("left_of", "right_of"):
        return fr.left if pred == "left_of" else -fr.left
    if fr.kind == "camera":  # in_front_of = closer to the camera
        return -fr.forward if pred == "in_front_of" else fr.forward
    return fr.forward if pred == "in_front_of" else -fr.forward


def relation_query(args: dict[str, Any], ctx: Any, env: Any) -> ToolResult:
    """``relation.query``: ``holds`` and a signed ``margin_m`` (> 0 iff it holds) for ``predicate(a, b)`` in
    ``frame``. ``centroid``: margin = (c_a - c_b) . u. ``box``: margin = min(a . u) - max(b . u), i.e. the gap
    between the point extents along u. ``near``: margin = threshold_m - distance (centroid distance, or the gap
    between the boxes aligned with the frame's axes). Operands as :func:`measure_distance` (a point or ``"ego"`` is
    a set of one point for every definition)."""
    oa, ob = resolve_operand(ctx, env, args["a"]), resolve_operand(ctx, env, args["b"])
    fr = resolve_frame(ctx, args["frame"])
    pred = args["predicate"]
    definition = args.get("definition", "centroid")
    A, B = oa.pts, ob.pts
    data: dict[str, Any] = {"predicate": pred, "a": oa.echo, "b": ob.echo, "frame": fr.wire,
                            "definition": definition}
    if pred == "near":
        if "threshold_m" not in args:
            raise fail(ErrorCode.INVALID_ARGS, "near needs threshold_m")
        thr = float(args["threshold_m"])
        if definition == "centroid":
            dist = float(np.linalg.norm(A.mean(axis=0) - B.mean(axis=0)))
        else:
            pa, pb = A @ fr.axes.T, B @ fr.axes.T
            gap = np.maximum(0.0, np.maximum(pa.min(axis=0) - pb.max(axis=0), pb.min(axis=0) - pa.max(axis=0)))
            dist = float(np.linalg.norm(gap))
        margin = thr - dist
        data.update(distance_m=r3(dist), threshold_m=thr)
        holds = dist <= thr
    else:
        u = predicate_axis(pred, fr, args.get("axis"))
        if definition == "centroid":
            margin = float((A.mean(axis=0) - B.mean(axis=0)) @ u)
        else:
            margin = float((A @ u).min() - (B @ u).max())
        holds = margin > 0
        data["axis_world"] = v3(u)
        if pred == "along":
            data["axis"] = args["axis"]
    return ToolResult("ok", data={"holds": bool(holds), "margin_m": r3(margin), **data})
