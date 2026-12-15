"""Pixel -> point picking on a render (``select.pick``).

Pure functions; nothing here mutates the scene.

Rule: among the hit pixels whose centres lie within ``radius_px`` (Euclidean distance between pixel centres) of the
query pixel, take the one nearest the query pixel centre; ties go to the smaller depth, then to the lower point ID.
Only the **visible** hit is returned; occluded points are never picked.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from point_cloud_skill.contracts import ErrorCode, ErrorInfo, PickResult, RenderRecord, ToolWarning, WarningCode
from point_cloud_skill.render import cameras
from point_cloud_skill.render.renderer import drawable_mask

#: Largest pick radius accepted (protocol ``radius_px`` 0-16).
MAX_RADIUS_PX = 16
#: An approximate pick whose ambiguity exceeds this returns ``miss`` (the tool adds ``AMBIGUOUS_PICK``).
AMBIGUITY_THRESHOLD = 0.5
#: At most this many other point IDs are reported in ``PickResult.candidates``.
MAX_CANDIDATES = 64


class StaleRenderError(ValueError):
    """A pick or overlay against a render whose ``scene_rev`` differs from the current geometry revision.
    ``error_info`` is the ready-made ``STALE_RENDER`` :class:`ErrorInfo`."""

    code = ErrorCode.STALE_RENDER

    def __init__(self, error_info: ErrorInfo) -> None:
        super().__init__(error_info.message)
        self.error_info = error_info


def is_stale(rec: RenderRecord, state: Any) -> bool:
    """True iff ``rec`` shows a different geometry revision than ``state.rev``."""
    return int(rec.scene_rev) != int(state.rev)


def stale_error(rec: RenderRecord, state: Any) -> ErrorInfo | None:
    """The ``STALE_RENDER`` error for ``rec`` against ``state``, or None if fresh. Message format:
    ``"r:6 shows scene_rev 1; current is 2"``. Used by the runtime before any render-referencing tool."""
    if not is_stale(rec, state):
        return None
    name = "render" if rec.render_id is None else str(rec.render_id)
    return ErrorInfo(ErrorCode.STALE_RENDER, f"{name} shows scene_rev {rec.scene_rev}; current is {state.rev}",
                     retryable=True, suggested_tools=["view.preset", "view.set"])


def ambiguous_pick_warning(res: PickResult) -> ToolWarning | None:
    """``AMBIGUOUS_PICK`` warning for a miss caused by ambiguity, else None."""
    if res.status == "miss" and res.ambiguity > AMBIGUITY_THRESHOLD:
        return ToolWarning(WarningCode.AMBIGUOUS_PICK,
                           f"approximate pick ambiguity {res.ambiguity:.2f} > {AMBIGUITY_THRESHOLD}")
    return None


def _window(shape: tuple[int, int], pixel: Any, radius_px: Any) -> tuple[int, int, np.ndarray, np.ndarray]:
    H, W = shape
    try:
        x, y = int(pixel[0]), int(pixel[1])
    except (TypeError, ValueError, IndexError) as e:
        raise ValueError(f"pixel must be [x, y] integers, got {pixel!r}") from e
    if len(pixel) != 2 or x != pixel[0] or y != pixel[1]:
        raise ValueError(f"pixel must be [x, y] integers, got {pixel!r}")
    if not (0 <= x < W and 0 <= y < H):
        raise ValueError(f"pixel {[x, y]} outside the {W}x{H} image")
    r = int(radius_px)
    if r != radius_px or not 0 <= r <= MAX_RADIUS_PX:
        raise ValueError(f"radius_px must be an integer in [0, {MAX_RADIUS_PX}], got {radius_px!r}")
    ys, xs = np.mgrid[max(0, y - r):min(H, y + r + 1), max(0, x - r):min(W, x + r + 1)]
    inside = (xs - x) ** 2 + (ys - y) ** 2 <= r * r
    return x, y, xs[inside], ys[inside]


def pick(rec: RenderRecord, ids: np.ndarray | None, depth: np.ndarray, pixel: Any, radius_px: int = 0, *,
         state: Any = None) -> PickResult:
    """Pick the visible point at ``pixel`` (``[x, y]``, zero-based, top-left origin) of the render ``rec``.

    - ``ids``/``depth``: the render's ID (int64[H,W], -1 = none) and depth (float32[H,W], metres, +inf = none)
      buffers. With ``ids`` (a validated ID pass) the result is ``exact``. With ``ids=None`` it falls back to the
      approximate path (depth unprojection + KD-tree over the drawable points; needs ``state``), which reports
      ``ambiguity`` and returns ``miss`` when ambiguity exceeds :data:`AMBIGUITY_THRESHOLD`
      (see :func:`ambiguous_pick_warning`).
    - ``radius_px``: integer 0-16 (protocol); see the module docstring for the selection rule.
    - ``state``: the current ``SceneState``. When given, ``xyz`` is the picked point's exact world position and a
      render of another ``scene_rev`` raises :class:`StaleRenderError`. When omitted (exact path only), ``xyz`` is
      the hit pixel's centre unprojected at its depth: exact along the view axis, within half a splat laterally.

    Returns a :class:`PickResult`: ``point_id`` and ``xyz`` (world, metres), ``depth`` (metres along the view
    axis), ``candidates`` (other point IDs within the radius, in pick order, at most 64) and ``ambiguity`` (0 for
    exact). Background only -> ``miss``. Raises ValueError for a pixel outside the image, a bad radius, or buffers
    that do not match ``rec.camera``.
    """
    cam = rec.camera
    shape = (cam.height, cam.width)
    if depth.shape != shape or (ids is not None and ids.shape != shape):
        raise ValueError(f"buffers {depth.shape} do not match the render's {cam.width}x{cam.height} camera")
    if state is not None:
        err = stale_error(rec, state)
        if err is not None:
            raise StaleRenderError(err)
    x, y, xs, ys = _window(shape, pixel, radius_px)
    if ids is None:
        if state is None:
            raise ValueError("the approximate pick path (ids=None) needs the scene state")
        return _approximate(rec, depth, x, y, xs, ys, state)
    pid = ids[ys, xs]
    m = pid >= 0
    if not m.any():
        return PickResult("miss", None, None, None, [], 0.0)
    xs, ys, pid = xs[m], ys[m], pid[m]
    dep = depth[ys, xs]
    d2 = (xs - x) ** 2 + (ys - y) ** 2
    order = np.lexsort((pid, dep, d2))
    best = int(pid[order[0]])
    bx, by, bd = int(xs[order[0]]), int(ys[order[0]]), float(dep[order[0]])
    others = list(dict.fromkeys(int(p) for p in pid[order] if p != best))[:MAX_CANDIDATES]
    if state is not None:
        xyz = tuple(float(v) for v in np.asarray(state.xyz)[best])
    else:
        xyz = tuple(float(v) for v in cameras.unproject(cam, [[bx + 0.5, by + 0.5]], [bd])[0])
    return PickResult("exact", best, xyz, bd, others, 0.0)


def _approximate(rec: RenderRecord, depth: np.ndarray, x: int, y: int, xs: np.ndarray, ys: np.ndarray,
                 state: Any) -> PickResult:
    """Approximate path: unproject the chosen depth pixel and look up nearby drawable points.

    Candidates are drawable points within the splat footprint radius (``point_size_px`` pixel widths at that depth,
    times sqrt(2)/2 + half a pixel) of the unprojected pixel centre. Ambiguity is ``d1 / d2`` of the two nearest
    candidates (0 with a single candidate)."""
    from scipy.spatial import cKDTree

    cam = rec.camera
    dep = depth[ys, xs]
    m = np.isfinite(dep)
    if not m.any():
        return PickResult("miss", None, None, None, [], 0.0)
    xs, ys, dep = xs[m], ys[m], dep[m]
    d2 = (xs - x) ** 2 + (ys - y) ** 2
    k = int(np.lexsort((dep, d2))[0])
    bd = float(dep[k])
    p = cameras.unproject(cam, [[xs[k] + 0.5, ys[k] + 0.5]], [bd])[0]
    px_m = (bd if cam.projection == "perspective" else 1.0) / cameras.focal_px(cam)
    radius_m = px_m * (rec.point_size_px * np.sqrt(0.5) + 0.5)
    drawable = np.flatnonzero(drawable_mask(state, rec.crop))
    pts = np.asarray(state.xyz, dtype=np.float64)[drawable]
    idx = cKDTree(pts).query_ball_point(p, radius_m)
    if not idx:
        return PickResult("miss", None, None, None, [], 0.0)
    cand = drawable[np.asarray(idx, dtype=np.int64)]
    dist = np.linalg.norm(np.asarray(state.xyz)[cand] - p, axis=1)
    order = np.lexsort((cand, dist))
    cand, dist = cand[order], dist[order]
    ambiguity = 0.0 if len(cand) == 1 else float(dist[0] / dist[1]) if dist[1] > 0 else 1.0
    others = [int(c) for c in cand[1:MAX_CANDIDATES + 1]]
    if ambiguity > AMBIGUITY_THRESHOLD:
        return PickResult("miss", None, None, None, [int(cand[0])] + others[:MAX_CANDIDATES - 1], ambiguity)
    best = int(cand[0])
    return PickResult("approximate", best, tuple(float(v) for v in np.asarray(state.xyz)[best]), bd, others,
                      ambiguity)
