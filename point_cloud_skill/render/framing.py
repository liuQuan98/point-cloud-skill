"""Per-view framing: pan and dolly a camera so the visible content is centred and fills the frame.

Pure numpy, deterministic, no rendering backend: the caller renders and hands over the ID buffer, so the framing
measures exactly what the image shows (cutaway and crop applied).

- :func:`content_stats`: bounding box of the drawn pixels of an ID buffer, its fill and its offset from the centre.
- :func:`fit_view`: one pan + dolly step. The **view direction never changes**; only the target, the eye position
  along the fixed direction (perspective) or ``ortho_height_m`` (ortho) do. Exact for the points it is given: the
  projected bounding box of the visible points is centred and fills :data:`FIT_FILL` of the frame on its binding axis.
- :func:`back_off`: move away by :data:`BACK_OFF` (15%) without changing direction or target.
- :func:`frame_view`: render, fit, re-render and re-measure once; a view whose content still touches an image edge
  backs off by 15% and is rendered a third time.

Units: metres; pixels zero-based (origin top-left, x right, y down).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Callable

import numpy as np

from point_cloud_skill.contracts import Camera
from point_cloud_skill.render.cameras import focal_px, view_basis

#: Target fill of the frame on the binding axis (the user asked for 88-90%).
FIT_FILL = 0.89
#: Distance (perspective) or viewport height (ortho) factor when a fitted view still touches an image edge.
BACK_OFF = 1.15
#: Smallest gap (metres) between the eye plane and the nearest visible point after a perspective dolly.
MIN_CLEARANCE_M = 0.1


@dataclass(frozen=True)
class ContentStats:
    """Drawn-pixel statistics of one ID buffer (pixels).

    ``bbox``: inclusive ``(x0, y0, x1, y1)``; ``fill``: ``max(width / W, height / H)`` of the bbox;
    ``offset_px``: bbox centre minus image centre, ``(dx, dy)``; ``touches_edge``: a drawn pixel lies on the outer
    row or column of the image."""

    bbox: tuple[int, int, int, int]
    fill: float
    offset_px: tuple[float, float]
    touches_edge: bool

    def to_dict(self) -> dict[str, Any]:
        """JSON form (rounded)."""
        return {"bbox": list(self.bbox), "fill": round(self.fill, 4),
                "offset_px": [round(self.offset_px[0], 2), round(self.offset_px[1], 2)],
                "touches_edge": self.touches_edge}


def content_stats(ids: np.ndarray) -> ContentStats | None:
    """:class:`ContentStats` of ``ids`` (``int64[H, W]``, ``-1`` = no hit), or None when nothing is drawn."""
    ids = np.asarray(ids)
    ys, xs = np.nonzero(ids >= 0)
    if xs.size == 0:
        return None
    h, w = ids.shape
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    fill = max((x1 - x0 + 1) / w, (y1 - y0 + 1) / h)
    off = ((x0 + x1 + 1) / 2.0 - w / 2.0, (y0 + y1 + 1) / 2.0 - h / 2.0)
    touches = x0 == 0 or y0 == 0 or x1 == w - 1 or y1 == h - 1
    return ContentStats((x0, y0, x1, y1), float(fill), (float(off[0]), float(off[1])), bool(touches))


def _centre_offset(p: np.ndarray, d: np.ndarray, lo: float, hi: float) -> float:
    """Shift ``s`` in ``[lo, hi]`` with ``max((p - s) / d) + min((p - s) / d) == 0`` (bisection; the function
    is strictly decreasing in ``s`` because every ``d > 0``). Deterministic: a fixed 80 halvings."""
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        q = (p - mid) / d
        if float(q.max() + q.min()) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fit_view(camera: Camera, ids: np.ndarray, xyz: np.ndarray, *, fill: float = FIT_FILL) -> Camera:
    """Pan and dolly ``camera`` so the points visible in ``ids`` are centred and fill ``fill`` of the frame.

    - ``ids``: the ID buffer rendered with ``camera`` (``int64[H, W]``, ``-1`` = no hit); only point IDs drawn
      there count, so a cutaway or crop is respected.
    - ``xyz``: world positions (metres) indexed by point ID (``SceneState.xyz``).
    - Perspective: the eye moves within the plane of the camera's right/up axes (pan) and along the fixed viewing
      direction (dolly). The solution is exact for the given points: the binding axis touches ``fill`` of the
      frame on both sides; the other axis is centred. The eye keeps :data:`MIN_CLEARANCE_M` in front of every point.
    - Ortho: the target pans to the centre of the projected extent and ``ortho_height_m`` scales to ``fill``; the
      eye keeps its distance (moved back if a point would be behind it).
    - The new target lies on the central ray at the old target's depth, so ``view.orbit`` turns about the same
      depth. ``up``, field of view, image size, near and far (grown if needed) are unchanged.

    Returns ``camera`` unchanged when nothing is drawn. Deterministic.
    """
    if not 0.0 < fill <= 1.0:
        raise ValueError(f"fill must be in (0, 1], got {fill!r}")
    ids = np.asarray(ids)
    vis = np.unique(ids[ids >= 0])
    if vis.size == 0:
        return camera
    pts = np.asarray(xyz, dtype=np.float64)[vis]
    right, up, fwd = view_basis(camera)
    a, b, c = pts @ right, pts @ up, pts @ fwd
    eye0 = np.asarray(camera.eye, dtype=np.float64)
    tgt0 = np.asarray(camera.target, dtype=np.float64)
    w, h = camera.width, camera.height
    if camera.projection == "ortho":
        ex, ey = 0.5 * (a.max() + a.min()), 0.5 * (b.max() + b.min())
        span_x, span_y = max(float(a.max() - a.min()), 1e-6), max(float(b.max() - b.min()), 1e-6)
        px_per_m = fill * min(w / span_x, h / span_y)
        ortho_h = h / px_per_m
        ez = min(float(eye0 @ fwd), float(c.min()) - 1.0)
        eye = ex * right + ey * up + ez * fwd
        depth = max(float(tgt0 @ fwd) - ez, 1e-3)
        far = max(camera.far, float(c.max()) - ez + 1.0)
        return replace(camera, eye=tuple(eye), target=tuple(eye + fwd * depth), ortho_height_m=float(ortho_h),
                       far=far)
    f = focal_px(camera)
    tx, ty = fill * (w / 2.0) / f, fill * (h / 2.0) / f
    m1, m2 = float((a - tx * c).max()), float((a + tx * c).min())
    n1, n2 = float((b - ty * c).max()), float((b + ty * c).min())
    ez_h, ez_v = (m2 - m1) / (2.0 * tx), (n2 - n1) / (2.0 * ty)
    ez = min(ez_h, ez_v)
    ez = min(ez, float(c.min()) - MIN_CLEARANCE_M)
    d = c - ez
    span = float(max(a.max() - a.min(), b.max() - b.min())) + 1.0
    if ez == ez_h:
        ex = 0.5 * (m1 + m2)
        ey = _centre_offset(b, d, float(b.min()) - span * 10, float(b.max()) + span * 10)
    elif ez == ez_v:
        ey = 0.5 * (n1 + n2)
        ex = _centre_offset(a, d, float(a.min()) - span * 10, float(a.max()) + span * 10)
    else:  # clearance-limited: centre both axes at this distance
        ex = _centre_offset(a, d, float(a.min()) - span * 10, float(a.max()) + span * 10)
        ey = _centre_offset(b, d, float(b.min()) - span * 10, float(b.max()) + span * 10)
    eye = ex * right + ey * up + ez * fwd
    depth = float(tgt0 @ fwd) - ez
    if depth <= MIN_CLEARANCE_M:
        depth = float(np.median(d))
    far = max(camera.far, float(c.max()) - ez + 1.0)
    return replace(camera, eye=tuple(eye), target=tuple(eye + fwd * depth), far=far)


def back_off(camera: Camera, factor: float = BACK_OFF) -> Camera:
    """Move away by ``factor`` (> 1): perspective scales the eye-target distance (target fixed), ortho scales
    ``ortho_height_m``. The direction never changes."""
    if not factor > 0:
        raise ValueError(f"factor must be > 0, got {factor!r}")
    if camera.projection == "ortho":
        return replace(camera, ortho_height_m=float(camera.ortho_height_m) * factor)
    tgt = np.asarray(camera.target, dtype=np.float64)
    off = (np.asarray(camera.eye, dtype=np.float64) - tgt) * factor
    far = max(camera.far, float(np.linalg.norm(off)) * 2.0 + 1.0)
    return replace(camera, eye=tuple(tgt + off), far=far)


@dataclass
class Framed:
    """Result of :func:`frame_view`: the final camera, the caller's render payload for it, and what happened
    (``renders``: 2 or 3; ``backed_off``; ``stats``: :class:`ContentStats` of the final render, or None)."""

    camera: Camera
    payload: Any
    renders: int
    backed_off: bool
    stats: ContentStats | None


def frame_view(camera: Camera, render: Callable[[Camera], tuple[np.ndarray, Any]], xyz: np.ndarray, *,
               fill: float = FIT_FILL, factor: float = BACK_OFF) -> Framed:
    """Frame one view: ``render(camera) -> (ids, payload)`` is called 2 or 3 times.

    1. Render ``camera`` and :func:`fit_view` it (pan + dolly to ``fill``).
    2. Re-render and re-measure once. If the content touches an image edge (e.g. the cutaway hid less from the new
       position), :func:`back_off` by ``factor`` and render a third time.

    A view showing nothing is returned after the first render, unchanged. Deterministic for a deterministic
    ``render``.
    """
    ids, payload = render(camera)
    if content_stats(ids) is None:
        return Framed(camera, payload, 1, False, None)
    cam = fit_view(camera, ids, xyz, fill=fill)
    ids, payload = render(cam)
    st = content_stats(ids)
    if st is None or not st.touches_edge:
        return Framed(cam, payload, 2, False, st)
    cam = back_off(cam, factor)
    ids, payload = render(cam)
    return Framed(cam, payload, 3, True, content_stats(ids))


def bearing_deg(camera: Camera) -> float:
    """Horizontal viewing direction in degrees, 0 = +X, counter-clockwise seen from above (the ego-frame
    convention), in ``[0, 360)``."""
    v = np.subtract(camera.target, camera.eye)
    return float(math.degrees(math.atan2(v[1], v[0])) % 360.0)


__all__ = ["BACK_OFF", "FIT_FILL", "ContentStats", "Framed", "back_off", "bearing_deg", "content_stats",
           "fit_view", "frame_view"]
