"""Camera math: view basis, projection, unprojection, presets and relative orbit.

Pure numpy; no rendering backend. Every renderer backend and every overlay uses these
functions, so the ID buffer, the depth buffer, the RGB image and the overlays share exactly one camera model.

Conventions:

- ``world`` frame: metres, right-handed, +Z up.
- View basis: ``forward = normalize(target - eye)``, ``right = normalize(forward x up)``,
  ``true_up = right x forward``. Image +x is ``right``, image -y is ``true_up``.
- Depth: metric view-space distance along ``forward`` (``dot(p - eye, forward)``), for both projections.
- Continuous pixel coordinates ``uv``: origin at the top-left image corner, x rightward, y downward, so pixel
  ``[x, y]`` spans ``[x, x+1) x [y, y+1)`` and has its centre at ``(x+0.5, y+0.5)``. ``floor(uv)`` is the pixel that
  contains the projection.
- Perspective: square pixels, principal point at the image centre, ``fy = (H/2) / tan(fov_v/2)``, ``fx = fy``.
- Orthographic: ``ortho_height_m`` is the world height of the viewport; ``px_per_m = H / ortho_height_m`` on both axes.
- A point is in view when ``near <= depth <= far`` and its ``uv`` lies inside ``[0, W) x [0, H)``.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Sequence

import numpy as np

from point_cloud_skill.contracts import Box, Camera

#: Preset names (protocol ``view.preset``).
PRESETS: tuple[str, ...] = ("top", "front", "back", "left", "right", "oblique")
#: Default vertical field of view for perspective presets, degrees.
DEFAULT_FOV_V_DEG = 60.0
#: Framing margin: the framed extent is ``(1 + 2 * MARGIN)`` times the focus extent (5% on each side).
MARGIN = 0.05

# forward direction and up vector of each preset (world frame). "front" looks along +Y, "left" along +X.
_OBLIQUE_PITCH = math.radians(35.0)
_PRESET_DIRS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "top": ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),      # +X right, +Y up in the image
    "front": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),     # +X right
    "back": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),     # -X right
    "left": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),      # -Y right
    "right": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),    # +Y right
    "oblique": ((math.cos(_OBLIQUE_PITCH) * math.sqrt(0.5), math.cos(_OBLIQUE_PITCH) * math.sqrt(0.5),
                 -math.sin(_OBLIQUE_PITCH)), (0.0, 0.0, 1.0)),  # from (-X, -Y, +Z), looking 35 deg down
}


def _unit(v: np.ndarray, what: str) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if not math.isfinite(n) or n < 1e-12:
        raise ValueError(f"degenerate camera: {what} has zero length")
    return v / n


def view_basis(cam: Camera) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(right, true_up, forward)`` as float64[3] unit vectors in ``world``.

    Raises ValueError when ``eye == target`` or ``up`` is parallel to the viewing direction.
    """
    eye = np.asarray(cam.eye, dtype=np.float64)
    fwd = _unit(np.asarray(cam.target, dtype=np.float64) - eye, "target - eye")
    right = _unit(np.cross(fwd, np.asarray(cam.up, dtype=np.float64)), "forward x up (up parallel to view)")
    true_up = np.cross(right, fwd)
    return right, true_up, fwd


def focal_px(cam: Camera) -> float:
    """Perspective focal length in pixels (``fy = fx``); for ortho, pixels per metre."""
    if cam.projection == "perspective":
        return (cam.height / 2.0) / math.tan(math.radians(cam.fov_v_deg) / 2.0)
    return cam.height / cam.ortho_height_m


def to_view(cam: Camera, xyz: np.ndarray) -> np.ndarray:
    """World points ``float[N,3]`` -> view coordinates ``float64[N,3]`` = (along right, along true_up, depth)."""
    right, up, fwd = view_basis(cam)
    rel = np.asarray(xyz, dtype=np.float64).reshape(-1, 3) - np.asarray(cam.eye, dtype=np.float64)
    return rel @ np.column_stack([right, up, fwd])


def project(cam: Camera, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project world points (metres) into the image.

    Returns ``(uv float64[N,2], depth float64[N], in_view bool[N])``: continuous pixel coordinates (see module
    docstring), metric depth along ``forward``, and the in-view mask (depth within ``[near, far]`` and ``uv`` inside
    the image). For perspective points with ``depth <= 0`` the returned ``uv`` is meaningless (and not in view).
    This is the same projection every renderer backend uses, so ``floor(uv)`` of a visible point with a 1 px splat
    is exactly the pixel where its ID appears.
    """
    v = to_view(cam, xyz)
    depth = v[:, 2]
    f = focal_px(cam)
    if cam.projection == "perspective":
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = np.where(depth > 0, 1.0 / depth, np.nan)
        sx, sy = f * v[:, 0] * inv, f * v[:, 1] * inv
    else:
        sx, sy = f * v[:, 0], f * v[:, 1]
    uv = np.column_stack([cam.width / 2.0 + sx, cam.height / 2.0 - sy])
    with np.errstate(invalid="ignore"):
        in_view = ((depth >= cam.near) & (depth <= cam.far)
                   & (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height))
    return uv, depth, in_view


def unproject(cam: Camera, uv: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Inverse of :func:`project`: continuous pixel coordinates ``float[N,2]`` and depths ``float[N]`` (metres
    along ``forward``) -> world points ``float64[N,3]``. Use ``uv = pixel + 0.5`` for a pixel centre."""
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    depth = np.asarray(depth, dtype=np.float64).reshape(-1)
    right, up, fwd = view_basis(cam)
    f = focal_px(cam)
    sx = uv[:, 0] - cam.width / 2.0
    sy = cam.height / 2.0 - uv[:, 1]
    if cam.projection == "perspective":
        x, y = sx * depth / f, sy * depth / f
    else:
        x, y = sx / f, sy / f
    return (np.asarray(cam.eye, dtype=np.float64) + np.outer(x, right) + np.outer(y, up) + np.outer(depth, fwd))


def _box_corners(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
                    dtype=np.float64)


def _focus_bounds(state: Any, focus: Box | Sequence[float] | None, radius_m: float | None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return (lo, hi, exact_target_or_None) of the region to frame."""
    if focus is None:
        act = np.asarray(state.active, dtype=bool)
        if not act.any():
            raise ValueError("cannot frame an empty scene (no active points)")
        pts = np.asarray(state.xyz, dtype=np.float64)[act]
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        if radius_m is not None:  # radius around the scene centre
            c = (lo + hi) / 2.0
            return c - radius_m, c + radius_m, c
        return lo, hi, None
    if isinstance(focus, Box):
        lo, hi = np.asarray(focus.min, dtype=np.float64), np.asarray(focus.max, dtype=np.float64)
        if np.any(hi < lo):
            raise ValueError(f"focus box has max < min: {focus}")
        if radius_m is not None:
            c = (lo + hi) / 2.0
            return c - radius_m, c + radius_m, c
        return lo, hi, None
    c = np.asarray(focus, dtype=np.float64).reshape(-1)
    if c.shape != (3,) or not np.all(np.isfinite(c)):
        raise ValueError(f"focus must be a Box or a point [x, y, z], got {focus!r}")
    r = 1.0 if radius_m is None else float(radius_m)
    return c - r, c + r, c


def preset(state: Any, name: str, projection: str | None = None, focus: Box | Sequence[float] | None = None,
           radius_m: float | None = None, *, width: int = 640, height: int = 478,
           fov_v_deg: float = DEFAULT_FOV_V_DEG) -> Camera:
    """A tightly framed preset camera (protocol ``view.preset``).

    - ``name``: one of :data:`PRESETS`. ``top`` looks down -Z with +X right and +Y up in the image; ``front`` looks
      along +Y, ``back`` along -Y, ``left`` along +X, ``right`` along -X; ``oblique`` looks from (-X, -Y, +Z) toward
      the focus, 35 degrees below the horizon, azimuth 45 degrees.
    - ``projection``: ``"ortho"`` | ``"perspective"`` | None (default: ortho for ``top``, perspective otherwise).
    - ``focus``: a world :class:`Box`, a point ``[x, y, z]`` (framed as a cube of half-size ``radius_m``, default
      1 m, centred exactly on the point), or None (the box of the active points of ``state``; with ``radius_m``, a
      cube of that half-size around the scene centre). ``radius_m`` with a Box replaces the box by a cube around its
      centre.
    - Framing: the focus box's 8 corners fit in the image with a 5% margin on each side (:data:`MARGIN`). For
      ortho, ``ortho_height_m`` is the metric height of the viewport and the target is the centre of the projected
      extent (the exact point for a point focus).

    ``state`` is any ``SceneState`` (only ``xyz``/``active`` are read, and only when ``focus`` is None).
    Units: metres, degrees. Returns a new immutable :class:`Camera` of ``width`` x ``height`` pixels.
    """
    if name not in _PRESET_DIRS:
        raise ValueError(f"unknown preset {name!r}; expected one of {PRESETS}")
    if projection is None:
        projection = "ortho" if name == "top" else "perspective"
    if projection not in ("ortho", "perspective"):
        raise ValueError(f"projection must be 'ortho' or 'perspective', got {projection!r}")
    lo, hi, exact = _focus_bounds(state, focus, radius_m)
    fwd = np.asarray(_PRESET_DIRS[name][0], dtype=np.float64)
    fwd /= np.linalg.norm(fwd)
    up = np.asarray(_PRESET_DIRS[name][1], dtype=np.float64)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, fwd)
    corners = _box_corners(lo, hi)
    centre = (lo + hi) / 2.0 if exact is None else exact
    rel = corners - centre
    vx, vy, vz = rel @ right, rel @ true_up, rel @ fwd
    aspect = width / height
    scale = 1.0 + 2.0 * MARGIN
    if projection == "ortho":
        if exact is None:  # centre the projected extent in the image
            centre = centre + right * (vx.max() + vx.min()) / 2.0 + true_up * (vy.max() + vy.min()) / 2.0
            rel = corners - centre
            vx, vy, vz = rel @ right, rel @ true_up, rel @ fwd
        half_w = max(float(np.abs(vx).max()), 1e-3)
        half_h = max(float(np.abs(vy).max()), 1e-3)
        ortho_h = 2.0 * max(half_h, half_w / aspect) * scale
        dist = float(-vz.min()) + 1.0  # eye 1 m in front of the nearest corner
        far = max(200.0, dist + float(vz.max()) + 1.0)
        eye = centre - fwd * dist
        return Camera("ortho", tuple(eye), tuple(centre), tuple(true_up), None, ortho_h, width, height, 0.05, far)
    tan_y = math.tan(math.radians(fov_v_deg) / 2.0) / scale
    tan_x = tan_y * aspect
    # smallest distance d (eye = centre - fwd * d) with every corner inside the shrunken frustum
    d = float(np.max(np.maximum(np.abs(vx) / tan_x - vz, np.abs(vy) / tan_y - vz)))
    d = max(d, float(-vz.min()) + 0.1, 0.1)
    eye = centre - fwd * d
    far = max(200.0, d + float(vz.max()) + 1.0)
    return Camera("perspective", tuple(eye), tuple(centre), tuple(true_up), float(fov_v_deg), None, width, height,
                  0.05, far)


def _rotate(v: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rodrigues rotation of ``v`` about unit ``axis`` by ``angle_rad`` (right-hand rule)."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return v * c + np.cross(axis, v) * s + axis * float(np.dot(axis, v)) * (1.0 - c)


def orbit(cam: Camera, d_yaw_deg: float = 0.0, d_pitch_deg: float = 0.0, zoom: float = 1.0) -> Camera:
    """Rigidly orbit the camera about its target (protocol ``view.orbit``).

    - ``d_yaw_deg``: rotation of eye and up about world +Z through the target, counter-clockwise seen from above.
    - ``d_pitch_deg``: rotation about the camera's right axis; positive raises the eye (looks more downward). The
      eye's elevation is clamped to [-90, 90] degrees, so the camera never flips over the pole.
    - ``zoom``: > 1 moves closer. Perspective divides the eye-target distance by ``zoom``; ortho divides
      ``ortho_height_m`` by ``zoom`` and keeps the eye distance.

    Eye and up rotate together, so the result is never degenerate (a top view keeps its in-image orientation under
    pitch). Returns a new Camera; size, near, far and projection are unchanged except ``far`` grows if needed.
    """
    if not (zoom > 0 and math.isfinite(zoom)):
        raise ValueError(f"zoom must be a positive finite number, got {zoom!r}")
    eye = np.asarray(cam.eye, dtype=np.float64)
    tgt = np.asarray(cam.target, dtype=np.float64)
    right, true_up, fwd = view_basis(cam)
    off, up = eye - tgt, true_up
    z = np.array([0.0, 0.0, 1.0])
    if d_yaw_deg:
        a = math.radians(d_yaw_deg)
        off, up = _rotate(off, z, a), _rotate(up, z, a)
    if d_pitch_deg:
        r = np.cross(-off / np.linalg.norm(off), up)
        r /= np.linalg.norm(r)
        elev = math.degrees(math.asin(max(-1.0, min(1.0, off[2] / np.linalg.norm(off)))))
        new_elev = max(-90.0, min(90.0, elev + d_pitch_deg))
        # rotating about -right raises the eye for a positive angle
        a = math.radians(new_elev - elev)
        off, up = _rotate(off, -r, a), _rotate(up, -r, a)
    kw: dict[str, Any] = {}
    if cam.projection == "perspective":
        off = off / zoom
    else:
        kw["ortho_height_m"] = cam.ortho_height_m / zoom
    new_eye = tgt + off
    far = max(cam.far, float(np.linalg.norm(off)) * 2.0 + 1.0)
    return replace(cam, eye=tuple(new_eye), up=tuple(up / np.linalg.norm(up)), far=far, **kw)
