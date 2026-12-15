"""Shared helpers for the tool implementations: errors, memberships, statistics, visibility, framing, frames.

Units are metres in the ``world`` frame unless stated otherwise. Nothing here mutates scene arrays;
tools submit commands through :meth:`ToolContext.submit`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Iterable

import numpy as np

from point_cloud_skill.contracts import (
    Box,
    Camera,
    ErrorCode,
    ErrorInfo,
    Handle,
    HandleError,
    ToolResult,
    WarningCode,
)
from point_cloud_skill.render import cameras
from point_cloud_skill.render.renderer import drawable_mask
from point_cloud_skill.runtime.errors import ActionAborted

#: Rounding of metric values in results (millimetres).
NDIGITS = 3
#: ``PARTIAL_VISIBILITY`` fires when fewer than this fraction of a membership's active points are visible.
PARTIAL_VISIBILITY_FRACTION = 0.5
#: ``LARGE_MEMBERSHIP`` fires when a membership holds more than this fraction of the active points.
LARGE_MEMBERSHIP_FRACTION = 0.5


# ------------------------------------------------------------------------------------------------ errors

def fail(code: ErrorCode | str, message: str, retryable: bool = True, suggested: Iterable[str] = ()) -> ActionAborted:
    """An :class:`ActionAborted` to ``raise`` from inside a tool (the engine turns it into an error observation)."""
    return ActionAborted(ErrorInfo(ErrorCode(code), message, retryable, list(suggested)))


def error_result(code: ErrorCode | str, message: str, retryable: bool = True,
                 suggested: Iterable[str] = ()) -> ToolResult:
    """A ``status: "error"`` :class:`ToolResult`."""
    return ToolResult("error", error=ErrorInfo(ErrorCode(code), message, retryable, list(suggested)))


def parse_handle(s: str | Handle) -> Handle:
    """Parse a wire handle; a malformed one is ``UNKNOWN_HANDLE``."""
    if isinstance(s, Handle):
        return s
    try:
        return Handle.parse(s)
    except HandleError as e:
        raise fail(ErrorCode.UNKNOWN_HANDLE, str(e)) from None


def require_kind(h: Handle, kinds: tuple[str, ...], what: str, code: ErrorCode = ErrorCode.INVALID_ARGS,
                 suggested: Iterable[str] = ()) -> None:
    """Raise ``code`` unless ``h`` is one of ``kinds`` (``"cand"`` means a ``ps:n/c:k`` candidate)."""
    kind = "cand" if h.kind == "ps" and h.is_candidate else h.kind
    if kind not in kinds:
        names = {"cand": "ps:n/c:k", "sel": "sel:n", "obj": "obj:n", "prev": "prev:n", "r": "r:n", "ps": "ps:n"}
        raise fail(code, f"{what} must be {' or '.join(names[k] for k in kinds)}, got {h}", suggested=suggested)


# ------------------------------------------------------------------------------------------------ numbers

def r3(x: float) -> float:
    """Round a metric value for results."""
    return round(float(x), NDIGITS) + 0.0  # no -0.0


def v3(v: Iterable[float]) -> list[float]:
    """Round a vector for results."""
    return [r3(x) for x in v]


def box_dict(lo: Iterable[float], hi: Iterable[float]) -> dict[str, list[float]]:
    """Box wire form, rounded."""
    return {"min": v3(lo), "max": v3(hi)}


# ------------------------------------------------------------------------------------------------ memberships

def active_of(state: Any, ids: np.ndarray) -> np.ndarray:
    """The active subset of point IDs ``ids`` (sorted int64)."""
    ids = np.asarray(ids, dtype=np.int64)
    if ids.size == 0:
        return ids
    return ids[np.asarray(state.active)[ids]]


@dataclass
class Member:
    """A resolved membership: the handle, all point IDs and the active ones."""

    handle: Handle
    ids: np.ndarray
    active: np.ndarray

    @property
    def n_total(self) -> int:
        return int(self.ids.size)

    @property
    def n_active(self) -> int:
        return int(self.active.size)


def member(ctx: Any, h: Handle | str) -> Member:
    """Resolve a membership handle through the context (``UNKNOWN_HANDLE``/``STALE_*`` raise)."""
    h = parse_handle(h)
    ids = np.asarray(ctx.membership(h), dtype=np.int64)
    return Member(h, ids, active_of(ctx.state, ids))


def require_active(m: Member, what: str = "") -> None:
    """``PRECONDITION_FAILED`` when the membership has no active points."""
    if m.n_active == 0:
        raise fail(ErrorCode.PRECONDITION_FAILED, f"{what or m.handle} has no active points (all deleted)",
                   retryable=False)


def bbox_of(state: Any, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """World AABB ``(lo, hi)`` of points ``ids`` (None when empty)."""
    if ids.size == 0:
        return None
    pts = np.asarray(state.xyz)[ids]
    return pts.min(axis=0), pts.max(axis=0)


def planarity(pts: np.ndarray) -> float:
    """``(l2 - l3) / l1`` of the PCA eigenvalues ``l1 >= l2 >= l3`` (the proposal pipeline's definition; 0 if
    degenerate)."""
    if len(pts) < 3:
        return 0.0
    c = np.cov((pts - pts.mean(axis=0)).T)
    w = np.sort(np.linalg.eigvalsh(c))[::-1]
    return float((w[1] - w[2]) / w[0]) if w[0] > 1e-12 else 0.0


def membership_summary(state: Any, m: Member) -> dict[str, Any]:
    """``{n_total, n_active, bbox, center}`` for results (``center``: the bbox centre, world metres; None when no
    point is active)."""
    out: dict[str, Any] = {"n_total": m.n_total, "n_active": m.n_active}
    bb = bbox_of(state, m.active)
    out["bbox"] = None if bb is None else box_dict(*bb)
    out["center"] = None if bb is None else v3((np.asarray(bb[0], float) + np.asarray(bb[1], float)) / 2.0)
    return out


def large_membership_warning(ctx: Any, m: Member) -> None:
    """``LARGE_MEMBERSHIP`` when a membership covers more than half of the active points."""
    n_act = int(np.count_nonzero(ctx.state.active))
    if n_act and m.n_active > LARGE_MEMBERSHIP_FRACTION * n_act:
        ctx.warn(WarningCode.LARGE_MEMBERSHIP, f"{m.handle} holds {m.n_active} points "
                                               f"({100.0 * m.n_active / n_act:.0f}% of the scene)")


# ------------------------------------------------------------------------------------------------ visibility

def visible_mask(state: Any, record: Any, ids_buf: np.ndarray, depth_buf: np.ndarray, pids: np.ndarray,
                 drawable: np.ndarray | None = None) -> np.ndarray:
    """bool per point of ``pids``: visible in a render.

    A point is visible when it is drawable in that render (active, inside its crop, and in ``drawable`` if given),
    projects inside the image, and either its ID is the one shown at its pixel or its depth is within a tolerance of
    the depth shown there (so points hidden only by splat overlap on a visible surface count as visible). The
    tolerance is 3 cm plus two pixel footprints at that depth.
    """
    pids = np.asarray(pids, dtype=np.int64)
    if pids.size == 0:
        return np.zeros(0, dtype=bool)
    cam = record.camera
    ok = drawable_mask(state, record.crop)[pids]
    if drawable is not None:
        ok &= drawable[pids]
    uv, d, inv = cameras.project(cam, np.asarray(state.xyz)[pids])
    ok &= inv
    out = np.zeros(pids.size, dtype=bool)
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return out
    px = np.floor(uv[idx]).astype(np.int64)
    px[:, 0] = np.clip(px[:, 0], 0, cam.width - 1)
    px[:, 1] = np.clip(px[:, 1], 0, cam.height - 1)
    shown_id = ids_buf[px[:, 1], px[:, 0]]
    shown_d = depth_buf[px[:, 1], px[:, 0]].astype(np.float64)
    f = cameras.focal_px(cam)
    foot = (d[idx] / f) if cam.projection == "perspective" else np.full(idx.size, 1.0 / f)
    tol = 0.03 + 2.0 * foot * record.point_size_px
    vis = (shown_id == pids[idx]) | (np.isfinite(shown_d) & (d[idx] <= shown_d + tol))
    out[idx] = vis
    return out


# ------------------------------------------------------------------------------------------------ cameras

def frame_camera(base: Camera, lo: np.ndarray, hi: np.ndarray, margin: float = cameras.MARGIN) -> Camera:
    """A camera with ``base``'s projection, viewing direction, up and image size, re-framed so that the box
    ``[lo, hi]`` (world) fills the image with ``margin`` on each side.

    Ortho: target at the centre of the projected extent, ``ortho_height_m`` fitted, eye 1 m in front of the box's
    nearest corner (so geometry more than 1 m in front of the box is behind the camera and not drawn). Perspective:
    the closest eye on the viewing axis that keeps every corner inside the frustum.
    """
    right, true_up, fwd = cameras.view_basis(base)
    lo, hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    hi = np.maximum(hi, lo + 1e-3)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    centre = (lo + hi) / 2.0
    rel = corners - centre
    vx, vy, vz = rel @ right, rel @ true_up, rel @ fwd
    aspect = base.width / base.height
    scale = 1.0 + 2.0 * margin
    if base.projection == "ortho":
        centre = centre + right * (vx.max() + vx.min()) / 2.0 + true_up * (vy.max() + vy.min()) / 2.0
        rel = corners - centre
        vx, vy, vz = rel @ right, rel @ true_up, rel @ fwd
        half_w = max(float(np.abs(vx).max()), 0.1)
        half_h = max(float(np.abs(vy).max()), 0.1)
        ortho_h = min(max(2.0 * max(half_h, half_w / aspect) * scale, 0.2), 200.0)
        dist = float(-vz.min()) + 1.0
        eye = centre - fwd * dist
        far = max(200.0, dist + float(vz.max()) + 1.0)
        return replace(base, eye=tuple(float(v) for v in eye), target=tuple(float(v) for v in centre),
                       up=tuple(float(v) for v in true_up), ortho_height_m=ortho_h, fov_v_deg=None, far=far)
    tan_y = math.tan(math.radians(base.fov_v_deg) / 2.0) / scale
    tan_x = tan_y * aspect
    d = float(np.max(np.maximum(np.abs(vx) / tan_x - vz, np.abs(vy) / tan_y - vz)))
    d = max(d, float(-vz.min()) + 0.1, 0.3)
    eye = centre - fwd * d
    far = max(200.0, d + float(vz.max()) + 1.0)
    return replace(base, eye=tuple(float(v) for v in eye), target=tuple(float(v) for v in centre),
                   up=tuple(float(v) for v in true_up), far=far)


def camera_dict(cam: Camera) -> dict[str, Any]:
    """Compact camera description for results (rounded)."""
    d: dict[str, Any] = {"projection": cam.projection, "eye": v3(cam.eye), "target": v3(cam.target)}
    if cam.projection == "ortho":
        d["ortho_height_m"] = r3(cam.ortho_height_m)
    else:
        d["fov_v_deg"] = round(float(cam.fov_v_deg), 2)
    return d


# ------------------------------------------------------------------------------------------------ frames

@dataclass(frozen=True)
class Frame:
    """A named frame resolved to world unit vectors.

    ``right``/``left``/``forward``/``up`` are float64[3] world directions; ``kind`` is ``world``, ``camera`` or
    ``ego``; ``wire`` echoes the frame as given. For ``world`` only ``up`` (+Z) and the ``axes`` are meaningful.
    ``axes`` is the frame's orthonormal basis (3 rows) used for box extents and gaps.
    """

    kind: str
    wire: Any
    up: np.ndarray
    forward: np.ndarray | None = None
    left: np.ndarray | None = None
    axes: np.ndarray = field(default_factory=lambda: np.eye(3))


def resolve_frame(ctx: Any, frame: Any) -> Frame:
    """``"world"`` | ``"ego"`` | ``"camera:r:n"`` | ``{"ego": {...}}`` -> :class:`Frame`. A camera frame needs a
    fresh render (``UNKNOWN_HANDLE``/``STALE_RENDER`` otherwise). The bare ``"ego"`` is the run's observer pose
    (``ctx.ego_pose``; ``PRECONDITION_FAILED`` when the run has none); its ``wire`` echo is that pose."""
    z = np.array([0.0, 0.0, 1.0])
    if frame is None or frame == "world":
        return Frame("world", "world", z, axes=np.eye(3))
    if frame == "ego":
        pose = getattr(ctx, "ego_pose", None)
        if pose is None:
            raise fail(ErrorCode.PRECONDITION_FAILED, 'frame "ego" needs an observer pose and this run has none; '
                                                      'give {"ego":{"position":[x,y,z],"yaw_deg":θ}}', False)
        frame = pose.to_frame()
    if isinstance(frame, str) and frame.startswith("camera:"):
        rid = parse_handle(frame[len("camera:"):])
        cam = ctx.render(rid).record.camera
        right, true_up, fwd = cameras.view_basis(cam)
        return Frame("camera", frame, true_up, forward=fwd, left=-right, axes=np.stack([right, true_up, fwd]))
    if isinstance(frame, dict) and "ego" in frame:
        th = math.radians(float(frame["ego"]["yaw_deg"]))
        fwd = np.array([math.cos(th), math.sin(th), 0.0])
        left = np.array([-math.sin(th), math.cos(th), 0.0])
        return Frame("ego", frame, z, forward=fwd, left=left, axes=np.stack([fwd, left, z]))
    raise fail(ErrorCode.INVALID_ARGS, f"unknown frame {frame!r}")


def translate_to_world(fr: Frame, t: Iterable[float]) -> np.ndarray:
    """A translation expressed in ``fr`` -> world. Camera: (right, up, forward); ego: (forward, left, up)."""
    t = np.asarray(list(t), dtype=np.float64)
    if fr.kind == "world":
        return t
    return t @ fr.axes  # rows are the frame's axes in its component order
