"""``view.*`` and ``select.show``: the agent view state (camera, crop) and the renders made from it.

The agent view state lives in the engine (``ctx.view``), separate from any human GUI camera. View tools change it
with ``ctx.set_view`` only after their render succeeded, so a failed action never moves the camera.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from point_cloud_skill.contracts import Box, Camera, CutawaySpec, ErrorCode, ToolResult
from point_cloud_skill.render import cameras
from point_cloud_skill.render.renderer import drawable_mask
from point_cloud_skill.tools.common import (
    box_dict,
    camera_dict,
    fail,
    member,
    parse_handle,
    r3,
)
from point_cloud_skill.tools.rendering import (
    tint_name,
    check_images,
    default_variants,
    render,
    visible_in,
)


def _size(ctx: Any) -> tuple[int, int]:
    w, h = ctx.image_policy.size
    return int(w), int(h)


def _drawable_box(ctx: Any) -> Box:
    """World AABB of the points the current view draws (active, inside the crop)."""
    st = ctx.state
    mask = drawable_mask(st, ctx.view.crop)
    if not mask.any():
        raise fail(ErrorCode.PRECONDITION_FAILED, "no drawable points (the scene is empty or the crop hides "
                                                  "everything)", suggested=["view.crop"])
    pts = np.asarray(st.xyz)[mask]
    return Box(tuple(pts.min(axis=0)), tuple(pts.max(axis=0)))


def _view_result(ctx: Any, r: Any, notes: dict[str, Any], **extra: Any) -> ToolResult:
    data: dict[str, Any] = {"render_id": str(r.record.render_id), **extra, "camera": camera_dict(r.record.camera)}
    data.update(r.info)
    data.update(notes)
    return ToolResult("ok", data=data, renders=[r.record])


def view_preset(args: dict[str, Any], ctx: Any, env: Any) -> ToolResult:
    """``view.preset``: a tightly framed preset camera on the drawable points, a handle's active points or a point
    (cube of half-size ``radius_m``, default 1 m). Units: metres; frames: world."""
    want, notes = default_variants(ctx, args.get("variants"))
    check_images(ctx, len(want))
    preset, projection = args["preset"], args.get("projection")
    focus = args.get("focus")
    radius = args.get("radius_m")
    if isinstance(focus, str):
        m = member(ctx, focus)
        if m.n_active == 0:
            raise fail(ErrorCode.PRECONDITION_FAILED, f"{m.handle} has no active points to frame", False)
        pts = np.asarray(ctx.state.xyz)[m.active]
        target: Any = Box(tuple(pts.min(axis=0)), tuple(pts.max(axis=0)))
    elif focus is not None:
        target = [float(v) for v in focus]
    else:
        target = _drawable_box(ctx)
    w, h = _size(ctx)
    try:
        cam = cameras.preset(ctx.state, preset, projection, target, radius, width=w, height=h)
    except ValueError as e:
        raise fail(ErrorCode.INVALID_ARGS, str(e)) from None
    # the default first view (o:0) draws the observer in its top view
    first_top = getattr(ctx, "ego_pose", None) is not None and is_first_view(ctx) and preset == "top"
    observer = observer_overlay(ctx, env) if first_top else None
    r = render(ctx, env.session(ctx), cam, show=want, seed=env.seed, given_mark=args.get("given_mark", True),
               markers=args.get("markers"), observer=observer)
    ctx.set_view(camera=cam)
    extra: dict[str, Any] = {}
    if observer is not None:
        extra["observer"] = observer_entry(ctx, r.observer_drawn, f"this top view ({r.record.render_id})")
    return _view_result(ctx, r, notes, preset=preset, projection=cam.projection, **extra)


def view_set(args: dict[str, Any], ctx: Any, env: Any) -> ToolResult:
    """``view.set``: an absolute agent camera (world, metres; exactly one of ``fov_v_deg``/``ortho_height_m``)."""
    want, notes = default_variants(ctx, args.get("variants"))
    check_images(ctx, len(want))
    w, h = _size(ctx)
    eye = tuple(float(v) for v in args["eye"])
    tgt = tuple(float(v) for v in args["target"])
    up = tuple(float(v) for v in args.get("up", (0.0, 0.0, 1.0)))
    dist = float(np.linalg.norm(np.subtract(tgt, eye)))
    ortho = "ortho_height_m" in args
    cam = Camera("ortho" if ortho else "perspective", eye, tgt, up,
                 None if ortho else float(args["fov_v_deg"]), float(args["ortho_height_m"]) if ortho else None,
                 w, h, 0.05, max(200.0, 4.0 * dist))
    try:
        cameras.view_basis(cam)
    except ValueError as e:
        raise fail(ErrorCode.INVALID_ARGS, f"{e} (eye must differ from target; up must not be parallel to the "
                                           f"viewing direction)") from None
    r = render(ctx, env.session(ctx), cam, show=want, seed=env.seed, given_mark=args.get("given_mark", True),
               markers=args.get("markers"))
    ctx.set_view(camera=cam)
    return _view_result(ctx, r, notes)


def view_orbit(args: dict[str, Any], ctx: Any, env: Any) -> ToolResult:
    """``view.orbit``: rotate the agent camera about its target (yaw about world +Z, pitch about the camera's right
    axis, eye elevation clamped to +-90 degrees) and zoom (> 1 moves closer)."""
    want, notes = default_variants(ctx, args.get("variants"))
    check_images(ctx, len(want))
    cam = cameras.orbit(ctx.view.camera, float(args.get("d_yaw_deg", 0.0)), float(args.get("d_pitch_deg", 0.0)),
                        float(args.get("zoom", 1.0)))
    r = render(ctx, env.session(ctx), cam, show=want, seed=env.seed, given_mark=args.get("given_mark", True),
               markers=args.get("markers"))
    ctx.set_view(camera=cam)
    return _view_result(ctx, r, notes)


#: ``view.ego`` defaults: vertical field of view (degrees) and the distance of the camera target along the gaze (m).
EGO_FOV_V_DEG = 70.0
EGO_TARGET_M = 2.0
#: Radius (m) around the pose for the percentile floor estimate used when no floor plane can be fitted.
EGO_FLOOR_RADIUS_M = 1.5


def ego_floor_z(ctx: Any, env: Any, x: float, y: float) -> tuple[float, str]:
    """Floor height (world z) below ``(x, y)`` and how it was found: the ``floor_fit`` plane of ``measure.height``
    (lowest large horizontal plane proposal) evaluated at ``(x, y)``; without such a plane, the 2nd percentile of
    the active points' z within :data:`EGO_FLOOR_RADIUS_M` of ``(x, y)`` (all active points if none are that close)."""
    from point_cloud_skill.runtime.errors import ActionAborted
    from point_cloud_skill.tools.measure import floor_fit

    try:
        fit = floor_fit(ctx, env)
        n, d = fit["normal"], fit["d"]
        if abs(float(n[2])) > 0.5:
            return float(-(n[0] * x + n[1] * y + d) / n[2]), "floor_fit"
    except ActionAborted:
        pass
    st = ctx.state
    pts = np.asarray(st.xyz, dtype=np.float64)[np.asarray(st.active)]
    if pts.size == 0:
        raise fail(ErrorCode.PRECONDITION_FAILED, "no active points to place the observer on", False)
    near = pts[np.hypot(pts[:, 0] - x, pts[:, 1] - y) <= EGO_FLOOR_RADIUS_M]
    use = near if len(near) >= 50 else pts
    return float(np.percentile(use[:, 2], 2)), "z_percentile"


def ego_eye_at(pose: Any, floor_z: float) -> np.ndarray:
    """The observer's eye (world metres): the pose's ``(x, y)`` and ``floor_z +``
    :data:`~point_cloud_skill.runtime.task_inputs.EGO_EYE_HEIGHT_M` (the pose's own z is ignored)."""
    from point_cloud_skill.runtime.task_inputs import EGO_EYE_HEIGHT_M

    return np.array([pose.position[0], pose.position[1], floor_z + EGO_EYE_HEIGHT_M], dtype=np.float64)


def ego_eye(ctx: Any, env: Any) -> np.ndarray:
    """The run's observer eye, placed exactly as :func:`view_ego` places its camera (floor of :func:`ego_floor_z`
    below the pose, plus the eye height). The ``"ego"`` operand of ``measure.distance`` / ``relation.query``.
    ``NO_POSE`` when the run has no pose."""
    pose = getattr(ctx, "ego_pose", None)
    if pose is None:
        raise fail(ErrorCode.NO_POSE, 'operand "ego" needs an observer pose and this run has none; use a handle or '
                                      'a point [x,y,z]', False)
    floor_z, _ = ego_floor_z(ctx, env, pose.position[0], pose.position[1])
    return ego_eye_at(pose, floor_z)


#: Observer arrow in the first views: length = this fraction of the larger horizontal extent of
#: the drawable points, clamped to the range below (metres); drawn this far above the floor.
OBSERVER_ARROW_FRACTION = 0.12
OBSERVER_ARROW_M = (0.5, 1.5)
OBSERVER_ARROW_LIFT_M = 0.05


def observer_overlay(ctx: Any, env: Any, scale: float = 1.0) -> dict[str, Any] | None:
    """The ``observer`` argument of :func:`~point_cloud_skill.tools.rendering.produce` for the run's pose (None without
    one): the arrow sits on the floor of :func:`ego_floor_z` below the pose and points along its yaw."""
    pose = getattr(ctx, "ego_pose", None)
    if pose is None:
        return None
    floor_z, _ = ego_floor_z(ctx, env, pose.position[0], pose.position[1])
    st = ctx.state
    pts = np.asarray(st.xyz, dtype=np.float64)[drawable_mask(st, ctx.view.crop)]
    ext = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))) if len(pts) else 5.0
    length = float(np.clip(OBSERVER_ARROW_FRACTION * ext, *OBSERVER_ARROW_M))
    return {"position": pose.position, "yaw_deg": pose.yaw_deg, "z": floor_z + OBSERVER_ARROW_LIFT_M,
            "length_m": length, "scale": scale}


def observer_entry(ctx: Any, drawn: bool, where: str = "") -> dict[str, Any]:
    """The ``o:0`` ``observer`` entry: the run's pose, whether the first view drew it, and a
    one-line note (``where``: the tiles or view that show the arrow)."""
    from point_cloud_skill.runtime.task_inputs import OBSERVER_NOT_DRAWN_NOTE

    pose = ctx.ego_pose
    note = (f"The observer (the task's pose) is the cyan arrow in {where}: the disc is where they stand, the arrow "
            f"points where they face." if drawn else OBSERVER_NOT_DRAWN_NOTE)
    return {**pose.to_dict(), "drawn": bool(drawn), "note": note}


def is_first_view(ctx: Any) -> bool:
    """True while the engine makes ``o:0`` (a script call without an action ID)."""
    return getattr(ctx, "action_id", "") is None and getattr(ctx, "actor", None) == "script"


def ego_camera(pose: Any, floor_z: float, width: int, height: int, d_yaw_deg: float = 0.0,
               d_pitch_deg: float = 0.0, fov_v_deg: float = EGO_FOV_V_DEG) -> Camera:
    """The observer's perspective camera: eye at the pose's ``(x, y)`` and ``floor_z +``
    :data:`~point_cloud_skill.runtime.task_inputs.EGO_EYE_HEIGHT_M` (the pose's own z is ignored), gaze at heading
    ``yaw_deg + d_yaw_deg`` (degrees from +X toward +Y, counter-clockwise from above, so a positive offset turns
    left) and elevation ``d_pitch_deg`` (positive looks up), up = +Z."""
    yaw = np.radians(float(pose.yaw_deg) + float(d_yaw_deg))
    pitch = np.radians(float(d_pitch_deg))
    eye = ego_eye_at(pose, floor_z)
    gaze = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    tgt = eye + EGO_TARGET_M * gaze
    return Camera("perspective", tuple(float(v) for v in eye), tuple(float(v) for v in tgt), (0.0, 0.0, 1.0),
                  float(fov_v_deg), None, int(width), int(height), 0.05, 200.0)


def view_ego(args: dict[str, Any], ctx: Any, env: Any) -> ToolResult:
    """``view.ego``: render the observer's own view from the run's pose
    (``ctx.ego_pose``; :func:`ego_camera` at the floor height of :func:`ego_floor_z`). ``d_yaw_deg`` /
    ``d_pitch_deg`` look around from the same spot (positive: left / up); ``fov_v_deg`` default
    :data:`EGO_FOV_V_DEG`. The agent camera becomes this camera. ``PRECONDITION_FAILED`` without a pose."""
    pose = getattr(ctx, "ego_pose", None)
    if pose is None:
        raise fail(ErrorCode.PRECONDITION_FAILED, "this run has no observer pose, so there is no ego view; use "
                                                  "view.set or view.preset", False, ["view.set", "view.preset"])
    want, notes = default_variants(ctx, args.get("variants"))
    check_images(ctx, len(want))
    w, h = _size(ctx)
    floor_z, how = ego_floor_z(ctx, env, pose.position[0], pose.position[1])
    d_yaw, d_pitch = float(args.get("d_yaw_deg", 0.0)), float(args.get("d_pitch_deg", 0.0))
    cam = ego_camera(pose, floor_z, w, h, d_yaw, d_pitch, float(args.get("fov_v_deg", EGO_FOV_V_DEG)))
    r = render(ctx, env.session(ctx), cam, show=want, seed=env.seed, given_mark=args.get("given_mark", True),
               markers=args.get("markers"))
    ctx.set_view(camera=cam)
    heading = ((float(pose.yaw_deg) + d_yaw + 180.0) % 360.0) - 180.0
    ego = {"pose": pose.to_dict(), "eye": list(r3(v) for v in cam.eye), "floor_z": r3(floor_z), "floor": how,
           "heading_deg": round(heading, 1), "pitch_deg": round(d_pitch, 1),
           "text": "The observer's own view. With no yaw offset, image right is the observer's right; frame "
                   "\"ego\" always uses the pose itself, not the offsets."}
    return _view_result(ctx, r, notes, ego=ego)


def view_crop(args: dict[str, Any], ctx: Any, env: Any) -> ToolResult:
    """``view.crop``: set or clear the render-only crop box (world AABB, inclusive). Never deletes points; points
    outside are not drawn and cannot be picked. Returns one render of the current agent camera."""
    want, notes = default_variants(ctx, None)
    check_images(ctx, len(want))
    st = ctx.state
    n_active = int(np.count_nonzero(st.active))
    if args.get("clear"):
        crop, cutaway = None, None
    else:
        lo, hi = args["box"]["min"], args["box"]["max"]
        if any(a > b for a, b in zip(lo, hi)):
            raise fail(ErrorCode.INVALID_ARGS, "crop box has min > max on some axis")
        crop = Box(tuple(float(v) for v in lo), tuple(float(v) for v in hi))
        if not drawable_mask(st, crop).any():
            raise fail(ErrorCode.INVALID_ARGS, "the crop box contains no active points")
        mode = args.get("cutaway", "none")
        # what is hidden is decided per render (it depends on the camera) and recorded in each RenderRecord
        cutaway = CutawaySpec("auto", [], "auto: camera-facing wall/ceiling planes hidden per render") \
            if mode == "auto" else None
    old = ctx.view
    if old.cutaway is not None and cutaway is None:  # never drop the cutaway silently
        notes["cutaway_reset"] = ("this call turned the cutaway off (cutaway defaults to none); add "
                                  "\"cutaway\": \"auto\" with a box to keep walls facing the camera hidden")
    ctx.set_view(crop=crop, cutaway=cutaway)
    try:
        r = render(ctx, env.session(ctx), ctx.view.camera, show=want, seed=env.seed)
    except Exception:
        ctx.set_view(crop=old.crop, cutaway=old.cutaway)
        raise
    n_draw = int(np.count_nonzero(drawable_mask(st, crop)))
    return _view_result(ctx, r, notes, crop=None if crop is None else box_dict(crop.min, crop.max),
                        hidden_points=n_active - n_draw, drawn_points=n_draw)


def select_show(args: dict[str, Any], ctx: Any, env: Any) -> ToolResult:
    """``select.show``: one render with up to 6 memberships tinted (palette order) and the rest dimmed. Uses the
    agent camera, or ``preset`` framing the union; does not move the agent camera."""
    check_images(ctx, 1)
    members = [member(ctx, parse_handle(h)) for h in args["handles"]]
    union = np.unique(np.concatenate([m.active for m in members])) if members else np.zeros(0, np.int64)
    if union.size == 0:
        raise fail(ErrorCode.PRECONDITION_FAILED, "none of the handles has active points", False)
    if "preset" in args:
        pts = np.asarray(ctx.state.xyz)[union]
        w, h = _size(ctx)
        cam = cameras.preset(ctx.state, args["preset"], None, Box(tuple(pts.min(axis=0)), tuple(pts.max(axis=0))),
                             None, width=w, height=h)
    else:
        cam = ctx.view.camera
    session = env.session(ctx)
    r = render(ctx, session, cam, show=["highlight"], main="highlight",
               highlight=[(m.handle, m.active) for m in members], seed=env.seed)
    shown = {}
    for i, m in enumerate(members):
        vis = visible_in(ctx, session, m.active, r.record.render_id)
        shown[str(m.handle)] = {"tint": tint_name(i), "n_active": m.n_active,
                                "n_visible": vis, "visible_fraction": None if not m.n_active or vis is None
                                else r3(vis / m.n_active)}
    return ToolResult("ok", data={"render_id": str(r.record.render_id), "handles": shown,
                                  "camera": camera_dict(cam), **r.info}, renders=[r.record])
