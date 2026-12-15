"""Offscreen renderer: RGB, depth and ID passes from one camera, viewport and scene revision.

One ``Renderer`` per engine. It is not thread-safe; with the ``o3d`` backend it owns an Open3D
``OffscreenRenderer`` (and its Filament engine) for its lifetime.

Backends (recorded in ``RenderRecord.backend``):

- ``"cpu"`` -> ``"cpu_zbuffer"`` (default, chosen by ``"auto"``): IDs, depth **and RGB** come from the numpy z-buffer
  in :mod:`point_cloud_skill.render.zbuffer`. The RGB pixel at ``[x, y]`` is exactly the colour of point ``ids[y, x]``, so
  what the agent sees and what it picks are the same thing by construction. Needs no GPU or display and is
  bit-identical across runs.
- ``"o3d"`` -> ``"o3d_rgb+cpu_ids"``: RGB from Open3D 0.18 ``OffscreenRenderer`` (headless EGL when there is no
  display; ``EGL_PLATFORM=surfaceless`` is set then, see :mod:`point_cloud_skill.render.o3d_offscreen`), IDs and depth
  still from the CPU z-buffer. Where EGL cannot start, Open3D may crash the process instead of raising: callers that
  need a fallback probe first with :func:`point_cloud_skill.render.o3d_offscreen.probe`. A prototype measured 0.5-0.9% of foreground pixels
  rasterised 1 px away from the CPU splat (GPU snapping), so RGB and IDs may differ at splat edges. Optional.

Engine ownership: the CPU backend creates no Open3D engine, so it coexists with ``gui.Application`` in one process
trivially. Whether an Open3D ``OffscreenRenderer`` can coexist with a running ``gui.Application`` is not verified
here (no display in agent sessions); the GUI should keep agent renders on the CPU backend and verify the GUI side.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from point_cloud_skill.contracts import Box, Camera, Handle, RenderRecord
from point_cloud_skill.contracts.records import COLOR_MODES
from point_cloud_skill.render import cameras
from point_cloud_skill.render.colors import point_colors
from point_cloud_skill.render.zbuffer import covers, zbuffer

#: Default background, RGB floats in [0, 1] (mid-gray: gray means "no points observed").
DEFAULT_BACKGROUND: tuple[float, float, float] = (0.55, 0.55, 0.55)
DEFAULT_POINT_SIZE_PX = 2.0
BACKENDS: tuple[str, ...] = ("auto", "cpu", "o3d")
_BACKEND_NAMES = {"cpu": "cpu_zbuffer", "o3d": "o3d_rgb+cpu_ids"}


@dataclass(frozen=True)
class RenderOpts:
    """Render options.

    - ``point_size_px``: square splat edge length in pixels (default 2).
    - ``background``: RGB floats in [0, 1] (default mid-gray 0.55).
    - ``color_mode``: ``"rgb"`` | ``"height"`` | ``"intensity"`` | ``"neutral"``; never label colours.
    - ``crop``: render-time mask; only points inside the world box (inclusive) are drawn. Never deletes points.
    - ``highlight``, ``marks``, ``proposal_set``: passed through to the record for the overlays; the renderer draws
      no styling.
    """

    point_size_px: float = DEFAULT_POINT_SIZE_PX
    background: tuple[float, float, float] = DEFAULT_BACKGROUND
    color_mode: str = "rgb"
    crop: Box | None = None
    highlight: tuple[Handle, ...] = ()
    marks: dict[int, Handle] = field(default_factory=dict)
    proposal_set: Handle | None = None

    def __post_init__(self) -> None:
        if not (self.point_size_px > 0 and math.isfinite(self.point_size_px)):
            raise ValueError(f"point_size_px must be positive, got {self.point_size_px!r}")
        bg = tuple(float(c) for c in self.background)
        if len(bg) != 3 or not all(0.0 <= c <= 1.0 for c in bg):
            raise ValueError(f"background must be 3 floats in [0, 1], got {self.background!r}")
        object.__setattr__(self, "background", bg)
        if self.color_mode not in COLOR_MODES:
            raise ValueError(f"color_mode must be one of {COLOR_MODES} (never label colours), got {self.color_mode!r}")
        object.__setattr__(self, "highlight", tuple(self.highlight))


def drawable_mask(state: Any, crop: Box | None) -> np.ndarray:
    """bool[N]: points a render draws: active, inside ``crop`` (inclusive) if given, and among the display
    representatives if the scene has a ``display_subsample``."""
    mask = np.array(state.active, dtype=bool, copy=True)
    sub = getattr(state.coord, "display_subsample", None) if getattr(state, "coord", None) is not None else None
    if sub is not None:
        disp = np.zeros_like(mask)
        disp[np.asarray(sub, dtype=np.int64)] = True
        mask &= disp
    if crop is not None:
        xyz = np.asarray(state.xyz)
        lo, hi = np.asarray(crop.min), np.asarray(crop.max)
        mask &= np.all((xyz >= lo) & (xyz <= hi), axis=1)
    return mask


def background_u8(background: tuple[float, ...]) -> np.ndarray:
    """Background floats in [0, 1] -> uint8[3] (rounded)."""
    return np.array([int(round(c * 255)) for c in background[:3]], dtype=np.uint8)


class Renderer:
    """Headless point-cloud renderer producing RGB, depth and ID images from one camera.

    ``width``/``height`` are the default canvas size (use them when building cameras); the **camera's** size is
    authoritative for each render. ``backend``: ``"auto"`` (= ``"cpu"``), ``"cpu"`` or ``"o3d"`` (see module
    docstring). ``backend_name`` is the string recorded in ``RenderRecord.backend``.
    """

    def __init__(self, width: int = 640, height: int = 478, backend: str = "auto") -> None:
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
        self.width, self.height = int(width), int(height)
        self.backend = "cpu" if backend == "auto" else backend
        self.backend_name = _BACKEND_NAMES[self.backend]
        self._o3d: Any = None

    def render(self, state: Any, camera: Camera, opts: RenderOpts | None = None,
               ) -> tuple[RenderRecord, dict[str, np.ndarray]]:
        """Render ``state`` (a ``SceneState``) from ``camera``.

        Returns ``(record, images)``. ``record`` is a :class:`RenderRecord` with ``render_id=None`` (the runtime assigns
        it), ``scene_rev = state.rev`` (geometry revision), empty ``variants`` and ``backend`` set. ``images`` (new
        arrays owned by the caller): ``"rgb"`` uint8[H,W,3]; ``"depth"`` float32[H,W], metres along the view axis,
        ``+inf`` where nothing was hit; ``"ids"`` int64[H,W] point IDs, ``-1`` where nothing was hit.
        ``H, W = camera.height, camera.width``. Images are never resized.
        """
        opts = opts or RenderOpts()
        mask = drawable_mask(state, opts.crop)
        pid = np.flatnonzero(mask).astype(np.int64)
        xyz = np.asarray(state.xyz, dtype=np.float64)[pid]
        ids, depth = zbuffer(camera, xyz, pid, opts.point_size_px)
        hit = ids >= 0
        colours, mode_used = point_colors(state, ids[hit], opts.color_mode)
        if self.backend == "cpu":
            rgb = np.empty((camera.height, camera.width, 3), dtype=np.uint8)
            rgb[:] = background_u8(opts.background)
            rgb[hit] = colours
        else:
            pc_colours, _ = point_colors(state, pid, opts.color_mode)
            rgb = self._o3d_rgb(camera, xyz, pc_colours, opts)
        rec = RenderRecord(
            render_id=None, scene_rev=int(state.rev), camera=camera, point_size_px=float(opts.point_size_px),
            background=opts.background, color_mode=mode_used, crop=opts.crop, marks=dict(opts.marks),
            proposal_set=opts.proposal_set, highlight=list(opts.highlight), variants={}, backend=self.backend_name)
        return rec, {"rgb": rgb, "depth": depth, "ids": ids}

    # ------------------------------------------------------------------ optional Open3D RGB backend

    def _o3d_rgb(self, cam: Camera, xyz: np.ndarray, colours: np.ndarray, opts: RenderOpts) -> np.ndarray:
        from point_cloud_skill.render.o3d_offscreen import prepare_env

        prepare_env()                                     # EGL_PLATFORM=surfaceless on Linux without a display
        import open3d as o3d
        import open3d.visualization.rendering as R

        if self._o3d is None or self._o3d[1] != (cam.width, cam.height):
            self._o3d = (R.OffscreenRenderer(cam.width, cam.height), (cam.width, cam.height))
            self._o3d[0].scene.view.set_post_processing(False)
        r = self._o3d[0]
        r.scene.clear_geometry()
        # Filament linearises the background colour (vertex colours of the unlit shader pass through unchanged,
        # verified by a prototype), so pre-encode it with the sRGB transfer function to match the CPU background.
        r.scene.set_background([*(_srgb_encode(c) for c in opts.background), 1.0])
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.array(xyz, dtype=np.float64)))
        pc.colors = o3d.utility.Vector3dVector(colours.astype(np.float64) / 255.0)
        mat = R.MaterialRecord()
        mat.shader = "defaultUnlit"
        mat.point_size = float(opts.point_size_px)
        r.scene.add_geometry("pc", pc, mat)
        if cam.projection == "ortho":
            hh = cam.ortho_height_m / 2.0
            hw = hh * cam.width / cam.height
            r.scene.camera.set_projection(R.Camera.Projection.Ortho, -hw, hw, -hh, hh, cam.near, cam.far)
        else:  # verified by a prototype: the fov passed here is vertical
            r.scene.camera.set_projection(cam.fov_v_deg, cam.width / cam.height, cam.near, cam.far,
                                          R.Camera.FovType.Vertical)
        _, true_up, _ = cameras.view_basis(cam)
        r.scene.camera.look_at(list(cam.target), list(cam.eye), list(true_up))
        return np.array(r.render_to_image(), dtype=np.uint8)[..., :3].copy()


def _srgb_encode(c: float) -> float:
    """Linear [0, 1] -> sRGB-encoded [0, 1] (IEC 61966-2-1)."""
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1.0 / 2.4) - 0.055


def validate_id_pass(state: Any, rec: RenderRecord, ids: np.ndarray, depth: np.ndarray) -> bool:
    """Round-trip check of an ID pass against the camera model.

    True iff the buffers have the record's shape and dtypes, background pixels are ``-1``/``+inf``, and every hit
    pixel shows a drawable point (active, inside ``rec.crop``) whose splat covers that pixel at exactly the stored
    depth (float32). It does not re-derive occlusion; tests compare against a brute-force reference for that.
    """
    cam = rec.camera
    if ids.shape != (cam.height, cam.width) or depth.shape != ids.shape:
        return False
    if ids.dtype != np.int64 or depth.dtype != np.float32:
        return False
    hit = ids >= 0
    if not np.all(np.isposinf(depth[~hit])) or np.any(ids < -1):
        return False
    ys, xs = np.nonzero(hit)
    pid = ids[ys, xs]
    if pid.size == 0:
        return True
    if pid.max() >= len(state.xyz) or not drawable_mask(state, rec.crop)[pid].all():
        return False
    uv, d, _ = cameras.project(cam, np.asarray(state.xyz)[pid])
    ok = covers(uv, rec.point_size_px, np.column_stack([xs, ys])) & (d.astype(np.float32) == depth[ys, xs])
    return bool(ok.all())
