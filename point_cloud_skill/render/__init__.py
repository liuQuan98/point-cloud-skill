"""Camera model, offscreen RGB/depth/ID passes, exact picking, render records; overlays.

Public API::

    r = Renderer(width=640, height=478, backend="auto")      # one per engine; not thread-safe
    rec, images = r.render(state, camera, RenderOpts())       # rec.render_id is None until the runtime assigns it
    pick(rec, images["ids"], images["depth"], pixel, radius_px, state=state) -> PickResult
    cameras.preset(state, name, projection, focus, radius_m) -> Camera
    cameras.orbit(cam, d_yaw_deg, d_pitch_deg, zoom) -> Camera
    cameras.project(cam, xyz) -> (uv, depth, in_view)
    is_stale(rec, state) / stale_error(rec, state)            # STALE_RENDER helper for the runtime
    save_render(rec, images, run_dir, render_id) / load_render(rec, run_dir)
    overlays.compose(rgb, rec, ids, depth, state, OverlaySpec(...)) -> {"clean", "marked", "ids", "depth",
        "record", "marks_drawn", "marks_omitted", "not_visible", "hidden_note"}
"""

from point_cloud_skill.render import cameras, overlays
from point_cloud_skill.render.colors import RenderPreconditionError
from point_cloud_skill.render.artifacts import assign_render_id, load_render, save_render
from point_cloud_skill.render.picking import (
    AMBIGUITY_THRESHOLD,
    StaleRenderError,
    ambiguous_pick_warning,
    is_stale,
    pick,
    stale_error,
)
from point_cloud_skill.render.overlays import OverlaySpec, compose
from point_cloud_skill.render.renderer import (
    DEFAULT_BACKGROUND,
    DEFAULT_POINT_SIZE_PX,
    Renderer,
    RenderOpts,
    drawable_mask,
    validate_id_pass,
)

__all__ = [
    "AMBIGUITY_THRESHOLD", "DEFAULT_BACKGROUND", "DEFAULT_POINT_SIZE_PX", "OverlaySpec", "RenderOpts",
    "RenderPreconditionError", "Renderer", "StaleRenderError", "ambiguous_pick_warning", "assign_render_id",
    "cameras", "compose", "drawable_mask", "is_stale", "load_render", "overlays", "pick", "save_render",
    "stale_error", "validate_id_pass",
]
