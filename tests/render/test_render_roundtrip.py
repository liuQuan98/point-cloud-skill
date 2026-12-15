"""Acceptance: exact pixel -> point round trip against a brute-force CPU projection.

For 500 random foreground pixels, ``pick`` must return the point whose splat covers that pixel with minimum depth
(ties: lowest ID): 100% agreement on the exact path. Background pixels must have no covering point and pick ``miss``.
Parametrised over scenes, projections, canvas sizes and point sizes.
"""

from __future__ import annotations

import numpy as np
import pytest

from point_cloud_skill.render import Renderer, RenderOpts, cameras, drawable_mask, pick, validate_id_pass
from tests.render.synth_scenes import SCENES, reference_hit


def _check_roundtrip(state, cam, size_px, n_fg=500, n_bg=100, seed=0):
    rec, im = Renderer(cam.width, cam.height).render(state, cam, RenderOpts(point_size_px=size_px))
    ids, depth = im["ids"], im["depth"]
    assert validate_id_pass(state, rec, ids, depth)
    drawable = np.flatnonzero(drawable_mask(state, None))
    rng = np.random.default_rng(seed)
    fg = np.argwhere(ids >= 0)
    bg = np.argwhere(ids < 0)
    assert len(fg) > 0
    for y, x in fg[rng.choice(len(fg), min(n_fg, len(fg)), replace=False)]:
        want = reference_hit(state, cam, size_px, int(x), int(y), drawable)
        p = pick(rec, ids, depth, (int(x), int(y)), 0, state=state)
        assert p.status == "exact" and p.point_id == want == ids[y, x], (x, y, p.point_id, want)
        assert np.array_equal(p.xyz, state.xyz[want])
        uv, d, _ = cameras.project(cam, state.xyz[want][None])
        assert np.float32(d[0]) == depth[y, x] == np.float32(p.depth)
    for y, x in bg[rng.choice(len(bg), min(n_bg, len(bg)), replace=False)]:
        assert reference_hit(state, cam, size_px, int(x), int(y), drawable) == -1
        assert pick(rec, ids, depth, (int(x), int(y)), 0, state=state).status == "miss"


@pytest.mark.parametrize("scene", sorted(SCENES))
@pytest.mark.parametrize("view", [("top", "ortho"), ("oblique", "perspective"), ("front", "perspective"),
                                  ("left", "ortho")])
def test_roundtrip_scenes(scene, view):
    state = SCENES[scene]()
    cam = cameras.preset(state, view[0], view[1], None, None)
    _check_roundtrip(state, cam, 2.0)


@pytest.mark.parametrize("size", [(640, 478), (320, 240), (257, 411), (1024, 768)])
@pytest.mark.parametrize("point_size", [1.0, 2.0, 3.0, 2.5, 0.75])
def test_roundtrip_canvas_and_point_size(size, point_size):
    state = SCENES["overlap"]()
    for name, proj in (("top", "ortho"), ("oblique", "perspective")):
        cam = cameras.preset(state, name, proj, None, None, width=size[0], height=size[1])
        _check_roundtrip(state, cam, point_size, n_fg=150, n_bg=40)


def test_roundtrip_zoomed_partial_view():
    """Points outside the image and behind the camera are clipped; splats straddling the border are partial."""
    state = SCENES["table_chairs"]()
    cam = cameras.orbit(cameras.preset(state, "oblique", "perspective", None, None), 20, -10, 3.0)
    _check_roundtrip(state, cam, 3.0)


def test_project_matches_id_buffer_with_1px_splats():
    """``cameras.project`` is consistent with the renderer: with 1 px splats, every visible point appears exactly
    at ``floor(uv)``."""
    state = SCENES["boxes3"]()
    cam = cameras.preset(state, "oblique", "perspective", None, None)
    rec, im = Renderer().render(state, cam, RenderOpts(point_size_px=1.0))
    ys, xs = np.nonzero(im["ids"] >= 0)
    uv, _, in_view = cameras.project(cam, state.xyz[im["ids"][ys, xs]])
    assert in_view.all()
    assert np.array_equal(np.floor(uv).astype(np.int64), np.column_stack([xs, ys]))
