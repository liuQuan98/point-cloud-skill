"""Per-view framing (``point_cloud_skill.render.framing``): centring, fill, no edge contact, the 15% back-off path,
fixed view direction, determinism. Synthetic scene, CPU renderer, no display."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from point_cloud_skill.session.factory import load_store
from point_cloud_skill.contracts import Camera
from point_cloud_skill.render import Renderer, RenderOpts, cameras
from point_cloud_skill.render.framing import (
    BACK_OFF,
    FIT_FILL,
    back_off,
    bearing_deg,
    content_stats,
    fit_view,
    frame_view,
)


@pytest.fixture(scope="module")
def state():
    return load_store("synthetic:table_chairs").state


@pytest.fixture(scope="module")
def renderer():
    return Renderer(width=640, height=478)


def _render(renderer, state):
    def fn(cam: Camera):
        _, images = renderer.render(state, cam, RenderOpts())
        return images["ids"], images
    return fn


def _fwd(cam: Camera) -> np.ndarray:
    return cameras.view_basis(cam)[2]


@pytest.mark.parametrize("preset, projection, yaw", [("oblique", None, 0), ("oblique", None, 90),
                                                     ("oblique", None, 200), ("top", "ortho", 0),
                                                     ("front", None, 0)])
def test_fit_centres_and_fills(state, renderer, preset, projection, yaw):
    cam0 = cameras.preset(state, preset, projection, None, None)
    if yaw:
        cam0 = cameras.orbit(cam0, d_yaw_deg=yaw)
    cam0 = cameras.orbit(cam0, zoom=0.6)  # start too far away and off-centre
    cam0 = replace(cam0, target=tuple(np.add(cam0.target, [0.4, -0.3, 0.1])),
                   eye=tuple(np.add(cam0.eye, [0.4, -0.3, 0.1])))
    fr = frame_view(cam0, _render(renderer, state), state.xyz)
    st = fr.stats
    assert fr.renders == 2 and not fr.backed_off
    assert abs(st.offset_px[0]) <= 3 and abs(st.offset_px[1]) <= 3, st
    assert 0.85 <= st.fill <= 0.92, st
    assert not st.touches_edge
    assert np.allclose(_fwd(fr.camera), _fwd(cam0), atol=1e-9)      # the direction never changes
    assert np.allclose(fr.camera.up, cam0.up) and fr.camera.fov_v_deg == cam0.fov_v_deg
    assert abs(bearing_deg(fr.camera) - bearing_deg(cam0)) < 1e-6 or preset == "top"


def test_fit_is_deterministic(state, renderer):
    cam0 = cameras.preset(state, "oblique", None, None, None)
    a = frame_view(cam0, _render(renderer, state), state.xyz)
    b = frame_view(cam0, _render(renderer, state), state.xyz)
    assert a.camera == b.camera
    assert np.array_equal(a.payload["ids"], b.payload["ids"])


def test_fit_view_exact_for_given_points(state, renderer):
    """One fit_view step: the projected box of the visible points is centred and fills FIT_FILL exactly."""
    cam0 = cameras.preset(state, "oblique", None, None, None)
    _, images = renderer.render(state, cam0, RenderOpts())
    cam = fit_view(cam0, images["ids"], state.xyz)
    vis = np.unique(images["ids"][images["ids"] >= 0])
    uv, _, _ = cameras.project(cam, np.asarray(state.xyz)[vis])
    lo, hi = uv.min(axis=0), uv.max(axis=0)
    fill = max((hi[0] - lo[0]) / cam.width, (hi[1] - lo[1]) / cam.height)
    assert abs(fill - FIT_FILL) < 1e-6
    assert np.allclose((lo + hi) / 2, [cam.width / 2, cam.height / 2], atol=1e-4)


def test_back_off_path(state, renderer):
    """A view that still touches an edge after the fit backs off by 15% (target and direction fixed)."""
    real = _render(renderer, state)
    calls = []

    def fn(cam):
        calls.append(cam)
        ids, images = real(cam)
        if len(calls) == 2:  # pretend the re-render grew (e.g. the cutaway hid less): content at the edge
            ids = ids.copy()
            ids[0, 0] = int(np.flatnonzero(state.active)[0])
        return ids, images
    cam0 = cameras.preset(state, "oblique", None, None, None)
    fr = frame_view(cam0, fn, state.xyz)
    assert fr.renders == 3 and fr.backed_off and len(calls) == 3
    fitted = calls[1]
    d_fit = np.linalg.norm(np.subtract(fitted.eye, fitted.target))
    d_new = np.linalg.norm(np.subtract(fr.camera.eye, fr.camera.target))
    assert d_new == pytest.approx(d_fit * BACK_OFF)
    assert fr.camera.target == fitted.target
    assert np.allclose(_fwd(fr.camera), _fwd(fitted))
    ortho = cameras.preset(state, "top", "ortho", None, None)
    assert back_off(ortho).ortho_height_m == pytest.approx(ortho.ortho_height_m * BACK_OFF)


def test_empty_view_unchanged(state):
    cam = cameras.preset(state, "oblique", None, None, None)
    empty = np.full((478, 640), -1, dtype=np.int64)
    assert fit_view(cam, empty, state.xyz) == cam
    assert content_stats(empty) is None
    fr = frame_view(cam, lambda c: (empty, None), state.xyz)
    assert fr.camera == cam and fr.renders == 1 and fr.stats is None


def test_content_stats():
    ids = np.full((10, 20), -1, dtype=np.int64)
    ids[2:5, 4:12] = 7
    st = content_stats(ids)
    assert st.bbox == (4, 2, 11, 4) and st.fill == pytest.approx(max(8 / 20, 3 / 10))
    assert st.offset_px == (-2.0, -1.5) and not st.touches_edge
    ids[9, 0] = 1
    assert content_stats(ids).touches_edge
