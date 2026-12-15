"""Camera model: projection conventions, presets and framing, orbit/zoom."""

from __future__ import annotations

import math

import numpy as np
import pytest

from point_cloud_skill.contracts import Box, Camera
from point_cloud_skill.render import cameras
from point_cloud_skill.testing.fakes import FakeScene
from tests.render.synth_scenes import table_chairs


def test_perspective_projection_matches_pinhole_and_fov_is_vertical():
    cam = Camera("perspective", (0, 0, 0), (0, 1, 0), (0, 0, 1), 60.0, None, 640, 478)
    # straight ahead -> image centre; depth along forward
    uv, d, iv = cameras.project(cam, [[0, 5, 0]])
    assert np.allclose(uv, [[320, 239]]) and np.allclose(d, 5) and iv.all()
    # a point at +fov/2 elevation lands on the top edge (v = 0); +x world is image right
    t = math.tan(math.radians(30))
    uv, _, _ = cameras.project(cam, [[0, 2, 2 * t], [0.5, 2, 0]])
    assert np.isclose(uv[0, 1], 0.0) and np.isclose(uv[0, 0], 320)
    assert uv[1, 0] > 320 and np.isclose(uv[1, 0], 320 + (239 / t) * 0.25)
    # behind the camera or beyond far: not in view
    _, _, iv = cameras.project(cam, [[0, -1, 0], [0, 300, 0], [0, 0.01, 0]])
    assert not iv.any()


def test_ortho_projection_metric():
    cam = Camera("ortho", (1, 2, 10), (1, 2, 0), (0, 1, 0), None, 4.78, 640, 478)  # 100 px / m
    uv, d, _ = cameras.project(cam, [[1, 2, 3], [2, 2, 0], [1, 3, 5]])
    assert np.allclose(uv, [[320, 239], [420, 239], [320, 139]]) and np.allclose(d, [7, 10, 5])


@pytest.mark.parametrize("proj", ["ortho", "perspective"])
def test_unproject_inverts_project(proj):
    s = FakeScene()
    cam = cameras.preset(s, "oblique", proj, None, None)
    uv, d, _ = cameras.project(cam, s.xyz)
    assert np.allclose(cameras.unproject(cam, uv, d), s.xyz, atol=1e-9)


def test_top_ortho_axes_and_table_centroid_centred():
    """Acceptance: ortho top of table_chairs, table centroid within 2 px of the image centre; +X step moves it
    right, +Y step moves it up."""
    s, table = table_chairs()
    c = s.xyz[table].mean(axis=0)
    tbox = Box(tuple(s.xyz[table].min(0)), tuple(s.xyz[table].max(0)))
    uvb, _, _ = cameras.project(cameras.preset(s, "top", "ortho", tbox, None), [np.add(tbox.min, tbox.max) / 2])
    assert np.allclose(uvb, [[320, 239]])  # a box focus centres the box
    # the table sits at the scene centre: framed by the whole scene, or by the table centroid with a radius
    for focus, radius in ((None, None), (tuple(c), 1.0)):
        cam = cameras.preset(s, "top", "ortho", focus, radius)
        assert cam.projection == "ortho" and cam.ortho_height_m > 0
        uv, _, iv = cameras.project(cam, c[None])
        assert iv.all() and np.hypot(uv[0, 0] - 320, uv[0, 1] - 239) <= 2.0, (focus, uv)
        right, up, fwd = cameras.view_basis(cam)
        assert np.allclose(right, [1, 0, 0]) and np.allclose(up, [0, 1, 0]) and np.allclose(fwd, [0, 0, -1])
        for step, axis, sign in (((0.1, 0, 0), 0, +1), ((0, 0.1, 0), 1, -1)):
            moved, mtable = table_chairs(table_offset=step)
            uv2, _, _ = cameras.project(cam, moved.xyz[mtable].mean(axis=0)[None])
            delta = uv2[0] - uv[0]
            assert np.isclose(delta[axis], sign * 0.1 * cameras.focal_px(cam), atol=1e-6)
            assert abs(delta[1 - axis]) < 1e-6


@pytest.mark.parametrize("name", cameras.PRESETS)
@pytest.mark.parametrize("proj", ["ortho", "perspective"])
@pytest.mark.parametrize("size", [(640, 478), (300, 500)])
def test_preset_frames_focus_tightly_with_margin(name, proj, size):
    s = FakeScene()
    box = Box((0.7, 0.6, 0.0), (3.3, 2.6, 0.8))
    cam = cameras.preset(s, name, proj, box, None, width=size[0], height=size[1])
    corners = np.array([[x, y, z] for x in (box.min[0], box.max[0]) for y in (box.min[1], box.max[1])
                        for z in (box.min[2], box.max[2])])
    uv, _, iv = cameras.project(cam, corners)
    assert iv.all()
    W, H = size
    # 5% margin on each side of the binding axis: tight but fully inside
    lo_x, hi_x, lo_y, hi_y = uv[:, 0].min(), uv[:, 0].max(), uv[:, 1].min(), uv[:, 1].max()
    gx = min(lo_x, W - hi_x) / W
    gy = min(lo_y, H - hi_y) / H
    assert min(gx, gy) >= 0.05 / 1.1 - 1e-6
    assert min(gx, gy) <= 0.06
    if proj == "ortho":  # extent centred
        assert abs((lo_x + hi_x) / 2 - W / 2) < 1e-6 and abs((lo_y + hi_y) / 2 - H / 2) < 1e-6


def test_preset_directions_follow_protocol():
    s = FakeScene()
    want_fwd = {"top": (0, 0, -1), "front": (0, 1, 0), "back": (0, -1, 0), "left": (1, 0, 0), "right": (-1, 0, 0)}
    for name, fwd in want_fwd.items():
        cam = cameras.preset(s, name, "perspective", None, None)
        assert np.allclose(cameras.view_basis(cam)[2], fwd)
    cam = cameras.preset(s, "oblique", None, None, None)
    f = cameras.view_basis(cam)[2]
    assert cam.projection == "perspective" and f[0] > 0 and f[1] > 0 and f[2] < 0
    assert cameras.preset(s, "top", None, None, None).projection == "ortho"
    assert cameras.preset(s, "front", None, None, None).projection == "perspective"


def test_preset_point_focus_and_errors():
    s = FakeScene()
    cam = cameras.preset(s, "front", "perspective", (2.0, 1.0, 0.3), 0.5)
    assert np.allclose(cam.target, (2.0, 1.0, 0.3))
    uv, _, _ = cameras.project(cam, [[2.0, 1.0, 0.3]])
    assert np.allclose(uv, [[320, 239]])
    ortho = cameras.preset(s, "top", "ortho", (2.0, 1.0, 0.3), 0.5)
    assert np.isclose(ortho.ortho_height_m, 1.0 * 1.1)  # 1 m cube, height-bound at 640x478, 5% margins
    with pytest.raises(ValueError):
        cameras.preset(s, "under", None, None, None)
    with pytest.raises(ValueError):
        cameras.preset(s, "top", "fisheye", None, None)
    with pytest.raises(ValueError):
        cameras.preset(s, "top", None, (1.0, 2.0), None)


def test_orbit_yaw_pitch_zoom():
    s = FakeScene()
    cam = cameras.preset(s, "front", "perspective", (2.0, 1.0, 0.3), 1.0)
    tgt = np.array(cam.target)
    # yaw +90 (counter-clockwise from above): looking along +Y becomes looking along -X
    c2 = cameras.orbit(cam, d_yaw_deg=90)
    assert np.allclose(cameras.view_basis(c2)[2], (-1, 0, 0), atol=1e-12)
    assert np.allclose(c2.target, cam.target)
    assert np.isclose(np.linalg.norm(np.array(c2.eye) - tgt), np.linalg.norm(np.array(cam.eye) - tgt))
    # pitch +30 raises the eye; clamped at the pole without flipping
    c3 = cameras.orbit(cam, d_pitch_deg=30)
    assert c3.eye[2] > cam.eye[2] and np.isclose(cameras.view_basis(c3)[2][2], -math.sin(math.radians(30)))
    c4 = cameras.orbit(cam, d_pitch_deg=80)
    c5 = cameras.orbit(c4, d_pitch_deg=80)
    assert np.allclose(cameras.view_basis(c5)[2], (0, 0, -1), atol=1e-9)
    assert np.allclose(cameras.view_basis(c5)[1], (0, 1, 0), atol=1e-9)   # image up stays +Y
    # zoom: perspective halves the distance; ortho halves the viewport height
    c6 = cameras.orbit(cam, zoom=2.0)
    assert np.isclose(np.linalg.norm(np.array(c6.eye) - tgt), np.linalg.norm(np.array(cam.eye) - tgt) / 2)
    top = cameras.preset(s, "top", "ortho", None, None)
    t2 = cameras.orbit(top, zoom=2.0)
    assert np.isclose(t2.ortho_height_m, top.ortho_height_m / 2) and t2.eye == top.eye
    # pitching a top view keeps it non-degenerate
    t3 = cameras.orbit(top, d_pitch_deg=-40, d_yaw_deg=30)
    cameras.view_basis(t3)
    with pytest.raises(ValueError):
        cameras.orbit(cam, zoom=0)


def test_view_basis_rejects_degenerate_cameras():
    with pytest.raises(ValueError):
        cameras.view_basis(Camera("perspective", (0, 0, 1), (0, 0, 0), (0, 0, 1), 60.0, None))
    with pytest.raises(ValueError):
        cameras.view_basis(Camera("perspective", (0, 0, 0), (0, 0, 0), (0, 1, 0), 60.0, None))
