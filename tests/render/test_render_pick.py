"""Pick semantics on hand-built buffers and real renders."""

from __future__ import annotations

import numpy as np
import pytest

from point_cloud_skill.contracts import Camera, Command, ErrorCode, Handle, RenderRecord, WarningCode
from point_cloud_skill.render import (
    AMBIGUITY_THRESHOLD,
    Renderer,
    RenderOpts,
    StaleRenderError,
    ambiguous_pick_warning,
    cameras,
    is_stale,
    pick,
    stale_error,
)
from point_cloud_skill.testing.fakes import FakeScene, FakeStore
from tests.render.synth_scenes import SynthScene, overlap

W, H = 40, 30


def _rec(scene_rev=0, rid=None):
    cam = Camera("ortho", (0, 0, 10), (0, 0, 0), (0, 1, 0), None, 3.0, W, H)
    return RenderRecord(rid, scene_rev, cam, 2.0, (0.55, 0.55, 0.55), "rgb")


def _buffers():
    return np.full((H, W), -1, np.int64), np.full((H, W), np.inf, np.float32)


def test_pick_nearest_pixel_centre_wins():
    ids, dep = _buffers()
    ids[10, 12], dep[10, 12] = 7, 5.0      # distance 2 from (10, 10)
    ids[11, 11], dep[11, 11] = 9, 1.0      # distance sqrt(2): nearer, wins despite larger ID
    p = pick(_rec(), ids, dep, (10, 10), 3)
    assert p.status == "exact" and p.point_id == 9 and p.depth == 1.0 and p.candidates == [7]


def test_pick_tie_on_distance_goes_to_smaller_depth_then_lower_id():
    ids, dep = _buffers()
    ids[10, 11], dep[10, 11] = 5, 2.0
    ids[10, 9], dep[10, 9] = 3, 2.5
    ids[9, 10], dep[9, 10] = 8, 1.5        # same distance 1, smallest depth -> wins
    assert pick(_rec(), ids, dep, (10, 10), 1).point_id == 8
    dep[9, 10] = 2.0                       # now depth tie between 5 and 8 -> lower ID 5
    assert pick(_rec(), ids, dep, (10, 10), 1).point_id == 5


def test_pick_radius_is_euclidean_and_zero_radius_is_the_pixel_only():
    ids, dep = _buffers()
    ids[12, 12], dep[12, 12] = 4, 1.0      # distance sqrt(8) ~ 2.83 from (10, 10)
    assert pick(_rec(), ids, dep, (10, 10), 2).status == "miss"
    assert pick(_rec(), ids, dep, (10, 10), 3).point_id == 4
    assert pick(_rec(), ids, dep, (10, 10), 0).status == "miss"
    assert pick(_rec(), ids, dep, (12, 12), 0).point_id == 4


def test_pick_window_clipped_at_border_and_invalid_inputs():
    ids, dep = _buffers()
    ids[0, 0], dep[0, 0] = 1, 1.0
    assert pick(_rec(), ids, dep, (2, 1), 3).point_id == 1
    for bad in ((W, 0), (0, H), (-1, 0), (1.5, 2)):
        with pytest.raises(ValueError):
            pick(_rec(), ids, dep, bad, 0)
    for r in (-1, 17, 1.5):
        with pytest.raises(ValueError):
            pick(_rec(), ids, dep, (1, 1), r)
    with pytest.raises(ValueError):
        pick(_rec(), ids[:, :-1], dep[:, :-1], (1, 1), 0)


def test_pick_on_fakescene_render_exact_and_background_miss():
    """Equivalent of test_stack_conformance.test_pick on FakeScene."""
    s = FakeScene()
    rec, im = Renderer().render(s, cameras.preset(s, "top", "ortho", None, None), RenderOpts())
    ys, xs = np.nonzero(im["ids"] >= 0)
    x, y = int(xs[len(xs) // 2]), int(ys[len(ys) // 2])
    p = pick(rec, im["ids"], im["depth"], (x, y), state=s)
    assert p.status == "exact" and p.point_id == im["ids"][y, x] and p.ambiguity == 0.0
    assert np.allclose(p.xyz, s.xyz[p.point_id])
    bg = np.argwhere(im["ids"] < 0)
    assert len(bg) and pick(rec, im["ids"], im["depth"], (int(bg[0][1]), int(bg[0][0])), state=s).status == "miss"


def test_pick_without_state_unprojects_pixel_centre():
    s = FakeScene()
    cam = cameras.preset(s, "oblique", "perspective", None, None)
    rec, im = Renderer().render(s, cam, RenderOpts(point_size_px=2.0))
    ys, xs = np.nonzero(im["ids"] >= 0)
    x, y = int(xs[0]), int(ys[0])
    p = pick(rec, im["ids"], im["depth"], (x, y))
    true = s.xyz[p.point_id]
    # exact along the view axis, within a splat laterally
    px_m = p.depth / cameras.focal_px(cam)
    assert np.linalg.norm(np.asarray(p.xyz) - true) <= 2.0 * px_m * 1.01


def test_overlap_tie_break_coincident_points():
    """Equivalent of test_stack_conformance.test_overlap_pick_tie_breaks: at equal depth the smaller ID wins."""
    s = overlap()
    rec, im = Renderer().render(s, cameras.preset(s, "top", "ortho", None, None), RenderOpts())
    shown = np.unique(im["ids"][im["ids"] >= 0])
    xyz = s.xyz
    # every coincident group that is visible shows only its smallest ID
    _, inv, counts = np.unique(xyz, axis=0, return_inverse=True, return_counts=True)
    group_min = np.full(counts.size, np.iinfo(np.int64).max)
    np.minimum.at(group_min, inv.reshape(-1), np.arange(len(xyz)))
    dup_ids = np.flatnonzero(counts[inv.reshape(-1)] > 1)
    assert dup_ids.size == 1200
    visible_dups = np.intersect1d(shown, dup_ids)
    assert visible_dups.size > 0
    assert np.array_equal(visible_dups, np.intersect1d(visible_dups, group_min[inv.reshape(-1)][visible_dups]))
    assert np.all(group_min[inv.reshape(-1)][visible_dups] == visible_dups)
    # and the pick on such a pixel returns the group minimum
    pid = int(visible_dups[0])
    y, x = np.argwhere(im["ids"] == pid)[0]
    p = pick(rec, im["ids"], im["depth"], (int(x), int(y)), state=s)
    same = np.flatnonzero(np.all(s.xyz == s.xyz[p.point_id], axis=1))
    assert same.size == 2 and p.point_id == same.min()


def test_coplanar_equal_depth_overlapping_splats_lower_id_wins():
    # two points 1 px apart on a plane facing an ortho camera: equal depth, overlapping 3 px splats
    cam = Camera("ortho", (0, 0, 10), (0, 0, 0), (0, 1, 0), None, 1.0, 100, 100)   # 100 px per metre
    xyz = np.array([[0.01, 0.0, 0.0], [0.0, 0.0, 0.0]])   # ID 0 at u=51.0, ID 1 at u=50.0
    s = SynthScene(xyz)
    rec, im = Renderer(100, 100).render(s, cam, RenderOpts(point_size_px=3.0))
    # centre rule (u - 1.5, u + 1.5]: ID 1 covers columns 49..51, ID 0 covers 50..52, rows 49..51
    rows = im["ids"][49:52]
    assert (rows[:, 49] == 1).all() and (rows[:, 50:53] == 0).all()
    assert (im["ids"][:, 48] == -1).all() and (im["ids"][:, 53] == -1).all()
    assert (im["ids"][48] == -1).all() and (im["ids"][52] == -1).all()


def test_occluded_point_never_picked():
    cam = Camera("ortho", (0, 0, 10), (0, 0, 0), (0, 1, 0), None, 1.0, 50, 50)
    s = SynthScene(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))   # ID 1 is above (closer) and hides ID 0
    rec, im = Renderer(50, 50).render(s, cam, RenderOpts(point_size_px=4.0))
    assert set(np.unique(im["ids"]).tolist()) == {-1, 1}
    p = pick(rec, im["ids"], im["depth"], (25, 25), 16, state=s)
    assert p.point_id == 1 and 0 not in p.candidates and np.isclose(p.depth, 9.0)


def test_stale_render_helper_and_pick_raises():
    store = FakeStore()
    s = store.state
    rec, im = Renderer().render(s, cameras.preset(s, "top", "ortho", None, None), RenderOpts())
    assert not is_stale(rec, s) and stale_error(rec, s) is None
    # a membership command does not change scene_rev: render stays fresh
    payload = {"kind": "sel", "ids": [1, 2, 3], "name": "a", "provenance": {"tool": "t"}}
    assert store.commit(Command.create("c1", "selection.create", payload, s.rev)).ok
    assert not is_stale(rec, s)
    assert store.commit(Command.create("c2", "points.delete", {"handle": "sel:1"}, s.rev)).ok
    assert is_stale(rec, s)
    from dataclasses import replace
    err = stale_error(replace(rec, render_id=Handle("r", 6)), s)
    assert err.code == ErrorCode.STALE_RENDER and err.retryable
    assert err.message == "r:6 shows scene_rev 0; current is 1"
    ys, xs = np.nonzero(im["ids"] >= 0)
    with pytest.raises(StaleRenderError) as ei:
        pick(rec, im["ids"], im["depth"], (int(xs[0]), int(ys[0])), state=s)
    assert ei.value.error_info.code == ErrorCode.STALE_RENDER
    # a fresh render of the new revision shows the new scene_rev and no deleted point
    rec2, im2 = Renderer().render(s, cameras.preset(s, "top", "ortho", None, None), RenderOpts())
    assert rec2.scene_rev == s.rev == 1 != rec.scene_rev
    assert not np.isin(im2["ids"], [1, 2, 3]).any()


def test_approximate_path_agrees_with_exact_and_reports_ambiguity():
    s = FakeScene()
    cam = cameras.preset(s, "top", "ortho", None, None)
    rec, im = Renderer().render(s, cam, RenderOpts())
    rng = np.random.default_rng(0)
    fg = np.argwhere(im["ids"] >= 0)
    agree = 0
    for y, x in fg[rng.choice(len(fg), 200, replace=False)]:
        e = pick(rec, im["ids"], im["depth"], (int(x), int(y)), state=s)
        a = pick(rec, None, im["depth"], (int(x), int(y)), state=s)
        assert a.status in ("approximate", "miss")
        if a.status == "approximate":
            assert a.ambiguity <= AMBIGUITY_THRESHOLD and ambiguous_pick_warning(a) is None
            agree += a.point_id == e.point_id
        else:
            assert a.ambiguity > AMBIGUITY_THRESHOLD
            assert ambiguous_pick_warning(a).code == WarningCode.AMBIGUOUS_PICK
    assert agree >= 150
    bg = np.argwhere(im["ids"] < 0)[0]
    assert pick(rec, None, im["depth"], (int(bg[1]), int(bg[0])), state=s).status == "miss"
    with pytest.raises(ValueError):
        pick(rec, None, im["depth"], (0, 0))


def test_approximate_coincident_points_are_ambiguous():
    cam = Camera("ortho", (0, 0, 10), (0, 0, 0), (0, 1, 0), None, 1.0, 50, 50)
    s = SynthScene(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    rec, im = Renderer(50, 50).render(s, cam, RenderOpts(point_size_px=2.0))
    p = pick(rec, None, im["depth"], (25, 25), 0, state=s)
    assert p.status == "miss" and p.ambiguity == 1.0 and ambiguous_pick_warning(p) is not None
