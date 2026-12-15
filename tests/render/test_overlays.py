"""Overlays: marks, leaders, tint, scale bar, axis glyph, cutaway, isolated mode; intensity wiring."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from point_cloud_skill.contracts import Camera, ErrorCode, Handle
from point_cloud_skill.render import (Renderer, RenderOpts, RenderPreconditionError, StaleRenderError, cameras,
                              validate_id_pass)
from point_cloud_skill.render import overlays as ov
from point_cloud_skill.render.overlays import OverlaySpec, compose
from point_cloud_skill.scene import SceneStore, fixtures
from tests.render.synth_scenes import SynthScene

# table_chairs fixture ID ranges (point_cloud_skill.scene.fixtures docstring)
FLOOR = np.arange(0, 6000)
WALL_Y0, WALL_Y4 = np.arange(6000, 9200), np.arange(9200, 12950)
WALL_X0, WALL_X5 = np.arange(12950, 15950), np.arange(15950, 18950)
TABLE = np.arange(18950, 21450)
CHAIRS = [np.arange(21450 + 1000 * i, 22450 + 1000 * i) for i in range(4)]


@pytest.fixture(scope="module")
def tc_state():
    return SceneStore(fixtures.make("table_chairs"), seed=0).state


def _render(state, cam, **opts):
    rec, im = Renderer().render(state, cam, RenderOpts(**opts))
    return rec, im


def _compose(state, cam, spec, **opts):
    rec, im = _render(state, cam, **opts)
    return rec, im, compose(im["rgb"], rec, im["ids"], im["depth"], state, spec)


def _tc_marks():
    parts = [TABLE, *CHAIRS, FLOOR, WALL_Y4, WALL_X5]
    return {i + 1: p for i, p in enumerate(parts)}


def _check_layout(out, marks, shape):
    """No two labels overlap; no label covers any anchor pixel; no leader passes through another label;
    every label inside the image; anchors on visible member pixels of their own mark."""
    H, W = shape
    drawn = out["marks_drawn"]
    for a, d in drawn.items():
        x, y = d["anchor"]
        assert np.isin(out["ids"][y, x], marks[a]), f"anchor of {a} is not a visible member pixel"
        cx, cy = d["label_center"][0] + 0.5, d["label_center"][1] + 0.5
        r = d["label_radius"]
        assert r <= cx <= W - r and r <= cy <= H - r
        for b, e in drawn.items():
            ax, ay = e["anchor"][0] + 0.5, e["anchor"][1] + 0.5
            assert math.hypot(ax - cx, ay - cy) > r + 1, f"label {a} covers the anchor of {b}"
            if b <= a:
                continue
            ex, ey = e["label_center"][0] + 0.5, e["label_center"][1] + 0.5
            assert math.hypot(ex - cx, ey - cy) >= r + e["label_radius"] + 1, f"labels {a} and {b} overlap"
            # leader of b vs label a, leader of a vs label b
            for (lc, la, oc, orad) in (((ex, ey), (ax, ay), (cx, cy), r),
                                       ((cx, cy), (d["anchor"][0] + 0.5, d["anchor"][1] + 0.5), (ex, ey),
                                        e["label_radius"])):
                dist = ov._seg_point_dist(np.array(lc), np.array(la), np.array(oc))
                assert dist >= orad, "a leader passes through another label"


# ----------------------------------------------------------------------------------------------- colour modes


def test_intensity_mode_uses_state_intensity_on_sparse_lidar():
    st = SceneStore(fixtures.make("sparse_lidar"), seed=0).state
    assert st.rgb is None and st.intensity is not None
    cam = cameras.preset(st, "top", "ortho", None, 12.0)
    rec, im = _render(st, cam, color_mode="intensity")
    assert rec.color_mode == "intensity"
    hit = im["ids"] >= 0
    inten = np.asarray(st.intensity)[im["ids"][hit]]
    lum = im["rgb"][hit].astype(float).sum(axis=1)
    # viridis is monotone in luminance: brighter points have higher intensity on average
    assert lum[inten > np.percentile(inten, 80)].mean() > lum[inten < np.percentile(inten, 20)].mean()
    # rgb on a scene without RGB falls back to neutral and records it
    rec, _ = _render(st, cam, color_mode="rgb")
    assert rec.color_mode == "neutral"


def test_intensity_without_channel_is_precondition_failed(tc_state):
    assert tc_state.intensity is None
    cam = cameras.preset(tc_state, "top", "ortho")
    with pytest.raises(RenderPreconditionError) as ei:
        _render(tc_state, cam, color_mode="intensity")
    assert ei.value.code == ErrorCode.PRECONDITION_FAILED
    assert ei.value.error_info.code == ErrorCode.PRECONDITION_FAILED
    assert isinstance(ei.value, ValueError)


# ----------------------------------------------------------------------------------------------- marks


def test_marks_anchor_on_visible_members_and_do_not_collide(tc_state):
    marks = _tc_marks()
    handles = {a: Handle("ps", 1, "c", a) for a in marks}
    for view in (("top", "ortho"), ("oblique", "perspective"), ("front", "perspective")):
        cam = cameras.preset(tc_state, *view)
        rec, im, out = _compose(tc_state, cam, OverlaySpec(marks=marks, mark_handles=handles))
        assert set(out["marks_drawn"]) | set(out["not_visible"]) | set(out["marks_omitted"]) == set(marks)
        _check_layout(out, marks, (cam.height, cam.width))
        assert out["record"].marks == {a: handles[a] for a in out["marks_drawn"]}
        # marks only on the marked variant; outside labels/leaders/anchors the two variants are identical
        diff = np.any(out["clean"] != out["marked"], axis=2)
        assert diff.any()
        assert np.array_equal(out["clean"], compose(im["rgb"], rec, im["ids"], im["depth"], tc_state,
                                                    OverlaySpec())["clean"])


def test_anchor_avoids_occluded_centroid(tc_state):
    """The floor's projected centroid lies under the table in a top view: the anchor must sit on a visible floor
    pixel, never on the table."""
    cam = cameras.preset(tc_state, "top", "ortho")
    _, im, out = _compose(tc_state, cam, OverlaySpec(marks={1: FLOOR}))
    x, y = out["marks_drawn"][1]["anchor"]
    assert np.isin(im["ids"][y, x], FLOOR)
    uv, _, _ = cameras.project(cam, tc_state.xyz[FLOOR].mean(axis=0)[None])
    cx, cy = (int(v) for v in np.floor(uv[0]))
    assert not np.isin(im["ids"][cy, cx], FLOOR)  # the centroid pixel itself is occluded (table / chairs)


def _dense_scene(n_side=(5, 4), pitch=0.22):
    """20 small coloured blobs on a grid over a floor; returns (scene, memberships)."""
    rng = np.random.default_rng(3)
    parts = [np.column_stack([rng.uniform(-1.5, 1.5, 4000), rng.uniform(-1.2, 1.2, 4000), np.zeros(4000)])]
    cols = [np.full((4000, 3), 110)]
    members = []
    start = 4000
    for j in range(n_side[1]):
        for i in range(n_side[0]):
            c = np.array([(i - (n_side[0] - 1) / 2) * pitch, (j - (n_side[1] - 1) / 2) * pitch, 0.1])
            p = c + rng.uniform(-0.06, 0.06, (150, 3))
            parts.append(p)
            cols.append(np.tile(rng.integers(30, 250, 3), (150, 1)))
            members.append(np.arange(start, start + 150))
            start += 150
    return SynthScene(np.vstack(parts), np.vstack(cols).astype(np.uint8), "synth:dense20"), members


def test_dense_twenty_candidates_layout():
    st, members = _dense_scene()
    marks = {i + 1: m for i, m in enumerate(members)}
    cam = cameras.preset(st, "top", "ortho")
    _, _, out = _compose(st, cam, OverlaySpec(marks=marks, max_marks=20))
    assert len(members) == 20
    assert sorted(out["marks_drawn"]) == list(range(1, 21)) and out["marks_omitted"] == []
    _check_layout(out, marks, (cam.height, cam.width))
    # leaders never cross each other in this layout (soft constraint, but the greedy finds it here)
    drawn = out["marks_drawn"]
    segs = [(np.array(d["label_center"]) + 0.5, np.array(d["anchor"]) + 0.5) for d in drawn.values()]
    crossings = sum(ov._segments_cross(*segs[i], *segs[j]) for i in range(len(segs)) for j in range(i + 1, len(segs)))
    assert crossings <= 2


def test_max_marks_reports_omitted_least_visible():
    st, members = _dense_scene()
    marks = {i + 1: m for i, m in enumerate(members)}
    cam = cameras.preset(st, "top", "ortho")
    rec, im, out = _compose(st, cam, OverlaySpec(marks=marks))
    assert len(out["marks_drawn"]) == ov.MAX_MARKS == 12
    assert len(out["marks_omitted"]) == 8
    vis = {a: int(np.isin(im["ids"], m).sum()) for a, m in marks.items()}
    worst_drawn = min(vis[a] for a in out["marks_drawn"])
    assert all(vis[a] <= worst_drawn for a in out["marks_omitted"])
    ranked = ov.rank_visible(im["ids"], members, len(st.xyz))
    assert [i + 1 for i, _ in ranked[:12]] == sorted(out["marks_drawn"], key=lambda a: (-vis[a], a))


def test_not_visible_candidates_get_no_mark(tc_state):
    cam = cameras.preset(tc_state, "top", "ortho", focus=[0.6, 0.6, 0.0], radius_m=0.4)  # table/chairs out of view
    out = _compose(tc_state, cam, OverlaySpec(marks={1: FLOOR, 2: TABLE}))[2]
    assert list(out["marks_drawn"]) == [1] and out["not_visible"] == [2]


def test_mark_alias_validation():
    for bad in (0, 100, -1, True, 1.5):
        with pytest.raises(ValueError):
            OverlaySpec(marks={bad: [1, 2]})
    with pytest.raises(ValueError):
        OverlaySpec(isolated=True)
    with pytest.raises(ValueError):
        OverlaySpec(cutaway="walls")


def test_label_digits_readable_size():
    m = ov.text_mask("12", scale=2)
    assert m.shape == (14, 22)  # 5x7 glyphs at 2x, 1 font pixel gap: no clipping inside the disc
    for alias in (7, 42):
        tm = ov.text_mask(str(alias))
        r_inner = ov.label_radius(alias) - 1.6
        assert math.hypot(tm.shape[1] / 2, tm.shape[0] / 2) <= r_inner + 0.75
    with pytest.raises(ValueError):
        ov.text_mask("A")


def test_label_pixels_drawn_and_anchor_not_covered(tc_state):
    cam = cameras.preset(tc_state, "oblique", "perspective")
    marks = _tc_marks()
    _, _, out = _compose(tc_state, cam, OverlaySpec(marks=marks))
    for a, d in out["marks_drawn"].items():
        cx, cy = d["label_center"]
        assert tuple(out["marked"][cy, cx - 6]) in (ov.LABEL_FILL, ov.LABEL_INK)
        # ring pixel at the top of the disc is dark ink
        assert tuple(out["marked"][cy - int(d["label_radius"]), cx]) == ov.LABEL_INK
        x, y = d["anchor"]
        assert tuple(out["marked"][y, x]) == ov.LABEL_FILL  # anchor dot: light centre, dark ring


# ----------------------------------------------------------------------------------------------- membership display


def test_tint_dim_and_silhouette(tc_state):
    cam = cameras.preset(tc_state, "oblique", "perspective")
    rec, im, out = _compose(tc_state, cam, OverlaySpec(highlights=[TABLE, CHAIRS[0]], axis_glyph=False))
    ids, rgb, clean = im["ids"], im["rgb"].astype(float), out["clean"]
    tm = np.isin(ids, TABLE)
    expect = np.round(rgb[tm] * (1 - ov.TINT_ALPHA) + np.array(ov.HIGHLIGHT_PALETTE[0]) * ov.TINT_ALPHA)
    assert np.array_equal(clean[tm], expect.astype(np.uint8))
    # dimmed non-members are darker on average; background untouched except silhouettes
    other = (ids >= 0) & ~tm & ~np.isin(ids, CHAIRS[0])
    assert clean[other].astype(float).mean() < rgb[other].mean()
    bg = ids < 0
    sil = bg & np.any(clean != im["rgb"], axis=2)
    assert sil.any()
    cols = {tuple(c) for c in clean[sil]}
    assert cols <= {ov.HIGHLIGHT_PALETTE[0], ov.HIGHLIGHT_PALETTE[1]}
    assert out["record"].hidden_note is None and out["hidden_note"] is None


def test_isolated_mode_draws_only_members(tc_state):
    cam = cameras.preset(tc_state, "oblique", "perspective")
    rec, im, out = _compose(tc_state, cam, OverlaySpec(highlights=[CHAIRS[1]], isolated=True))
    shown = np.unique(out["ids"][out["ids"] >= 0])
    assert shown.size and np.isin(shown, CHAIRS[1]).all()
    # a chair partly hidden by the table in context is fully visible when isolated
    assert (out["ids"] >= 0).sum() > np.isin(im["ids"], CHAIRS[1]).sum()
    assert "isolated" in out["record"].hidden_note and out["hidden_note"] == out["record"].hidden_note
    assert out["record"].backend == "cpu_zbuffer"
    assert validate_id_pass(tc_state, out["record"], out["ids"], out["depth"])


# ----------------------------------------------------------------------------------------------- corner annotations


@pytest.mark.parametrize("ortho_h", [0.3, 1.0, 1.9, 2.7, 3.4, 4.78, 6.1, 9.0, 13.0, 33.0, 47.0])
def test_scale_bar_round_length_in_range(ortho_h):
    cam = Camera("ortho", (0, 0, 10), (0, 0, 0), (0, 1, 0), None, ortho_h)
    metres, px = ov.scale_bar_length(cam)
    assert 0.15 * cam.width <= px <= 0.25 * cam.width
    assert metres in ov._SCALE_STEPS_M
    assert abs(px - metres * cam.height / ortho_h) <= 0.5


def test_scale_bar_only_in_ortho_and_glyph_in_corner(tc_state):
    top = cameras.preset(tc_state, "top", "ortho")
    obl = cameras.preset(tc_state, "oblique", "perspective")
    assert ov.scale_bar_length(obl) is None
    for cam, has_bar in ((top, True), (obl, False)):
        rec, im, out = _compose(tc_state, cam, OverlaySpec())
        changed = np.any(out["clean"] != im["rgb"], axis=2)
        ys, xs = np.nonzero(changed)
        H, W = cam.height, cam.width
        glyph = (xs < ov._MARGIN + ov.GLYPH_PX) & (ys >= H - ov._MARGIN - ov.GLYPH_PX)
        assert ov.GLYPH_PX <= 48
        bar = (xs >= W // 2) & (ys >= H - 60)
        assert np.all(glyph | bar)  # nothing outside the two corners changes
        assert glyph.any()
        assert bar.any() == has_bar
        assert np.array_equal(out["clean"], out["marked"])  # no marks -> identical variants


def test_axis_glyph_follows_camera(tc_state):
    """Top view: +X points right and +Y up inside the glyph (red pixels right of centre, green above)."""
    cam = cameras.preset(tc_state, "top", "ortho")
    img = np.full((cam.height, cam.width, 3), 140, np.uint8)
    x0, y0, w, h = ov._draw_axis_glyph(img, cam)
    patch = img[y0:y0 + h, x0:x0 + w]
    ys, xs = np.nonzero(np.all(patch == ov._AXIS_COLORS["X"], axis=2))
    assert xs.mean() > w / 2 + 3 and abs(ys.mean() - h / 2) < 6
    ys, xs = np.nonzero(np.all(patch == ov._AXIS_COLORS["Y"], axis=2))
    assert ys.mean() < h / 2 - 3 and abs(xs.mean() - w / 2) < 6


# ----------------------------------------------------------------------------------------------- cutaway


class _Stats:
    def __init__(self, ids, xyz, plane, orientation):
        p = xyz[ids]
        self.plane, self.orientation = plane, orientation
        self.z_range = (float(p[:, 2].min()), float(p[:, 2].max()))
        ext = p.max(0) - p.min(0)
        self.area_m2 = float(np.prod(np.sort(ext)[1:]))


class _Cand:
    def __init__(self, index, ids, xyz, plane, orientation):
        self.index, self.ids, self.stats = index, ids, _Stats(ids, xyz, plane, orientation)


class _Planes:
    def __init__(self, xyz):
        self.candidates = [
            _Cand(1, FLOOR, xyz, (0, 0, 1, 0), "horizontal"),
            _Cand(2, WALL_Y0, xyz, (0, 1, 0, 0), "vertical"),
            _Cand(3, WALL_Y4, xyz, (0, -1, 0, 4), "vertical"),
            _Cand(4, WALL_X0, xyz, (1, 0, 0, 0), "vertical"),
            _Cand(5, WALL_X5, xyz, (-1, 0, 0, 5), "vertical"),
            _Cand(6, TABLE, xyz, (0, 0, 1, -0.75), "horizontal"),
        ]


def test_cutaway_hides_camera_facing_walls_from_planes(tc_state):
    cam = cameras.preset(tc_state, "oblique", "perspective")  # from (-X, -Y, +Z): walls x=0 and y=0 face it
    spec = OverlaySpec(cutaway="auto", planes=_Planes(np.asarray(tc_state.xyz)), planes_handle=Handle("ps", 3))
    rec, im, out = _compose(tc_state, cam, spec)
    r = out["record"]
    assert r.cutaway is not None and r.cutaway.mode == "auto"
    assert sorted(r.cutaway.hidden_handles) == [Handle("ps", 3, "c", 2), Handle("ps", 3, "c", 4)]
    assert r.hidden_note and "ps:3/c:2" in r.hidden_note and r.hidden_note == r.cutaway.note == out["hidden_note"]
    shown = out["ids"][out["ids"] >= 0]
    assert not np.isin(shown, np.concatenate([WALL_Y0, WALL_X0])).any()
    assert np.isin(shown, WALL_Y4).any() and np.isin(shown, TABLE).any()
    assert validate_id_pass(tc_state, r, out["ids"], out["depth"]) and r.backend == "cpu_zbuffer"
    # more of the chairs is visible than without the cutaway
    assert np.isin(out["ids"], np.concatenate(CHAIRS)).sum() >= np.isin(im["ids"], np.concatenate(CHAIRS)).sum()


def test_cutaway_top_view_and_inside_view_hide_nothing(tc_state):
    planes = _Planes(np.asarray(tc_state.xyz))
    inside = Camera("perspective", (2.5, 0.5, 1.5), (2.5, 2.0, 0.8), (0, 0, 1), 60.0, None)
    for cam in (cameras.preset(tc_state, "top", "ortho"), inside):
        rec, im, out = _compose(tc_state, cam, OverlaySpec(cutaway="auto", planes=planes))
        assert np.array_equal(out["ids"], im["ids"])  # no re-render needed
        assert out["record"].cutaway.hidden_handles == [] and "nothing hidden" in out["hidden_note"]


def test_cutaway_z_band_heuristic_without_planes(tc_state):
    cam = cameras.preset(tc_state, "oblique", "perspective")
    rec, im, out = _compose(tc_state, cam, OverlaySpec(cutaway="auto"))
    note = out["hidden_note"]
    assert "heuristic" in note and "wall band x" in note and "wall band y" in note
    shown = out["ids"][out["ids"] >= 0]
    assert np.isin(shown, WALL_Y0).mean() < 0.01 and np.isin(shown, WALL_X0).mean() < 0.01
    assert np.isin(shown, WALL_Y4).any()
    assert out["record"].cutaway.hidden_handles == []


def test_ceiling_band_heuristic():
    rng = np.random.default_rng(1)
    floor = np.column_stack([rng.uniform(0, 4, 3000), rng.uniform(0, 3, 3000), np.zeros(3000)])
    ceil = np.column_stack([rng.uniform(0, 4, 3000), rng.uniform(0, 3, 3000), np.full(3000, 2.8)])
    box = rng.uniform([1.5, 1, 0], [2.5, 2, 0.8], (1000, 3))
    st = SynthScene(np.vstack([floor, ceil, box]))
    cam = cameras.preset(st, "top", "ortho")
    rec, im, out = _compose(st, cam, OverlaySpec(cutaway="auto"))
    assert "ceiling band" in out["hidden_note"]
    shown = out["ids"][out["ids"] >= 0]
    assert not ((shown >= 3000) & (shown < 6000)).any() and (shown >= 6000).any()
    rec, im, out = _compose(st, cam, OverlaySpec())
    assert out["record"].cutaway is None and out["hidden_note"] is None
    r = ov.compute_cutaway(st, cam, np.ones(len(st.xyz), bool))
    assert r.ceiling and r.sides == () and r.plain == "Hidden to see inside: the ceiling."


# ------------------------------------------------------------------- plain-language cutaway note


def test_compute_cutaway_matches_cutaway_mask_and_names_sides(tc_state):
    """``compute_cutaway`` returns exactly ``cutaway_mask``'s triple, plus the hidden walls' room sides in words."""
    planes = _Planes(np.asarray(tc_state.xyz))
    drawn = np.asarray(tc_state.active).copy()
    cam = cameras.preset(tc_state, "oblique", "perspective")      # from (-X, -Y, +Z): walls x=0 and y=0
    for pl in (planes, None):
        r = ov.compute_cutaway(tc_state, cam, drawn, pl, Handle("ps", 3))
        hide, handles, note = ov.cutaway_mask(tc_state, cam, drawn, pl, Handle("ps", 3))
        assert np.array_equal(r.hide, hide) and r.handles == handles and r.note == note
        assert r.sides == ("-x", "-y") and not r.ceiling
        assert r.plain.startswith("Hidden to see inside: the walls on the -x and -y sides (camera side).")
        assert "view.orbit d_yaw_deg 180" in r.plain and "c:" not in r.plain and len(r.plain) < 240
    front = cameras.preset(tc_state, "front", "perspective")       # looks along +Y: only the y=0 wall
    r = ov.compute_cutaway(tc_state, front, drawn, planes)
    assert r.sides == ("-y",) and r.plain.startswith("Hidden to see inside: the wall on the -y side (camera side).")
    r = ov.compute_cutaway(tc_state, cameras.preset(tc_state, "top", "ortho"), drawn, planes)
    assert r.sides == () and r.plain == "Cutaway: nothing hidden in this view."
    r = ov.compute_cutaway(tc_state, cam, np.zeros_like(drawn), planes)
    assert r.plain == "Cutaway: nothing drawn in this view."


def test_side_labels_and_plain_note_wording():
    assert ov.side_label([0.0, -1.0, 0.0]) == "-y" and ov.side_label([1.0, 0.1]) == "+x"
    assert ov.side_label([-0.7, 0.7, 0.0]) == "-x+y"
    assert ov.plain_cutaway_note(("+x", "-y", "+y"), True) == (
        "Hidden to see inside: the walls on the +x, -y and +y sides (camera side) and the ceiling. Anything mounted "
        "on a hidden wall is hidden with it; to see that wall, view it from the other side (e.g. view.orbit "
        "d_yaw_deg 180).")


# ----------------------------------------------------------------------------------------------- misc


def test_stale_render_and_shape_checks(tc_state):
    cam = cameras.preset(tc_state, "top", "ortho")
    rec, im = _render(tc_state, cam)
    with pytest.raises(StaleRenderError):
        compose(im["rgb"], replace(rec, scene_rev=rec.scene_rev + 1), im["ids"], im["depth"], tc_state)
    with pytest.raises(ValueError):
        compose(im["rgb"][:-1], rec, im["ids"], im["depth"], tc_state)


def test_inputs_not_modified_and_deterministic(tc_state):
    cam = cameras.preset(tc_state, "oblique", "perspective")
    rec, im = _render(tc_state, cam)
    before = {k: v.copy() for k, v in im.items()}
    spec = OverlaySpec(marks=_tc_marks(), highlights=[TABLE], cutaway="auto",
                       planes=_Planes(np.asarray(tc_state.xyz)), mark_outline=True)
    a = compose(im["rgb"], rec, im["ids"], im["depth"], tc_state, spec)
    b = compose(im["rgb"], rec, im["ids"], im["depth"], tc_state, spec)
    for k in before:
        assert np.array_equal(before[k], im[k])
    for k in ("clean", "marked", "ids", "depth"):
        assert np.array_equal(a[k], b[k])
    assert a["marks_drawn"] == b["marks_drawn"] and a["record"] == b["record"]


def test_on_stage1_proposals(tc_state):
    """Realistic marks: the coarse proposal set's primary candidates, ranked by visibility, 1..12."""
    from point_cloud_skill import segment

    ps = segment.propose(tc_state, "coarse", seed=0)
    prim = [ps.candidate(k) for k in ps.primary]
    cam = cameras.preset(tc_state, "oblique", "perspective")
    rec, im = _render(tc_state, cam)
    ranked = ov.rank_visible(im["ids"], [c.ids for c in prim], len(tc_state.xyz))
    marks = {a + 1: prim[i].ids for a, (i, _) in enumerate(ranked[:12])}
    out = compose(im["rgb"], rec, im["ids"], im["depth"], tc_state, OverlaySpec(marks=marks))
    assert sorted(out["marks_drawn"]) == list(range(1, len(marks) + 1))
    _check_layout(out, marks, (cam.height, cam.width))


def test_given_outline_never_vanishes_on_a_fragmented_object():
    """An object visible in more than 6 scattered fragments (no part with 90% of the area) keeps an outline, one per
    fragment; the plain silhouette still gives up (highlight renders unchanged)."""
    H, W = 120, 160
    ids_img = np.full((H, W), -1, dtype=np.int64)
    blobs = [(10 + 35 * (k % 4), 15 + 50 * (k // 4)) for k in range(8)]      # 8 separate 6x6 blobs, 30+ px apart
    for k, (x, y) in enumerate(blobs):
        ids_img[y:y + 6, x:x + 6] = k
    vis = ids_img >= 0
    assert not ov.silhouette(vis).any()                                        # the old rule: fragmented -> nothing
    band, n_vis = ov.given_outline_mask(ids_img, 8, np.arange(8))
    assert n_vis == 8 * 36 and band.any() and not (band & vis).any()
    for x, y in blobs:                                                         # every fragment is outlined
        ring = np.zeros((H, W), dtype=bool)
        ring[max(0, y - 10):y + 16, max(0, x - 10):x + 16] = True
        assert (band & ring).any(), (x, y)
    # a compact object keeps its single silhouette band, as before
    one = np.full((H, W), -1, dtype=np.int64)
    one[40:80, 50:100] = 0
    b1, n1 = ov.given_outline_mask(one, 1, np.array([0]))
    assert n1 == 40 * 50 and b1.any() and np.array_equal(ov.silhouette(one >= 0), ov.silhouette(one >= 0, True))
