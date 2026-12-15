"""``select.region``: image-space box/polygon selection on the boxes3 and table_chairs fixtures. Hits match a
brute-force walk over the render's ID buffer; occluded points are never selected with ``snap: "none"``;
``snap: "candidates"`` takes whole fine candidates (and reports occluded points); fallback; errors; stale renders;
determinism; T1 only."""

from __future__ import annotations

import numpy as np
from tl_helpers import FLOOR, RED, World

from point_cloud_skill import segment
from point_cloud_skill.contracts import Handle
from point_cloud_skill.render import cameras
from point_cloud_skill.tools.common import visible_mask
from point_cloud_skill.tools.select import REGION_SNAP_FRACTION, REGION_SNAP_MIN_PIXELS, region_mask


# ------------------------------------------------------------------------------------------------ brute force

def _on_segment(x, y, a, b):
    (xa, ya), (xb, yb) = a, b
    return ((xb - xa) * (y - ya) - (yb - ya) * (x - xa) == 0
            and min(xa, xb) <= x <= max(xa, xb) and min(ya, yb) <= y <= max(ya, yb))


def _inside_even_odd(x, y, poly):
    """Plain per-pixel ray casting (W. R. Franklin's PNPOLY) plus the edge pixels."""
    if any(_on_segment(x, y, poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly))):
        return True
    c = False
    j = len(poly) - 1
    for i in range(len(poly)):
        (xi, yi), (xj, yj) = poly[i], poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            c = not c
        j = i
    return c


def _brute_ids(ids, box=None, polygon=None):
    """(set of point IDs, visible pixel count) by walking every pixel of the region's bounding box."""
    if box is not None:
        x0, y0, x1, y1 = box
        inside = lambda x, y: x0 <= x <= x1 and y0 <= y <= y1  # noqa: E731
        xs, ys = range(x0, x1 + 1), range(y0, y1 + 1)
    else:
        inside = lambda x, y: _inside_even_odd(x, y, polygon)  # noqa: E731
        xs = range(min(p[0] for p in polygon), max(p[0] for p in polygon) + 1)
        ys = range(min(p[1] for p in polygon), max(p[1] for p in polygon) + 1)
    out, n_px = set(), 0
    for y in ys:
        for x in xs:
            if inside(x, y) and ids[y, x] >= 0:
                out.add(int(ids[y, x]))
                n_px += 1
    return out, n_px


def _bbox_of(ids, members):
    ys, xs = np.nonzero(np.isin(ids, members))
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def _members(w, prev):
    return set(int(i) for i in w.eng.previews[Handle.parse(str(prev))].ids)


# ------------------------------------------------------------------------------------------------ region mask

def test_region_mask_box_polygon_and_even_odd():
    m = region_mask(20, 10, box=[2, 3, 5, 7])
    assert m.sum() == 4 * 5 and m[3, 2] and m[7, 5] and not m[2, 2] and not m[7, 6]
    sq = region_mask(20, 10, polygon=[[2, 3], [5, 3], [5, 7], [2, 7]])
    assert np.array_equal(sq, m)                       # a polygon through the box corners covers exactly the box
    tri = region_mask(20, 10, polygon=[[0, 0], [9, 0], [0, 9]])
    want = np.array([[x + y <= 9 for x in range(20)] for y in range(10)])
    assert np.array_equal(tri, want)
    bow = region_mask(11, 11, polygon=[[0, 0], [10, 10], [10, 0], [0, 10]])   # self-intersecting bow tie
    assert bow[5, 1] and bow[5, 9] and not bow[1, 5] and not bow[9, 5] and bow[5, 5]  # crossing point is an edge
    star = [[50, 0], [79, 90], [2, 34], [97, 34], [20, 90]]                 # pentagram: even-odd hole in the middle
    s = region_mask(100, 100, polygon=star)
    assert not s[45, 50] and s[20, 50] and s[36, 10] and not s[42, 10]
    for poly in ([[1, 1], [8, 2], [4, 9]], star, [[0, 0], [10, 10], [10, 0], [0, 10]]):
        r = region_mask(100, 100, polygon=poly)
        for y in range(0, 100, 3):
            for x in range(0, 100, 3):
                assert r[y, x] == _inside_even_odd(x, y, poly), (poly, x, y)


# ------------------------------------------------------------------------------------------------ snap none

def test_box_and_polygon_hits_match_brute_force(run_dir):
    w = World(run_dir)
    rid = w.top()
    ids = w.render_buffers(rid)["ids"]
    box = _bbox_of(ids, RED)
    o = w.ok("select.region", {"render_id": rid, "box": box})
    want, n_px = _brute_ids(ids, box=box)
    assert _members(w, o.created[0]) == want and o.result["n_visible_px"] == n_px
    assert set(RED[np.isin(RED, ids)]) <= want                     # every visible red point is inside its own box
    r = o.result
    assert (r["snap"], r["region"], r["n_active"], r["n_visible_in_last_render"]) == ("none", "box", len(want),
                                                                                      len(want))
    assert r["text"] == f"Selected the {len(want)} visible points inside the box on {rid} ({n_px} pixels)."
    assert not o.warnings and "fallback" not in r and "point_ids" not in r
    # a concave polygon (an L around part of the red box and floor) and a self-intersecting one
    x0, y0, x1, y1 = box
    xm, ym = (x0 + x1) // 2, (y0 + y1) // 2
    for poly in ([[x0 - 30, y0 - 30], [xm, y0 - 30], [xm, ym], [x1 + 30, ym], [x1 + 30, y1 + 30], [x0 - 30, y1 + 30]],
                 [[x0, y0], [x1, y1], [x1, y0], [x0, y1]]):
        o = w.ok("select.region", {"render_id": rid, "polygon": poly})
        want, n_px = _brute_ids(ids, polygon=poly)
        assert _members(w, o.created[0]) == want and o.result["n_visible_px"] == n_px
        assert o.result["region"] == "polygon"
    # a polygon through the box corners selects exactly what the box selects
    o = w.ok("select.region", {"render_id": rid, "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]})
    assert _members(w, o.created[0]) == _brute_ids(ids, box=box)[0]


def test_occluded_points_are_never_selected(run_dir):
    """Front view: a box around the red box covers floor that lies behind it. Those floor points project into the
    region but are hidden, so snap none must not select them (only ID-buffer hits)."""
    w = World(run_dir)
    o = w.ok("view.preset", {"preset": "front"})
    rid = str(o.images[0].render_id)
    buf = w.render_buffers(rid)
    ids = buf["ids"]
    box = _bbox_of(ids, RED)
    o = w.ok("select.region", {"render_id": rid, "box": box})
    got = _members(w, o.created[0])
    rec = w.eng.renders[Handle.parse(rid)].record
    uv, _, inview = cameras.project(rec.camera, w.store.state.xyz[FLOOR])
    px = np.floor(uv).astype(int)
    in_box = inview & (px[:, 0] >= box[0]) & (px[:, 0] <= box[2]) & (px[:, 1] >= box[1]) & (px[:, 1] <= box[3])
    # occluded: behind the box by the depth test and shown at no pixel of the render
    hidden = ~visible_mask(w.store.state, rec, ids, buf["depth"], FLOOR) & ~np.isin(FLOOR, ids)
    occluded = set(FLOOR[in_box & hidden].tolist())
    assert len(occluded) > 50                                    # the test is not vacuous
    assert not (got & occluded)
    assert got == _brute_ids(ids, box=box)[0]
    assert o.result["n_visible_in_last_render"] == o.result["n_active"] == len(got)


def test_empty_region_is_status_empty(run_dir):
    w = World(run_dir)
    rid = w.top()
    ids = w.render_buffers(rid)["ids"]
    ys, xs = np.nonzero(ids < 0)
    corner = [int(xs[0]), int(ys[0])]                            # top-left background
    assert ids[0:4, 0:4].max() < 0
    o = w.ok("select.region", {"render_id": rid, "box": [0, 0, 3, 3]}, status="empty")
    assert o.created == [] and o.result["n_visible_px"] == 0 and o.result["n_total"] == 0
    assert o.result["text"] == f"No visible point inside the box on {rid}."
    o = w.ok("select.region", {"render_id": rid, "box": [0, 0, 3, 3], "snap": "candidates"}, status="empty")
    assert corner and o.created == []


# ------------------------------------------------------------------------------------------------ snap candidates

def _fine(w):
    return segment.propose(w.store.state, "fine", seed=w.reg.env.seed)


def test_snap_candidates_takes_whole_parts_and_reports_occluded(run_dir):
    """Top view of the red box: fine patches split it into faces; the sides are not visible from the top. A box
    around its top takes every qualifying fine candidate whole, sides included."""
    w = World(run_dir)
    rid = w.top()
    ids = w.render_buffers(rid)["ids"]
    box = _bbox_of(ids, RED)
    o = w.ok("select.region", {"render_id": rid, "box": box, "snap": "candidates"})
    r = o.result
    assert r["fallback"] is False and r["snap"] == "candidates"
    ks = r["candidate_ids"]                                       # no fine set registered: fine-set indices
    assert len(ks) >= 2                                           # the box was split; the snap unites the parts
    ps = _fine(w)
    by_k = {c.index: c for c in ps.candidates}
    # brute-force the 60% rule over every fine candidate
    mask = region_mask(ids.shape[1], ids.shape[0], box=box)
    want = []
    for c in ps.candidates:
        on = np.isin(ids, c.ids)
        tot, inn = int(on.sum()), int((on & mask).sum())
        if tot >= REGION_SNAP_MIN_PIXELS and inn >= REGION_SNAP_FRACTION * tot:
            want.append(c.index)
    assert ks == want
    union = set(np.concatenate([by_k[k].ids for k in ks]).tolist())
    got = _members(w, o.created[0])
    assert got == union
    assert len(got & set(RED.tolist())) >= 0.95 * len(RED)       # the whole red box, faces hidden from the top too
    hidden_red = set(RED.tolist()) - set(np.unique(ids).tolist())
    assert len(hidden_red & got) >= 0.9 * len(hidden_red) > 500   # occluded red side points are included
    assert r["n_not_visible_in_last_render"] == r["n_active"] - r["n_visible_in_last_render"] > 0
    assert "PARTIAL_VISIBILITY" in [x.code.value for x in o.warnings]
    assert r["text"].startswith(f"Selected {r['n_active']} points: the whole of {len(ks)} fine candidates")
    assert f"not visible in {rid}" in r["text"]
    # snap none on the same box is a strict subset (visible hits only)
    o2 = w.ok("select.region", {"render_id": rid, "box": box})
    assert _members(w, o2.created[0]) < got


def test_snap_candidates_names_handles_of_the_active_fine_set(run_dir):
    w = World(run_dir)
    o = w.ok("candidate.propose", {"scale": "fine"})
    rid = str(o.images[0].render_id)
    ps = o.result["proposal_set"]
    ids = w.render_buffers(rid)["ids"]
    box = _bbox_of(ids, RED)
    o = w.ok("select.region", {"render_id": rid, "box": box, "snap": "candidates"})
    cands = o.result["candidates"]
    assert cands and all(c.startswith(f"{ps}/c:") for c in cands) and "candidate_ids" not in o.result
    union = set()
    for c in cands:
        union |= set(int(i) for i in w.eng.proposal_sets[Handle.parse(ps)].candidates[Handle.parse(c).sub_n])
    assert _members(w, o.created[0]) == union
    # the same k as the unregistered fine set (one deterministic pipeline)
    assert [Handle.parse(c).sub_n for c in cands] == [c.index for c in _fine(w).candidates
                                                       if c.index in {Handle.parse(x).sub_n for x in cands}]


def test_snap_candidates_falls_back_to_visible_points(run_dir):
    """A small box inside the floor: the floor patches have most of their pixels outside, so none qualifies and
    the result is the snap-none selection with ``fallback: true``."""
    w = World(run_dir)
    rid = w.top()
    ids = w.render_buffers(rid)["ids"]
    box = [40, 30, 79, 69]                                        # the (0, 3) floor corner, far from the boxes
    sub = ids[30:70, 40:80]
    assert (sub >= 0).sum() > 20 and np.isin(sub[sub >= 0], FLOOR).all()
    o = w.ok("select.region", {"render_id": rid, "box": box, "snap": "candidates"})
    r = o.result
    assert r["fallback"] is True and "candidate_ids" not in r and "candidates" not in r
    assert _members(w, o.created[0]) == _brute_ids(ids, box=box)[0]
    assert r["text"].startswith(f"No fine candidate lies >=60% inside the box on {rid}, so the selection is the")
    assert not o.warnings


def test_snap_candidates_on_table_chairs_whole_chair_parts(run_dir):
    """table_chairs top view: a box around one chair takes fine candidates whole (the seat and back are partly
    under the table top); every selected point is from that chair or within the box's candidates."""
    w = World(run_dir, name="table_chairs")
    rid = w.top()
    ids = w.render_buffers(rid)["ids"]
    chair = np.arange(21450, 22450)
    box = _bbox_of(ids, chair)
    o = w.ok("select.region", {"render_id": rid, "box": box, "snap": "candidates"})
    got = _members(w, o.created[0])
    assert o.result["fallback"] is False
    vis_chair = set(chair[np.isin(chair, ids)].tolist())
    assert len(vis_chair & got) >= 0.9 * len(vis_chair)
    o2 = w.ok("select.region", {"render_id": rid, "box": box})
    assert _members(w, o2.created[0]) == _brute_ids(ids, box=box)[0]


# ------------------------------------------------------------------------------------------------ errors, staleness

def test_errors(run_dir):
    w = World(run_dir)
    rid = w.top()
    ids = w.render_buffers(rid)["ids"]
    H, W = ids.shape
    tri = [[10, 10], [40, 10], [20, 40]]
    w.err("select.region", {"render_id": rid, "box": [10, 10, 40, 40], "polygon": tri}, "INVALID_ARGS")  # both
    w.err("select.region", {"render_id": rid}, "INVALID_ARGS")                                          # neither
    w.err("select.region", {"render_id": rid, "snap": "candidates"}, "INVALID_ARGS")
    w.err("select.region", {"render_id": rid, "box": [10, 10, 10, 40]}, "INVALID_ARGS")                 # degenerate
    w.err("select.region", {"render_id": rid, "box": [40, 10, 10, 40]}, "INVALID_ARGS")
    w.err("select.region", {"render_id": rid, "box": [10, 40, 40, 39]}, "INVALID_ARGS")
    w.err("select.region", {"render_id": rid, "box": [10, 10, 40]}, "INVALID_ARGS")
    w.err("select.region", {"render_id": rid, "box": [10, 10, W, 40]}, "INVALID_ARGS")                  # bounds
    w.err("select.region", {"render_id": rid, "box": [10, 10, 40, H]}, "INVALID_ARGS")
    w.err("select.region", {"render_id": rid, "box": [-1, 10, 40, 40]}, "INVALID_ARGS")
    w.err("select.region", {"render_id": rid, "box": [1.5, 10, 40, 40]}, "INVALID_ARGS")
    w.err("select.region", {"render_id": rid, "polygon": tri[:2]}, "INVALID_ARGS")                      # 2 vertices
    w.err("select.region", {"render_id": rid, "polygon": [[i, i % 3] for i in range(17)]}, "INVALID_ARGS")
    w.err("select.region", {"render_id": rid, "polygon": [[10, 10], [20, 20], [30, 30]]}, "INVALID_ARGS")  # no area
    w.err("select.region", {"render_id": rid, "polygon": [[10, 10], [W, 10], [20, 40]]}, "INVALID_ARGS")
    w.err("select.region", {"render_id": rid, "polygon": [[10, 10, 1], [40, 10], [20, 40]]}, "INVALID_ARGS")
    w.err("select.region", {"render_id": rid, "box": [10, 10, 40, 40], "snap": "all"}, "INVALID_ARGS")
    w.err("select.region", {"render_id": rid, "box": [10, 10, 40, 40], "extra": 1}, "INVALID_ARGS")
    w.err("select.region", {"render_id": "r:99", "box": [10, 10, 40, 40]}, "UNKNOWN_HANDLE")
    w.err("select.region", {"render_id": "sel:1", "box": [10, 10, 40, 40]}, "UNKNOWN_HANDLE")
    w.err("select.region", {"render_id": "r:x", "box": [10, 10, 40, 40]}, "UNKNOWN_HANDLE")
    # 16 vertices is fine
    poly16 = [[int(320 + 100 * np.cos(t)), int(240 + 100 * np.sin(t))] for t in np.linspace(0, 2 * np.pi, 17)[:-1]]
    w.ok("select.region", {"render_id": rid, "polygon": poly16})


def test_stale_render(run_dir):
    w = World(run_dir)
    rid = w.top()
    box = _bbox_of(w.render_buffers(rid)["ids"], RED)
    w.bump()
    for snap in ("none", "candidates"):
        o = w.err("select.region", {"render_id": rid, "box": box, "snap": snap}, "STALE_RENDER")
        assert "view.preset" in o.error.suggested_tools


def test_t1_only(run_dir):
    w = World(run_dir, track="T0", edit=False)
    rid = w.top()
    w.err("select.region", {"render_id": rid, "box": [10, 10, 40, 40]}, "TOOL_NOT_IN_TRACK")


def test_deterministic(run_dir):
    def episode(d):
        w = World(d)
        rid = w.top()
        box = _bbox_of(w.render_buffers(rid)["ids"], RED)
        out = []
        for snap in ("none", "candidates"):
            o = w.ok("select.region", {"render_id": rid, "box": box, "snap": snap})
            out.append((o.result, sorted(_members(w, o.created[0])), [x.message for x in o.warnings]))
        w.eng.close()
        return out

    assert episode(run_dir / "a") == episode(run_dir / "b")
