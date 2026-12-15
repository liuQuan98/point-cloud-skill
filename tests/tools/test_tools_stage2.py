"""``select.grow`` and ``candidate.propose`` with ``region`` through the real engine."""

from __future__ import annotations

import numpy as np
from tl_helpers import BLUE, GREEN, RED, World

from point_cloud_skill.contracts import Handle

FLOOR = np.arange(0, 3000)
TABLE = np.arange(18950, 21450)
CHAIRS = [np.arange(21450 + 1000 * i, 22450 + 1000 * i) for i in range(4)]


def _members(w: World, h: str) -> np.ndarray:
    return np.asarray(w.eng._membership(Handle.parse(h), None))


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    i = np.intersect1d(a, b).size
    return i / (a.size + b.size - i)


def test_grow_from_a_pick_recovers_the_box_with_occluded_sides(run_dir):
    w = World(run_dir)
    rid = w.top()
    ids = w.render_buffers(rid)["ids"]
    ys, xs = np.nonzero((ids >= 3000) & (ids < 4500))                    # a red-box pixel (its top face)
    seed = str(w.ok("select.pick", {"render_id": rid, "pixel": [int(xs[0]), int(ys[0])]}).created[0])
    o = w.ok("select.grow", {"seeds": [seed]})
    prev = str(o.created[0])
    got = _members(w, prev)
    assert prev.startswith("prev:") and _iou(got, RED) >= 0.95
    assert np.intersect1d(got, FLOOR).size == 0                          # the floor plane is a barrier
    r = o.result
    assert r["seeds"] == [seed] and r["negative"] == [] and r["max_radius_m"] == 1.0 and r["n_seed_points"] == 1
    assert r["n_total"] == got.size and r["n_not_visible_in_last_render"] > 0       # the box sides, seen from above
    assert r["n_visible_in_last_render"] + r["n_not_visible_in_last_render"] == r["n_active"]
    assert "PARTIAL_VISIBILITY" in [x.code.value for x in o.warnings]
    # the grown preview saves like any other and keeps the pick's render as evidence
    s = w.ok("select.save", {"source": prev, "name": "red box", "label": "box"})
    assert w.store.state.objects[s.created[0]].evidence == (Handle.parse(rid),)


def test_grow_with_negatives_radius_and_empty(run_dir):
    w = World(run_dir, name="table_chairs")
    chair = w.sel(CHAIRS[0][::100], "chair seeds")
    table = w.sel(TABLE[::250], "table seeds")
    o = w.ok("select.grow", {"seeds": [chair], "negative": [table], "max_radius_m": 1.5})
    got = _members(w, str(o.created[0]))
    assert _iou(got, CHAIRS[0]) >= 0.9 and np.intersect1d(got, TABLE[::250]).size == 0
    small = w.ok("select.grow", {"seeds": [chair], "max_radius_m": 0.05})
    assert small.result["n_total"] < got.size
    o = w.ok("select.grow", {"seeds": [chair], "negative": [chair]}, status="empty")
    assert not o.created and o.result["n_total"] == 0


def test_grow_is_deterministic_across_runs(run_dir):
    out = []
    for i in range(2):
        w = World(run_dir / str(i), name="table_chairs")
        o = w.ok("select.grow", {"seeds": [w.sel(CHAIRS[2][::200])], "negative": [w.sel(TABLE[::500])]})
        out.append(_members(w, str(o.created[0])).tobytes())
    assert out[0] == out[1]


def test_propose_in_a_box_region(run_dir):
    w = World(run_dir)
    box = {"min": [0.6, 0.6, 0.01], "max": [1.4, 1.4, 0.6]}               # the red box, without the floor
    o = w.ok("candidate.propose", {"scale": "coarse", "region": box})
    ps = Handle.parse(o.result["proposal_set"])
    entry = w.eng.proposal_sets[ps]
    union = np.unique(np.concatenate(list(entry.candidates.values())))
    xyz = w.store.state.xyz
    inside = np.flatnonzero(np.all((xyz >= box["min"]) & (xyz <= box["max"]), axis=1))
    assert np.isin(inside, RED).all() and inside.size > 0.95 * RED.size
    assert np.array_equal(union, inside)                                  # every in-box point, nothing outside
    assert o.result["region"] == {"box": box, "n_points": inside.size}
    assert entry.meta["region"] == {"box": box}
    plain = w.ok("candidate.propose", {"scale": "coarse"})
    assert w.eng.proposal_sets[Handle.parse(plain.result["proposal_set"])].cache_key != entry.cache_key
    assert "region" not in w.eng.proposal_sets[Handle.parse(plain.result["proposal_set"])].meta
    o = w.ok("candidate.propose", {"scale": "fine", "region": {"min": [9, 9, 9], "max": [10, 10, 10]}},
             status="empty")
    assert o.result["n_candidates"] == 0 and not o.created


def test_propose_in_a_membership_region(run_dir):
    w = World(run_dir)
    h = w.sel(np.r_[GREEN, BLUE], "two boxes")
    o = w.ok("candidate.propose", {"scale": "fine", "region": h})
    entry = w.eng.proposal_sets[Handle.parse(o.result["proposal_set"])]
    union = np.unique(np.concatenate(list(entry.candidates.values())))
    assert np.array_equal(union, np.r_[GREEN, BLUE])
    assert o.result["region"] == {"handle": h, "n_active": GREEN.size + BLUE.size,
                                  "n_points": GREEN.size + BLUE.size}
    assert o.images and o.images[0].variant == "marked"
