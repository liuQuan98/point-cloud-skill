"""Stage 2: seeded growth with positive and negative seeds, and region-restricted proposals."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from seg_synth import table_chairs_scene, iou

from point_cloud_skill.contracts import Box
from point_cloud_skill.scene import SceneStore, fixtures
from point_cloud_skill.segment import (
    GrowParams,
    ProposalCache,
    ProposalCacheError,
    grow,
    propose,
    propose_all,
    resolve_region,
)

REPO = Path(__file__).resolve().parents[2]
# real table_chairs fixture layout (point_cloud_skill/scene/fixtures.py)
FLOOR = np.arange(0, 6000)
TABLE = np.arange(18950, 21450)
CHAIRS = [np.arange(21450 + 1000 * i, 22450 + 1000 * i) for i in range(4)]


@pytest.fixture(scope="module")
def real():
    return SceneStore(fixtures.make("table_chairs"), seed=0).state


def _central(xyz: np.ndarray, ids: np.ndarray) -> int:
    """The member point nearest the members' centroid."""
    p = xyz[ids]
    return int(ids[np.argmin(np.linalg.norm(p - p.mean(axis=0), axis=1))])


# ------------------------------------------------------------------------------------------------ grow

def test_grow_from_one_point_recovers_each_real_chair(real):
    for i, ch in enumerate(CHAIRS):
        g = grow(real, np.array([_central(real.xyz, ch)]), None, 1.0)
        assert g.dtype == np.int64 and np.all(np.diff(g) > 0)
        assert iou(g, ch) >= 0.9, (i, iou(g, ch))
        assert np.intersect1d(g, FLOOR).size == 0              # the floor plane is a barrier


def test_grow_contract_seeds_negatives_radius_and_inactive(real):
    ch = CHAIRS[0]
    s = _central(real.xyz, ch)
    neg = ch[:50]
    g = grow(real, np.array([s, s, ch[100]]), neg, 1.0)
    assert np.isin([s, ch[100]], g).all()                       # active positive seeds always in
    assert np.intersect1d(g, neg).size == 0                     # negative seeds never
    assert np.linalg.norm(real.xyz[g] - real.xyz[s], axis=1).max() <= 1.0 + 1e-9
    g_full = grow(real, np.array([s]), None, 1.0)
    g_small = grow(real, np.array([s]), None, 0.2)
    assert np.linalg.norm(real.xyz[g_small] - real.xyz[s], axis=1).max() <= 0.2 + 1e-9
    assert g_small.size < g_full.size and g.size < g_full.size   # the negatives carve part of the chair away
    assert grow(real, np.array([s]), np.array([s]), 1.0).size == 0       # a seed that is also negative
    with pytest.raises(ValueError):
        grow(real, np.array([len(real.xyz)]), None, 1.0)
    with pytest.raises(ValueError):
        grow(real, np.array([s]), None, 0.0)
    with pytest.raises(ValueError):
        grow(real, np.array([s]), None, 1.0, {"no_such_param": 1})
    # inactive seeds are ignored; points of inactive chairs never come back
    sc, objs = table_chairs_scene(seed=0)
    active = np.ones(len(sc.xyz), bool)
    active[objs["chair_a"]] = False
    edited = sc.with_active(active, rev=1)
    assert grow(edited, objs["chair_a"][:5], None, 1.0).size == 0
    g = grow(edited, np.array([_central(sc.xyz, objs["table"])]), None, 2.0)
    assert np.intersect1d(g, objs["chair_a"]).size == 0


def test_negative_seeds_separate_same_colour_touching_objects():
    """Same-colour chairs touching the table bridge in one-seed growth; one negative seed on the table splits them
    along the geometric discontinuity (competing fronts with a normal-weighted cost)."""
    sc, objs = table_chairs_scene(seed=0, chair_colours=("table",) * 4)
    t = np.array([_central(sc.xyz, objs["table"])])
    for name in ("chair_a", "chair_b", "chair_c", "chair_d"):
        s = np.array([_central(sc.xyz, objs[name])])
        alone, split = iou(grow(sc, s, None, 1.0), objs[name]), iou(grow(sc, s, t, 1.0), objs[name])
        assert alone < 0.5 and split >= 0.75, (name, alone, split)


def test_grow_seeded_on_a_plane_stays_on_it():
    sc, objs = table_chairs_scene(seed=0)
    floor = objs["floor"]
    s = int(floor[np.argmin(np.linalg.norm(sc.xyz[floor] - [1.0, 3.0, 0.0], axis=1))])   # open floor, near a wall
    g = grow(sc, np.array([s]), None, 0.8)
    near = floor[np.linalg.norm(sc.xyz[floor] - sc.xyz[s], axis=1) <= 0.8]
    assert np.isin(g, floor).mean() >= 0.98 and np.isin(near, g).mean() >= 0.9


def test_grow_params_split_and_documented_defaults():
    from point_cloud_skill.segment.grow import resolve_grow_params

    p, g = resolve_grow_params({"grow_angle_deg": 30, "voxel_m": 0.03})
    assert g.grow_angle_deg == 30.0 and p.voxel_m == 0.03 and g.grow_color_de == GrowParams().grow_color_de


_GROW_CHILD = """
import sys, hashlib, numpy as np
sys.path.insert(0, {tests!r})
from seg_synth import table_chairs_scene
from point_cloud_skill.segment import grow
sc, objs = table_chairs_scene(seed=0, chair_colours=("table",) * 4)
g = grow(sc, objs["chair_a"][:3], objs["table"][:3], 1.0, seed=3)
print(hashlib.sha256(g.tobytes()).hexdigest())
"""


def test_grow_is_deterministic_across_processes():
    sc, objs = table_chairs_scene(seed=0, chair_colours=("table",) * 4)
    here = hashlib.sha256(grow(sc, objs["chair_a"][:3], objs["table"][:3], 1.0, seed=3).tobytes()).hexdigest()
    code = _GROW_CHILD.format(tests=str(REPO / "tests" / "segment"))
    for _ in range(2):
        out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True,
                             env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"})
        assert out.stdout.strip().splitlines()[-1] == here


# ------------------------------------------------------------------------------------------------ region

BOX = Box((0.6, 0.6, -0.1), (2.3, 3.4, 1.2))   # the table's west half and chairs on that side (synthetic scene)


def test_region_box_restricts_every_scale_and_enters_the_key():
    sc, objs = table_chairs_scene(seed=0)
    full = propose_all(sc, seed=0)
    loc = propose_all(sc, seed=0, region=BOX)
    _, mask = resolve_region(sc, BOX)
    inside = np.flatnonzero(mask & sc.active)
    for s, ps in loc.items():
        assert ps.params["region"] == {"box": {"min": list(BOX.min), "max": list(BOX.max)}}
        assert ps.cache_key != full[s].cache_key and ps.verify()
        assert ps.n_points == inside.size
        for c in ps.candidates:
            assert np.isin(c.ids, inside).all(), (s, c.index)
    # planes + fine still partition the region's active points
    ids = np.sort(np.concatenate([c.ids for c in loc["planes"].candidates + loc["fine"].candidates]))
    assert np.array_equal(ids, inside)
    # the same region as a dict gives the same set; the unrestricted set is not served from the memo by mistake
    assert propose(sc, "coarse", region=BOX.to_dict()) == loc["coarse"]
    assert propose(sc, "coarse") == full["coarse"]


def test_region_by_ids_matches_the_box_memberships_with_its_own_key():
    sc, _ = table_chairs_scene(seed=0)
    _, mask = resolve_region(sc, BOX)
    by_box = propose(sc, "fine", region=BOX)
    by_ids = propose(sc, "fine", region=np.flatnonzero(mask)[::-1])            # any order
    key, _ = resolve_region(sc, np.flatnonzero(mask))
    assert by_ids.params["region"] == key and set(key) == {"ids_sha256", "n"}
    assert by_ids.cache_key != by_box.cache_key
    assert [c.ids.tolist() for c in by_ids.candidates] == [c.ids.tolist() for c in by_box.candidates]


def test_region_isolates_a_chair_locally(real):
    lo = real.xyz[CHAIRS[0]].min(axis=0) - 0.15
    hi = real.xyz[CHAIRS[0]].max(axis=0) + 0.15
    ps = propose(real, "coarse", region=Box(tuple(lo), tuple(hi)))
    assert max(iou(c.ids, CHAIRS[0]) for c in ps.candidates) >= 0.8


def test_region_edge_cases():
    sc, _ = table_chairs_scene(seed=0)
    empty = propose_all(sc, region=Box((50, 50, 50), (51, 51, 51)))
    assert all(len(ps) == 0 and ps.n_points == 0 and ps.verify() for ps in empty.values())
    assert len(propose(sc, "fine", region=np.zeros(0, np.int64))) == 0
    with pytest.raises(ValueError):
        propose(sc, "fine", region=Box((1, 0, 0), (0, 1, 1)))
    with pytest.raises(ValueError):
        propose(sc, "fine", region=np.array([len(sc.xyz)]))
    assert resolve_region(sc, None) == (None, None)


def test_region_cache_round_trip_and_corruption(tmp_path):
    sc, _ = table_chairs_scene(seed=0)
    cache = ProposalCache(tmp_path)
    a = propose(sc, "coarse", region=BOX, cache=cache)
    p = cache.path(a.cache_key)
    assert p.exists()
    b = cache.get(a.cache_key)
    assert b == a and dict(b.params)["region"] == dict(a.params)["region"]
    assert json.loads(json.dumps(dict(b.params)))["region"]["box"]["min"] == list(BOX.min)
    raw = bytearray(p.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    p.write_bytes(bytes(raw))
    with pytest.raises(ProposalCacheError):
        propose(sc, "coarse", region=BOX, cache=cache)
