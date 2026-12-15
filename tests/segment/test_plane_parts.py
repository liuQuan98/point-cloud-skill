"""Flush wall-mounted / coplanar parts as ``plane_part`` children of vertical plane candidates.

Synthetic room corner: a floor, a side wall and a slightly bowed back wall (+-8 mm, like real walls that a global
plane fit misses), optionally carrying a panel 1.6 cm proud of the wall with nearly the wall's colour (the S3DIS
office_19 whiteboard numbers: wall RGB 163/166/159, board 150/159/159). Point IDs of the panel stand in for GT here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from seg_synth import SynthScene, iou

import point_cloud_skill.segment.pipeline as pipeline
from point_cloud_skill.segment import (
    ALGORITHM,
    ALGORITHM_VERSION,
    LEVELS,
    ProposalCache,
    cache_key,
    children,
    load_npz,
    propose,
    propose_all,
    save_npz,
)

DENSITY = 2500.0                       # points per m^2, about 2 cm spacing (S3DIS at 2 cm)
WALL_RGB = (163, 166, 159)
PANEL_RGB = (150, 159, 159)
PANEL = (1.0, 2.2, 0.9, 2.0)           # x0, x1, z0, z1 on the back wall (1.2 x 1.1 m)


def wall_scene(panel: str | None = "relief+colour", seed: int = 0, rgb: bool = True,
               relief_m: float = 0.016) -> tuple[SynthScene, np.ndarray]:
    """``(scene, panel_ids)``. ``panel``: None (plain wall), ``"relief+colour"``, ``"relief"`` (wall colour) or
    ``"colour"`` (flush, a clearly different colour)."""
    rng = np.random.default_rng(seed)

    def sheet(a0, a1, b0, b1):
        n = int(round((a1 - a0) * (b1 - b0) * DENSITY))
        return rng.uniform(a0, a1, n), rng.uniform(b0, b1, n)

    parts, cols, is_panel = [], [], []
    x, y = sheet(0.0, 4.0, 0.0, 3.0)                                       # floor
    parts.append(np.column_stack([x, y, np.zeros_like(x)]))
    cols.append(np.tile([170, 168, 160], (len(x), 1)))
    y, z = sheet(0.0, 3.0, 0.0, 2.5)                                       # side wall x = 0
    parts.append(np.column_stack([np.zeros_like(y), y, z]))
    cols.append(np.tile(WALL_RGB, (len(y), 1)))
    x, z = sheet(0.0, 4.0, 0.0, 2.5)                                       # back wall y = 3 (bowed)
    yb = 3.0 + 0.008 * np.sin(np.pi * x / 4.0)
    inside = (x >= PANEL[0]) & (x <= PANEL[1]) & (z >= PANEL[2]) & (z <= PANEL[3])
    col = np.tile(np.array(WALL_RGB, float), (len(x), 1))
    if panel is not None:
        if "relief" in panel:
            yb = np.where(inside, yb - relief_m, yb)
        if panel == "relief+colour":
            col[inside] = PANEL_RGB
        elif panel == "colour":
            col[inside] = (205, 205, 215)
    parts.append(np.column_stack([x, yb, z]))
    cols.append(col)
    xyz = np.concatenate(parts)
    xyz += rng.normal(0.0, 0.002, xyz.shape)
    rgbs = np.clip(np.concatenate(cols) + rng.normal(0.0, 4.0, (len(xyz), 3)), 0, 255).astype(np.uint8)
    n_before = len(parts[0]) + len(parts[1])
    panel_ids = (n_before + np.nonzero(inside)[0]).astype(np.int64) if panel is not None else np.zeros(0, np.int64)
    return SynthScene(xyz, rgbs if rgb else None, f"synth:wall:{panel}:{rgb}"), panel_ids


def _host(ps, ids):
    return max(ps.primary, key=lambda k: np.intersect1d(ps.candidate(k).ids, ids).size)


@pytest.mark.parametrize("panel", ["relief+colour", "relief", "colour"])
def test_panel_becomes_child_of_its_wall(panel):
    scene, pids = wall_scene(panel)
    ps = propose(scene, "planes")
    host = _host(ps, pids)
    wall = ps.candidate(host)
    assert wall.level == "plane" and wall.stats.orientation == "vertical"
    assert np.isin(pids, wall.ids).mean() > 0.95                 # the panel is inside its wall's plane candidate
    assert iou(wall.ids, pids) < 0.5
    kids = children(ps, host)
    assert kids, "a protruding / differently coloured panel must give the wall children"
    best = max(kids, key=lambda c: iou(c.ids, pids))
    assert iou(best.ids, pids) >= 0.8, iou(best.ids, pids)
    assert best.level == "plane_part" and best.parent == host and best.index > len(ps.primary)
    assert best.stats.orientation == "vertical" and best.stats.plane == wall.stats.plane
    assert 0.8 * 1.32 <= best.stats.area_m2 <= 1.2 * 1.32


def test_relief_alone_without_colour():
    scene, pids = wall_scene("relief", rgb=False)
    ps = propose(scene, "planes")
    kids = children(ps, _host(ps, pids))
    assert kids and max(iou(c.ids, pids) for c in kids) >= 0.8


@pytest.mark.parametrize("rgb", [True, False])
def test_plain_walls_give_no_children(rgb):
    scene, _ = wall_scene(None, rgb=rgb)
    ps = propose(scene, "planes")
    assert len(ps) == len(ps.primary) >= 3                      # floor, side wall, back wall; no parts
    assert all(not c.children for c in ps.candidates)
    assert ps.info["n_plane_parts"] == 0


def test_planes_hierarchy_invariants():
    scene, pids = wall_scene("relief+colour")
    sets = propose_all(scene)
    ps = sets["planes"]
    n_pl = len(ps.primary)
    assert list(ps.primary) == list(range(1, n_pl + 1))          # planes first, in size order, and only they are marked
    assert all(c.level == "plane" and c.parent is None for c in ps.candidates[:n_pl])
    assert all(c.level == "plane_part" and c.parent is not None for c in ps.candidates[n_pl:])
    assert "plane_part" in LEVELS
    sizes = [c.stats.n for c in ps.candidates[:n_pl]]
    assert sizes == sorted(sizes, reverse=True)
    prim = np.concatenate([ps.candidate(k).ids for k in ps.primary])
    assert len(np.unique(prim)) == len(prim)                     # planes stay disjoint
    patches = [c.ids for c in sets["fine"].candidates if c.level == "fine"]
    fine = np.concatenate(patches) if patches else np.zeros(0, np.int64)
    assert np.array_equal(np.sort(np.concatenate([prim, fine])), np.arange(len(scene.xyz)))
    seen = []
    for c in ps.candidates[:n_pl]:
        kids = children(ps, c.index)
        assert [k.index for k in kids] == list(c.children)
        assert [k.stats.n for k in kids] == sorted((k.stats.n for k in kids), reverse=True)
        for k in kids:
            assert k.parent == c.index and np.isin(k.ids, c.ids).all() and len(k.ids) < len(c.ids)
        if kids:
            u = np.concatenate([k.ids for k in kids])
            assert len(np.unique(u)) == len(u)                   # children of a plane are disjoint
        seen += list(c.children)
    assert seen == list(range(n_pl + 1, len(ps) + 1))            # parts follow the planes, grouped by parent
    assert ps.verify()


def test_parts_disabled_leave_planes_unchanged():
    scene, _ = wall_scene("relief+colour")
    on = propose(scene, "planes")
    off = propose(scene, "planes", params={"part_max_frac": 0})
    assert len(off) == len(off.primary) == len(on.primary) and len(on) > len(on.primary)
    for k in on.primary:
        assert np.array_equal(on.candidate(k).ids, off.candidate(k).ids)
    assert on.cache_key != off.cache_key


@pytest.mark.parametrize("panel", ["relief+colour", "relief"])
def test_panel_reachable_in_fine_and_coarse(panel):
    """Version 1.3.0: an object-sized part is also a fine candidate and a primary coarse root (so it gets marks)."""
    scene, pids = wall_scene(panel)
    sets = propose_all(scene)
    planes = sets["planes"]
    obj = [c for c in planes.candidates if c.level == "plane_part" and max(c.stats.size) <= 3.0]
    for scale in ("fine", "coarse"):
        ps = sets[scale]
        best = max(ps.candidates, key=lambda c: iou(c.ids, pids))
        assert iou(best.ids, pids) >= 0.8 and best.level == "plane_part", scale
        assert best.index in ps.primary and best.parent is None and best.children == ()
        in_set = sorted(tuple(c.ids) for c in ps.candidates if c.level == "plane_part")
        assert in_set == sorted(tuple(c.ids) for c in obj)        # the same object parts as in the planes set
    co = sets["coarse"]
    prim = np.concatenate([co.candidate(k).ids for k in co.primary]) if co.primary else np.zeros(0, np.int64)
    assert len(np.unique(prim)) == len(prim)                     # coarse marks stay disjoint
    assert set(co.primary) == {c.index for c in co.roots()}


def test_wall_sized_parts_stay_out_of_fine_and_coarse():
    scene, pids = wall_scene("relief+colour")
    sets = propose_all(scene, params={"part_object_max_side_m": 1.0})   # the 1.2 x 1.1 m panel is now "too big"
    assert any(c.level == "plane_part" for c in sets["planes"].candidates)
    for scale in ("fine", "coarse"):
        assert not any(c.level == "plane_part" for c in sets[scale].candidates)
    assert sets["planes"].info["n_object_parts"] == 0


def test_parts_deterministic():
    scene, _ = wall_scene("relief+colour")
    a = propose(scene, "planes")
    pipeline._MEMO.clear()
    b = propose(scene, "planes")
    assert a is not b and a.membership_hash == b.membership_hash and a.cache_key == b.cache_key
    assert [c.children for c in a.candidates] == [c.children for c in b.candidates]
    other, _ = wall_scene("relief+colour", seed=0)
    assert propose(other, "planes").membership_hash == a.membership_hash


@pytest.mark.parametrize("scale", ["planes", "coarse", "fine"])
def test_version_bump_and_cache_round_trip(tmp_path, scale):
    assert ALGORITHM_VERSION == "1.3.0"
    scene, _ = wall_scene("relief+colour")
    ps = propose(scene, scale)
    assert ps.version == "1.3.0"
    for old_version in ("1.1.0", "1.2.0"):                       # older cache entries are never reused
        old = cache_key(ps.geometry_fingerprint, pipeline.rgb_digest(scene), ALGORITHM, old_version,
                        dict(ps.params), ps.seed)
        assert old != ps.cache_key
    save_npz(ps, tmp_path / "p.npz")
    again = load_npz(tmp_path / "p.npz", expected_key=ps.cache_key)
    assert again == ps and [c.children for c in again.candidates] == [c.children for c in ps.candidates]
    assert [c.level for c in again.candidates] == [c.level for c in ps.candidates]
    cache = ProposalCache(tmp_path / "cache")
    first = propose(scene, scale, cache=cache)
    assert propose(scene, scale, cache=cache) == first


def test_candidate_children_tool_reaches_the_panel(run_dir):
    """Through the engine: ``candidate.propose scale=planes`` then ``candidate.children`` on the wall lists the
    panel part; the planes set's marks stay on the planes."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from tl_helpers import World

    from point_cloud_skill.contracts import CoordinateContract, Handle
    from point_cloud_skill.scene.loaded import LoadedScene

    sc, pids = wall_scene("relief+colour")
    loaded = LoadedScene(xyz=sc.xyz, rgb=sc.rgb, normals=None, coord=CoordinateContract(),
                         source_index=np.arange(len(sc.xyz), dtype=np.int64), scene_id="synthetic:wall_panel",
                         adapter="synthetic", adapter_version="test")
    w = World(run_dir, loaded=loaded)
    o = w.ok("candidate.propose", {"scale": "planes"})
    entry = w.eng.proposal_sets[Handle("ps", 1)]
    assert entry.meta["primary"] == list(range(1, len(entry.meta["primary"]) + 1))
    host = max(entry.meta["primary"], key=lambda k: np.intersect1d(entry.candidates[k], pids).size)
    o = w.ok("candidate.children", {"handle": f"ps:1/c:{host}"})
    kids = o.result["children"]
    assert kids and all(k["handle"].startswith("ps:1/c:") for k in kids)
    best = max(iou(entry.candidates[Handle.parse(k["handle"]).sub_n], pids) for k in kids)
    assert best >= 0.8
    # the coarse set marks the panel when the view is on it
    w.ok("view.preset", {"preset": "front", "focus": [1.6, 2.98, 1.45], "radius_m": 1.3})
    _, marks = w.propose("coarse")
    entry = w.eng.proposal_sets[Handle("ps", 2)]
    assert max(iou(entry.candidates[Handle.parse(h).sub_n], pids) for h in marks.values()) >= 0.8
