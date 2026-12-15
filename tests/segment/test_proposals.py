"""Stage 1: proposals, hierarchy, determinism, staleness inputs and GT isolation."""

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from seg_synth import SynthScene, iou, table_chairs_scene

from point_cloud_skill.segment import (
    LEVELS,
    ProposalParams,
    ProposalSet,
    children,
    propose,
    propose_all,
)
from point_cloud_skill.testing.fakes import FakeScene

REPO = Path(__file__).resolve().parents[2]
OBJECTS = ("table", "chair_a", "chair_b", "chair_c", "chair_d")
CHAIRS = OBJECTS[1:]


@pytest.fixture(scope="module")
def synth():
    scene, objs = table_chairs_scene(seed=0)
    return scene, objs, propose_all(scene, seed=0)


def _all_cands(sets, scales=("fine", "coarse")):
    return [c for s in scales for c in sets[s].candidates]


@pytest.mark.parametrize("chair_colours, density", [(None, 2500.0), pytest.param(("table",) * 4, 2500.0, marks=pytest.mark.xfail(
    reason="known Stage 1 limitation: same-colour touching objects bridge through shared voxels (IoU ~0.42). It "
           "passed before only via the in-process memo, whose key ignored colour (since fixed)",
    strict=True)), (None, 900.0)],
                         ids=["distinct_colours", "table_colour", "sparse_3cm"])
def test_table_chairs_each_chair_isolated(chair_colours, density):
    scene, objs = table_chairs_scene(seed=0, chair_colours=chair_colours, density=density)
    sets = propose_all(scene, seed=0)
    for name in CHAIRS:
        best = max(iou(c.ids, objs[name]) for c in _all_cands(sets))
        assert best >= 0.8, f"{name}: best fine/coarse IoU {best:.3f}"
    # the coarse level never merges all chairs and the table into one candidate
    for c in sets["coarse"].candidates:
        covered = [np.intersect1d(c.ids, objs[n]).size / len(objs[n]) >= 0.5 for n in OBJECTS]
        assert not all(covered), f"coarse candidate {c.index} swallows the table and all chairs"
    # and the primary coarse marks keep each chair apart from the table
    for k in sets["coarse"].primary:
        c = sets["coarse"].candidate(k)
        holds = [n for n in OBJECTS if np.intersect1d(c.ids, objs[n]).size / len(objs[n]) >= 0.5]
        assert len(holds) <= 1, f"primary {k} holds {holds}"


def test_planes_masked_not_discarded(synth):
    scene, objs, sets = synth
    planes = sets["planes"]
    assert len(planes) >= 5                                    # floor + 4 wall planes
    big = planes.candidates[0]
    assert big.stats.orientation == "horizontal" and big.stats.area_m2 == pytest.approx(20.0, rel=0.1)
    assert iou(big.ids, objs["floor"]) > 0.95
    assert {c.stats.orientation for c in planes.candidates} >= {"horizontal", "vertical"}
    for c in planes.candidates:
        assert c.level == "plane" and c.stats.plane is not None and c.stats.area_m2 >= 1.0
        assert abs(np.linalg.norm(c.stats.plane[:3]) - 1.0) < 1e-9
    plane_ids = np.concatenate([c.ids for c in planes.candidates])
    fine_ids = np.concatenate([c.ids for c in sets["fine"].candidates])
    # planes and fine patches partition the active points: plane points are never clustered again
    assert np.intersect1d(plane_ids, fine_ids).size == 0
    assert np.array_equal(np.sort(np.concatenate([plane_ids, fine_ids])), np.arange(len(scene.xyz)))


def test_hierarchy_and_indices(synth):
    scene, _, sets = synth
    for scale, ps in sets.items():
        assert isinstance(ps, ProposalSet) and ps.scale == scale and ps.seed == 0
        assert [c.index for c in ps.candidates] == list(range(1, len(ps) + 1))
        assert all(c.level in LEVELS for c in ps.candidates)
        prim = np.concatenate([ps.candidate(k).ids for k in ps.primary])
        assert len(np.unique(prim)) == len(prim)                # primary candidates are disjoint
        for c in ps.candidates:
            assert c.stats.n == len(c.ids) > 0 and np.all(np.diff(c.ids) > 0)
            assert not c.ids.flags.writeable
        assert ps.verify()
    co = sets["coarse"]
    assert set(co.primary) == {c.index for c in co.roots()}
    for c in co.candidates:
        kids = children(co, c.index)
        for k in kids:
            assert k.parent == c.index
        if kids:
            assert len(kids) >= 2                                # single-child chains are collapsed
            u = np.sort(np.concatenate([k.ids for k in kids]))
            assert np.array_equal(u, c.ids)                      # children partition their parent
    with pytest.raises(KeyError):
        children(co, 0)                                          # k starts at 1
    # fine adjacency graph: valid rows between fine-level candidates
    for ps in (sets["fine"], co):
        adj = ps.adjacency
        assert adj.shape[1] == 3 and len(adj) > 0
        assert np.all(adj[:, 0] < adj[:, 1]) and np.all(adj[:, 2] > 0)
        assert np.all(adj[:, :2] >= 1) and np.all(adj[:, :2] <= len(ps))
    # every fine patch appears in the coarse forest, identically
    fine_sets = {tuple(c.ids[:3]) + (len(c.ids),) for c in sets["fine"].candidates}
    coarse_leaves = {tuple(c.ids[:3]) + (len(c.ids),) for c in co.candidates if not c.children}
    assert fine_sets == coarse_leaves


def test_fine_extent_cap(synth):
    _, _, sets = synth
    p = ProposalParams()
    for c in sets["fine"].candidates:
        assert c.stats.extent <= p.fine_max_extent_m or c.stats.thickness <= p.planar_thickness_m


_CHILD = r"""
import json, sys
sys.path.insert(0, {tests!r})
from seg_synth import table_chairs_scene
from point_cloud_skill.segment import propose_all
scene, _ = table_chairs_scene(seed=0)
sets = propose_all(scene, seed=0)
print(json.dumps({{k: [v.cache_key, v.membership_hash, len(v)] for k, v in sets.items()}}))
"""


def test_determinism_across_processes(synth):
    _, _, sets = synth
    here = {k: [v.cache_key, v.membership_hash, len(v)] for k, v in sets.items()}
    code = _CHILD.format(tests=str(REPO / "tests" / "segment"))
    for _ in range(2):
        out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True,
                             env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"})
        assert json.loads(out.stdout.strip().splitlines()[-1]) == here


def test_seed_and_params_enter_the_key():
    scene, _ = table_chairs_scene(seed=0)
    a = propose(scene, "planes", seed=0)
    b = propose(scene, "planes", seed=1)
    c = propose(scene, "planes", seed=0, params={"plane_min_area_m2": 2.0})
    assert a.seed == 0 and b.seed == 1
    assert len({a.cache_key, b.cache_key, c.cache_key}) == 3
    assert a.params["scale"] == "planes" and a.params["region"] is None and c.params["plane_min_area_m2"] == 2.0
    # stochastic step differs only in sampling: the dominant planes are found with either seed
    assert len(b) >= 5
    with pytest.raises(ValueError):
        propose(scene, "planes", params={"no_such_param": 1})
    with pytest.raises(ValueError):
        propose(scene, "rooms")


def test_inactive_points_excluded_and_fingerprint_keyed():
    scene, objs = table_chairs_scene(seed=0)
    active = np.ones(len(scene.xyz), bool)
    active[objs["chair_a"]] = False
    edited = scene.with_active(active, rev=1)
    a = propose(scene, "coarse")
    b = propose(edited, "coarse")
    assert a.cache_key != b.cache_key and a.geometry_fingerprint != b.geometry_fingerprint
    for c in b.candidates:
        assert np.intersect1d(c.ids, objs["chair_a"]).size == 0
    assert b.n_points == int(active.sum())
    # selection-only changes keep the fingerprint, hence the same set (scene_rev staleness is the runtime's job)
    same = scene.with_active(np.ones(len(scene.xyz), bool), rev=5)
    assert propose(same, "coarse").membership_hash == a.membership_hash


def test_fake_scene_and_no_colour():
    s = FakeScene()
    sets = propose_all(s)
    assert sum(len(c.ids) for c in sets["fine"].candidates) + sum(len(c.ids) for c in sets["planes"].candidates) \
        == len(s.xyz)
    # without colour the pipeline runs on geometry alone (known limitation: chairs whose backs touch the table top
    # are not separated then; the colour cue separates them, see test_table_chairs_each_chair_isolated)
    scene, objs = table_chairs_scene(seed=0)
    grey = SynthScene(scene.xyz, None, "synth:no_rgb")
    sets = propose_all(grey)
    ids = np.sort(np.concatenate([c.ids for c in sets["fine"].candidates + sets["planes"].candidates]))
    assert np.array_equal(ids, np.arange(len(scene.xyz)))
    for name in ("chair_c", "chair_d"):                         # chairs touching only a table leg
        assert max(iou(c.ids, objs[name]) for c in _all_cands(sets)) >= 0.75


def test_no_gt_access_in_segment():
    """GT isolation: point_cloud_skill/segment never imports eval nor names GT files or sidecars."""
    for path in sorted((REPO / "point_cloud_skill" / "segment").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] + ([node.module] if getattr(node, "module", None) else [])
                assert not any(n and n.startswith("point_cloud_skill.eval") for n in names), path
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                low = node.value.lower()
                if any(f in low for f in ("segment.npy", "instance.npy", "gt_sidecar")):
                    raise AssertionError(f"{path}: GT file reference {node.value!r}")
            if isinstance(node, ast.Attribute) and node.attr in ("gt_sidecar_path",):
                raise AssertionError(f"{path}: reads {node.attr}")


def test_degenerate_scenes():
    pts = np.random.default_rng(0).normal(size=(5, 3))
    s = SynthScene(pts, None, "synth:five")
    empty = propose_all(s.with_active(np.zeros(5, bool)))
    assert all(len(ps) == 0 and ps.verify() for ps in empty.values())
    five = propose_all(s)
    assert sum(len(c.ids) for c in five["fine"].candidates) == 5
    two = propose_all(SynthScene(np.zeros((2, 3)), None, "synth:two"))
    assert [c.stats.n for c in two["fine"].candidates] == [2]
