"""Synthetic fixtures: determinism, documented layouts, GT sidecars."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

from point_cloud_skill.scene import SceneStore, fixtures
from point_cloud_skill.scene.fixtures import _BUILDERS

REPO = Path(__file__).resolve().parents[2]
GT_DIR = REPO / "outputs" / "pytest" / "fixtures_gt"


def _gt(scene):
    if scene.gt_sidecar_path is None:   # sidecars are opt-in: ask for one
        scene = fixtures.make(scene.scene_id.split(":", 1)[1], gt_dir=GT_DIR)
    with np.load(scene.gt_sidecar_path) as z:
        return z["instance"], z["semantic"], list(z["classes"])


@pytest.mark.parametrize("name", fixtures.NAMES)
def test_fixture_basics_and_gt(name):
    s = fixtures.make(name)
    assert s.scene_id == f"synthetic:{name}" and s.adapter == "synthetic"
    assert s.xyz.dtype == np.float64 and np.isfinite(s.xyz).all()
    assert np.array_equal(s.source_index, np.arange(s.n_points))
    assert s.coord.source_to_world_matrix().tolist() == np.eye(4).tolist()
    inst, sem, classes = _gt(s)
    assert len(inst) == len(sem) == s.n_points and inst.min() >= 1 and 0 <= sem.min() and sem.max() < len(classes)
    assert s.gt_sidecar_path is None   # nothing is written unless asked
    assert str(GT_DIR) in fixtures.make(name, gt_dir=GT_DIR).gt_sidecar_path
    assert fixtures.make(name) is s  # cached


@pytest.mark.parametrize("name", fixtures.NAMES)
def test_builders_deterministic(name):
    a, ca = _BUILDERS[name]()
    b, cb = _BUILDERS[name]()
    assert ca == cb and a.keys() == b.keys()
    for k in a:
        assert (a[k] is None and b[k] is None) or np.array_equal(a[k], b[k])


def test_fixture_fingerprints_identical_across_processes():
    code = ("from point_cloud_skill.scene import SceneStore, fixtures\n"
            "print(' '.join(SceneStore(fixtures.make(n)).state.geometry_fingerprint for n in fixtures.NAMES))")
    outs = {subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True,
                           check=True).stdout.strip() for _ in range(2)}
    here = " ".join(SceneStore(fixtures.make(n)).state.geometry_fingerprint for n in fixtures.NAMES)
    assert outs == {here}


def test_boxes3_layout():
    s = fixtures.make("boxes3")
    inst, sem, classes = _gt(s)
    assert s.n_points == 7500 and classes == ["floor", "box"]
    assert (inst[:3000] == 1).all() and np.allclose(s.xyz[:3000, 2], 0)
    for k, (lo, hi, rgb) in enumerate([(3000, 4500, (200, 40, 40)), (4500, 6000, (40, 180, 60)),
                                        (6000, 7500, (40, 70, 200))]):
        assert (inst[lo:hi] == 2 + k).all() and (s.rgb[lo:hi] == rgb).all()
    red = s.xyz[3000:4500]
    assert np.allclose(red.min(0), [0.75, 0.75, 0.0], atol=0.02) and np.allclose(red.max(0), [1.25, 1.25, 0.5])
    assert np.allclose(np.linalg.norm(s.normals, axis=1), 1.0)


def test_table_chairs_layout_contact_and_door_gap():
    s = fixtures.make("table_chairs")
    inst, sem, classes = _gt(s)
    assert s.n_points == 25450 and classes == ["floor", "wall", "table", "chair"]
    assert sorted(np.unique(inst).tolist()) == list(range(1, 11))
    assert (sem[21450:] == 3).all() and (inst[21450:25450].reshape(4, 1000) == np.arange(7, 11)[:, None]).all()
    assert (sem[18950:21450] == 2).all()
    table = cKDTree(s.xyz[inst == 6])
    for k in range(7, 11):
        d, _ = table.query(s.xyz[inst == k])
        assert d.min() < 0.02, f"chair {k} does not touch the table"
        assert np.array_equal(s.rgb[inst == k][0], s.rgb[inst == 7][0])  # identical chairs
    wall0 = s.xyz[6000:9200]
    assert np.allclose(wall0[:, 1], 0.0)
    in_gap = (wall0[:, 0] > 3.6) & (wall0[:, 0] < 4.5) & (wall0[:, 2] < 2.05)
    assert not in_gap.any()
    assert ((wall0[:, 0] > 3.6) & (wall0[:, 0] < 4.5)).any()  # wall above the door exists


def test_overlap_has_coincident_points_with_spread_ids():
    s = fixtures.make("overlap")
    assert s.n_points == 2900
    _, counts = np.unique(s.xyz, axis=0, return_counts=True)
    assert (counts == 3).sum() == 900 and (counts == 2).sum() == 100 and len(counts) == 1000
    # duplicates are not simply consecutive IDs
    _, inv = np.unique(s.xyz, axis=0, return_inverse=True)
    groups = [np.flatnonzero(inv == g) for g in range(5)]
    assert any(np.diff(g).max() > 1 for g in groups)


def test_sparse_lidar_rings_intensity_only():
    s = fixtures.make("sparse_lidar")
    inst, _, classes = _gt(s)
    assert s.rgb is None and s.normals is None
    assert s.intensity.dtype == np.float32 and 0 <= s.intensity.min() and s.intensity.max() <= 1
    assert classes == ["ground", "box", "pole", "wall"] and set(np.unique(inst)) == {1, 2, 3, 4}
    ground = s.xyz[inst == 1]
    r = np.hypot(ground[:, 0], ground[:, 1])
    assert 3 <= len(np.unique(np.round(r, 0))) and ground[:, 2].max() < 0.05
    assert s.n_points > 1000
