"""Stage 1 on real data: S3DIS Area_5/office_19 at 2 cm through the S3DIS adapter (skipped when unavailable).

The S3DIS root comes from ``PCS_TEST_DATA_CONFIG`` (see ``tests/pcs_testdata.py``).
"""

import time

import pytest
from pcs_testdata import data_path

from point_cloud_skill.data import load_scene
from point_cloud_skill.scene import SceneStore
from point_cloud_skill.segment import ProposalParams, propose_all


def _state(sidecar_dir):
    try:
        scene = load_scene("s3dis", "Area_5/office_19", root=data_path("s3dis"))
    except (FileNotFoundError, KeyError, ValueError) as e:
        pytest.skip(f"S3DIS Area_5/office_19 not loadable: {e}")
    return SceneStore(scene, seed=0).state


def test_office19_stage1_runtime_and_fine_extent(run_dir):
    state = _state(run_dir)
    t0 = time.perf_counter()
    sets = propose_all(state, seed=0)
    elapsed = time.perf_counter() - t0
    p = ProposalParams()
    fine = sets["fine"]
    print(f"office_19 @2cm: {len(state.xyz)} points, Stage 1 {elapsed:.2f} s, planes {len(sets['planes'])}, "
          f"fine {len(fine)}, coarse primary {len(sets['coarse'].primary)}, components {len(sets['components'])}")
    assert elapsed < 20.0
    assert len(sets["planes"]) >= 6                     # floor, ceiling and walls at least
    assert 50 <= len(fine) <= 3000
    for c in fine.candidates:
        assert c.stats.extent <= 2.0 or c.stats.thickness <= p.planar_thickness_m, (c.index, c.stats)


def test_office19_stage2_grow_and_region(run_dir):
    import numpy as np

    from point_cloud_skill.contracts import Box
    from point_cloud_skill.segment import grow, propose

    state = _state(run_dir)
    xyz = np.asarray(state.xyz)
    c = xyz.mean(axis=0)
    s = int(np.argmin(np.linalg.norm(xyz - [c[0], c[1], 0.5], axis=1)))
    t0 = time.perf_counter()
    g = grow(state, np.array([s]), None, 5.0)
    elapsed = time.perf_counter() - t0
    print(f"office_19 grow r=5 m: {g.size} points in {elapsed:.2f} s")
    assert elapsed < 20.0 and s in g and np.linalg.norm(xyz[g] - xyz[s], axis=1).max() <= 5.0 + 1e-9
    box = Box((c[0] - 1, c[1] - 1, -1.0), (c[0] + 1, c[1] + 1, 3.0))
    ps = propose(state, "coarse", region=box)
    lo, hi = np.asarray(box.min), np.asarray(box.max)
    for cand in ps.candidates:
        assert np.all((xyz[cand.ids] >= lo) & (xyz[cand.ids] <= hi))
    assert 0 < ps.n_points < len(xyz) and ps.params["region"]["box"]["min"] == list(box.min)
