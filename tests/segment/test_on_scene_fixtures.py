"""Cross-check: Stage 1 on the real ``table_chairs`` scene fixture (the other tests use a local stand-in).

Object point-ID ranges come from the documented layout in ``point_cloud_skill/scene/fixtures.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from point_cloud_skill.scene import SceneStore, fixtures
from point_cloud_skill.segment import propose_all

TABLE = np.arange(18950, 21450)
CHAIRS = {f"chair_{i}": np.arange(21450 + 1000 * i, 21450 + 1000 * (i + 1)) for i in range(4)}
OBJECTS = {"table": TABLE, **CHAIRS}


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.intersect1d(a, b).size
    return inter / (len(a) + len(b) - inter)


@pytest.fixture(scope="module")
def sets():
    state = SceneStore(fixtures.make("table_chairs"), seed=0).state
    return propose_all(state, seed=0)


def test_each_chair_isolated_on_real_fixture(sets):
    cands = [c for s in ("fine", "coarse") for c in sets[s].candidates]
    for name, ids in CHAIRS.items():
        best = max(_iou(c.ids, ids) for c in cands)
        assert best >= 0.8, f"{name}: best fine/coarse IoU {best:.3f}"


def test_no_coarse_candidate_swallows_table_and_chairs(sets):
    for c in sets["coarse"].candidates:
        covered = [np.intersect1d(c.ids, ids).size / len(ids) >= 0.5 for ids in OBJECTS.values()]
        assert not all(covered), f"coarse candidate {c.index} swallows the table and all chairs"


def test_primary_coarse_marks_keep_chairs_apart(sets):
    for k in sets["coarse"].primary:
        c = sets["coarse"].candidate(k)
        holds = [n for n, ids in OBJECTS.items() if np.intersect1d(c.ids, ids).size / len(ids) >= 0.5]
        assert len(holds) <= 1, f"primary {k} holds {holds}"
