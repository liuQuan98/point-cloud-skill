"""Question readers on the real benchmark downloads (each test skips unless ``PCS_TEST_DATA_CONFIG`` names the
download, see ``tests/pcs_testdata.py``). Item counts and the pinned values below are those of the
point-cloud-harness benchmark loaders on the same files (MSQA's count only: those loaders shuffle MSQA, pcs keeps
file order); the observer poses equal their ego poses to 1e-4."""

from __future__ import annotations

import pytest
from pcs_testdata import data_path

from point_cloud_skill.questions import list_questions, read_question
from point_cloud_skill.questions.readers import read_rows

COUNTS = {"scanqa": 4675, "scan2cap": 2007, "sqa3d": 3519, "msqa": 826, "real3dqa": 1485, "relspatialqa": 5521,
          "absspatialqa": 2673, "pope": 5142, "scanrefer": 9508, "multi3drefer": 11120}
SCANNET = data_path("scannet")


def _folder(bench: str):
    p = data_path(bench)
    if p is None:
        pytest.skip(f"{bench} download not configured")
    return p


@pytest.mark.parametrize("bench", sorted(COUNTS))
def test_item_counts_and_unique_ids(bench):
    rows, files = read_rows(bench, _folder(bench))
    assert len(rows) == COUNTS[bench] and len({r["id"] for r in rows}) == len(rows)
    assert all(f.is_file() for f in files)


def _by_id(bench, scene, item_id, **kw):
    folder = _folder(bench)
    for e in list_questions(bench, folder, scene):
        if e["item_id"] == item_id:
            return read_question(bench, folder, scene, e["idx"], **kw)
    raise AssertionError(f"{bench} item {item_id} not found in {scene}")


@pytest.mark.skipif(SCANNET is None, reason="ScanNet scans not configured")
@pytest.mark.parametrize("bench,scene,item,observer", [
    ("sqa3d", "scene0050_00", "220602000002", {"position": [-0.0762, -0.5326, 1.2835], "yaw_deg": -89.3465}),
    ("real3dqa", "scene0169_00", "220602000029", {"position": [-1.1794, 2.6166, 1.1262], "yaw_deg": -166.2127}),
])
def test_situated_poses_match(bench, scene, item, observer):
    if not (SCANNET / scene).is_dir():
        pytest.skip(f"{scene} not in the ScanNet root")
    q = _by_id(bench, scene, item, scannet_root=SCANNET)
    assert q.observer == observer and q.situation and "view.ego" in q.task


def test_msqa_pose_needs_no_scans():
    q = _by_id("msqa", "scene0015_00", "msqa_7804")
    assert q.observer == {"position": [0.6678, -1.9794, 0.0], "yaw_deg": 55.4705}


def test_scanqa_first_question_of_scene0011():
    q = read_question("scanqa", _folder("scanqa"), "scene0011_00", 0)
    assert (q.item_id, q.question) == ("val-scene0011-0", "What color is the chair in the kitchen?")


def test_relspatialqa_fix_on_the_real_file():
    folder = _folder("relspatialqa")
    q = _by_id("relspatialqa", "scene0050_00", "val-scene0050-11-1")
    assert q.question == "What is to the right of the shelf?"
    assert not [e for e in list_questions("relspatialqa", folder, "scene0427_00") if e["item_id"].startswith(
        "val-scene0427-4-")]


def test_scan2cap_given_object_on_scene0011():
    try:
        q = read_question("scan2cap", _folder("scan2cap"), "scene0011_00", 0)
    except FileNotFoundError as e:
        pytest.skip(str(e))
    assert q.item_id == "scene0011_00|1" and q.given_object.proposal_id == 14
    assert q.given_object.point_ids.size > 0 and int(q.given_object.point_ids.max()) < 237360
