"""Real ScanNet sessions (skipped unless ``PCS_TEST_DATA_CONFIG`` names a ScanNet scans folder holding
``scene0011_00``; benchmark parts skip without their download). See ``tests/pcs_testdata.py``."""

from __future__ import annotations

from pathlib import Path

import pytest

from pcs_session_helpers import act
from pcs_testdata import data_path
from point_cloud_skill.session import api

SCENE = "scene0011_00"


@pytest.fixture
def scans() -> Path:
    root = data_path("scannet")
    if root is None or not (root / SCENE / f"{SCENE}_vh_clean_2.ply").is_file():
        pytest.skip("no ScanNet scans folder with scene0011_00 configured (PCS_TEST_DATA_CONFIG)")
    return root


def test_scannet_session(ws, scans):
    out, _ = api.start(dataset="scannet", root=str(scans), scene=SCENE)
    sid = out["session"]
    assert out["scene"]["id"] == f"scannet:{SCENE}" and out["scene"]["n_points"] > 100_000
    o, code = act(sid, {"tool": "candidate.propose", "args": {"scale": "coarse"}})
    assert code == 0 and o["result"]["n_candidates"] > 50
    o, code = act(sid, {"tool": "candidate.inspect", "args": {"render_id": "r:5", "marks": [1]}},
                  {"tool": "select.save", "args": {"source": o["images"][0]["marks"]["1"], "name": "x"}},
                  {"tool": "measure.height", "args": {"handle": "sel:1"}})
    assert code == 0 and o["batch"][2]["result"]["height_m"] > 0
    shown = api.show(sid)
    assert shown["selections"][0]["handle"] == "sel:1" and len(shown["renders"]) == 6


def test_scannet_benchmark_question(ws, scans):
    folder = data_path("scanqa")
    if folder is None:
        pytest.skip("no ScanQA download configured")
    rows = api.questions("scanqa", str(folder), SCENE)
    if not rows:
        pytest.skip("scene0011_00 has no ScanQA questions in this download")
    out, _ = api.start(dataset="scannet", root=str(scans), scene=SCENE, bench="scanqa", questions=str(folder),
                       idx=0)
    assert out["task"] and out["question"]["item_id"] == rows[0]["item_id"]
