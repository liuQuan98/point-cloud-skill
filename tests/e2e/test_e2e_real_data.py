"""Smoke tests on real data through the command line (``python -m point_cloud_skill`` in a workspace folder).

They skip unless the data is there: ``PCS_TEST_DATA_CONFIG`` names the ScanNet scans folder and the benchmark downloads
(see ``tests/pcs_testdata.py``); the Mask3D test also needs ``PCS_MASK3D_HOME`` pointing at a complete Mask3D setup
(its conda env, source and checkpoint; a GPU). Datasets are only read; sessions and the Mask3D mask cache live in the
test's own workspace folder.

- a ScanNet session: start, candidates, inspect, save, measure, show;
- one benchmark question per benchmark through ``--bench``: the task text, the observer (situated benchmarks, with
  ``view.ego``), the given object (Scan2Cap);
- Mask3D candidates (``candidate.propose`` with ``scale: "mask3d"``) and the mask cache; without a setup the same
  action fails with ``PRECONDITION_FAILED`` naming ``pcs check`` (that part always runs).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from pcs_cli_run import actions, check_observation, run_pcs
from pcs_testdata import data_path
from point_cloud_skill.questions import BENCHES
from point_cloud_skill.questions.readers import SITUATED, read_rows

SCENE = "scene0011_00"
SCANNET = data_path("scannet")


def _scans(scene: str = SCENE) -> Path:
    if SCANNET is None or not (SCANNET / scene / f"{scene}_vh_clean_2.ply").is_file():
        pytest.skip(f"no ScanNet scans folder with {scene} configured (PCS_TEST_DATA_CONFIG)")
    return SCANNET


def _act(ws: Path, sid: str, *acts: dict, env: dict | None = None) -> dict:
    r = run_pcs(ws, "act", sid, stdin=actions(*acts), env=env)
    assert r.code == 0, r.describe()
    check_observation(r.obj)
    return r.obj


def _start(ws: Path, *args: str, env: dict | None = None) -> dict:
    r = run_pcs(ws, "start", *args, env=env)
    assert r.code == 0, r.describe()
    check_observation(r.obj)
    return r.obj


# ---------------------------------------------------------------------------------------------- ScanNet
def test_scannet_session(run_dir):
    scans = _scans()
    ws = run_dir
    o0 = _start(ws, "--dataset", "scannet", "--root", str(scans), "--scene", SCENE)
    sid, sdir = o0["session"], Path(o0["full"]).parents[1]
    assert o0["scene"]["id"] == f"scannet:{SCENE}" and o0["scene"]["n_points"] > 100_000
    copied = sorted(p.name for p in (sdir / "scan" / SCENE).iterdir())
    assert copied == [f"{SCENE}.txt", f"{SCENE}_vh_clean_2.ply"]
    o1 = _act(ws, sid, {"tool": "view.preset", "args": {"preset": "top", "projection": "ortho"}},
              {"tool": "candidate.propose", "args": {"scale": "coarse"}})
    assert o1["batch"][1]["result"]["n_candidates"] > 50
    o2 = _act(ws, sid, {"tool": "candidate.inspect", "args": {"render_id": "r:6", "marks": [1]}},
              {"tool": "select.from_candidates", "args": {"render_id": "r:6", "marks": [1]}},
              {"tool": "select.save", "args": {"source": "prev:1", "name": "first candidate"}},
              {"tool": "measure.height", "args": {"handle": "sel:1"}})
    assert [e["status"] for e in o2["batch"]] == ["ok"] * 4 and o2["batch"][3]["result"]["height_m"] > 0
    shown = run_pcs(ws, "show", sid).obj
    assert [s["handle"] for s in shown["selections"]] == ["sel:1"] and shown["scan_copy"] == "present"


# ---------------------------------------------------------------------------------------------- benchmark questions
def _first_item(bench: str, folder: Path, scans: Path) -> dict:
    rows, _ = read_rows(bench, folder)
    for row in rows[:500]:
        if (scans / row["scene"] / f"{row['scene']}_vh_clean_2.ply").is_file():
            return row
    pytest.skip(f"none of the first {bench} questions has its scene in the ScanNet folder")


@pytest.mark.parametrize("bench", BENCHES)
def test_benchmark_question_start(run_dir, bench):
    folder = data_path(bench)
    if folder is None:
        pytest.skip(f"no {bench} download configured (PCS_TEST_DATA_CONFIG)")
    if SCANNET is None:
        pytest.skip("no ScanNet scans folder configured (PCS_TEST_DATA_CONFIG)")
    ws = run_dir
    item = _first_item(bench, folder, SCANNET)
    scene = item["scene"]
    r = run_pcs(ws, "questions", "--bench", bench, "--questions", str(folder), "--scene", scene)
    assert r.code == 0 and r.objs, r.describe()
    [row] = [x for x in r.objs if x["item_id"] == item["id"]]
    assert row["question"] and isinstance(row["idx"], int)
    o0 = _start(ws, "--dataset", "scannet", "--root", str(SCANNET), "--scene", scene, "--bench", bench,
                "--questions", str(folder), "--idx", str(row["idx"]))
    sid = o0["session"]
    assert isinstance(o0.get("task"), str) and o0["task"].strip()
    assert o0["question"] == {"bench": bench, "idx": row["idx"], "item_id": item["id"]}
    result = o0.get("result") or {}
    if bench in SITUATED:
        obs = result.get("observer")
        assert obs and len(obs["position"]) == 3 and isinstance(obs["yaw_deg"], (int, float)), o0
        o = _act(ws, sid, {"tool": "view.ego", "args": {}})
        assert o["images"][0]["render_id"] == "r:5"
    else:
        assert "observer" not in result
    if bench == "scan2cap":
        given = result.get("given")
        assert given and given["handle"] == "obj:1" and given["n_points"] > 0, o0
        o = _act(ws, sid, {"tool": "measure.box", "args": {"handle": "obj:1"}})
        assert o["result"]["n_active"] == given["n_points"]
    else:
        assert "given" not in result


# ---------------------------------------------------------------------------------------------- Mask3D
MASK3D = {"tool": "candidate.propose", "args": {"scale": "mask3d"}}


def test_mask3d_unavailable_names_pcs_check(run_dir):
    ws = run_dir
    (ws / "no_setup").mkdir()
    env = {"PCS_MASK3D_HOME": str(ws / "no_setup")}
    sid = _start(ws, "--dataset", "synthetic", "--scene", "table_chairs", env=env)["session"]
    r = run_pcs(ws, "act", sid, stdin=actions(MASK3D), env=env)
    assert r.code == 2, r.describe()
    err = r.obj["error"]
    assert err["code"] == "PRECONDITION_FAILED" and "pcs check" in err["message"]
    o = _act(ws, sid, {"tool": "candidate.propose", "args": {"scale": "coarse"}}, env=env)   # the rest still works
    assert o["result"]["n_candidates"] > 0


def _mask3d_env() -> dict[str, str]:
    home = os.environ.get("PCS_MASK3D_HOME", "").strip()
    if not home:
        pytest.skip("PCS_MASK3D_HOME not set")
    from point_cloud_skill.segment import mask3d

    st = mask3d.status()
    if not st.get("available"):
        pytest.skip(f"Mask3D setup not usable: {st.get('reason')}")
    keep = ("PCS_MASK3D_HOME", "PCS_MASK3D_ENV_NAME", "PCS_MASK3D_GPU")   # the cache stays in the workspace
    return {k: os.environ[k] for k in keep if os.environ.get(k)}


def test_mask3d_candidates_and_cache(run_dir):
    env = _mask3d_env()
    ws = run_dir
    if SCANNET is not None and (SCANNET / SCENE / f"{SCENE}_vh_clean_2.ply").is_file():
        scene_args = ("--dataset", "scannet", "--root", str(SCANNET), "--scene", SCENE)
    else:
        scene_args = ("--dataset", "synthetic", "--scene", "table_chairs")
    r = run_pcs(ws, "check", env=env)
    assert r.obj["mask3d"]["available"] is True, r.describe()
    sid = _start(ws, *scene_args, env=env)["session"]
    o = _act(ws, sid, MASK3D, env=env)
    assert o["result"]["n_candidates"] > 0 and o["images"][0]["marks"], o
    cache = ws / ".pcs_runs" / "cache" / "mask3d"
    cached = sorted(p for p in cache.rglob("*") if p.is_file())
    assert cached, f"no Mask3D cache under {cache}"
    sid2 = _start(ws, *scene_args, env=env)["session"]                 # same scene: served from the cache
    o2 = _act(ws, sid2, MASK3D, env=env)
    assert o2["result"]["n_candidates"] == o["result"]["n_candidates"]
    assert sorted(p for p in cache.rglob("*") if p.is_file()) == cached
