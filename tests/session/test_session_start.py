"""Starting sessions: PLY files, dataset scenes and their errors, benchmark questions (task text, observer pose with
view.ego, given object as a handle) on tiny downloads in the benchmarks' own formats; the listings (questions,
scenes); pcs check; GIFs."""

from __future__ import annotations

import io
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pcs_session_helpers import act, boxes_ply, runs, start_synth, write_ply
from point_cloud_skill.session import api
from point_cloud_skill.session.errors import EnvironmentProblem, InputError

SCENE = "scene0001_00"


def _scannet(root: Path, scene: str = SCENE) -> Path:
    """A small ScanNet scan folder: a floor and two boxes as a ``_vh_clean_2.ply`` plus the meta ``.txt``."""
    rng = np.random.default_rng(3)
    floor = np.c_[rng.uniform(0, 4, 3000), rng.uniform(0, 3, 3000), np.zeros(3000)]
    box1 = np.c_[rng.uniform(1, 1.6, 1500), rng.uniform(1, 1.6, 1500), rng.uniform(0, 0.8, 1500)]
    box2 = np.c_[rng.uniform(2.5, 3.0, 1500), rng.uniform(0.5, 1.5, 1500), rng.uniform(0, 1.2, 1500)]
    xyz = np.vstack([floor, box1, box2])
    rgb = np.vstack([np.full((3000, 3), 150), np.tile([200, 40, 40], (1500, 1)), np.tile([40, 40, 200], (1500, 1))])
    write_ply(root / scene / f"{scene}_vh_clean_2.ply", xyz, rgb)
    (root / scene / f"{scene}.txt").write_text("axisAlignment = 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\nsceneType = Test\n")
    return root


def _write_pt(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(f"{path.stem}/data.pkl", pickle.dumps(obj, protocol=2))
        zf.writestr(f"{path.stem}/version", "3\n")
    path.write_bytes(buf.getvalue())


@pytest.fixture
def dl(ws) -> dict[str, Path]:
    root = ws / "downloads"
    out = {"scans": _scannet(root / "scans")}
    out["scanqa"] = root / "ScanQA"
    out["scanqa"].mkdir(parents=True)
    (out["scanqa"] / "ScanQA_v1.0_val.json").write_text(json.dumps([
        {"answers": ["red"], "object_ids": [1], "object_names": ["box"], "question": "What color is the small box?",
         "question_id": "val-scene0001-0", "scene_id": SCENE},
        {"answers": ["2"], "object_ids": [], "object_names": [], "question": "How many boxes are there?",
         "question_id": "val-scene0001-1", "scene_id": SCENE}]))
    out["sqa3d"] = root / "SQA3D"
    out["sqa3d"].mkdir(parents=True)
    (out["sqa3d"] / "v1_balanced_questions_test_scannetv2.json").write_text(json.dumps({"info": {}, "questions": [
        {"scene_id": SCENE, "situation": "I stand between the boxes.", "alternative_situation": [],
         "question": "What is on my left?", "question_id": 7}]}))
    (out["sqa3d"] / "v1_balanced_sqa_annotations_test_scannetv2.json").write_text(json.dumps({
        "info": {}, "annotations": [{"scene_id": SCENE, "question_id": 7, "answer_type": "other",
                                     "answers": [{"answer": "box"}], "position": {"x": 0.1, "y": 0.0, "z": 0.0},
                                     "rotation": {"_x": 0, "_y": 0, "_z": 0.0, "_w": 1.0}}]}))
    out["scan2cap"] = root / "densecap"
    out["scan2cap"].mkdir(parents=True)
    (out["scan2cap"] / "scan2cap_mask3d_val.json").write_text(json.dumps([
        {"scene_id": SCENE, "obj_id": 3, "pred_id": 1, "prompt": "x", "ref_captions": ["a red box"], "iou": 0.9}]))
    _write_pt(out["scan2cap"] / "mask3d_inst_seg" / f"{SCENE}.pt",
              [{"label": "floor", "segments": list(range(0, 3000))},
               {"label": "box", "segments": list(range(3000, 4500))}])
    return out


# ---------------------------------------------------------------------------------------------- files and datasets
def test_file_start(ws):
    src = boxes_ply(ws / "clouds" / "boxes.ply")
    out, _ = api.start(file=str(src))
    assert out["scene"]["id"] == "file:boxes.ply" and out["scene"]["n_points"] == 7500


def test_bad_starts_leave_nothing(ws):
    start_synth()
    n = len(list(runs(ws).iterdir()))
    bad = ws / "bad.ply"
    write_ply(bad, np.zeros((5, 3)))
    bad.write_bytes(bad.read_bytes().replace(b"property float z", b"property float w"))
    cases = [(dict(file=str(bad)), InputError), (dict(file=str(ws / "none.ply")), EnvironmentProblem),
             (dict(file=str(ws / "cloud.xyz")), InputError), (dict(), InputError),
             (dict(file=str(bad), dataset="synthetic", scene="boxes3"), InputError),
             (dict(dataset="kitti", scene="x", root=str(ws)), InputError),
             (dict(dataset="scannet", scene=SCENE), InputError),
             (dict(dataset="scannet", scene=SCENE, root=str(ws / "nowhere")), EnvironmentProblem),
             (dict(dataset="scannet", scene=SCENE, root=str(ws)), EnvironmentProblem),
             (dict(dataset="scannet", scene="bad id", root=str(ws)), InputError),
             (dict(dataset="synthetic", scene="castle"), InputError),
             (dict(dataset="synthetic", scene="boxes3", bench="scanqa"), InputError),
             (dict(dataset="synthetic", scene="boxes3", bench="scanqa", questions=str(ws), idx=0), InputError)]
    for kw, exc in cases:
        with pytest.raises(exc):
            api.start(**kw)
    assert len(list(runs(ws).iterdir())) == n


def test_scannet_start_copies_the_files_it_reads(ws, dl):
    out, _ = api.start(dataset="scannet", root=str(dl["scans"]), scene=SCENE)
    sdir = Path(out["full"]).parents[1]
    meta = json.loads((sdir / "session.json").read_text())
    assert sorted(f["path"] for f in meta["source"]["files"]) == [f"{SCENE}/{SCENE}.txt",
                                                                  f"{SCENE}/{SCENE}_vh_clean_2.ply"]
    for f in meta["source"]["files"]:
        assert (sdir / "scan" / f["path"]).read_bytes() == Path(f["original"]).read_bytes()
    assert out["scene"]["id"] == f"scannet:{SCENE}" and out["scene"]["n_points"] == 6000


# ---------------------------------------------------------------------------------------------- benchmark questions
def test_benchmark_question_task(ws, dl):
    out, _ = api.start(dataset="scannet", root=str(dl["scans"]), scene=SCENE, bench="scanqa",
                       questions=str(dl["scanqa"]), idx=1)
    assert "How many boxes are there?" in out["task"] and "red" not in out["task"]
    assert out["question"] == {"bench": "scanqa", "idx": 1, "item_id": "val-scene0001-1"}
    meta = json.loads((Path(out["full"]).parents[1] / "session.json").read_text())
    assert meta["question"]["folder"] == str(dl["scanqa"].resolve()) and "answers" not in json.dumps(meta)
    with pytest.raises(InputError, match="out of range"):
        api.start(dataset="scannet", root=str(dl["scans"]), scene=SCENE, bench="scanqa",
                  questions=str(dl["scanqa"]), idx=5)
    with pytest.raises(EnvironmentProblem):
        api.start(dataset="scannet", root=str(dl["scans"]), scene=SCENE, bench="scanqa",
                  questions=str(ws / "no_download"), idx=0)


def test_benchmark_observer_enables_view_ego(ws, dl):
    out, _ = api.start(dataset="scannet", root=str(dl["scans"]), scene=SCENE, bench="sqa3d",
                       questions=str(dl["sqa3d"]), idx=0)
    sid = out["session"]
    assert "I stand between the boxes." in out["task"] and out["task"].count("I stand between the boxes.") == 1
    obs = out["result"]["observer"]
    assert set(obs["position"]) and "yaw_deg" in obs
    o, code = act(sid, {"tool": "view.ego", "args": {}})
    assert code == 0 and o["images"][0]["render_id"] == "r:5"
    assert api.show(sid)["observer"]["yaw_deg"] == obs["yaw_deg"]


def test_without_observer_view_ego_fails(ws):
    _o, sid, _ = start_synth()
    o, code = act(sid, {"tool": "view.ego", "args": {}})
    assert code in (1, 2) and o["status"] == "error"


def test_benchmark_given_object_is_a_handle(ws, dl):
    out, _ = api.start(dataset="scannet", root=str(dl["scans"]), scene=SCENE, bench="scan2cap",
                       questions=str(dl["scan2cap"]), idx=0)
    given = out["result"]["given"]
    assert given["handle"] == "obj:1" and given["n_points"] == 1500
    o, code = act(out["session"], {"tool": "measure.box", "args": {"handle": "obj:1"}})
    assert code == 0 and o["result"]["n_active"] == 1500
    sel = api.show(out["session"])["selections"][0]
    assert sel["handle"] == "obj:1" and sel["n_points"] == 1500


# ---------------------------------------------------------------------------------------------- listings and check
def test_questions_and_scenes(ws, dl):
    rows = api.questions("scanqa", str(dl["scanqa"]), SCENE)
    assert [r["idx"] for r in rows] == [0, 1] and rows[0]["item_id"] == "val-scene0001-0"
    assert api.questions("scanqa", str(dl["scanqa"]), "scene0002_00") == []
    with pytest.raises(InputError):
        api.questions("nope", str(dl["scanqa"]), SCENE)
    with pytest.raises(EnvironmentProblem):
        api.questions("scanqa", str(ws / "missing"), SCENE)
    assert api.scenes("synthetic", None) == ["boxes3", "overlap", "sparse_lidar", "table_chairs"]
    assert api.scenes("scannet", str(dl["scans"])) == [SCENE]
    with pytest.raises(InputError):
        api.scenes("scannet", None)
    with pytest.raises(EnvironmentProblem):
        api.scenes("scannet", str(ws / "missing"))


def test_check_report(ws):
    report, ok = api.check(probe_o3d=False)
    assert ok is True and report["ok"] is True
    assert report["renderer"]["agent_renders"].startswith("ok")
    assert report["runs_folder"]["status"].startswith("not created yet") and not runs(ws).exists()
    assert {"available", "reason"} <= set(report["mask3d"])
    assert all(not v.startswith("missing") for v in report["packages"].values())
    runs(ws).mkdir()
    report, ok = api.check(probe_o3d=False)
    assert ok is False and "not made by pcs" in report["runs_folder"]["status"]


# ---------------------------------------------------------------------------------------------- gif
def test_gif_parts_and_output_folder(ws):
    _o, sid, sdir = start_synth()
    for yaw in (20, 40, 60, 80, 100):
        act(sid, {"tool": "view.orbit", "args": {"d_yaw_deg": yaw}, "memo": f"turn {yaw}"})
    res = api.gif(sid, backend="cpu")
    assert [Path(p).name for p in res["gif"]] == ["part_01.gif"] and Path(res["gif"][0]).parent == sdir / "gif"
    assert "rerendered" not in res or not res["rerendered"]
    res = api.gif(sid, 2, str(ws / "people"), backend="cpu")
    assert [Path(p).name for p in res["gif"]] == ["part_01.gif", "part_02.gif", "part_03.gif"]
    with Image.open(res["gif"][0]) as im:
        assert im.size == (1280, 800) and im.n_frames > 1
    with pytest.raises(InputError):
        api.gif(sid, 0)
    act(sid, {"tool": "storage.delete", "args": {"renders": "all"}})
    api.end(sid)
    res = api.gif(sid, backend="cpu")                        # closed, renders deleted: re-rendered
    assert res["rerendered"] is True and Path(res["gif"][0]).is_file()


def test_gif_shows_the_situation_of_a_situated_question(ws, dl):
    """The situation says who "me" is; the event log holds only the bare question, the session record both."""
    from point_cloud_skill.gif.make_gif import collect_steps

    _o, rec = api.start(dataset="scannet", root=str(dl["scans"]), scene=SCENE, bench="sqa3d",
                        questions=str(dl["sqa3d"]), idx=0)
    sdir = Path(".pcs_runs") / rec["session"]
    q = json.loads((sdir / "session.json").read_text(encoding="utf-8"))["question"]
    assert q["situation"] and q["question"]
    got = collect_steps(sdir)
    assert got.situation == q["situation"] and got.task == q["question"]
    assert got.board().situation == q["situation"]
