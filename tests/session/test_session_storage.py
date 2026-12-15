"""Storage: ``storage.delete`` removes only recorded files whose bytes still match, keeps handles usable, refuses to
delete the scan copy when the original is missing or different (unless ``force``); ``storage.regenerate`` restores
renders and reports ``identical``; ``answer.final`` with ``cleanup``; loading from the original after the copy is gone,
with a sha256 check; GIFs from a cleaned-up session."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pcs_session_helpers import act, boxes_ply, obs_file, start_synth, state
from point_cloud_skill.session import api
from point_cloud_skill.session.errors import EnvironmentProblem

PROPOSE = {"tool": "candidate.propose", "args": {"scale": "coarse"}}
ANSWER = {"tool": "answer.final", "args": {"answer": "boxes", "grounding": [], "confidence": 0.5,
                                           "limitations": "not grounded in this test", "cleanup": True}}


def _start_file(ws: Path):
    src = boxes_ply(ws / "data" / "boxes.ply")
    out, _rec = api.start(file=str(src))
    return src, out["session"], Path(out["full"]).parents[1]


def _pngs(sdir: Path) -> list[str]:
    return sorted(p.name for p in (sdir / "renders").glob("*.png"))


def test_delete_renders_keeps_handles(ws):
    _o, sid, sdir = start_synth()
    act(sid, PROPOSE)
    out, code = act(sid, {"tool": "storage.delete", "args": {"renders": ["r:5", "r:1"]}})
    assert code == 0 and out["result"]["deleted"] == ["r:5", "r:1"] and out["result"]["files_deleted"] == 3
    assert out["result"]["freed_bytes"] > 0 and "state_changed" not in out
    assert "r0005_marked.png" not in _pngs(sdir) and "r0001_clean.png" not in _pngs(sdir)
    assert state(sdir)["files"]["renders/r0005_marked.png"]["status"] == "deleted"
    out, code = act(sid, {"tool": "candidate.inspect", "args": {"render_id": "r:5", "marks": [1]}})
    assert code == 0                                       # the handle still works
    shown = {r["render_id"]: r for r in api.show(sid)["renders"]}
    assert shown["r:5"]["file"] == "deleted" and "paths" not in shown["r:5"] and shown["r:2"]["file"] == "present"
    out, _ = act(sid, {"tool": "storage.delete", "args": {"renders": ["r:5"]}})
    assert out["result"]["already_deleted"] == ["r:5"] and out["result"]["files_deleted"] == 0
    out, code = act(sid, {"tool": "storage.delete", "args": {"renders": ["r:99"]}})
    assert code == 2 and out["error"]["code"] == "UNKNOWN_HANDLE"


def test_changed_files_are_never_deleted(ws):
    _o, sid, sdir = start_synth()
    p = sdir / "renders" / "r0002_clean.png"
    p.write_bytes(b"someone else's bytes")
    out, code = act(sid, {"tool": "storage.delete", "args": {"renders": ["r:2"]}})
    assert code == 0 and p.read_bytes() == b"someone else's bytes"
    assert out["result"]["not_deleted"][0]["file"] == "renders/r0002_clean.png"
    (sdir / "renders" / "r0003_clean.png").unlink()        # gone by other means: reported, not an error
    out, _ = act(sid, {"tool": "storage.delete", "args": {"renders": ["r:3"]}})
    assert out["result"]["already_missing"] == ["renders/r0003_clean.png"]


def test_delete_all_takes_the_overview_and_regenerate_restores(ws):
    _o, sid, sdir = start_synth()
    act(sid, PROPOSE)
    before = {p.name: p.read_bytes() for p in (sdir / "renders").glob("*.png")}
    overview = sdir / "artifacts" / "first_view_o0.png"
    ov_bytes = overview.read_bytes()
    out, _ = act(sid, {"tool": "storage.delete", "args": {"renders": "all"}})
    assert out["result"]["deleted"] == ["r:1", "r:2", "r:3", "r:4", "r:5"] and "overview" in out["result"]
    assert _pngs(sdir) == [] and not overview.exists()
    assert api.show(sid)["overview"]["file"] == "deleted"
    out, code = act(sid, {"tool": "storage.regenerate", "args": {"renders": ["r:5", "r:1"]}})
    assert code == 0
    got = {(r["render_id"], r["variant"]): r for r in out["result"]["renders"]}
    assert set(got) == {("r:5", "clean"), ("r:5", "marked"), ("r:1", "clean")}
    assert all(r["identical"] is True and Path(r["path"]).is_absolute() and Path(r["path"]).is_file()
               for r in got.values())
    assert out["result"]["overview"]["identical"] is True and overview.read_bytes() == ov_bytes
    assert {n: (sdir / "renders" / n).read_bytes() for n in _pngs(sdir)} == {
        n: before[n] for n in ("r0001_clean.png", "r0005_clean.png", "r0005_marked.png")}
    assert obs_file(sdir, 3)["result"]["renders"][0]["path"].startswith("renders/")   # relative in the file
    shown = {r["render_id"]: r["file"] for r in api.show(sid)["renders"]}
    assert shown == {"r:1": "present", "r:2": "deleted", "r:3": "deleted", "r:4": "deleted", "r:5": "present"}
    out, _ = act(sid, {"tool": "storage.delete", "args": {"renders": ["r:5"]}})    # regenerated files are pcs's
    assert out["result"]["deleted"] == ["r:5"]


def test_render_deleted_in_the_same_batch_is_never_written(ws):
    _o, sid, sdir = start_synth()
    out, code = act(sid, {"tool": "view.orbit", "args": {"d_yaw_deg": 30}},
                    {"tool": "storage.delete", "args": {"renders": ["r:5"]}})
    assert code == 0 and out["batch"][1]["result"]["deleted"] == ["r:5"]
    assert not any(n.startswith("r0005") for n in _pngs(sdir))
    assert {r["render_id"]: r["file"] for r in api.show(sid)["renders"]}["r:5"] == "deleted"
    out, _ = act(sid, {"tool": "storage.regenerate", "args": {"renders": ["r:5"]}})
    assert out["result"]["renders"][0]["identical"] is True and (sdir / "renders" / "r0005_clean.png").is_file()


def test_synthetic_scene_has_no_scan_copy(ws):
    _o, sid, _sdir = start_synth()
    out, code = act(sid, {"tool": "storage.delete", "args": {"scene_copy": True}})
    assert code == 0 and out["result"]["scene_copy"].startswith("none")


def test_file_session_copy_is_byte_identical(ws):
    src, sid, sdir = _start_file(ws)
    meta = json.loads((sdir / "session.json").read_text())
    copy = sdir / "scan" / "boxes.ply"
    assert copy.read_bytes() == src.read_bytes()
    [f] = meta["source"]["files"]
    assert f["original"] == str(src.resolve()) and f["path"] == "boxes.ply" and len(f["sha256"]) == 64
    assert meta["scene"]["label"] == "file:boxes.ply"
    assert api.show(sid)["scan_copy"] == "present"


def test_delete_scan_copy_then_load_the_original(ws):
    src, sid, sdir = _start_file(ws)
    out, code = act(sid, {"tool": "storage.delete", "args": {"scene_copy": True}})
    assert code == 0 and out["result"]["scene_copy"] == "deleted" and not (sdir / "scan" / "boxes.ply").exists()
    out, code = act(sid, PROPOSE)                           # loads the original after its sha256 check
    assert code == 0 and api.show(sid)["scan_copy"] == "deleted"
    src.write_bytes(src.read_bytes() + b"\n")               # the original changes
    with pytest.raises(EnvironmentProblem, match="changed") as e:
        act(sid, PROPOSE)
    assert e.value.exit_code == 4
    with pytest.raises(EnvironmentProblem):
        api.gif(sid, backend="cpu")
    src.unlink()
    with pytest.raises(EnvironmentProblem, match="missing"):
        api.show(sid)


def test_scan_copy_refused_when_original_differs(ws):
    src, sid, sdir = _start_file(ws)
    src.write_bytes(src.read_bytes()[:-12])                 # the original changes after the copy was made
    out, code = act(sid, {"tool": "storage.delete", "args": {"renders": ["r:1"], "scene_copy": True}})
    assert code == 2 and out["error"]["code"] == "PRECONDITION_FAILED"
    msg = out["error"]["message"]
    assert str(src.resolve()) in msg and str(sdir / "scan" / "boxes.ply") in msg and "force" in msg
    assert (sdir / "scan" / "boxes.ply").is_file() and (sdir / "renders" / "r0001_clean.png").is_file()  # unchanged
    # the refusal replays as a refusal: a batch it stops stays stopped, render numbering stays aligned
    out, code = act(sid, {"tool": "storage.delete", "args": {"scene_copy": True}},
                    {"tool": "view.orbit", "args": {"d_yaw_deg": 20}})
    assert code == 2 and out["batch"][1]["status"] == "not_run"
    out, code = act(sid, {"tool": "view.orbit", "args": {"d_yaw_deg": 20}})
    assert code == 0 and out["obs"] == "o:3" and out["images"][0]["render_id"] == "r:5"
    out, code = act(sid, {"tool": "storage.delete", "args": {"scene_copy": True, "force": True}})
    assert code == 0 and out["result"]["scene_copy"] == "deleted"
    with pytest.raises(EnvironmentProblem):                 # the only matching version is gone now
        act(sid, PROPOSE)


def test_scan_copy_refused_when_original_missing(ws):
    src, sid, sdir = _start_file(ws)
    src.unlink()
    out, code = act(sid, {"tool": "storage.delete", "args": {"scene_copy": True}})
    assert code == 2 and "missing" in out["error"]["message"]
    out, code = act(sid, PROPOSE)                           # the copy still serves the session
    assert code == 0


def test_answer_cleanup_and_gif_afterwards(ws):
    src, sid, sdir = _start_file(ws)
    act(sid, PROPOSE)
    out, code = act(sid, ANSWER)
    assert code == 0 and out["run_status"] == "FINISHED" and out["result"]["cleanup"] is True
    rep = out["result"]["cleanup_result"]
    assert rep["scene_copy"] == "deleted" and rep["files_deleted"] == 8 and rep["freed_bytes"] > 0
    assert _pngs(sdir) == [] and not (sdir / "scan" / "boxes.ply").exists()
    assert not (sdir / "artifacts" / "first_view_o0.png").exists()
    for kept in ("events.jsonl", "calls.jsonl", "run.json", "obs/o_0002.json", "artifacts/answer.json"):
        assert (sdir / kept).is_file(), kept
    res = api.gif(sid, backend="cpu")                       # re-renders, scene from the original after a check
    assert res["rerendered"] is True and all(Path(p).is_file() for p in res["gif"])
    assert _pngs(sdir) == []                                # the GIF does not bring the renders back


def test_cleanup_keeps_a_scan_copy_that_may_be_the_last(ws):
    src, sid, sdir = _start_file(ws)
    src.write_bytes(b"changed")
    out, code = act(sid, ANSWER)
    assert code == 0 and out["result"]["cleanup_result"]["scene_copy"].startswith("kept: ")
    assert (sdir / "scan" / "boxes.ply").is_file() and _pngs(sdir) == []
