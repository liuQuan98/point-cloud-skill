"""The runs folder and its marker, PCS_RUNS_DIR, session ids, start / act / end / show / sessions, output format B,
exit codes, closed and unknown sessions, crashes."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from pcs_session_helpers import act, lines, obs_file, runs, start_synth, state
from point_cloud_skill.session import api
from point_cloud_skill.session import runs as runs_mod
from point_cloud_skill.session.errors import EnvironmentProblem, InputError, SessionError

PROPOSE = {"tool": "candidate.propose", "args": {"scale": "coarse"}, "memo": "boxes first"}


def _tree(d: Path) -> dict[str, int]:
    return {p.relative_to(d).as_posix(): p.stat().st_size for p in sorted(d.rglob("*")) if p.is_file()}


# ---------------------------------------------------------------------------------------------- runs folder
def test_first_start_creates_runs_folder_with_marker(ws):
    out, sid, sdir = start_synth()
    assert (runs(ws) / ".gitignore").read_text() == "*\n"
    assert re.fullmatch(r"s-\d{8}-\d{4}-[0-9a-f]{4}", sid) and sdir == runs(ws) / sid
    for f in ("session.json", "state.json", "events.jsonl", "run.json", "obs/o_0000.json", "scan"):
        assert (sdir / f).exists() or f == "scan", f
    assert state(sdir)["status"] == "open"


def test_foreign_runs_folder_is_refused_before_writing(ws):
    foreign = runs(ws)
    foreign.mkdir()
    (foreign / "notes.txt").write_text("mine")
    before = _tree(foreign)
    with pytest.raises(EnvironmentProblem, match="not made by pcs") as e:
        start_synth()
    assert e.value.exit_code == 4 and _tree(foreign) == before
    (foreign / ".gitignore").write_text("build/\n")     # a .gitignore without '*' is not the marker
    with pytest.raises(EnvironmentProblem):
        start_synth()
    with pytest.raises(EnvironmentProblem):
        api.sessions()
    with pytest.raises(EnvironmentProblem):
        api.show("s-20261123-1708-a1b2")
    (foreign / "runs_file").write_text("x")
    assert sorted(p.name for p in foreign.iterdir()) == [".gitignore", "notes.txt", "runs_file"]


def test_runs_folder_named_by_a_file_is_refused(ws):
    runs(ws).write_text("not a folder")
    with pytest.raises(EnvironmentProblem):
        start_synth()


def test_pcs_runs_dir_override(ws, monkeypatch):
    monkeypatch.setenv("PCS_RUNS_DIR", "elsewhere/runs")
    _out, _sid, sdir = start_synth()
    assert sdir.parent == ws / "elsewhere" / "runs" and (sdir.parent / ".gitignore").is_file()
    assert not runs(ws).exists()
    assert [r["session"] for r in api.sessions()] == [sdir.name]
    monkeypatch.setenv("PCS_RUNS_DIR", str(ws / "abs_runs"))
    _out, _sid, sdir2 = start_synth()
    assert sdir2.parent == ws / "abs_runs"


def test_unknown_and_malformed_sessions(ws):
    start_synth()
    for sid in ("s-20990101-0000-abcd", "nope", "../x", "s-20261123-1708-A1B2"):
        with pytest.raises(SessionError) as e:
            api.act(sid, lines(PROPOSE))
        assert e.value.exit_code == 3
        with pytest.raises(SessionError):
            api.show(sid)
        with pytest.raises(SessionError):
            api.end(sid)
        with pytest.raises(SessionError):
            api.gif(sid)


def test_idle_text():
    assert [runs_mod.idle_text(s) for s in (5, 600, 7980, 3 * 86400 + 4 * 3600)] == ["5 s", "10 min", "2 h 13 min",
                                                                                     "3 d 4 h"]


# ---------------------------------------------------------------------------------------------- o:0 and format B
def test_o0_shape(ws):
    out, sid, sdir = start_synth()
    assert out["obs"] == "o:0" and out["session"] == sid and out["status"] == "ok" and out["scene_rev"] == 0
    assert out["scene"]["id"] == "synthetic:boxes3" and out["scene"]["n_points"] == 7500
    assert out["scene"]["units"] == "m" and out["scene"]["up"] == "+Z" and len(out["scene"]["extent_m"]) == 3
    [img] = out["images"]
    assert img["variant"] == "overview_2x2" and img["size"] == [1280, 956]
    assert Path(img["path"]).is_absolute() and Path(img["path"]).is_file()
    tiles = img["tiles"]
    assert sorted(t["render_id"] for t in tiles) == ["r:1", "r:2", "r:3", "r:4"]
    assert sorted(t["position"] for t in tiles) == ["bottom-left", "bottom-right", "top-left", "top-right"]
    assert all(set(t["camera"]) <= {"projection", "eye", "target", "up", "fov_v_deg", "ortho_height_m"}
               for t in tiles)
    assert "task" not in out and "notes" not in out and "view" not in out and "state_changed" not in out
    assert out["full"] == str(sdir / "obs" / "o_0000.json")
    rec = obs_file(sdir, 0)
    assert rec["images"][0]["path"] == "artifacts/first_view_o0.png"   # relative in the file
    assert "full" not in rec and "width" in rec["images"][0]["tiles"][0]["camera"]   # the file keeps everything


def test_single_action_output(ws):
    _o, sid, sdir = start_synth()
    out, code = act(sid, PROPOSE)
    assert code == 0 and out["obs"] == "o:1" and out["tool"] == "candidate.propose" and out["status"] == "ok"
    assert out["created"] == ["ps:1"] and out["view"] == {"active": "ps:1"}
    assert "state_changed" not in out and "warnings" not in out and "error" not in out and "run_status" not in out
    [img] = out["images"]
    assert img["render_id"] == "r:5" and img["variant"] == "marked" and img["size"] == [640, 478]
    assert Path(img["path"]) == sdir / "renders" / "r0005_marked.png" and Path(img["path"]).is_file()
    assert all(re.fullmatch(r"ps:1/c:\d+", h) for h in img["marks"].values())
    assert set(img["camera"]) == {"projection", "eye", "target", "up", "fov_v_deg"}
    rec = obs_file(sdir, 1)
    assert rec["images"][0]["path"] == "renders/r0005_marked.png"
    # rounding: stdout 3 decimals (metres), 1 (degrees); the file keeps full precision
    eye_file, eye_out = rec["images"][0]["camera"]["eye"], img["camera"]["eye"]
    assert eye_out == [round(v, 3) for v in eye_file] and any(v != round(v, 3) for v in eye_file)
    # the next call: same candidate set active, so no view entry
    out2, _ = act(sid, {"tool": "view.orbit", "args": {"d_yaw_deg": 30}})
    assert "view" not in out2 and "camera" not in out2["result"]   # the image carries the camera


def test_batch_output(ws):
    _o, sid, sdir = start_synth()
    act(sid, PROPOSE)
    out, code = act(sid, {"tool": "candidate.inspect", "args": {"render_id": "r:5", "marks": [1]}},
                    {"tool": "select.from_candidates", "args": {"render_id": "r:5", "marks": [1]}},
                    {"tool": "measure.box", "args": {"handle": "prev:1"}},
                    {"tool": "measure.box", "args": {"handle": "prev:1"}})
    assert code == 0 and out["status"] == "ok" and "tool" not in out and "images" not in out
    b = out["batch"]
    assert [e["index"] for e in b] == [1, 2, 3, 4] and [e["status"] for e in b] == ["ok", "ok", "ok", "not_run"]
    assert b[0]["images"][0]["render_id"] == "r:6" and b[0]["images"][0]["variant"] == "highlight"
    assert "images" not in b[1] and b[1]["created"] == ["prev:1"] and "duplicate" in b[3]["reason"]
    assert all("action_id" not in e for e in b)
    out, code = act(sid, {"tool": "measure.box", "args": {"handle": "prev:1"}},
                    {"tool": "measure.box", "args": {"handle": "sel:9"}},
                    {"tool": "view.preset", "args": {"preset": "top"}})
    assert code == 2 and out["status"] == "error" and out["error"]["code"] == "UNKNOWN_HANDLE"
    assert [e["status"] for e in out["batch"]] == ["ok", "error", "not_run"]
    assert out["batch"][1]["error"]["code"] == "UNKNOWN_HANDLE" and "stopped" in out["batch"][2]["reason"]


def test_exit_codes_and_what_is_logged(ws):
    _o, sid, sdir = start_synth()
    out, code = act(sid, {"tool": "view.preset", "args": {"preset": "sideways"}})
    assert code == 1 and out["error"]["code"] == "INVALID_ARGS" and out["obs"] == "o:1"   # logged: reached the engine
    assert "suggested_tools" not in out["error"] and "retryable" not in out["error"]
    out, code = act(sid, {"tool": "view.zoom", "args": {}})
    assert code == 1 and out["error"]["code"] == "UNKNOWN_TOOL"
    out, code = act(sid, {"tool": "view.preset", "args": {"preset": "top"}, "action_id": "a:1"})
    assert code == 1 and out["error"]["code"] == "INVALID_ENVELOPE"
    out, code = act(sid, {"tool": "measure.box", "args": {"handle": "sel:7"}})
    assert code == 2 and out["error"]["code"] == "UNKNOWN_HANDLE"
    out, code = act(sid, {"tool": "view.preset", "args": {"preset": "top"}})
    assert code == 0 and out["obs"] == "o:5"
    n_calls = len((sdir / "calls.jsonl").read_text().splitlines())
    for bad in ("not json\n", "[{\"tool\": \"view.preset\", \"args\": {}}]\n", "", "  \n", "{\"tool\": 1}\n{"):
        with pytest.raises(InputError) as e:
            api.act(sid, bad)
        assert e.value.exit_code == 1
    assert len((sdir / "calls.jsonl").read_text().splitlines()) == n_calls     # bad input leaves no trace
    assert not (sdir / "obs" / "o_0006.json").exists()
    out, code = api.act(sid, '{"tool": "view.orbit",\n "args": {"d_yaw_deg": 10}}')   # spread over lines: accepted
    assert code == 0 and out["obs"] == "o:6"


def test_memo_and_protocol_field(ws):
    _o, sid, sdir = start_synth()
    out, code = act(sid, {"tool": "view.preset", "args": {"preset": "top"}, "protocol": "pch/1", "memo": "plan"})
    assert code == 0
    shown = api.show(sid)
    assert shown["memos"] == [{"obs": "o:1", "text": "plan"}]


def test_answer_final_closes_the_session(ws):
    _o, sid, sdir = start_synth()
    act(sid, PROPOSE)
    act(sid, {"tool": "select.from_candidates", "args": {"render_id": "r:5", "marks": [1]}})
    act(sid, {"tool": "select.save", "args": {"source": "prev:1", "name": "box"}})
    out, code = act(sid, {"tool": "answer.final", "args": {
        "answer": "a box", "grounding": [{"handle": "sel:1", "role": "target"}], "confidence": 0.6,
        "limitations": ""}})
    assert code == 0 and out["run_status"] == "FINISHED" and out["result"]["grounding"] == [
        {"handle": "sel:1", "role": "target"}]                       # no saved_as: grounded as is
    assert "answer_path" not in out["result"] and obs_file(sdir, 4)["result"]["answer_path"]
    assert state(sdir)["status"] == "finished"
    with pytest.raises(SessionError, match="closed") as e:
        act(sid, PROPOSE)
    assert e.value.exit_code == 3
    with pytest.raises(SessionError):
        api.end(sid)
    assert api.show(sid)["status"] == "finished"   # show works on closed sessions


def test_answer_saved_as_only_when_different(ws):
    _o, sid, _sdir = start_synth()
    act(sid, PROPOSE)
    act(sid, {"tool": "select.from_candidates", "args": {"render_id": "r:5", "marks": [1]}})
    out, _ = act(sid, {"tool": "answer.final", "args": {
        "answer": "a box", "grounding": [{"handle": "prev:1", "role": "target"}], "confidence": 0.6,
        "limitations": ""}})
    assert out["result"]["grounding"] == [{"handle": "prev:1", "role": "target", "saved_as": "sel:1"}]
    assert out["created"] == ["sel:1"] and out["state_changed"] is True


def test_end_deletes_nothing(ws):
    _o, sid, sdir = start_synth()
    act(sid, PROPOSE)
    before = {k: v for k, v in _tree(sdir).items() if k not in ("state.json", "calls.jsonl", "events.jsonl")}
    out = api.end(sid)
    assert out["status"] == "ended" and out["last_obs"] == "o:1"
    after = _tree(sdir)
    assert all(k in after and after[k] == v for k, v in before.items())
    assert state(sdir)["status"] == "ended"
    ev = [json.loads(x) for x in (sdir / "events.jsonl").read_text().splitlines()]
    assert ev[-1]["type"] == "run_finished" and ev[-1]["payload"]["reason"] == "ended with pcs end"
    assert [e["seq"] for e in ev] == list(range(len(ev)))
    with pytest.raises(SessionError, match="ended"):
        act(sid, PROPOSE)
    assert api.show(sid)["status"] == "ended"


def test_show_lists_live_handles(ws):
    _o, sid, sdir = start_synth()
    act(sid, PROPOSE)
    act(sid, {"tool": "select.from_candidates", "args": {"render_id": "r:5", "marks": [1]}, "memo": "box 1?"})
    act(sid, {"tool": "select.save", "args": {"source": "ps:1/c:1", "name": "first", "label": "box"}})
    s = api.show(sid)
    assert s["session"] == sid and s["status"] == "open" and s["last_obs"] == "o:3" and s["scene_rev"] == 0
    assert s["selections"][0]["handle"] == "obj:1" and s["selections"][0]["label"] == "box"
    assert s["temporary"] == [{"handle": "prev:1", "n_points": s["temporary"][0]["n_points"], "usable_for_calls": 2}]
    assert s["candidate_sets"][0]["handle"] == "ps:1" and s["candidate_sets"][0]["scale"] == "coarse"
    assert [r["render_id"] for r in s["renders"]] == ["r:1", "r:2", "r:3", "r:4", "r:5"]
    assert all(r["file"] == "present" for r in s["renders"]) and s["overview"]["file"] == "present"
    assert s["memos"] == [{"obs": "o:1", "text": "boxes first"}, {"obs": "o:2", "text": "box 1?"}]
    assert s["view"]["active"] == "ps:1"
    act(sid, {"tool": "view.orbit", "args": {"d_yaw_deg": 20}})
    act(sid, {"tool": "view.orbit", "args": {"d_yaw_deg": 20}})
    assert "temporary" not in api.show(sid)    # expired: usable in the 3 calls after the one that made it


def test_sessions_and_unfinished_notes(ws):
    _o, sid1, _ = start_synth()
    out2, sid2, _ = start_synth("table_chairs")
    assert out2["notes"] == [f"unfinished session {sid1} (synthetic:boxes3, idle 0 s)"]
    api.end(sid1)
    out3, sid3, _ = start_synth()
    assert out3["notes"] == [f"unfinished session {sid2} (synthetic:table_chairs, idle 0 s)"]
    rows = {r["session"]: r for r in api.sessions()}
    assert [rows[s]["status"] for s in (sid1, sid2, sid3)] == ["ended", "open", "open"]
    assert rows[sid2]["scene"] == "synthetic:table_chairs" and rows[sid2]["size_bytes"] > 0
    assert rows[sid2]["idle"].endswith(" s") and rows[sid2]["last_obs"] == "o:0"


def test_sessions_without_runs_folder(ws):
    assert api.sessions() == []
    assert not runs(ws).exists()


# ---------------------------------------------------------------------------------------------- crashes
def test_engine_internal_error_is_exit_5_with_errors_log(ws, monkeypatch):
    from point_cloud_skill.tools import registry

    _o, sid, sdir = start_synth()

    def boom(args, ctx, env):
        raise RuntimeError("tool exploded")

    monkeypatch.setitem(registry.IMPLEMENTATIONS, "measure.box", boom)
    out, code = act(sid, {"tool": "measure.box", "args": {"handle": "r:1"}})
    assert code == 5 and out["error"]["code"] == "INTERNAL"
    assert "tool exploded" in (sdir / "errors.log").read_text()


def test_session_layer_crash_goes_to_errors_log(ws, monkeypatch):
    from point_cloud_skill.session import rebuild

    _o, sid, sdir = start_synth()

    def broken(self, *a, **k):
        raise KeyError("lost")

    monkeypatch.setattr(rebuild.Rebuild, "commit", broken)
    with pytest.raises(api.InternalError) as e:
        act(sid, PROPOSE)
    assert e.value.exit_code == 5 and e.value.log_path == sdir / "errors.log"
    assert "KeyError" in e.value.message and "Traceback" in (sdir / "errors.log").read_text()
    assert not any(p.name.startswith(".rebuild-") for p in sdir.iterdir())   # the temporary folder is gone


def test_failed_start_leaves_no_session(ws, monkeypatch):
    from point_cloud_skill.session import api as api_mod

    start_synth()
    n = len(list(runs(ws).iterdir()))
    monkeypatch.setattr(api_mod.Rebuild, "replay", lambda self, initial=False: (_ for _ in ()).throw(
        EnvironmentProblem("no renderer")))
    with pytest.raises(EnvironmentProblem):
        start_synth()
    assert len(list(runs(ws).iterdir())) == n


def test_lock_file_and_no_leftovers(ws):
    _o, sid, sdir = start_synth()
    act(sid, PROPOSE)
    api.show(sid)
    assert (sdir / ".lock").exists()
    assert not [p for p in sdir.iterdir() if p.name.startswith(".rebuild-")]
    assert not (ws / "outputs").exists() or not list((ws / "outputs").rglob("*_gt.npz"))
    assert os.listdir(runs(ws)) and set(os.listdir(runs(ws))) <= {".gitignore", "cache", sid}
