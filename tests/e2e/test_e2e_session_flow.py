"""End to end through the command line, as an agent calls it: ``python -m point_cloud_skill ...`` in a workspace
folder, actions piped on stdin, every stdout line parsed as JSON and checked against the documented output format.

Covers a whole session on a synthetic scene (start, batch, selection, show, storage delete / regenerate, answer with
cleanup, GIF parts afterwards), ending without an answer, the sessions listing with the unfinished-session note, the
``.pcs_runs`` marker rule, ``PCS_RUNS_DIR``, a real shell heredoc, and the exit codes 0-5.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pytest

from pcs_cli_run import actions, check_observation, png_width, run_pcs

ANSWER_ARGS = {"answer": "3 boxes", "confidence": 0.7, "limitations": "only one box is grounded in this test"}


def start(ws: Path, *extra: str, env: dict | None = None, scene: str = "boxes3"):
    """``(o:0, session id, session folder)`` of a new synthetic session started through the command line."""
    r = run_pcs(ws, "start", "--dataset", "synthetic", "--scene", scene, *extra, env=env)
    assert r.code == 0, r.describe()
    o0 = r.obj
    check_observation(o0)
    return o0, o0["session"], Path(o0["full"]).parents[1]


def act(ws: Path, sid: str, *acts: dict, code: int = 0, env: dict | None = None) -> dict:
    """The observation printed by one ``pcs act`` call; asserts the exit code and the output format."""
    r = run_pcs(ws, "act", sid, stdin=actions(*acts), env=env)
    assert r.code == code, r.describe()
    check_observation(r.obj)
    return r.obj


# ---------------------------------------------------------------------------------------------- whole session
def test_whole_session_with_storage_cleanup_and_gif(run_dir):
    ws = run_dir
    o0, sid, sdir = start(ws)
    assert o0["obs"] == "o:0" and o0["scene"]["id"] == "synthetic:boxes3" and o0["scene"]["n_points"] > 0
    assert sdir.parent == ws / ".pcs_runs" and (ws / ".pcs_runs" / ".gitignore").read_text() == "*\n"
    [overview] = o0["images"]
    assert overview["variant"] == "overview_2x2" and png_width(overview["path"]) == overview["size"][0]

    # a batch: plan view, then candidates marked on it
    o1 = act(ws, sid, {"tool": "view.preset", "args": {"preset": "top", "projection": "ortho"}, "memo": "plan view"},
             {"tool": "candidate.propose", "args": {"scale": "coarse"}, "memo": "looking for boxes"})
    assert o1["obs"] == "o:1" and [e["tool"] for e in o1["batch"]] == ["view.preset", "candidate.propose"]
    assert o1["batch"][1]["created"] == ["ps:1"] and o1["view"] == {"active": "ps:1"}
    marked = o1["batch"][1]["images"][0]
    assert marked["render_id"] == "r:6" and marked["variant"] == "marked" and "1" in marked["marks"]

    # hold, save and measure one candidate
    o2 = act(ws, sid, {"tool": "select.from_candidates", "args": {"render_id": "r:6", "marks": [1]}})
    assert o2["created"] == ["prev:1"] and "state_changed" not in o2
    o3 = act(ws, sid, {"tool": "select.save", "args": {"source": "prev:1", "name": "box", "label": "box"}},
             {"tool": "measure.box", "args": {"handle": "obj:1"}})
    assert o3["state_changed"] is True and o3["batch"][0]["created"] == ["obj:1"]
    size = o3["batch"][1]["result"]["size_m"]
    assert len(size) == 3 and all(s > 0 for s in size)

    # show: live handles, renders with file status, memos
    r = run_pcs(ws, "show", sid)
    assert r.code == 0, r.describe()
    shown = r.obj
    assert shown["session"] == sid and shown["status"] == "open" and shown["last_obs"] == "o:3"
    assert [s["handle"] for s in shown["selections"]] == ["obj:1"]
    assert [c["handle"] for c in shown["candidate_sets"]] == ["ps:1"]
    assert [m["text"] for m in shown["memos"]] == ["plan view", "looking for boxes"]
    assert [x["render_id"] for x in shown["renders"]] == [f"r:{i}" for i in range(1, 7)]
    assert all(x["file"] == "present" and all(Path(p).is_file() for p in x["paths"].values())
               for x in shown["renders"])

    # storage: delete two renders, regenerate one; handles keep working
    r6 = Path(marked["path"])
    o4 = act(ws, sid, {"tool": "storage.delete", "args": {"renders": ["r:5", "r:6"]}})
    assert o4["result"]["deleted"] == ["r:5", "r:6"] and not r6.exists() and "state_changed" not in o4
    files = {x["render_id"]: x["file"] for x in run_pcs(ws, "show", sid).obj["renders"]}
    assert files["r:5"] == files["r:6"] == "deleted" and files["r:1"] == "present"
    o5 = act(ws, sid, {"tool": "storage.regenerate", "args": {"renders": ["r:6"]}})
    regen = {e["variant"]: e for e in o5["result"]["renders"]}
    assert set(regen) == {"clean", "marked"} and all(e["identical"] is True for e in regen.values())
    assert Path(regen["marked"]["path"]) == r6 and r6.is_file()
    o6 = act(ws, sid, {"tool": "candidate.inspect", "args": {"render_id": "r:6", "marks": [1]}})
    assert o6["status"] == "ok"

    # the answer, grounded on the saved object, with cleanup
    o7 = act(ws, sid, {"tool": "answer.final", "args": {**ANSWER_ARGS, "cleanup": True,
                                                         "grounding": [{"handle": "obj:1", "role": "target"}]}})
    assert o7["run_status"] == "FINISHED"
    assert o7["result"]["grounding"] == [{"handle": "obj:1", "role": "target"}]     # no saved_as: same handle
    assert o7["result"]["cleanup"] is True and "cleanup_result" in o7["result"]
    assert list((sdir / "renders").glob("*.png")) == [] and not Path(overview["path"]).exists()
    assert sorted(p.name for p in (sdir / "obs").iterdir()) == [f"o_{i:04d}.json" for i in range(8)]

    # closed: act is refused (exit 3), show and sessions still work
    r = run_pcs(ws, "act", sid, stdin=actions({"tool": "view.orbit", "args": {"d_yaw_deg": 10}}))
    assert r.code == 3 and r.stdout == "" and len(r.stderr.strip().splitlines()) == 1 and "closed" in r.stderr
    shown = run_pcs(ws, "show", sid).obj
    assert shown["status"] == "finished" and {x["file"] for x in shown["renders"]} == {"deleted"}
    [row] = run_pcs(ws, "sessions").objs
    assert row["session"] == sid and row["status"] == "finished"

    # GIF parts from the cleaned-up session (renders come back through a rebuild)
    r = run_pcs(ws, "gif", sid, "--steps-per-file", "3", "--out", str(ws / "for_people"))
    assert r.code == 0, r.describe()
    gifs = r.obj["gif"]
    assert [Path(p).name for p in gifs] == [f"part_{k:02d}.gif" for k in range(1, math.ceil(7 / 3) + 1)]
    assert all(Path(p).parent == ws / "for_people" and png_width(p) == 1280 for p in gifs)
    assert r.obj.get("rerendered") is True
    assert list((sdir / "renders").glob("*.png")) == []          # re-rendering for the GIF restores nothing


def test_end_without_answer_deletes_nothing(run_dir):
    ws = run_dir
    _o0, sid, sdir = start(ws)
    act(ws, sid, {"tool": "view.orbit", "args": {"d_yaw_deg": 45}, "memo": "another side"})
    before = sorted(p.relative_to(sdir).as_posix() for p in sdir.rglob("*") if p.is_file() and p.name != ".lock")
    r = run_pcs(ws, "end", sid)
    assert r.code == 0, r.describe()
    assert r.obj["session"] == sid and r.obj["status"] == "ended" and r.obj["last_obs"] == "o:1"
    after = sorted(p.relative_to(sdir).as_posix() for p in sdir.rglob("*") if p.is_file() and p.name != ".lock")
    assert set(before) <= set(after)                                  # nothing deleted
    for args, stdin in ((("act", sid), actions({"tool": "view.orbit", "args": {}})), (("end", sid), "")):
        r = run_pcs(ws, *args, stdin=stdin)
        assert r.code == 3 and r.stdout == "" and "pcs start" in r.stderr
    r = run_pcs(ws, "gif", sid)
    assert r.code == 0 and Path(r.obj["gif"][0]).is_file() and not r.obj.get("rerendered")
    assert run_pcs(ws, "show", sid).obj["status"] == "ended"


# ---------------------------------------------------------------------------------------------- sessions, runs folder
def test_sessions_listing_and_unfinished_note(run_dir):
    ws = run_dir
    r = run_pcs(ws, "sessions")
    assert r.code == 0 and r.stdout == "" and not (ws / ".pcs_runs").exists()   # listing creates nothing
    _o, first, _ = start(ws)
    _o, second, _ = start(ws, scene="table_chairs")
    act(ws, second, {"tool": "answer.final", "args": {**ANSWER_ARGS, "grounding": []}})
    o0, third, _ = start(ws, scene="overlap")
    notes = o0.get("notes") or []
    assert len(notes) == 1 and first in notes[0] and "synthetic:boxes3" in notes[0] and "idle" in notes[0]
    rows = run_pcs(ws, "sessions").objs
    assert [x["session"] for x in rows] == sorted([first, second, third])
    by = {x["session"]: x for x in rows}
    assert (by[first]["status"], by[second]["status"], by[third]["status"]) == ("open", "finished", "open")
    for x in rows:
        assert {"scene", "idle", "size", "size_bytes", "last_obs"} <= set(x) and x["size_bytes"] > 0


@pytest.mark.parametrize("marker", [None, "node_modules/\n"], ids=["no_marker", "marker_without_star"])
def test_foreign_runs_folder_in_the_workspace(run_dir, marker):
    ws = run_dir
    theirs = ws / ".pcs_runs"
    theirs.mkdir()
    (theirs / "notes.txt").write_text("someone else's folder\n")
    if marker is not None:
        (theirs / ".gitignore").write_text(marker)
    snapshot = {p.name: p.read_bytes() for p in theirs.iterdir()}
    r = run_pcs(ws, "start", "--dataset", "synthetic", "--scene", "boxes3")
    assert r.code == 4 and r.stdout == "" and len(r.stderr.strip().splitlines()) == 1
    assert "rename" in r.stderr and "PCS_RUNS_DIR" in r.stderr
    for args in (("sessions",), ("show", "s-20261123-1708-a1b2")):
        r = run_pcs(ws, *args)
        assert r.code == 4 and r.stdout == ""
    assert {p.name: p.read_bytes() for p in theirs.iterdir()} == snapshot      # nothing written there
    r = run_pcs(ws, "check")
    assert r.code == 4 and r.obj["ok"] is False and "not made by pcs" in r.obj["runs_folder"]["status"]
    # the way out: another location
    _o, sid, sdir = start(ws, env={"PCS_RUNS_DIR": "elsewhere"})
    assert sdir.parent == ws / "elsewhere" and {p.name: p.read_bytes() for p in theirs.iterdir()} == snapshot


def test_pcs_runs_dir(run_dir):
    ws = run_dir
    absolute = ws / "shared" / "runs"
    _o, sid_abs, sdir = start(ws, env={"PCS_RUNS_DIR": str(absolute)})
    assert sdir.parent == absolute and (absolute / ".gitignore").read_text() == "*\n"
    _o, sid_rel, sdir = start(ws, env={"PCS_RUNS_DIR": "rel/runs"})
    assert sdir.parent == ws / "rel" / "runs"
    assert not (ws / ".pcs_runs").exists()
    env = {"PCS_RUNS_DIR": str(absolute)}
    assert [x["session"] for x in run_pcs(ws, "sessions", env=env).objs] == [sid_abs]
    act(ws, sid_abs, {"tool": "view.orbit", "args": {"d_yaw_deg": 30}}, env=env)
    r = run_pcs(ws, "act", sid_abs, stdin=actions({"tool": "view.orbit", "args": {}}))   # not in ./.pcs_runs
    assert r.code == 3 and "not found" in r.stderr
    other = ws / "elsewhere_cwd"
    other.mkdir()
    r = run_pcs(other, "show", sid_abs, env=env)                    # an absolute location works from any folder
    assert r.code == 0 and r.obj["last_obs"] == "o:1"


# ---------------------------------------------------------------------------------------------- stdin
def test_actions_from_a_shell_heredoc(run_dir):
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash not available")
    import subprocess
    import sys

    from pcs_cli_run import pcs_env

    ws = run_dir
    _o, sid, _ = start(ws)
    script = (f'"{sys.executable}" -m point_cloud_skill act {sid} <<\'EOF\'\n'
              '{"tool": "view.preset", "args": {"preset": "top", "projection": "ortho"}}\n'
              '{"tool": "candidate.propose", "args": {"scale": "coarse"}, "memo": "it\'s a heredoc"}\n'
              'EOF\n')
    p = subprocess.run([bash, "-c", script], capture_output=True, text=True, cwd=ws, env=pcs_env(), timeout=600)
    assert p.returncode == 0, p.stderr
    [line] = p.stdout.splitlines()
    o = json.loads(line)
    check_observation(o)
    assert [e["status"] for e in o["batch"]] == ["ok", "ok"]
    # an object spread over several lines and blank lines between objects are accepted too
    text = '\n{\n  "tool": "view.orbit",\n  "args": {"d_yaw_deg": 15}\n}\n\n{"tool": "view.orbit", "args": {}}\n'
    r = run_pcs(ws, "act", sid, stdin=text)
    assert r.code == 0 and len(r.obj["batch"]) == 2, r.describe()


# ---------------------------------------------------------------------------------------------- exit codes
def _err_line(r) -> str:
    assert r.stdout == "", r.describe()
    lines = r.stderr.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("pcs: "), r.describe()
    return lines[0]


def test_exit_codes(run_dir):
    ws = run_dir
    _o, sid, sdir = start(ws)
    # 0: ok, and empty ("nothing found") is not a failure
    o = act(ws, sid, {"tool": "select.pick", "args": {"render_id": "r:1", "pixel": [1, 1]}})
    assert o["status"] == "empty"
    n_obs = len(list((sdir / "obs").iterdir()))
    # 1: input that never reached the engine leaves no trace
    for text in ("{oops\n", '[{"tool": "view.orbit", "args": {}}]\n', "", "   \n"):
        r = run_pcs(ws, "act", sid, stdin=text)
        assert r.code == 1, r.describe()
        _err_line(r)
    assert len(list((sdir / "obs").iterdir())) == n_obs
    # 1: not a valid action (an observation that says why)
    for a, err in (({"tool": "view.preset", "args": {}}, "INVALID_ARGS"),
                   ({"tool": "view.preset", "args": {"preset": "top"}, "colour": "red"}, "INVALID_ENVELOPE"),
                   ({"tool": "view.preset", "args": {"preset": "top"}, "action_id": "a:1"}, "INVALID_ENVELOPE"),
                   ({"tool": "frobnicate.now", "args": {}}, "UNKNOWN_TOOL")):
        o = act(ws, sid, a, code=1)
        assert o["status"] == "error" and o["error"]["code"] == err, o
    o = act(ws, sid, {"tool": "view.orbit", "args": {"d_yaw_deg": 10}},
            {"tool": "answer.final", "args": {**ANSWER_ARGS, "grounding": []}}, code=1)
    assert o["error"]["code"] == "FINAL_IN_BATCH" and o["batch"][1]["status"] == "not_run"
    # 2: an action failed on the scene; the batch stops there, earlier actions stay done
    o = act(ws, sid, {"tool": "view.orbit", "args": {"d_yaw_deg": 10}},
            {"tool": "measure.box", "args": {"handle": "sel:9"}},
            {"tool": "view.orbit", "args": {"d_yaw_deg": 20}}, code=2)
    assert [e["status"] for e in o["batch"]] == ["ok", "error", "not_run"]
    assert o["error"]["code"] == "UNKNOWN_HANDLE" and o["batch"][1]["error"]["code"] == "UNKNOWN_HANDLE"
    assert Path(o["batch"][0]["images"][0]["path"]).is_file()
    # 3: unknown or malformed session id
    for bad in ("s-20000101-0000-abcd", "latest"):
        r = run_pcs(ws, "show", bad)
        assert r.code == 3, r.describe()
        _err_line(r)
    # 4: environment problems
    r = run_pcs(ws, "start", "--dataset", "scannet", "--root", str(ws / "no_such_root"), "--scene", "scene0000_00")
    assert r.code == 4
    _err_line(r)
    # 1: a bad command line
    for args in (("start",), ("start", "--dataset", "synthetic"), ("start", "--file", "cloud.txt"),
                 ("gif", sid, "--steps-per-file", "0"), ("frobnicate",)):
        r = run_pcs(ws, *args)
        assert r.code == 1, r.describe()
        _err_line(r)
    # 5: internal error: one line on stderr, the traceback in errors.log, printed with PCS_DEBUG=1
    (sdir / "calls.jsonl").write_text("not json\n", encoding="utf-8")
    r = run_pcs(ws, "act", sid, stdin=actions({"tool": "view.orbit", "args": {}}))
    assert r.code == 5
    assert "errors.log" in _err_line(r) and "Traceback" in (sdir / "errors.log").read_text(encoding="utf-8")
    r = run_pcs(ws, "act", sid, stdin=actions({"tool": "view.orbit", "args": {}}), env={"PCS_DEBUG": "1"})
    assert r.code == 5 and r.stdout == "" and "Traceback" in r.stderr


def test_changed_original_after_deleting_the_copy_is_exit_4(run_dir):
    """A PLY session whose scan copy was deleted loads the original after a sha256 check; once the original changed,
    every call that needs the scene stops with exit 4 (and the copy is never deleted while it may be the last)."""
    from pcs_session_helpers import boxes_ply

    ws = run_dir
    src = boxes_ply(ws / "data" / "boxes.ply")
    r = run_pcs(ws, "start", "--file", str(src))
    assert r.code == 0, r.describe()
    sid = r.obj["session"]
    assert r.obj["scene"]["id"].startswith("file:")
    o = act(ws, sid, {"tool": "storage.delete", "args": {"scene_copy": True}})
    assert o["result"]["scene_copy"] == "deleted"
    act(ws, sid, {"tool": "view.orbit", "args": {"d_yaw_deg": 20}})          # rebuilt from the original
    src.write_bytes(src.read_bytes() + b"\n")
    for args, stdin in ((("act", sid), actions({"tool": "view.orbit", "args": {}})), (("gif", sid), "")):
        r = run_pcs(ws, *args, stdin=stdin)
        assert r.code == 4, r.describe()
        _err_line(r)


def test_error_messages_use_pcs_terms(run_dir):
    """Error messages the agent reads name pcs's own concepts: handles are listed by ``pcs show``, and actions are
    sent in ``pcs act`` calls (there is no "ledger" and no "reply" in pcs)."""
    ws = run_dir
    _o, sid, _ = start(ws)
    o = act(ws, sid, {"tool": "measure.box", "args": {"handle": "sel:4"}}, code=2)
    o2 = act(ws, sid, {"tool": "view.orbit", "args": {"d_yaw_deg": 10}},
             {"tool": "answer.final", "args": {**ANSWER_ARGS, "grounding": []}}, code=1)
    texts = [o["error"]["message"], o2["error"]["message"], o2["batch"][1]["reason"]]
    for t in texts:
        assert "ledger" not in t and "reply" not in t, t


def test_answer_final_reports_state_changed(run_dir):
    """``state_changed`` is true for the final answer (it commits lasting state), also when the grounding is an
    existing selection and nothing new is saved."""
    ws = run_dir
    _o, sid, _ = start(ws)
    o = act(ws, sid, {"tool": "answer.final", "args": {**ANSWER_ARGS, "grounding": []}})
    assert o["run_status"] == "FINISHED"
    assert o.get("state_changed") is True, o


def test_other_commands_omit_empty_fields(run_dir):
    """Like observations, the objects printed by show, end, gif, sessions and check leave out empty fields."""
    ws = run_dir
    _o, sid, _ = start(ws)
    act(ws, sid, {"tool": "view.orbit", "args": {"d_yaw_deg": 30}})
    outs = [run_pcs(ws, "show", sid), run_pcs(ws, "gif", sid), run_pcs(ws, "sessions"), run_pcs(ws, "end", sid)]
    for r in outs:
        assert r.code == 0, r.describe()
        for obj in r.objs:
            empty = sorted(k for k, v in obj.items() if v is None or v in ("", [], {}))
            assert not empty, f"pcs {r.args[0]} prints empty fields {empty}: {obj}"
