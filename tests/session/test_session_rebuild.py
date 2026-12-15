"""Rebuild: a session driven one action per ``pcs act`` call (every call re-executes the whole log in a fresh
engine) gives exactly the observations and render bytes of one engine running the same actions in one process; one
batch call gives the same per-action results; the per-session lock serialises calls."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from pcs_session_helpers import act, obs_file, start_synth
from point_cloud_skill.session import api, output
from point_cloud_skill.session.factory import build_engine
from point_cloud_skill.session.rebuild import actions_text

REPO = Path(__file__).resolve().parents[2]

#: 22 actions on synthetic boxes3: views, candidates, picks, temporary selections used within their 3 calls,
#: saves, measurements, a relation, a crop, an edit and its undo, an error.
ACTIONS: list[dict] = [
    {"tool": "view.preset", "args": {"preset": "top", "projection": "ortho"}, "memo": "plan view"},
    {"tool": "candidate.propose", "args": {"scale": "coarse"}},
    {"tool": "candidate.inspect", "args": {"render_id": "r:6", "marks": [1, 2]}},
    {"tool": "select.from_candidates", "args": {"render_id": "r:6", "marks": [1]}},
    {"tool": "measure.box", "args": {"handle": "prev:1"}},
    {"tool": "select.save", "args": {"source": "prev:1", "name": "first", "label": "box"}},
    {"tool": "select.pick", "args": {"render_id": "r:5", "pixel": [300, 200]}},
    {"tool": "select.grow", "args": {"seeds": ["prev:2"]}},
    {"tool": "measure.height", "args": {"handle": "obj:1"}},
    {"tool": "view.orbit", "args": {"d_yaw_deg": 60, "zoom": 1.3}},
    {"tool": "select.from_candidates", "args": {"handles": ["ps:1/c:2"]}},
    {"tool": "select.save", "args": {"source": "prev:4", "name": "second"}},
    {"tool": "relation.query", "args": {"a": "obj:1", "b": "sel:1", "predicate": "near", "frame": "world",
                                        "threshold_m": 3.0}},
    {"tool": "measure.distance", "args": {"a": "obj:1", "b": "sel:1", "definition": "centroid"}},
    {"tool": "view.crop", "args": {"box": {"min": [0.0, 0.0, -0.1], "max": [2.5, 3.0, 1.0]}}},
    {"tool": "select.show", "args": {"handles": ["obj:1", "sel:1"]}},
    {"tool": "edit.transform", "args": {"handle": "sel:1", "translate": [0.2, 0.0, 0.0]}},
    {"tool": "measure.box", "args": {"handle": "sel:1"}},
    {"tool": "edit.undo", "args": {}},
    {"tool": "measure.box", "args": {"handle": "prev:1"}},                 # expired by now: an error
    {"tool": "view.crop", "args": {"clear": True}},
    {"tool": "view.preset", "args": {"preset": "oblique", "focus": "obj:1"}},
]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _reference(run_dir: Path, actions: list[dict]) -> tuple[list[dict], dict[str, str]]:
    """Records and render PNG hashes from one engine in one process (no rebuild, no candidate cache)."""
    from point_cloud_skill.data import load_scene

    eng = build_engine(load_scene("synthetic", "boxes3"), run_dir, run_id="ref")
    obs = [eng.initial_observation("").to_dict()]
    recs = []
    for a in actions:
        obs.append(eng.execute(actions_text([a])).to_dict())
        info = {str(h): {"paths": dict(e.paths), "camera": e.record.camera.to_dict(), "action_id": e.action_id}
                for h, e in eng.renders.items()}
        recs.append(output.record(obs[-1], tool=a["tool"], renders=info, prev_view=obs[-2].get("view_state")))
    hashes = {p.relative_to(run_dir).as_posix(): _sha(p) for p in sorted((run_dir / "renders").glob("*.png"))}
    eng.close()
    return recs, hashes


def test_rebuild_equals_one_engine(ws, run_dir):
    _o, sid, sdir = start_synth()
    codes = []
    for a in ACTIONS:
        out, code = act(sid, a)
        codes.append(code)
    assert codes.count(2) == 1 and codes[19] == 2 and codes.count(0) == len(ACTIONS) - 1, codes
    recs, hashes = _reference(run_dir / "reference", ACTIONS)
    for n, ref in enumerate(recs, 1):
        assert obs_file(sdir, n) == ref, f"o:{n} ({ACTIONS[n - 1]['tool']}) differs"
    mine = {p.relative_to(sdir).as_posix(): _sha(p) for p in sorted((sdir / "renders").glob("*.png"))}
    assert mine == hashes and len(mine) >= 10


def test_one_batch_gives_the_same_results(ws):
    """The first 16 actions (no errors, previews used within their 3 calls) once per call and once as one batch:
    every action's status, result and created handles agree."""
    batchable = ACTIONS[:16]
    _o, sid1, sdir1 = start_synth()
    single = [act(sid1, a)[0] for a in batchable]
    _o, sid2, sdir2 = start_synth()
    out, code = act(sid2, *batchable)
    assert code == 0 and len(out["batch"]) == len(batchable)
    for one, entry in zip(single, out["batch"]):
        assert entry["status"] == one["status"] and entry.get("created") == one.get("created"), entry["tool"]
        assert entry.get("result") == one.get("result"), entry["tool"]
    s1 = {p.name: _sha(p) for p in (sdir1 / "renders").glob("*.png")}
    s2 = {p.name: _sha(p) for p in (sdir2 / "renders").glob("*.png")}
    assert s1 == s2


def test_storage_actions_keep_numbering_aligned(ws):
    """Storage actions are observations: they count for o:n and for temporary-selection expiry, and a refused one
    is refused again on every rebuild, so a batch it stopped stays stopped."""
    _o, sid, sdir = start_synth()
    act(sid, {"tool": "candidate.propose", "args": {"scale": "coarse"}})                     # o:1, r:5
    act(sid, {"tool": "select.from_candidates", "args": {"render_id": "r:5", "marks": [1]}})  # o:2, prev:1
    out, _ = act(sid, {"tool": "storage.delete", "args": {"renders": ["r:5"]}})              # o:3
    assert out["result"]["deleted"] == ["r:5"]
    out, _ = act(sid, {"tool": "storage.regenerate", "args": {"renders": ["r:5"]}})          # o:4
    assert out["result"]["renders"][0]["identical"] is True
    out, code = act(sid, {"tool": "measure.box", "args": {"handle": "prev:1"}})              # o:5: last use
    assert code == 0
    out, code = act(sid, {"tool": "measure.box", "args": {"handle": "prev:1"}})              # o:6: expired
    assert code == 2 and "expired" in out["error"]["message"]
    out, _ = act(sid, {"tool": "view.orbit", "args": {"d_yaw_deg": 15}})
    assert out["obs"] == "o:7" and out["images"][0]["render_id"] == "r:6"


def test_lock_serialises_calls(ws):
    """A call waits while another holds the session lock (here: the test), then runs."""
    from filelock import FileLock

    _o, sid, sdir = start_synth()
    env = {**os.environ, "PYTHONPATH": str(REPO), "EGL_PLATFORM": "surfaceless"}
    lock = FileLock(str(sdir / ".lock"))
    with lock:
        p = subprocess.Popen([sys.executable, "-m", "point_cloud_skill", "act", sid], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, cwd=ws)
        p.stdin.write(json.dumps({"tool": "view.orbit", "args": {"d_yaw_deg": 10}}) + "\n")
        p.stdin.close()
        time.sleep(3.0)
        assert p.poll() is None          # still waiting for the lock
        assert not (sdir / "obs" / "o_0001.json").exists()
    out, err = p.stdout.read(), p.stderr.read()
    assert p.wait(timeout=120) == 0, err
    assert json.loads(out)["obs"] == "o:1"


def test_concurrent_calls_both_run(ws):
    _o, sid, sdir = start_synth()
    env = {**os.environ, "PYTHONPATH": str(REPO), "EGL_PLATFORM": "surfaceless"}
    procs = []
    for yaw in (10, 20):
        p = subprocess.Popen([sys.executable, "-m", "point_cloud_skill", "act", sid], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, cwd=ws)
        p.stdin.write(json.dumps({"tool": "view.orbit", "args": {"d_yaw_deg": yaw}}) + "\n")
        p.stdin.close()
        procs.append(p)
    outs = []
    for p in procs:
        outs.append(json.loads(p.stdout.read()))
        p.stderr.read()
        assert p.wait(timeout=180) == 0
    assert sorted(o["obs"] for o in outs) == ["o:1", "o:2"]
    assert len((sdir / "calls.jsonl").read_text().splitlines()) == 2
    assert sorted(o["images"][0]["render_id"] for o in outs) == ["r:5", "r:6"]


@pytest.mark.parametrize("scene", ["table_chairs"])
def test_rebuild_after_show_and_gif_changes_nothing(ws, scene):
    _o, sid, sdir = start_synth(scene)
    act(sid, {"tool": "candidate.propose", "args": {"scale": "coarse"}})
    before = (sdir / "calls.jsonl").read_text(), (sdir / "events.jsonl").read_text(), (sdir / "state.json").read_text()
    api.show(sid)
    after = (sdir / "calls.jsonl").read_text(), (sdir / "events.jsonl").read_text(), (sdir / "state.json").read_text()
    assert before == after
