"""Message API: in-process ``handle()`` and the same fake episode in a subprocess over a pipe."""

from __future__ import annotations

import json

from point_cloud_skill.runtime import EngineClient, handle
from point_cloud_skill.runtime.fakes import make_fake_engine

SCRIPT = [
    {"protocol": "pch/1", "tool": "view.preset",
     "args": {"preset": "top"}},
    {"protocol": "pch/1", "tool": "select.pick",
     "args": {"render_id": "r:2", "pixel": [320, 239]}},
    "this is not json",
    {"protocol": "pch/1", "tool": "select.save",
     "args": {"source": "prev:1", "name": "box", "label": "box", "confidence": 0.5}},
    json.dumps({"protocol": "pch/1", "tool": "answer.final",
                "args": {"answer": "a box", "grounding": [{"handle": "obj:1", "role": "target"}],
                         "confidence": 0.5, "limitations": "fake"}}),
]


def _run_in_process(run_dir):
    eng = make_fake_engine(run_dir)
    out = [handle(eng, {"op": "initial_observation", "task": "t"})["observation"]]
    for a in SCRIPT:
        out.append(handle(eng, {"op": "execute", "action": a, "actor": "agent"})["observation"])
    eng.close()
    return out


def test_handle_ops(run_dir):
    eng = make_fake_engine(run_dir)
    assert handle(eng, {"op": "nope"})["ok"] is False
    r = handle(eng, {"op": "execute", "action": SCRIPT[0]})
    assert r["ok"] is False and r["error"]["type"] == "EngineError"
    assert handle(eng, {"op": "initial_observation"})["observation"]["observation_id"] == "o:0"
    assert handle(eng, {"op": "state"})["state"] == "RUNNING"
    assert handle(eng, {"op": "inject_human", "text": "hi", "hint": {"point_ids": [1, 2], "view_record": {}}})["ok"]
    assert handle(eng, {"op": "unsolicited"})["observation"]["human_input"][0]["text"] == "hi"
    assert handle(eng, {"op": "request_pause"})["state"] == "PAUSED"
    assert handle(eng, {"op": "resume"})["state"] == "RUNNING"
    assert handle(eng, {"op": "resolve_approval", "token": "apr:x", "approve": True})["accepted"] is False
    assert handle(eng, {"op": "ledger"})["ledger"] == {"handles": {}, "memos": []}
    assert len(handle(eng, {"op": "specs"})["specs"]) == 6
    assert handle(eng, {"op": "events", "since": 0})["events"][0]["type"] == "run_started"
    assert handle(eng, {"op": "request_cancel"})["state"] == "CANCELLED"
    json.dumps(handle(eng, {"op": "events"}))  # everything is JSON-serialisable
    eng.close()


def test_same_episode_in_subprocess_gives_same_observations(run_dir):
    local = _run_in_process(run_dir / "local")
    assert local[-1]["run_status"] == "FINISHED" and local[3]["error"]["code"] == "INVALID_JSON"
    client = EngineClient.spawn(make_fake_engine, run_dir=str(run_dir / "remote"))
    try:
        remote = [client.initial_observation("t").to_dict()]
        for a in SCRIPT:
            remote.append(client.execute(a, actor="agent").to_dict())
        state = client.request({"op": "state"})
    finally:
        client.close()
    assert remote == local
    assert state["state"] == "FINISHED"
    assert (run_dir / "remote" / "artifacts" / "answer.json").exists()
