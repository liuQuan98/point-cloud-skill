"""Action batches: the reply parser and the engine's batch execution, against the testing fakes. A reply of any
number of actions (no limit by default; an explicit ``max_batch`` caps it) runs in order through the normal path and
one observation answers it. The engine assigns the action IDs (``a:n``)."""

from __future__ import annotations

import json
import threading

import pytest
from rt_helpers import Actor, EventLog, engine, multi_view_tool, spec

from point_cloud_skill.contracts import Command, ErrorCode, EventType, Observation, RunState
from point_cloud_skill.runtime.errors import ProtocolError
from point_cloud_skill.runtime.protocol import parse_action, parse_reply

S = RunState


def _a(n: int, tool: str = "view.preset", args: dict | None = None, obs: str = "o:0", **kw) -> dict:
    """An action dict. ``n`` (the action number the engine will assign) and ``obs`` (the observation it answers) are
    documentation only: neither is sent."""
    d = {"tool": tool, "args": {"preset": "top"} if args is None else args}
    d.update(kw)
    return d


def _line(d: dict) -> str:
    return json.dumps(d, separators=(",", ":"))


def _reply(*acts: dict, sep: str = "\n") -> str:
    return sep.join(_line(a) for a in acts)


def _sel(eng, ids, name="seed"):
    payload = {"kind": "sel", "ids": [int(i) for i in ids], "name": name, "provenance": {"tool": "human"}}
    return eng.store.commit(Command.create("c:h", "selection.create", payload, eng.store.state.rev))


PRESETS = ("top", "front", "left", "right", "back")


# ------------------------------------------------------------------------------------------------ parser

@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_parser_accepts_one_to_max_batch(n):
    acts = [_a(i, args={"preset": PRESETS[i]}) for i in range(n)]
    envs = parse_reply(_reply(*acts), 4)
    assert [e.to_dict() for e in envs] == acts


def test_parser_single_object_is_parse_action():
    raw = _line(_a(1))
    assert [e.to_dict() for e in parse_reply(raw, 4)] == [parse_action(raw).to_dict()]
    assert [e.to_dict() for e in parse_reply(_a(1), 4)] == [_a(1)]  # a dict from a script: one action


def _code(raw, max_batch=4):
    with pytest.raises(ProtocolError) as ei:
        parse_reply(raw, max_batch)
    return ei.value.code.value, ei.value.stage


GOOD = _line(_a(1))
OTHER = _line(_a(2, args={"preset": "front"}))


@pytest.mark.parametrize("raw, code", [
    (_reply(*[_a(i, args={"preset": PRESETS[i]}) for i in range(5)]), "BATCH_TOO_LONG"),
    (GOOD + "\nthen I will look closer\n" + OTHER, "PROSE_OUTSIDE_JSON"),
    ("first: " + GOOD + "\n" + OTHER, "PROSE_OUTSIDE_JSON"),
    (GOOD + "\n" + OTHER + "\ndone.", "PROSE_OUTSIDE_JSON"),
    (GOOD + "\n" + '{"observation_id":"o:1","status":"ok","result":{}}', "INVALID_ENVELOPE"),
    ("[" + GOOD + "," + OTHER + "]", "INVALID_ENVELOPE"),
    (GOOD + "\n" + '{"protocol":"pch/1","protocol":"pch/1"}', "INVALID_JSON"),
    (GOOD + '\n{"protocol":"pch/1","action_id":', "INVALID_JSON"),
    ("```json\n" + GOOD + "\n```\n```json\n" + OTHER + "\n```", "MULTIPLE_ACTIONS"),
    (GOOD + "\n```json\n" + OTHER + "\n```", "MULTIPLE_ACTIONS"),
    ("", "INVALID_JSON"),
    ("no json here", "INVALID_JSON"),
])
def test_parser_rejects_the_whole_reply(raw, code):
    assert _code(raw)[0] == code


def test_parser_stages_and_messages():
    assert _code(_reply(*[_a(i, args={"preset": PRESETS[i]}) for i in range(3)]), 2) == ("BATCH_TOO_LONG", "text")
    with pytest.raises(ProtocolError) as ei:
        parse_reply(GOOD + "\n" + '{"observation_id":"o:1","status":"ok"}', 4)
    assert ei.value.stage == "envelope" and "object 2 of 2" in ei.value.message
    with pytest.raises(ProtocolError) as ei:
        parse_reply("[" + GOOD + "]", 4)
    assert "array is not accepted" in ei.value.message


def test_parser_fenced_batch_and_separators():
    acts = [_a(1), _a(2, args={"preset": "front"})]
    for raw in ("```json\n" + _reply(*acts) + "\n```", "```\n" + _reply(*acts) + "\n```", _reply(*acts, sep=""),
                _reply(*acts, sep="\n\n  "), "﻿" + _reply(*acts)):
        assert [e.to_dict() for e in parse_reply(raw, 4)] == acts, raw


def test_max_batch_one_keeps_the_old_rejection():
    assert _code(GOOD + "\n" + OTHER, 1)[0] == "MULTIPLE_ACTIONS"
    assert _code(GOOD + GOOD, 1)[0] == "MULTIPLE_ACTIONS"


# ------------------------------------------------------------------------------------------------ engine

def test_batch_of_three_views_one_observation(run_dir):
    eng = engine(run_dir, max_batch=4)
    log = EventLog(eng)
    o0 = eng.initial_observation("t")
    acts = [_a(i + 1, args={"preset": p}, obs=str(o0.observation_id)) for i, p in enumerate(("front", "left", "right"))]
    obs = eng.execute(_reply(*acts), actor="agent")
    Observation.from_json(obs.to_json())
    assert obs.status == "ok" and obs.action_id == "a:3" and obs.result == {}
    assert [e["status"] for e in obs.batch] == ["ok"] * 3
    assert [e["action_id"] for e in obs.batch] == ["a:1", "a:2", "a:3"]
    assert [e["result"]["preset"] for e in obs.batch] == ["front", "left", "right"]
    assert len(obs.images) == 3 and [i.index for i in obs.images] == [1, 2, 3]
    assert [str(i.render_id) for i in obs.images] == [e["result"]["render_id"] for e in obs.batch]
    assert len(log.of("observation")) == 2  # o:0 and the batch's one observation
    proposed = [e.payload for e in log.of("action_proposed")]
    assert [(p["batch_id"], p["batch_index"], p["batch_len"]) for p in proposed] == [("b:1", i, 3) for i in (1, 2, 3)]
    assert len(log.of("action_started")) == 3 and len(log.of("action_completed")) == 3
    assert eng.agent_actions == 3
    eng.finish("no_answer", "test")
    man = json.loads((run_dir / "run.json").read_text())
    assert man["metrics"] == {"actions": 3} and man["config"]["max_batch"] == 4


def test_single_action_reply_is_unchanged(run_dir):
    """A one-action reply in batch mode behaves exactly as with max_batch 1 (no batch keys anywhere)."""
    outs = []
    for mb in (1, 4):
        eng = engine(run_dir / f"mb{mb}", max_batch=mb)
        log = EventLog(eng)
        eng.initial_observation("t")
        o = eng.execute(_line(_a(1)), actor="agent")
        # o:0's scene card states the batch image cap (); the reply's events are unchanged
        outs.append((o.to_dict(), [(e.type, e.action_id, e.payload) for e in log.events if e.type in (
            EventType.ACTION_PROPOSED, EventType.ACTION_COMPLETED, EventType.OBSERVATION)
            and e.payload.get("observation_id") != "o:0"]))
        assert o.batch is None and "batch_id" not in log.of("action_proposed")[0].payload
    assert outs[0] == outs[1]


def test_old_multiple_actions_rejection_with_max_batch_one(run_dir):
    eng = engine(run_dir, max_batch=1)
    assert eng.max_batch == 1
    eng.initial_observation("t")
    o = eng.execute(GOOD + "\n" + OTHER, actor="agent")
    assert o.status == "error" and o.error.code == ErrorCode.MULTIPLE_ACTIONS and o.batch is None


def test_batch_too_long_runs_nothing(run_dir):
    eng = engine(run_dir, max_batch=2)
    log = EventLog(eng)
    eng.initial_observation("t")
    o = eng.execute(_reply(_a(1), _a(2, args={"preset": "front"}), _a(3, args={"preset": "left"})))
    assert o.error.code == ErrorCode.BATCH_TOO_LONG and o.error.retryable and o.action_id is None
    assert not log.of("action_started") and len(eng.renders) == 1  # only o:0's render


def test_garbage_rejects_the_whole_reply(run_dir):
    eng = engine(run_dir, max_batch=4)
    log = EventLog(eng)
    eng.initial_observation("t")
    o = eng.execute(GOOD + '\nok, here is what I saw:\n{"observation_id":"o:1","status":"ok"}')
    assert o.error.code == ErrorCode.PROSE_OUTSIDE_JSON and not log.of("action_started")


def test_stop_at_first_error(run_dir):
    eng = engine(run_dir, max_batch=4)
    log = EventLog(eng)
    eng.initial_observation("t")
    o = eng.execute(_reply(_a(1), _a(2, "select.pick", {"render_id": "r:99", "pixel": [1, 1]}),
                           _a(3, args={"preset": "left"})))
    assert o.status == "error" and o.error.code == ErrorCode.UNKNOWN_HANDLE and o.action_id == "a:2"
    assert [e["status"] for e in o.batch] == ["ok", "error", "not_run"]
    assert o.batch[1]["error"]["code"] == "UNKNOWN_HANDLE"
    assert o.batch[2] == {"action_id": "a:3", "tool": "view.preset", "status": "not_run",
                          "reason": "stopped after action 2 (select.pick) failed"}
    assert len(o.images) == 1 and len(log.of("action_started")) == 1
    done = [(e.action_id, e.payload["status"]) for e in log.of("action_completed")]
    assert done == [("a:1", "ok"), ("a:2", "error"), ("a:3", "not_run")]
    assert eng.agent_actions == 2


def test_final_in_batch_not_run(run_dir):
    eng = engine(run_dir, max_batch=4)
    eng.initial_observation("t")
    final = _a(2, "answer.final", {"answer": "x", "grounding": [], "confidence": 0.5, "limitations": "none"})
    o = eng.execute(_reply(_a(1), final, _a(3, args={"preset": "left"})))
    assert o.status == "error" and o.error.code == ErrorCode.FINAL_IN_BATCH and o.error.retryable
    assert [e["status"] for e in o.batch] == ["ok", "not_run", "not_run"]
    assert o.batch[1]["code"] == "FINAL_IN_BATCH" and "alone" in o.batch[1]["reason"]
    assert eng.state == S.RUNNING and eng.outcome is None
    o2 = eng.execute(_line(_a(4, "answer.final", final["args"], obs=str(o.observation_id))))
    assert o2.status == "ok" and eng.state == S.FINISHED and eng.outcome["outcome"] == "answer"


def test_exact_duplicates_run_once(run_dir):
    eng = engine(run_dir, max_batch=4)
    eng.initial_observation("t")
    o = eng.execute(_reply(_a(1), _a(1)))  # the same action twice
    assert [e["status"] for e in o.batch] == ["ok", "not_run"] and "duplicate of action 1" in o.batch[1]["reason"]
    assert len(eng.renders) == 2 and o.status == "ok"  # o:0's render and a:1's
    o = eng.execute(_reply(_a(2, obs=str(o.observation_id)), _a(3, obs=str(o.observation_id))))
    assert [e["status"] for e in o.batch] == ["ok", "not_run"]


def test_identical_action_in_a_later_reply_runs_again(run_dir):
    """Without client action IDs nothing is cached: the same action sent in a later reply runs again."""
    eng = engine(run_dir, max_batch=4)
    eng.initial_observation("t")
    o1 = eng.execute(_line(_a(1)))
    o = eng.execute(_reply(_a(1), _a(2, args={"preset": "front"})))
    assert [e["status"] for e in o.batch] == ["ok", "ok"] and len(eng.renders) == 4
    assert [e["action_id"] for e in o.batch] == ["a:2", "a:3"] and o1.action_id == "a:1"


def test_staleness_against_the_shared_observation(run_dir):
    eng = engine(run_dir, max_batch=4, extra={"test.save": (spec("test.save", {"name": {"type": "string"}}),
                                                             _save_tool)})
    eng.initial_observation("t")
    o = eng.execute(_line(_a(1)))
    oid = str(o.observation_id)
    # the first action changes state (a commit); the second still answers the same observation and is not stale
    o2 = eng.execute(_reply(_a(2, "test.save", {"name": "x"}, obs=oid), _a(3, args={"preset": "front"}, obs=oid)))
    assert [e["status"] for e in o2.batch] == ["ok", "ok"] and o2.state_changed
    # every action answers the latest observation: there is no stale-observation check any more
    o3 = eng.execute(_reply(_a(4, args={"preset": "left"}), _a(5, args={"preset": "right"})))
    assert [e["status"] for e in o3.batch] == ["ok", "ok"]


def _save_tool(args, ctx):
    from point_cloud_skill.contracts import ToolResult

    res = ctx.submit("selection.create", {"kind": "sel", "ids": [0, 1, 2], "name": args["name"],
                                           "provenance": {"tool": "test.save", "args": args}})
    return ToolResult("ok", data={"saved": str(res.created[0])}, created=list(res.created), state_changed=True)


def test_handles_created_inside_a_batch_are_unknown_until_seen(run_dir):
    eng = engine(run_dir, max_batch=4)
    eng.initial_observation("t")
    o = eng.execute(_reply(_a(1), _a(2, "select.pick", {"render_id": "r:2", "pixel": [10, 10]})))
    # r:1 is o:0's render; a:1 makes r:2 inside the batch, so a:2 may name it (it exists at its turn)
    assert o.batch[0]["result"]["render_id"] == "r:2"
    assert o.batch[1]["status"] in ("ok", "empty")


def test_every_image_of_a_batch_is_shown(run_dir):
    """No image cap. A 4-action batch with 3 renders (3 variants each) shows all of them;
    identical render+variant pairs only once."""
    tool = spec("test.multi", {"k": {"type": "integer"}})
    eng = engine(run_dir, max_batch=4, extra={"test.multi": (tool, multi_view_tool)})
    eng.initial_observation("t")
    o = eng.execute(_reply(*[_a(i, "test.multi", {"k": i}) for i in (1, 2, 3)], _a(4, args={"preset": "top"})))
    assert [e["status"] for e in o.batch] == ["ok"] * 4
    assert len(o.images) == 3 * 3 + 1 and [i.index for i in o.images] == list(range(1, 11))
    assert {str(i.render_id) for i in o.images} == {"r:2", "r:3", "r:4", "r:5"}
    assert all("not_shown" not in e for e in o.batch) and o.budget.images_left is None
    assert len({(str(i.render_id), i.variant) for i in o.images}) == len(o.images)
    Observation.from_json(o.to_json())


def test_optional_batch_image_cap_and_not_shown(run_dir):
    """An explicit cap (cost-controlled callers) still works: images past it are ``not_shown``."""
    tool = spec("test.multi", {"k": {"type": "integer"}})
    eng = engine(run_dir, max_batch=4, max_batch_images=4, extra={"test.multi": (tool, multi_view_tool)})
    eng.initial_observation("t")
    o = eng.execute(_reply(*[_a(i, "test.multi", {"k": i}) for i in (1, 2, 3)]))
    assert len(o.images) == 4 and [str(i.render_id) for i in o.images] == ["r:2", "r:2", "r:2", "r:3"]
    assert "not_shown" not in o.batch[0] and o.batch[2]["not_shown"] == ["r:4"]
    Observation.from_json(o.to_json())


def test_image_budget_caps_the_batch_observation(run_dir):
    from point_cloud_skill.contracts import Budget

    eng = engine(run_dir, max_batch=4, budget_hook=lambda e: Budget(requests_left=5, images_left=2,
                                                                   must_finalize=False))
    eng.initial_observation("t")
    o = eng.execute(_reply(*[_a(i, args={"preset": p}) for i, p in enumerate(("front", "left", "right"), 1)]))
    assert len(o.images) == 2 and o.batch[2]["not_shown"] == [o.batch[2]["result"]["render_id"]]


def test_human_input_mid_batch_stops_it(run_dir):
    def nag(args, ctx):
        from point_cloud_skill.contracts import ToolResult

        eng.inject_human("stop, look at the door")
        return ToolResult("ok", data={})
    eng = engine(run_dir, max_batch=4, extra={"test.nag": (spec("test.nag"), nag)})
    eng.initial_observation("t")
    o = eng.execute(_reply(_a(1, "test.nag", {}), _a(2), _a(3, args={"preset": "front"})))
    assert [e["status"] for e in o.batch] == ["ok", "not_run", "not_run"]
    assert o.batch[1]["reason"] == "stopped: human input arrived" and o.status == "ok"
    assert o.human_input and o.human_input[0]["text"] == "stop, look at the door"


def test_pause_mid_batch_stops_it(run_dir):
    def pause(args, ctx):
        from point_cloud_skill.contracts import ToolResult

        eng.request_pause()
        return ToolResult("ok", data={})
    eng = engine(run_dir, max_batch=4, extra={"test.pause": (spec("test.pause"), pause)})
    eng.initial_observation("t")
    o = eng.execute(_reply(_a(1, "test.pause", {}), _a(2)))
    assert [e["status"] for e in o.batch] == ["ok", "not_run"] and "paused" in o.batch[1]["reason"]
    assert eng.state == S.PAUSED and o.run_status == S.PAUSED


def test_cancel_from_another_thread_waits_for_the_batch(run_dir):
    started, proceed = threading.Event(), threading.Event()

    def slow(args, ctx):
        from point_cloud_skill.contracts import ToolResult

        started.set()
        assert proceed.wait(5.0)
        return ToolResult("ok", data={})
    eng = engine(run_dir, max_batch=4, extra={"test.slow": (spec("test.slow"), slow)})
    log = EventLog(eng)
    eng.initial_observation("t")
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("o", eng.execute(_reply(_a(1, "test.slow", {}), _a(2)))))
    t.start()
    assert started.wait(5)
    eng.request_cancel()
    proceed.set()
    t.join(5)
    o = out["o"]
    assert [e["status"] for e in o.batch] == ["ok", "not_run"] and eng.state == S.CANCELLED
    assert log.events[-1].type == EventType.RUN_FINISHED  # the batch observation came before run_finished


@pytest.mark.parametrize("approve", [True, False])
def test_approval_inside_a_batch(run_dir, approve):
    eng = engine(run_dir, max_batch=4, approval="ask", timeout_s=5.0)
    log = EventLog(eng)
    log.hooks[EventType.APPROVAL_REQUESTED] = lambda ev: eng.resolve_approval(ev.payload["token"], approve)
    eng.initial_observation("t")
    _sel(eng, [5, 6])
    o = eng.execute(_reply(_a(1, "edit.delete", {"handle": "sel:1"}), _a(2)))
    states = [(e.payload["from"], e.payload["to"]) for e in log.of("run_state")]
    assert ("RUNNING", "WAITING_FOR_APPROVAL") in states
    if approve:
        assert [e["status"] for e in o.batch] == ["ok", "ok"] and eng.store.state.rev == 1
    else:
        assert [e["status"] for e in o.batch] == ["error", "not_run"]
        assert o.error.code == ErrorCode.APPROVAL_DENIED and eng.store.state.rev == 0


def test_repeated_failure_inside_a_batch_ends_the_run(run_dir):
    """Only when a caller opts in (the default never ends a run)."""
    eng = engine(run_dir, max_batch=4, repeated_failure_ends_run=True)
    eng.initial_observation("t")
    bad = {"render_id": "r:99", "pixel": [1, 1]}
    o = eng.execute(_line(_a(1, "select.pick", bad)))
    o = eng.execute(_reply(_a(2, "select.pick", bad, obs=str(o.observation_id)), _a(3)))
    assert o.error.code == ErrorCode.REPEATED_FAILURE and eng.state == S.FINISHED
    assert [e["status"] for e in o.batch] == ["error", "not_run"]


def test_memo_of_a_batch_action(run_dir):
    eng = engine(run_dir, max_batch=4)
    eng.initial_observation("t")
    o = eng.execute(_reply(_a(1, memo="table is left"), _a(2, args={"preset": "front"})))
    assert [m.text for m in o.ledger.memos] == ["table is left"]


def test_actor_script_batches_and_metrics_count_agent_only(run_dir):
    eng = engine(run_dir, max_batch=4)
    eng.initial_observation("t")
    a = Actor(eng)
    a.run("view.preset", {"preset": "top"})
    o = eng.execute(_reply(_a(10, obs=str(eng.latest_observation)), _a(11, args={"preset": "front"},
                                                                       obs=str(eng.latest_observation))),
                    actor="script")
    assert len(o.batch) == 2 and eng.agent_actions == 0


def test_engine_rejects_bad_max_batch(run_dir):
    with pytest.raises(ValueError):
        engine(run_dir / "a", max_batch=0)
    with pytest.raises(ValueError):
        engine(run_dir / "b", max_batch_images=-1)
    assert engine(run_dir / "c", max_batch_images=9).max_batch_images == 9      # any explicit cap


def test_schema_batch_observation_rules():
    from point_cloud_skill.contracts import WireError

    eng_obs = {"observation_id": "o:1", "action_id": "a:2", "run_status": "RUNNING", "status": "ok",
               "scene_rev": 0, "state_changed": False, "result": {}, "created": [], "warnings": [], "error": None,
               "images": [], "view_state": {"camera": {"projection": "ortho", "eye": [0, 0, 5], "target": [0, 0, 0],
                                                       "up": [0, 1, 0], "fov_v_deg": None, "ortho_height_m": 2.0,
                                                       "width": 640, "height": 478, "near": 0.01, "far": 100.0},
                                            "crop": None, "cutaway": None, "proposal_set": None},
               "ledger": {"handles": {}, "memos": []},
               "budget": {"requests_left": 5, "images_left": 5, "must_finalize": False, "warn": None},
               "batch": [{"action_id": "a:1", "tool": "view.preset", "status": "ok", "result": {}},
                         {"action_id": "a:2", "tool": "view.preset", "status": "not_run", "reason": "x"}]}
    Observation.from_json(dict(eng_obs))
    for bad in ({"batch": eng_obs["batch"][:1]},                                  # a batch has >= 2 entries
                {"result": {"x": 1}},                                             # a batch observation's result is {}
                {"batch": [eng_obs["batch"][0], {**eng_obs["batch"][1], "result": {}}]},  # not_run has no result
                {"batch": [eng_obs["batch"][0], {"action_id": "a:2", "tool": "t", "status": "error"}]}):
        with pytest.raises(WireError):
            Observation.from_json({**eng_obs, **bad})


# ------------------------------------------------------------------------------------------------ previews, memos, caps

def test_preview_ttl_counts_observations_not_actions(run_dir):
    """A pick followed by two more actions in one batch is still usable in the next replies; it expires
    after the model has seen 3 observations created after it (the announcing one is the first)."""
    eng = engine(run_dir, max_batch=4)
    eng.initial_observation("t")
    o = eng.execute(_reply(_a(1), _a(2, "select.pick", {"render_id": "r:2", "pixel": [320, 239]}),
                           _a(3, args={"preset": "front"}), _a(4, args={"preset": "left"})))
    assert o.batch[1]["created"] == ["prev:1"] and str(o.observation_id) == "o:1"   # announced in o:1
    o = eng.execute(_line(_a(5, args={"preset": "back", "focus": "prev:1"}, obs="o:1")))
    assert o.status == "ok", o.error                                                 # reply to o:1
    o = eng.execute(_reply(_a(6, args={"preset": "top", "focus": "prev:1"}, obs="o:2"),
                           _a(7, args={"preset": "front", "focus": "prev:1"}, obs="o:2")))
    assert [e["status"] for e in o.batch] == ["ok", "ok"]                           # reply to o:2: one clock
    o = eng.execute(_line(_a(8, args={"preset": "left", "focus": "prev:1"}, obs="o:3")))
    assert o.status == "ok", o.error                                                 # reply to o:3: last use
    o = eng.execute(_line(_a(9, args={"preset": "back", "focus": "prev:1"}, obs="o:4")))
    assert o.error.code == ErrorCode.UNKNOWN_HANDLE and "3 observations" in o.error.message


@pytest.mark.parametrize("max_batch", [1, 4])
def test_long_memo_is_truncated_not_rejected(run_dir, max_batch):
    """A memo over 200 characters is stored as its first 200 characters plus "…" with a warning in that
    action's result; it never rejects the reply or the batch."""
    from point_cloud_skill.runtime.protocol import MEMO_TRUNCATED_WARNING

    eng = engine(run_dir, max_batch=max_batch)
    eng.initial_observation("t")
    long = "because " + "x" * 300
    o = eng.execute(_line(_a(1, memo=long)))
    assert o.status == "ok" and o.result["warnings"] == [MEMO_TRUNCATED_WARNING]
    assert o.ledger.memos[-1].text == long[:200] + "…" and len(o.ledger.memos[-1].text) == 201
    Observation.from_json(o.to_json())
    if max_batch > 1:
        o = eng.execute(_reply(_a(2, args={"preset": "front"}, obs="o:1", memo=long),
                               _a(3, args={"preset": "left"}, obs="o:1", memo="short")))
        assert [e["status"] for e in o.batch] == ["ok", "ok"]
        assert o.batch[0]["result"]["warnings"] == [MEMO_TRUNCATED_WARNING]
        assert "warnings" not in o.batch[1]["result"]
        assert [m.text for m in o.ledger.memos][-2:] == [long[:200] + "…", "short"]
        Observation.from_json(o.to_json())


def test_not_shown_render_says_so_in_its_result(run_dir):
    """Kept as a code path for explicit caps (there are no default caps): a render past the batch's image cap
    is listed in ``not_shown`` and its own result says ``image_not_shown`` with a one-line reason; a not-shown marked
    render warns that its marks were never seen. The scene card states the caps."""
    from rt_helpers import propose_tool

    tool = spec("test.multi", {"k": {"type": "integer"}})
    from point_cloud_skill.runtime import ImagePolicy

    eng = engine(run_dir, max_batch=4, max_batch_images=4, image_policy=ImagePolicy(max_per_obs=2),
                 extra={"test.multi": (tool, multi_view_tool), "test.propose": (spec("test.propose"), propose_tool)})
    o0 = eng.initial_observation("t")
    assert o0.scene_card["image_policy"]["max_per_batch"] == 4 and o0.scene_card["image_policy"]["max_per_obs"] == 2
    o = eng.execute(_reply(_a(1, "test.multi", {"k": 1}), _a(2, "test.multi", {"k": 2}), _a(3, "test.propose", {})))
    assert len(o.images) == 4 and o.batch[2]["not_shown"]
    res = o.batch[2]["result"]
    assert res["image_not_shown"] is True and "\n" not in res["image_not_shown_reason"]
    assert "at most 4 images" in res["image_not_shown_reason"] and "marks were never shown" in res["image_not_shown_reason"]
    assert "image_not_shown" not in o.batch[0]["result"]
    Observation.from_json(o.to_json())


def test_default_scene_card_states_no_image_cap(run_dir):
    for mb in (1, 4):
        pol = engine(run_dir / f"mb{mb}", max_batch=mb).initial_observation("t").scene_card["image_policy"]
        assert set(pol) == {"size"}   # no "max 2 images"


def test_budget_images_left_may_be_null(run_dir):
    eng = engine(run_dir)
    o = eng.initial_observation("t")
    d = json.loads(o.to_json())
    assert d["budget"]["images_left"] is None
    Observation.from_json(d)
    d["budget"]["images_left"] = 3
    Observation.from_json(d)


def test_repeated_failures_never_end_the_run_by_default(run_dir):
    """The same failing action many times in a row: the run goes on (no repeated-failure detection)."""
    eng = engine(run_dir)
    eng.initial_observation("t")
    bad = {"render_id": "r:99", "pixel": [1, 1]}
    for _ in range(5):
        o = eng.execute(_line(_a(1, "select.pick", bad)))
        assert o.error.code == ErrorCode.UNKNOWN_HANDLE and eng.state == S.RUNNING


def test_large_batch_has_no_limit(run_dir):
    """Twenty actions in one reply run (the engine default has no batch-size limit)."""
    eng = engine(run_dir)
    eng.initial_observation("t")
    acts = [_a(i, args={"preset": "top", "focus": [0.1 * i, 0.0, 0.0]}) for i in range(1, 21)]
    o = eng.execute(_reply(*acts))
    assert len(o.batch) == 20 and all(e["status"] == "ok" for e in o.batch)
    assert o.action_id == "a:20"


def test_list_of_dicts_is_a_batch(run_dir):
    """execute() also takes a Python list of action dicts (the host's parsed stdin lines)."""
    eng = engine(run_dir)
    eng.initial_observation("t")
    o = eng.execute([_a(1), _a(2, args={"preset": "front"})])
    assert [e["status"] for e in o.batch] == ["ok", "ok"]
    o = eng.execute([_a(3, args={"preset": "left"})])
    assert o.batch is None and o.status == "ok"
    o = eng.execute([{"tool": "view.preset", "args": {"preset": "top"}, "action_id": "a:9"}])
    assert o.error.code == ErrorCode.INVALID_ENVELOPE
