"""Engine behaviour against the fakes: dispatch, staleness, approvals, cancel/pause, observations."""

from __future__ import annotations

import json
import threading

import numpy as np
import pytest
from rt_helpers import (
    H,
    Actor,
    EventLog,
    bare_render_tool,
    engine,
    gated_tool,
    multi_view_tool,
    propose_tool,
    spec,
)

from point_cloud_skill.contracts import Budget, Command, ErrorCode, EventType, Handle, Observation, RunState
from point_cloud_skill.runtime import EngineError, Hint, IllegalTransition
from point_cloud_skill.runtime.state import RunStateMachine

S = RunState


def _sel(eng, ids, name="seed"):
    """A human selection commit straight to the store (bumps membership_rev only)."""
    payload = {"kind": "sel", "ids": [int(i) for i in ids], "name": name, "provenance": {"tool": "human"}}
    return eng.store.commit(Command.create("c:h", "selection.create", payload, eng.store.state.rev))


def _geometry_commit(eng, handle="sel:1"):
    """A human geometry commit (points.delete) straight to the store (bumps scene_rev)."""
    return eng.store.commit(Command.create("c:g", "points.delete", {"handle": handle}, eng.store.state.rev))


def _valid(o: Observation) -> Observation:
    assert Observation.from_json(o.to_json()) == o
    return o


# ------------------------------------------------------------------------------------------------ lifecycle

def test_initial_observation(run_dir):
    eng = engine(run_dir, edit=False)  # an explicit T1 run without edits (the gating still works when asked for)
    with pytest.raises(EngineError):
        eng.execute(Actor(eng).act("view.preset", {"preset": "top"}))
    o0 = _valid(eng.initial_observation("find the red box"))
    assert str(o0.observation_id) == "o:0" and o0.action_id is None and o0.run_status == S.RUNNING
    card = o0.scene_card
    assert card["scene_id"] == "fake:boxes3" and card["adapter"] == "fake" and card["n_points"] == 1000
    assert card["track"] == "T1" and card["edit"] is False and "edit.delete" not in card["tools_enabled"]
    assert [str(i.render_id) for i in o0.images] == ["r:1"] and o0.view_state.camera == o0.images[0].camera
    with pytest.raises(EngineError):
        eng.initial_observation("again")
    manifest = json.loads((run_dir / "run.json").read_text())
    assert manifest["contracts_version"] == "contracts/0.12" and manifest["config"]["task"] == "find the red box"
    assert manifest["scene"]["geometry_fingerprint"] == eng.store.state.geometry_fingerprint


def test_full_episode_to_answer(run_dir):
    eng = engine(run_dir)
    a = Actor(eng)
    eng.initial_observation("t")
    o1 = _valid(a.run("view.preset", {"preset": "top"}))
    rid = str(o1.images[0].render_id)
    assert rid == "r:2" and (run_dir / "renders" / "r0002_clean.png").exists()
    o2 = _valid(a.run("select.pick", {"render_id": rid, "pixel": [320, 239]}, memo="seed on box"))
    assert o2.created == [Handle("prev", 1)] and o2.ledger.memos[0].source == Handle("o", 1)
    o3 = _valid(a.run("select.save", {"source": "prev:1", "name": "box", "label": "box", "confidence": 0.6}))
    assert o3.created == [Handle("obj", 1)] and o3.state_changed and o3.scene_rev == 0
    assert o3.ledger.handles[Handle("obj", 1)].n_total == 1
    o4 = _valid(a.run("answer.final", {"answer": "a box", "grounding": [{"handle": "obj:1", "role": "target"}],
                                       "confidence": 0.6, "limitations": "single point"}))
    assert o4.status == "ok" and o4.run_status == S.FINISHED and eng.state == S.FINISHED
    answer = json.loads((run_dir / "artifacts" / "answer.json").read_text())
    assert answer["abstain"] is False and answer["grounding"][0]["handle"] == "obj:1"
    ids = np.load(run_dir / answer["grounding"][0]["point_ids"])
    assert ids.tolist() == eng.store.state.objects[Handle("obj", 1)].ids.tolist()
    assert eng.outcome["outcome"] == "answer"
    after = a.run("view.preset", {"preset": "top"})
    assert after.error.code == ErrorCode.PRECONDITION_FAILED


def test_handle_counters_and_render_ids(run_dir):
    eng = engine(run_dir)
    a = Actor(eng)
    eng.initial_observation("t")
    rids = [str(a.run("view.preset", {"preset": p}).images[0].render_id) for p in ("top", "front", "left")]
    assert rids == ["r:2", "r:3", "r:4"] and str(eng.latest_observation) == "o:3"
    assert eng.counters.to_dict() == {"o": 3, "r": 4}


# ------------------------------------------------------------------------------------------------ staleness

def test_geometry_commit_stales_render_but_selection_does_not(run_dir):
    eng = engine(run_dir)
    a = Actor(eng)
    eng.initial_observation("t")
    rid = str(a.run("view.preset", {"preset": "top"}).images[0].render_id)
    assert _sel(eng, [1, 2, 3]).ok and eng.store.state.rev == 0  # selection: membership_rev only
    ok = a.run("select.pick", {"render_id": rid, "pixel": [320, 239]})
    assert ok.status == "ok"
    assert _geometry_commit(eng).ok and eng.store.state.rev == 1
    stale = a.run("select.pick", {"render_id": rid, "pixel": [320, 239]})
    assert stale.error.code == ErrorCode.STALE_RENDER and not stale.state_changed and stale.scene_rev == 1
    assert stale.error.suggested_tools == ["view.preset", "view.set"]


def test_proposal_and_preview_staleness(run_dir):
    eng = engine(run_dir, extra={"test.propose": (spec("test.propose", effects="view"), propose_tool)})
    a = Actor(eng)
    eng.initial_observation("t")
    o = a.run("test.propose")
    assert o.images[0].variant == "marked" and o.images[0].marks[1] == Handle("ps", 1, "c", 1)
    assert o.view_state.proposal_set == Handle("ps", 1) and (run_dir / "artifacts" / "ps_1.npz").exists()
    rid = str(o.images[0].render_id)
    pick = a.run("select.pick", {"render_id": rid, "pixel": [320, 239]})
    assert pick.status == "ok"
    # a saved selection does not make the proposal set stale
    s = a.run("select.save", {"source": "ps:1/c:1", "name": "red box"})
    assert s.status == "ok" and s.created == [Handle("sel", 1)]
    assert a.run("select.save", {"source": "ps:1/c:9", "name": "x"}).error.code == ErrorCode.UNKNOWN_HANDLE
    assert _geometry_commit(eng).ok
    assert a.run("select.save", {"source": "ps:1/c:2", "name": "x"}).error.code == ErrorCode.STALE_PROPOSAL
    assert a.run("select.save", {"source": "prev:1", "name": "x"}).error.code == ErrorCode.STALE_STATE


def test_preview_expires_after_three_actions(run_dir):
    eng = engine(run_dir)
    a = Actor(eng)
    eng.initial_observation("t")
    rid = str(a.run("view.preset", {"preset": "top"}).images[0].render_id)
    assert a.run("select.pick", {"render_id": rid, "pixel": [320, 239]}).created == [Handle("prev", 1)]  # action 2
    # actions 3, 4 and 5 may still use prev:1
    a.run("view.preset", {"preset": "front"})
    a.run("view.preset", {"preset": "left"})
    assert a.run("view.preset", {"preset": "top", "focus": "prev:1"}).status == "ok"  # action 5
    o = a.run("select.save", {"source": "prev:1", "name": "late"})  # action 6
    assert o.error.code == ErrorCode.UNKNOWN_HANDLE and "expired" in o.error.message


def test_every_action_answers_the_latest_observation(run_dir):
    """No stale-observation check: the engine binds each action to the latest observation and numbers it."""
    eng = engine(run_dir)
    log = EventLog(eng)
    a = Actor(eng)
    eng.initial_observation("t")
    o1 = a.run("view.preset", {"preset": "top"})
    o2 = a.run("view.preset", {"preset": "front"})
    assert (o1.action_id, o2.action_id) == ("a:1", "a:2") and o2.status == "ok"
    proposed = [e for e in log.of("action_proposed")]
    assert [e.action_id for e in proposed] == ["a:1", "a:2"]
    o3 = eng.execute({"tool": "view.preset", "args": {"preset": "top"}, "observation_id": "o:0"})
    assert o3.error.code == ErrorCode.INVALID_ENVELOPE and "observation_id" in o3.error.message
    assert not any(e.payload.get("code") == "STALE_OBSERVATION" for e in log.of("warning"))


def test_engine_defaults_enable_everything(run_dir):
    """Default engine: track T2, edits on and auto-approved, unlimited batches, no repeated-failure end."""
    from point_cloud_skill.runtime import Engine
    from point_cloud_skill.runtime.approval import AutoApprove
    from point_cloud_skill.runtime.fakes import FakeRegistry
    from point_cloud_skill.testing.fakes import FakeRenderer, FakeScene, FakeStore

    eng = Engine(FakeStore(FakeScene()), FakeRenderer(), FakeRegistry(), run_dir)
    assert (eng.track, eng.edit, eng.max_batch, eng.repeated_failure_ends_run) == ("T2", True, None, False)
    assert isinstance(eng.approval_policy, AutoApprove)
    assert set(eng.tools_enabled) == set(eng.specs)
    eng.initial_observation("t")
    for _ in range(3):
        o = eng.execute({"tool": "select.save", "args": {"source": "sel:7", "name": "x"}})
        assert o.error.code == ErrorCode.UNKNOWN_HANDLE and eng.state == S.RUNNING
    assert o.budget.requests_left > 0 and not o.budget.must_finalize and o.budget.warn is None


def test_invalid_actions_never_change_state(run_dir):
    eng = engine(run_dir)
    eng.initial_observation("t")
    for raw in ["I think I should pick the chair", "{", '{"protocol":"pch/1"}', b"\xff\xfe", 42, None]:
        o = _valid(eng.execute(raw, actor="agent"))
        assert o.status == "error" and not o.state_changed and o.scene_rev == 0
        assert o.error.code in (ErrorCode.INVALID_JSON, ErrorCode.PROSE_OUTSIDE_JSON, ErrorCode.INVALID_ENVELOPE)


def test_identical_actions_run_each_time(run_dir):
    """Nothing is cached by action: the same action sent twice runs twice and gets two action IDs."""
    eng = engine(run_dir)
    a = Actor(eng)
    eng.initial_observation("t")
    act = a.act("view.preset", {"preset": "top"})
    o1 = eng.execute(act)
    o2 = eng.execute(json.dumps(act))
    assert o2 is not o1 and eng.tools.calls.count("view.preset") == 3  # o:0 + two executions
    assert (o1.action_id, o2.action_id) == ("a:1", "a:2")


def test_repeated_failure_ends_run(run_dir):
    """Opt-in only (``repeated_failure_ends_run=True``); the default never ends a run."""
    eng = engine(run_dir, repeated_failure_ends_run=True)
    log = EventLog(eng)
    a = Actor(eng)
    eng.initial_observation("t")
    assert a.run("measure.box", {}).error.code == ErrorCode.UNKNOWN_TOOL
    assert a.run("view.preset", {"preset": "top"}).status == "ok"  # success resets
    assert a.run("select.save", {"source": "sel:7", "name": "x"}).error.code == ErrorCode.UNKNOWN_HANDLE
    o = a.run("select.save", {"source": "sel:7", "name": "x"})  # same tool+args+code, fresh action_id
    assert o.error.code == ErrorCode.REPEATED_FAILURE and o.run_status == S.FINISHED
    assert log.of("run_finished")[-1].payload["outcome"] == "no_answer"
    assert log.of("run_finished")[-1].payload["reason"] == "REPEATED_FAILURE"


def test_tool_not_in_track_and_t0(run_dir):
    eng = engine(run_dir, edit=False)
    eng.initial_observation("t")
    assert Actor(eng).run("edit.delete", {"handle": "sel:1"}).error.code == ErrorCode.TOOL_NOT_IN_TRACK
    eng0 = engine(run_dir / "t0", track="T0", extra={"test.propose": (spec("test.propose", tracks=frozenset(
        {"T1", "T2"})), propose_tool)})
    eng0.initial_observation("t")
    assert Actor(eng0).run("test.propose").error.code == ErrorCode.TOOL_NOT_IN_TRACK


# ------------------------------------------------------------------------------------------------ approvals

def test_auto_deny_and_auto_approve(run_dir):
    eng = engine(run_dir, approval="deny")
    eng.initial_observation("t")
    _sel(eng, [0, 1, 2])
    o = Actor(eng).run("edit.delete", {"handle": "sel:1"})
    assert o.error.code == ErrorCode.APPROVAL_DENIED and eng.store.state.rev == 0 and eng.store.state.active.all()
    eng2 = engine(run_dir / "ok", approval="approve")
    log = EventLog(eng2)
    eng2.initial_observation("t")
    _sel(eng2, [0, 1, 2])
    o2 = Actor(eng2).run("edit.delete", {"handle": "sel:1"})
    assert o2.status == "ok" and o2.scene_rev == 1 and not eng2.store.state.active[[0, 1, 2]].any()
    req = log.of("approval_requested")[0].payload
    assert req["kind"] == "points.delete" and req["expected_rev"] == 0 and req["membership_rev"] == 1
    assert len(req["payload_hash"]) == 64 and (run_dir / "ok" / "snapshots" / "rev_0000.npz").exists()
    done = log.of("action_completed")[-1].payload
    assert done["commits"][0]["command"]["kind"] == "points.delete" and done["commits"][0]["result"]["ok"]


def test_ask_human_resolved_synchronously_by_subscriber(run_dir):
    eng = engine(run_dir, approval="ask")
    log = EventLog(eng)
    log.hooks[EventType.APPROVAL_REQUESTED] = lambda ev: eng.resolve_approval(ev.payload["token"], True)
    eng.initial_observation("t")
    _sel(eng, [5])
    o = Actor(eng).run("edit.delete", {"handle": "sel:1"})
    assert o.status == "ok" and eng.store.state.rev == 1
    states = [(e.payload["from"], e.payload["to"]) for e in log.of("run_state")]
    assert ("RUNNING", "WAITING_FOR_APPROVAL") in states and ("WAITING_FOR_APPROVAL", "RUNNING") in states
    assert eng.resolve_approval(log.of("approval_requested")[0].payload["token"], True) is False  # already used


def test_ask_human_from_another_thread_and_timeout(run_dir):
    eng = engine(run_dir, approval="ask", timeout_s=5.0)
    log = EventLog(eng)
    eng.initial_observation("t")
    _sel(eng, [5])
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("o", Actor(eng).run("edit.delete", {"handle": "sel:1"})))
    t.start()
    tok = log.wait_for("approval_requested").payload["token"]
    assert eng.state == S.WAITING_FOR_APPROVAL and eng.pending_approvals == [tok]
    assert eng.resolve_approval(tok, False) is True
    t.join(5)
    assert out["o"].error.code == ErrorCode.APPROVAL_DENIED and eng.state == S.RUNNING
    eng2 = engine(run_dir / "timeout", approval="ask", timeout_s=0.05)
    eng2.initial_observation("t")
    _sel(eng2, [5])
    o = Actor(eng2).run("edit.delete", {"handle": "sel:1"})
    assert o.error.code == ErrorCode.APPROVAL_REQUIRED and eng2.store.state.rev == 0


@pytest.mark.parametrize("intervening", ["membership", "geometry"])
def test_approval_token_voided_by_intervening_human_commit(run_dir, intervening):
    eng = engine(run_dir, approval="ask")
    log = EventLog(eng)
    eng.initial_observation("t")
    _sel(eng, [5, 6])        # sel:1, the target
    _sel(eng, [7])           # sel:2
    result = {}

    def on_request(ev):
        if intervening == "membership":
            eng.commit_human("selection.create", {"kind": "sel", "ids": [9], "name": "h",
                                                  "provenance": {"tool": "gui"}})
        else:
            eng.commit_human("points.delete", {"handle": "sel:2"})
        result["accepted"] = eng.resolve_approval(ev.payload["token"], True)

    log.hooks[EventType.APPROVAL_REQUESTED] = on_request
    rev_before = eng.store.state.rev
    o = Actor(eng).run("edit.delete", {"handle": "sel:1"})
    assert result["accepted"] is False
    assert o.error.code == ErrorCode.STALE_STATE and "voided" in o.error.message
    assert eng.store.state.active[[5, 6]].all()  # the destructive command never committed
    assert eng.store.state.rev == rev_before + (1 if intervening == "geometry" else 0)
    assert log.of("approval_resolved")[-1].payload["accepted"] is False


# ------------------------------------------------------------------------------------------------ cancel / pause

def test_cancel_during_slow_tool_leaves_scene_unchanged(run_dir):
    started, proceed = threading.Event(), threading.Event()
    eng = engine(run_dir, extra={"test.slow_delete": (
        spec("test.slow_delete", {"handle": H}, ("handle",), effects="destructive"), gated_tool(started, proceed))})
    log = EventLog(eng)
    eng.initial_observation("t")
    _sel(eng, [1, 2, 3])
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("o", Actor(eng).run("test.slow_delete", {"handle": "sel:1"})))
    t.start()
    assert started.wait(5)
    assert eng.request_cancel() == S.CANCEL_REQUESTED
    proceed.set()
    t.join(5)
    o = out["o"]
    assert o.error.code == ErrorCode.CANCELLED and not o.state_changed
    assert eng.store.state.rev == 0 and eng.store.state.active.all() and eng.state == S.CANCELLED
    assert o.run_status == S.CANCELLED and log.of("run_finished")[-1].payload["outcome"] == "cancelled"
    assert not log.of("approval_requested")  # checked before the approval request too
    assert Actor(eng).run("view.preset", {"preset": "top"}).error.code == ErrorCode.CANCELLED


def test_cancel_while_waiting_for_approval(run_dir):
    eng = engine(run_dir, approval="ask", timeout_s=5.0)
    log = EventLog(eng)
    eng.initial_observation("t")
    _sel(eng, [1])
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("o", Actor(eng).run("edit.delete", {"handle": "sel:1"})))
    t.start()
    log.wait_for("approval_requested")
    eng.request_cancel()
    t.join(5)
    assert out["o"].error.code == ErrorCode.CANCELLED and eng.state == S.CANCELLED and eng.store.state.rev == 0


def test_late_tool_result_never_applies_to_newer_revision(run_dir):
    started, proceed = threading.Event(), threading.Event()
    eng = engine(run_dir, extra={"test.slow_save": (
        spec("test.slow_save", {}, effects="selection"),
        gated_tool(started, proceed, "selection.create",
                   lambda a: {"kind": "sel", "ids": [1], "name": "late", "provenance": {"tool": "t"}}))})
    eng.initial_observation("t")
    _sel(eng, [400])
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("o", Actor(eng).run("test.slow_save")))
    t.start()
    assert started.wait(5)
    assert eng.commit_human("points.delete", {"handle": "sel:1"}).ok  # geometry moves on under the tool
    proceed.set()
    t.join(5)
    assert out["o"].error.code == ErrorCode.STALE_STATE and Handle("sel", 2) not in eng.store.state.selections


def test_pause_between_actions(run_dir):
    started, proceed = threading.Event(), threading.Event()
    eng = engine(run_dir, extra={"test.slow_save": (
        spec("test.slow_save", {}, effects="selection"),
        gated_tool(started, proceed, "selection.create",
                   lambda a: {"kind": "sel", "ids": [1], "name": "s", "provenance": {"tool": "t"}}))})
    eng.initial_observation("t")
    a = Actor(eng)
    assert eng.request_pause() == S.PAUSED
    o = a.run("view.preset", {"preset": "top"})
    assert o.error.code == ErrorCode.PRECONDITION_FAILED and o.run_status == S.PAUSED
    assert eng.resume() == S.RUNNING
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("o", a.run("test.slow_save")))
    t.start()
    assert started.wait(5)
    assert eng.request_pause() == S.PAUSE_REQUESTED
    proceed.set()
    t.join(5)
    assert out["o"].status == "ok" and out["o"].run_status == S.PAUSED and eng.state == S.PAUSED
    eng.resume()
    eng.finish("no_answer", "budget")
    assert eng.state == S.FINISHED
    with pytest.raises(IllegalTransition):
        eng.request_pause()


def test_state_machine_rejects_illegal_transitions():
    sm = RunStateMachine()
    for bad in (S.FINISHED, S.PAUSED, S.WAITING_FOR_APPROVAL, S.CANCELLED):
        with pytest.raises(IllegalTransition):
            sm.to(bad)
    sm.to(S.RUNNING)
    sm.to(S.CANCEL_REQUESTED)
    with pytest.raises(IllegalTransition):
        sm.to(S.RUNNING)
    sm.to(S.CANCELLED)
    assert sm.terminal and not sm.can(S.RUNNING)


# ------------------------------------------------------------------------------------------------ observations

def test_human_input_with_hint_delivered_once(run_dir):
    eng = engine(run_dir)
    a = Actor(eng)
    o0 = eng.initial_observation("t")
    rec = {"camera": o0.view_state.camera.to_dict(), "render_id": "r:1"}
    entry = eng.inject_human("the red box is this one", Hint(point_ids=[402, 400, 401], view_record=rec))
    assert entry["hint"]["n_points"] == 3 and entry["hint"]["view_record"]["scene_rev"] == 0
    assert np.load(run_dir / entry["hint"]["point_ids_artifact"]).tolist() == [400, 401, 402]
    o1 = _valid(a.run("view.preset", {"preset": "top"}))
    assert o1.human_input[0]["text"] == "the red box is this one" and "hint" in o1.human_input[0]
    assert a.run("view.preset", {"preset": "top"}).human_input is None
    eng.inject_human("now look left")
    u = _valid(eng.unsolicited_observation())
    assert u.action_id is None and u.human_input[0]["text"] == "now look left"


def test_stale_hint_rejected_and_nothing_queued(run_dir):
    """A hint whose view_record.scene_rev is not the current scene_rev raises ValueError and queues nothing (no
    artifact, no human_input event)."""
    eng = engine(run_dir)
    o0 = eng.initial_observation("t")
    rec = {"camera": o0.view_state.camera.to_dict(), "render_id": "r:1", "scene_rev": 0}
    assert _sel(eng, [5]).ok and _geometry_commit(eng).ok and eng.store.state.rev == 1
    log = EventLog(eng)
    with pytest.raises(ValueError, match="stale hint"):
        eng.inject_human("this one", Hint(point_ids=[400], view_record=rec))
    assert eng.human_pending == 0 and log.events == [] and not list((run_dir / "artifacts").glob("hint_*"))
    fresh = eng.inject_human("this one", Hint(point_ids=[400], view_record=dict(rec, scene_rev=1)))
    assert fresh["hint"]["view_record"]["scene_rev"] == 1 and eng.human_pending == 1


def test_engine_refuses_a_used_run_dir(run_dir):
    """Engine.__init__ raises EngineError when run_dir/events.jsonl exists."""
    eng = engine(run_dir)
    eng.initial_observation("t")
    eng.close()
    assert (run_dir / "events.jsonl").exists()
    before = (run_dir / "events.jsonl").read_bytes()
    with pytest.raises(EngineError, match="events.jsonl"):
        engine(run_dir)
    assert (run_dir / "events.jsonl").read_bytes() == before
    manifest = json.loads((run_dir / "run.json").read_text())
    assert manifest["config"]["mark_permutation_seed"] is None


def test_image_policy_marked_first_and_capped(run_dir):
    eng = engine(run_dir, extra={"test.multi": (spec("test.multi", effects="view"), multi_view_tool)})
    eng.initial_observation("t")
    o = _valid(Actor(eng).run("test.multi"))   # no cap by default, marked first
    assert [i.variant for i in o.images] == ["marked", "highlight", "clean"] and [i.index for i in o.images] == [1, 2, 3]
    from point_cloud_skill.runtime import ImagePolicy

    eng = engine(run_dir / "capped", image_policy=ImagePolicy(max_per_obs=2),
                 extra={"test.multi": (spec("test.multi", effects="view"), multi_view_tool)})
    eng.initial_observation("t")
    o = _valid(Actor(eng).run("test.multi"))   # an explicit cap still works
    assert [i.variant for i in o.images] == ["marked", "highlight"] and [i.index for i in o.images] == [1, 2]


def test_budget_hook_and_unregistered_render(run_dir):
    eng = engine(run_dir, budget_hook=lambda e: Budget(3, 0, False, "LOW_BUDGET"),
                 extra={"test.bare": (spec("test.bare", effects="view"), bare_render_tool)})
    o0 = eng.initial_observation("t")
    assert o0.budget.requests_left == 3 and o0.images == [] and o0.scene_card["budget"] == {"requests": 3,
                                                                                            "images": 0}
    o = Actor(eng).run("test.bare")
    assert o.status == "ok" and o.images == [] and o.budget.warn == "LOW_BUDGET"
    # o:0 had no image budget, so the initial view refused (BUDGET_EXHAUSTED) and the bare render is r:1
    assert Handle("r", 1) in eng.renders and eng.renders[Handle("r", 1)].record.variants["clean"]


def test_tool_exceptions_become_internal_and_partial_commits_roll_back(run_dir):
    def boom(args, ctx):
        raise RuntimeError("kaboom")

    def half(args, ctx):
        ctx.submit("selection.create", {"kind": "sel", "ids": [1], "name": "a", "provenance": {"tool": "t"}})
        ctx.submit("selection.delete", {"handle": "sel:99"})  # store rejects: PRECONDITION_FAILED
        raise AssertionError("unreachable")

    eng = engine(run_dir, extra={"test.boom": (spec("test.boom"), boom),
                                 "test.half": (spec("test.half", effects="selection"), half)})
    log = EventLog(eng)
    eng.initial_observation("t")
    a = Actor(eng)
    o = a.run("test.boom")
    assert o.error.code == ErrorCode.INTERNAL and log.of("error")
    o = a.run("test.half")
    assert o.error.code == ErrorCode.PRECONDITION_FAILED and not eng.store.state.selections
    assert any(e.payload.get("code") == "ROLLBACK" for e in log.of("warning"))


def test_ledger_reports_deleted_handles_invalid(run_dir):
    eng = engine(run_dir)
    eng.initial_observation("t")
    _sel(eng, [1, 2])
    a = Actor(eng)
    assert a.run("view.preset", {"preset": "top"}).ledger.handles[Handle("sel", 1)].valid
    eng.commit_human("selection.delete", {"handle": "sel:1"})
    e = a.run("view.preset", {"preset": "top"}).ledger.handles[Handle("sel", 1)]
    assert not e.valid and e.n_total == 0


def test_command_committed_event_for_every_actor(run_dir):
    """One command_committed event per successful store commit (agent and human)."""
    eng = engine(run_dir, edit=True)
    log = EventLog(eng)
    a = Actor(eng)
    eng.initial_observation("t")
    rid = str(a.run("view.preset", {"preset": "top"}).images[0].render_id)
    prev = str(a.run("select.pick", {"render_id": rid, "pixel": [320, 239]}).created[0])
    assert a.run("select.save", {"source": prev, "name": "seed"}).status == "ok"
    res = eng.commit_human("selection.create", {"kind": "sel", "ids": [1, 2], "name": "h",
                                                "provenance": {"tool": "human"}})
    assert res.ok
    ev = [e for e in log.events if e.type == EventType.COMMAND_COMMITTED]
    assert [e.payload["actor"] for e in ev] == ["script", "human"]  # the action's actor (Actor helper uses actor="script")
    assert ev[0].action_id is not None and ev[1].action_id is None
    assert [e.payload["command"]["kind"] for e in ev] == ["selection.create", "selection.create"]
    assert ev[-1].payload["scene_rev"] == 0 and ev[-1].payload["membership_rev"] == 2
