"""Fake-backed equivalents of the engine tests in tests/conformance/test_stack_conformance.py (stale render, invalid
action, cancel before commit). Same calls and assertions; FakeStore/FakeRenderer/FakeRegistry stand in for the
store, renderer and tool registry, and ``edit.delete`` stands in for ``edit.transform`` (FakeStore has no transform)."""

from __future__ import annotations

from point_cloud_skill.contracts import Command, ErrorCode, Observation, RunState
from point_cloud_skill.runtime import AutoApprove, Engine
from point_cloud_skill.runtime.fakes import FakeRegistry
from point_cloud_skill.testing.fakes import FakeRenderer, FakeScene, FakeStore


def _engine(run_dir, edit=True):
    return Engine(FakeStore(FakeScene()), FakeRenderer(), FakeRegistry(), run_dir, track="T1", edit=edit,
                  approval_policy=AutoApprove())


def _create_selection(store, ids, name="seed"):
    payload = {"kind": "sel", "ids": [int(i) for i in ids], "name": name, "provenance": {"tool": "select.save"}}
    return store.commit(Command.create("c:create", "selection.create", payload, store.state.rev))


def _geometry_edit(store, handle="sel:1"):
    return store.commit(Command.create("c:delete", "points.delete", {"handle": handle}, store.state.rev))


def test_stale_render_rejected(run_dir):
    eng = _engine(run_dir)
    store = eng.store
    _create_selection(store, [1, 2, 3])
    o0 = eng.initial_observation("conformance")
    o1 = eng.execute({"protocol": "pch/1", "tool": "view.preset", "args": {"preset": "top"}}, actor="script")
    rid = str(o1.images[0].render_id)
    _geometry_edit(store)  # human geometry commit bumps scene_rev (a selection alone would not)
    o2 = eng.execute({"protocol": "pch/1", "tool": "select.pick", "args": {"render_id": rid, "pixel": [320, 239]}}, actor="script")
    assert o2.status == "error" and o2.error.code == ErrorCode.STALE_RENDER and not o2.state_changed


def test_invalid_action(run_dir):
    eng = _engine(run_dir)
    o0 = eng.initial_observation("conformance")
    o1 = eng.execute("I think I should pick the chair", actor="agent")
    assert isinstance(o1, Observation) and o1.status == "error"
    assert o1.error.code in (ErrorCode.INVALID_JSON, ErrorCode.PROSE_OUTSIDE_JSON)
    assert o1.scene_rev == o0.scene_rev and not o1.state_changed


def test_cancel_before_commit(run_dir):
    eng = _engine(run_dir, edit=True)
    o0 = eng.initial_observation("conformance")
    store = eng.store
    _create_selection(store, [1, 2, 3])
    rev = store.state.rev
    eng.request_cancel()
    o1 = eng.execute({"protocol": "pch/1", "tool": "edit.delete", "args": {"handle": "sel:1"}}, actor="script")
    assert store.state.rev == rev and store.state.active.all()
    assert eng.state == RunState.CANCELLED and o1.error is not None and o1.error.code == ErrorCode.CANCELLED
