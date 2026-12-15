"""The fakes are enough to run view.preset -> select.pick -> answer.final through the wire types."""

from dataclasses import replace

import numpy as np
import pytest

from point_cloud_skill.contracts import (
    ActionEnvelope,
    Budget,
    Command,
    ErrorCode,
    Handle,
    HandleCounters,
    ImageRef,
    Ledger,
    LedgerEntry,
    Observation,
    RunState,
    SceneState,
    ViewState,
)
from point_cloud_skill.testing.fakes import FakeRenderer, FakeScene, FakeStore, FakeTool


def test_fake_scene_shape_and_determinism():
    s = FakeScene()
    assert isinstance(s, SceneState)
    assert s.xyz.shape == (1000, 3) and s.xyz.dtype == np.float64 and s.rgb.dtype == np.uint8
    assert s.active.all() and s.rev == 0
    assert np.all(s.xyz[: s.n_floor, 2] == 0.0)  # floor plane z = 0
    for k in range(3):
        assert s.box_ids(k).size == 200 and np.all(s.xyz[s.box_ids(k), 2] > 0)
    assert FakeScene().geometry_fingerprint == s.geometry_fingerprint
    assert FakeScene(seed=1).geometry_fingerprint != s.geometry_fingerprint
    with pytest.raises(ValueError):
        s.xyz[0, 0] = 1.0
    with pytest.raises(ValueError):
        s.active[0] = False


def test_fake_renderer_ids_and_pick():
    s = FakeScene()
    t = FakeTool(s)
    t.call("view.preset", {"preset": "top"})
    rec, im = t.renders[Handle("r", 1)]
    ids, depth = im["ids"], im["depth"]
    H, W = ids.shape
    assert (H, W) == (rec.camera.height, rec.camera.width) == (478, 640)
    assert im["rgb"].shape == (H, W, 3) and depth.dtype == np.float32 and ids.dtype == np.int64
    assert ids[0, 0] == -1 and np.isinf(depth[0, 0])
    assert set(np.unique(ids[ids >= 0])) == set(range(1000))
    r = FakeRenderer()
    for x, y in [(320, 239), (160, 119), (479, 357)]:
        p = r.pick(s, rec, ids, depth, (x, y))
        assert p.status == "exact" and p.point_id == ids[y, x] and p.xyz == tuple(s.xyz[p.point_id])
    assert r.pick(s, rec, ids, depth, (5, 5)).status == "miss"
    # radius: nearest pixel centre wins even when the query pixel is background
    p = r.pick(s, rec, ids, depth, (159, 119), radius_px=2)
    assert p.status == "exact" and p.point_id == ids[119, 160]
    with pytest.raises(ValueError):
        r.pick(s, rec, ids, depth, (640, 0))
    rec2, im2 = r.render(s, rec.camera, Handle("r", 2))
    assert np.array_equal(im2["ids"], ids) and np.array_equal(im2["rgb"], im["rgb"])


def test_fake_store_revisions_and_undo():
    """Membership commands bump membership_rev only; the store allocates handles."""
    st = FakeStore()
    s = st.state
    cmd = Command.create("c:1", "selection.create",
                         {"kind": "sel", "ids": [5, 3, 9], "name": "seed", "provenance": {"tool": "select.save"}}, 0)
    res = st.commit(cmd)
    assert res.ok and res.created == [Handle("sel", 1)] and res.new_rev == 0 and s.rev == 0
    assert s.membership_rev == 1 and s.selections[Handle("sel", 1)].ids.tolist() == [3, 5, 9]
    assert s.selections[Handle("sel", 1)].rev_created == 0
    fp = s.geometry_fingerprint
    # geometry commit: rev bumps, membership_rev does not; a stale expected_rev changes nothing
    dele = st.commit(Command.create("c:2", "points.delete", {"handle": "sel:1"}, 0))
    assert dele.ok and dele.new_rev == 1 and s.rev == 1 and s.membership_rev == 1
    assert not s.active[[3, 5, 9]].any() and s.geometry_fingerprint != fp
    stale = st.commit(Command.create("c:3", "selection.delete", {"handle": "sel:1"}, 0))
    assert not stale.ok and stale.error.code == ErrorCode.STALE_STATE and s.rev == 1
    # undo of a geometry command bumps rev and restores the fingerprint
    undo = st.commit(Command.create("c:4", "undo", {}, 1))
    assert undo.ok and s.rev == 2 and s.active.all() and s.geometry_fingerprint == fp
    # undo of a membership command bumps membership_rev only
    undo2 = st.commit(Command.create("c:5", "undo", {}, 2))
    assert undo2.ok and s.rev == 2 and s.membership_rev == 2 and Handle("sel", 1) not in s.selections
    # handles are never reused
    again = st.commit(Command.create("c:6", "selection.create",
                                     {"kind": "sel", "ids": [1], "name": "b", "provenance": {"tool": "t"}}, 2))
    assert again.created == [Handle("sel", 2)]
    nope = st.commit(Command.create("c:7", "points.transform", {"handle": "sel:2"}, 2))
    assert not nope.ok and nope.error.code == ErrorCode.PRECONDITION_FAILED and s.rev == 2


ACTIONS = [
    '{"protocol":"pch/1","tool":"view.preset",'
    '"args":{"preset":"top","projection":"ortho"}}',
    '{"protocol":"pch/1","tool":"select.pick",'
    '"args":{"render_id":"r:1","pixel":[320,239],"radius_px":0},"memo":"seed on the plan centre"}',
    '{"protocol":"pch/1","tool":"answer.final",'
    '"args":{"answer":"A point near the plan centre was picked.","grounding":[],"confidence":0.3,'
    '"limitations":"Preview was not saved, so the answer is ungrounded."}}',
]


def _observe(tool: FakeTool, counters: HandleCounters, env: ActionEnvelope | None, res, budget_left: int) -> str:
    """Test-local stand-in for the engine's observation builder."""
    s = tool.scene
    images = [ImageRef(i + 1, r.render_id, "clean", r.camera.width, r.camera.height, r.scene_rev,
                       r.camera.projection, r.camera, dict(r.marks)) for i, r in enumerate(res.renders if res else [])]
    ledger = Ledger({h: LedgerEntry(sel.name, int(s.active[sel.ids].sum()), int(sel.ids.size),
                                    s.active_bbox(sel.ids), True) for h, sel in s.selections.items()})
    obs = Observation(
        observation_id=counters.next("o"), action_id=None if env is None else env.action_id,
        run_status=RunState.FINISHED if tool.final_answer else RunState.RUNNING,
        status="ok" if res is None else res.status, scene_rev=s.rev,
        state_changed=False if res is None else res.state_changed, result={} if res is None else res.data,
        created=[] if res is None else res.created, warnings=[] if res is None else res.warnings,
        error=None if res is None else res.error, images=images, view_state=ViewState(tool.camera) if tool.camera
        else ViewState(_initial_camera()), ledger=ledger,
        budget=Budget(budget_left, 10, budget_left == 1, None))
    return obs.to_json()  # schema-validated


def _initial_camera():
    from point_cloud_skill.contracts import Camera
    return Camera("perspective", (-1.0, -1.0, 3.0), (2.0, 1.5, 0.4), (0, 0, 1), 60.0, None)


def _run_episode() -> tuple[list[str], FakeTool]:
    counters = HandleCounters()
    tool = FakeTool(FakeScene(), counters=counters)
    transcript = [_observe(tool, counters, None, None, 4)]
    for i, raw in enumerate(ACTIONS):
        latest = Observation.from_json(transcript[-1]).observation_id.to_json()
        env = replace(ActionEnvelope.from_json(raw), action_id=f"a:{i + 1}", observation_id=latest)  # as the engine
        res = tool.call(env.tool, env.args, env.action_id)
        assert res.status == "ok", res.error
        transcript.append(_observe(tool, counters, env, res, 3 - i))
    return transcript, tool


def test_manual_episode_preset_pick_final():
    transcript, tool = _run_episode()
    o1, o2, o3 = (Observation.from_json(t) for t in transcript[1:])
    assert [str(i.render_id) for i in o1.images] == ["r:1"] and o1.images[0].projection == "ortho"
    assert o2.created == [Handle("prev", 1)] and o2.result["pick_status"] == "exact"
    assert o3.run_status == RunState.FINISHED and tool.final_answer["abstain"] is False
    assert transcript == _run_episode()[0]  # deterministic, byte-identical


def test_fake_tool_errors():
    counters = HandleCounters()
    scene = FakeScene()
    store = FakeStore(scene)
    tool = FakeTool(scene, counters=counters)
    assert tool.call("select.lasso", {}).error.code == ErrorCode.UNKNOWN_TOOL
    assert tool.call("view.preset", {"preset": "top", "zoom": 2}).error.code == ErrorCode.INVALID_ARGS
    assert tool.call("select.pick", {"render_id": "r3", "pixel": [1, 1]}).error.code == ErrorCode.UNKNOWN_HANDLE
    assert tool.call("select.pick", {"render_id": "r:9", "pixel": [1, 1]}).error.code == ErrorCode.UNKNOWN_HANDLE
    tool.call("view.preset", {"preset": "oblique"})
    assert tool.call("select.pick", {"render_id": "r:1", "pixel": [5, 5]}).status == "empty"
    assert tool.call("select.pick", {"render_id": "r:1", "pixel": [700, 5]}).error.code == ErrorCode.INVALID_ARGS
    pick = tool.call("select.pick", {"render_id": "r:1", "pixel": [320, 239]})
    prev = pick.created[0]
    bad = tool.call("answer.final", {"answer": "x", "grounding": [{"handle": str(prev), "role": "target"}],
                                     "confidence": 0.5, "limitations": ""})
    assert bad.error.code == ErrorCode.PRECONDITION_FAILED
    # a human-side commit saves the preview as sel:1; renders stay fresh (membership only)
    ids = tool.previews[prev].tolist()
    saved = store.commit(Command.create("c:1", "selection.create", {"kind": "sel", "ids": ids, "name": "seed",
                                                                    "provenance": {"tool": "select.save"}}, 0))
    assert saved.ok and saved.created == [Handle("sel", 1)]
    assert tool.call("select.pick", {"render_id": "r:1", "pixel": [320, 239]}).status == "ok"
    # a geometry commit on another membership makes the old render stale
    other = store.commit(Command.create("c:2", "selection.create", {"kind": "sel", "ids": [0], "name": "floor pt",
                                                                    "provenance": {"tool": "select.save"}}, 0))
    assert store.commit(Command.create("c:3", "points.delete", {"handle": str(other.created[0])}, 0)).ok
    stale = tool.call("select.pick", {"render_id": "r:1", "pixel": [320, 239]})
    assert stale.error.code == ErrorCode.STALE_RENDER and "view.preset" in stale.error.suggested_tools
    ok = tool.call("answer.final", {"answer": "x", "grounding": [{"handle": "sel:1", "role": "target"}],
                                    "confidence": 0.5, "limitations": "", "abstain": False})
    assert ok.status == "ok" and tool.final_answer["grounding"][0]["handle"] == "sel:1"
    assert tool.call("answer.final", {"answer": "x", "grounding": [{"handle": "sel:3", "role": "target"}],
                                      "confidence": 0.5, "limitations": ""}).error.code == ErrorCode.UNKNOWN_HANDLE


def test_view_preset_focus():
    scene = FakeScene()
    tool = FakeTool(scene)
    r = tool.call("view.preset", {"preset": "front", "focus": [1.0, 1.0, 0.25], "radius_m": 0.5})
    assert r.status == "ok" and r.renders[0].camera.projection == "perspective"
    assert tool.call("view.preset", {"preset": "top", "focus": "sel:7"}).error.code == ErrorCode.UNKNOWN_HANDLE
    assert tool.call("view.preset", {"preset": "top", "focus": "bogus"}).error.code == ErrorCode.UNKNOWN_HANDLE
