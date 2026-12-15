"""Synthetic headless conformance of the whole stack.

load -> render -> pick -> save selection -> transform -> render -> undo, plus an overlapping-point fixture, a stale
render, an invalid action and cancel before commit. Written against the public APIs of the scene store, the
renderer, the engine and the tool registry; the helpers below mark where command payload shapes are assumed.
"""

from __future__ import annotations

import numpy as np
import pytest

from point_cloud_skill.contracts import Command, ErrorCode, Handle, Observation, RunState




# ---------------------------------------------------------------- helpers (real APIs, imported lazily)

def _store(name: str = "boxes3"):
    from point_cloud_skill.scene import SceneStore, fixtures

    return SceneStore(fixtures.make(name), seed=0)


def _render(state, preset: str = "top", projection: str = "ortho"):
    from point_cloud_skill.render import Renderer, RenderOpts, cameras

    cam = cameras.preset(state, preset, projection, None, None)
    rec, images = Renderer(width=640, height=478).render(state, cam, RenderOpts())
    return rec, images


def _pick(rec, images, pixel, radius_px=0, state=None):
    from point_cloud_skill.render import pick

    # ``state`` lets the exact path return the point's true xyz (not the unprojected pixel centre).
    return pick(rec, images["ids"], images["depth"], pixel, radius_px, state=state)


def _foreground_pixel(images) -> tuple[int, int]:
    ys, xs = np.nonzero(images["ids"] >= 0)
    i = len(ys) // 2
    return int(xs[i]), int(ys[i])


def _create_selection(store, ids, name="seed"):
    # Store payload (point_cloud_skill/scene/store.py): selection.create carries the kind, ids, name and provenance.
    # The store allocates the handle and returns it in CommitResult.created.
    payload = {"kind": "sel", "ids": [int(i) for i in ids], "name": name, "provenance": {"tool": "select.save"}}
    return store.commit(Command.create("c:create", "selection.create", payload, store.state.rev))


def _transform(store, handle="sel:1", translate=(0.5, 0.0, 0.0)):
    payload = {"handle": handle, "translate": list(translate), "rotate_z_deg": 0.0}
    return store.commit(Command.create("c:transform", "points.transform", payload, store.state.rev))


def _undo(store):
    return store.commit(Command.create("c:undo", "undo", {}, store.state.rev))


def _engine(run_dir, edit=True):
    from point_cloud_skill.render import Renderer
    from point_cloud_skill.runtime import AutoApprove, Engine
    from point_cloud_skill.tools import ToolRegistry

    return Engine(_store(), Renderer(width=640, height=478), ToolRegistry.default("T1", edit), run_dir,
                  track="T1", edit=edit, approval_policy=AutoApprove())


# ---------------------------------------------------------------- the sequence

def test_load():
    s = _store().state
    assert s.rev == 0 and len(s.geometry_fingerprint) == 64
    assert s.xyz.dtype == np.float64 and s.active.all()
    with pytest.raises(ValueError):
        s.xyz[0, 0] = 1.0


def test_render():
    s = _store().state
    rec, images = _render(s)
    assert rec.scene_rev == s.rev and rec.camera.projection == "ortho"
    assert images["ids"].shape == images["depth"].shape == (478, 640)
    assert images["ids"].dtype == np.int64 and images["depth"].dtype == np.float32
    assert images["rgb"].shape == (478, 640, 3) and images["rgb"].dtype == np.uint8
    assert (images["ids"] >= 0).any() and np.isinf(images["depth"][images["ids"] < 0]).all()


def test_pick():
    s = _store().state
    rec, images = _render(s)
    x, y = _foreground_pixel(images)
    p = _pick(rec, images, (x, y), state=s)
    assert p.status == "exact" and p.point_id == images["ids"][y, x]
    assert np.allclose(p.xyz, s.xyz[p.point_id])
    bg = np.argwhere(images["ids"] < 0)
    if len(bg):
        assert _pick(rec, images, (int(bg[0][1]), int(bg[0][0]))).status == "miss"


def test_save_selection():
    store = _store()
    res = _create_selection(store, [1, 2, 3])
    # a selection bumps membership_rev, never scene_rev
    assert res.ok and res.created == [Handle("sel", 1)]
    assert res.new_rev == 0 and store.state.rev == 0 and store.state.membership_rev == 1
    sel = store.state.selections[Handle("sel", 1)]
    assert sel.ids.tolist() == [1, 2, 3] and sel.rev_created == 0
    assert store.state.geometry_fingerprint == _store().state.geometry_fingerprint  # selections don't change it


def test_transform():
    store = _store()
    ids = np.arange(10, 20)
    _create_selection(store, ids)
    before = store.state.xyz[ids].copy()
    fp = store.state.geometry_fingerprint
    res = _transform(store)
    assert res.ok and res.new_rev == 1 and Handle("sel", 1) in res.affected_selections
    assert np.allclose(store.state.xyz[ids], before + [0.5, 0.0, 0.0])
    assert store.state.geometry_fingerprint != fp


def test_render_after_transform():
    store = _store()
    rec0, _ = _render(store.state)
    _create_selection(store, np.arange(10, 20))
    _transform(store)
    rec1, _ = _render(store.state)
    assert rec1.scene_rev == store.state.rev != rec0.scene_rev


def test_undo():
    store = _store()
    ids = np.arange(10, 20)
    _create_selection(store, ids)
    before, fp = store.state.xyz.copy(), store.state.geometry_fingerprint
    _transform(store)
    res = _undo(store)
    assert res.ok and store.state.rev == 2 and store.state.membership_rev == 1
    assert np.array_equal(store.state.xyz, before) and store.state.geometry_fingerprint == fp


def test_overlap_pick_tie_breaks():
    store = _store("overlap")
    rec, images = _render(store.state)
    x, y = _foreground_pixel(images)
    p = _pick(rec, images, (x, y))
    s = store.state
    # coincident points: the smaller ID wins at equal depth
    same = np.flatnonzero(np.all(s.xyz == s.xyz[p.point_id], axis=1))
    assert p.point_id == same.min()


def test_stale_render_rejected(run_dir):
    eng = _engine(run_dir)
    store = eng.store if hasattr(eng, "store") else eng._store
    _create_selection(store, [1, 2, 3])
    o0 = eng.initial_observation("conformance")
    o1 = eng.execute({"protocol": "pch/1", "tool": "view.preset", "args": {"preset": "top"}}, actor="script")
    rid = str(o1.images[0].render_id)
    _transform(store)  # human geometry commit bumps scene_rev (a selection alone would not)
    o2 = eng.execute({"protocol": "pch/1", "tool": "select.pick", "args": {"render_id": rid, "pixel": [320, 239]}},
                     actor="script")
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
    store = eng.store if hasattr(eng, "store") else eng._store
    _create_selection(store, [1, 2, 3])
    rev = store.state.rev
    eng.request_cancel()
    o1 = eng.execute({"protocol": "pch/1", "tool": "edit.transform",
                      "args": {"handle": "sel:1", "translate": [0.5, 0, 0]}}, actor="script")
    assert store.state.rev == rev
    assert eng.state == RunState.CANCELLED or (o1.error is not None and o1.error.code == ErrorCode.CANCELLED)
