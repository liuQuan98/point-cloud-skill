"""SceneStore: revision arithmetic, handles, undo, errors, immutability."""

from __future__ import annotations

import numpy as np
import pytest

from point_cloud_skill.contracts import Command, ErrorCode, Handle, ObjectHypothesis, SceneState
from point_cloud_skill.scene import SceneStore, compute_fingerprint, fixtures

PROV = {"tool": "test"}


def _store(name="boxes3"):
    return SceneStore(fixtures.make(name), seed=0)


def _cmd(store, kind, payload, cid="c", rev=None):
    return Command.create(cid, kind, payload, store.state.rev if rev is None else rev)


def _create(store, ids, kind="sel", name="s", **extra):
    payload = {"kind": kind, "ids": [int(i) for i in ids], "name": name, "provenance": PROV, **extra}
    return store.commit(_cmd(store, "selection.create", payload))


def _snapshot_state(store):
    s = store.state
    return (s.rev, s.membership_rev, s.geometry_fingerprint, s.xyz.copy(), s.active.copy(),
            dict(s.selections), dict(s.objects), len(store.history), store.undo_depth)


def _same(a, b):
    assert a[:3] == b[:3]
    assert np.array_equal(a[3], b[3]) and np.array_equal(a[4], b[4])
    assert a[5] == b[5] and a[6] == b[6] and a[7:] == b[7:]


# ------------------------------------------------------------------ revisions


def test_membership_commands_bump_membership_rev_only():
    st = _store()
    fp = st.state.geometry_fingerprint
    steps = [
        ("selection.create", {"kind": "sel", "ids": [1, 2, 3], "name": "a", "provenance": PROV}),
        ("selection.rename", {"handle": "sel:1", "name": "b"}),
        ("object.label", {"handle": "sel:1", "label": "chair", "confidence": 0.7}),
        ("object.label", {"handle": "obj:1", "label": "stool", "confidence": 0.4, "evidence": ["r:2"]}),
        ("selection.delete", {"handle": "sel:1"}),
    ]
    for i, (kind, payload) in enumerate(steps, start=1):
        r = st.commit(_cmd(st, kind, payload))
        assert r.ok, r.error
        assert r.new_rev == 0 and st.state.rev == 0 and st.state.membership_rev == i
        assert r.affected_selections == []
    assert st.state.geometry_fingerprint == fp
    for i in range(len(steps)):
        r = st.commit(_cmd(st, "undo", {}))
        assert r.ok and r.new_rev == 0 and st.state.rev == 0
        assert st.state.membership_rev == len(steps) + i + 1
    assert not st.state.selections and not st.state.objects


def test_geometry_commands_and_undos_bump_rev_only():
    st = _store()
    _create(st, range(3000, 4500))
    m = st.state.membership_rev
    r = st.commit(_cmd(st, "points.transform", {"handle": "sel:1", "translate": [0.1, 0, 0]}))
    assert r.ok and r.new_rev == 1 == st.state.rev and st.state.membership_rev == m
    r = st.commit(_cmd(st, "points.delete", {"handle": "sel:1"}))
    assert r.ok and r.new_rev == 2 == st.state.rev and st.state.membership_rev == m
    for want in (3, 4):
        r = st.commit(_cmd(st, "undo", {}))
        assert r.ok and r.new_rev == want == st.state.rev and st.state.membership_rev == m


@pytest.mark.parametrize("kind, payload", [
    ("selection.create", {"kind": "sel", "ids": [5], "name": "x", "provenance": PROV}),
    ("selection.delete", {"handle": "sel:1"}),
    ("selection.rename", {"handle": "sel:1", "name": "y"}),
    ("object.label", {"handle": "sel:1", "label": "box", "confidence": 1.0}),
    ("points.transform", {"handle": "sel:1", "translate": [1, 0, 0]}),
    ("points.delete", {"handle": "sel:1"}),
    ("undo", {}),
])
def test_stale_expected_rev_rejected_for_every_kind(kind, payload):
    st = _store()
    _create(st, range(3000, 3100))
    st.commit(_cmd(st, "points.transform", {"handle": "sel:1", "translate": [0, 0, 0.1]}))  # rev 1
    before = _snapshot_state(st)
    for stale in (0, 2):
        r = st.commit(_cmd(st, kind, payload, rev=stale))
        assert not r.ok and r.error.code == ErrorCode.STALE_STATE and r.error.retryable
        assert r.new_rev == 1
        _same(before, _snapshot_state(st))


def test_membership_commit_does_not_stale_expected_rev():
    """A membership commit leaves rev unchanged, so a command prepared before it still applies."""
    st = _store()
    _create(st, range(3000, 3100))
    cmd = _cmd(st, "points.delete", {"handle": "sel:1"})
    assert _create(st, [1, 2]).ok
    assert st.commit(cmd).ok


# ------------------------------------------------------------------ handles


def test_store_allocates_handles_never_reused():
    st = _store()
    assert _create(st, [1]).created == [Handle("sel", 1)]
    assert _create(st, [2]).created == [Handle("sel", 2)]
    r = _create(st, [3], kind="obj", label="box", confidence=0.5)
    assert r.created == [Handle("obj", 1)]
    o = st.state.objects[Handle("obj", 1)]
    assert isinstance(o, ObjectHypothesis) and o.label == "box" and o.confidence == 0.5 and o.evidence == ()
    st.commit(_cmd(st, "undo", {}))  # removes obj:1
    st.commit(_cmd(st, "selection.delete", {"handle": "sel:2"}))
    st.commit(_cmd(st, "undo", {}))  # sel:2 comes back with the same handle
    assert Handle("sel", 2) in st.state.selections
    assert _create(st, [4]).created == [Handle("sel", 3)]
    assert _create(st, [4], kind="obj", label="x", confidence=1).created == [Handle("obj", 2)]


def test_selection_fields_and_rev_created():
    st = _store()
    _create(st, range(3000, 3010))
    st.commit(_cmd(st, "points.transform", {"handle": "sel:1", "translate": [1, 0, 0]}))
    r = _create(st, [7, 3, 3, 5], name="later")
    sel = st.state.selections[r.created[0]]
    assert sel.ids.tolist() == [3, 5, 7] and sel.name == "later" and sel.rev_created == 1
    assert sel.provenance.tool == "test"


def test_object_label_on_sel_creates_obj_and_relabel_in_place():
    st = _store()
    _create(st, [10, 11], name="seat")
    r = st.commit(_cmd(st, "object.label", {"handle": "sel:1", "label": "chair", "confidence": 0.6,
                                            "evidence": ["r:3"]}))
    assert r.ok and r.created == [Handle("obj", 1)]
    o = st.state.objects[Handle("obj", 1)]
    assert o.name == "seat" and o.ids.tolist() == [10, 11] and o.evidence == (Handle("r", 3),)
    assert o.provenance.tool == "object.label" and o.provenance.args == {"source": "sel:1"}
    assert Handle("sel", 1) in st.state.selections  # kept
    r = st.commit(_cmd(st, "object.label", {"handle": "obj:1", "label": "stool", "confidence": 0.3}))
    assert r.ok and r.created == []
    o2 = st.state.objects[Handle("obj", 1)]
    assert (o2.label, o2.confidence, o2.evidence, o2.name) == ("stool", 0.3, (), "seat")
    # the inverse command restores the previous label exactly
    assert st.commit(r.inverse).ok
    assert st.state.objects[Handle("obj", 1)] == o


# ------------------------------------------------------------------ geometry


def test_transform_then_undo_is_exact():
    st = _store()
    ids = np.arange(3000, 4500)
    _create(st, ids)
    xyz0, n0, fp0 = st.state.xyz.copy(), st.state.normals.copy(), st.state.geometry_fingerprint
    r = st.commit(_cmd(st, "points.transform", {"handle": "sel:1", "translate": [0.3, -0.2, 0.05],
                                                "rotate_z_deg": 37.0}))
    assert r.ok and st.state.geometry_fingerprint != fp0
    others = np.setdiff1d(np.arange(st.state.n_points), ids)
    assert np.array_equal(st.state.xyz[others], xyz0[others])
    assert not np.allclose(st.state.xyz[ids], xyz0[ids])
    r = st.commit(_cmd(st, "undo", {}))
    assert r.ok and Handle("sel", 1) in r.affected_selections
    assert np.array_equal(st.state.xyz, xyz0) and np.array_equal(st.state.normals, n0)
    assert st.state.geometry_fingerprint == fp0 == compute_fingerprint(st.state.xyz, st.state.active)


def test_transform_rotation_about_default_pivot_and_normals():
    st = _store()
    ids = np.arange(3000, 4500)  # red box
    _create(st, ids)
    p0 = st.state.xyz[ids].copy()
    c = p0.mean(axis=0)
    n0 = st.state.normals[ids].copy()
    r = st.commit(_cmd(st, "points.transform", {"handle": "sel:1", "rotate_z_deg": 90.0,
                                                "translate": [1.0, 0.0, 0.0]}))
    assert r.ok
    want = np.column_stack([c[0] - (p0[:, 1] - c[1]), c[1] + (p0[:, 0] - c[0]), p0[:, 2]]) + [1.0, 0.0, 0.0]
    assert np.allclose(st.state.xyz[ids], want, atol=1e-12)
    assert np.allclose(st.state.normals[ids], np.column_stack([-n0[:, 1], n0[:, 0], n0[:, 2]]), atol=1e-6)
    # applying the reported inverse returns (numerically) to the start
    assert r.inverse.kind == "points.transform" and r.inverse.expected_rev == 1
    assert st.commit(r.inverse).ok
    assert np.allclose(st.state.xyz[ids], p0, atol=1e-12)


def test_transform_explicit_pivot_and_ego_frame():
    st = _store()
    _create(st, [3000])
    p = st.state.xyz[3000].copy()
    st.commit(_cmd(st, "points.transform", {"handle": "sel:1", "rotate_z_deg": 180.0, "pivot": [0.0, 0.0, 0.0]}))
    assert np.allclose(st.state.xyz[3000], [-p[0], -p[1], p[2]])
    # ego frame with yaw 90: forward (+x in ego) is world +y
    st.commit(_cmd(st, "points.transform", {"handle": "sel:1", "translate": [1.0, 0.0, 0.0],
                                            "frame": {"ego": {"position": [0, 0, 0], "yaw_deg": 90.0}}}))
    assert np.allclose(st.state.xyz[3000], [-p[0], -p[1] + 1.0, p[2]])


def test_delete_then_undo_restores_active_and_reports_affected():
    st = _store()
    _create(st, range(3000, 4500), name="red")
    _create(st, range(4400, 4600), name="overlap")
    _create(st, range(6000, 6100), name="disjoint")
    fp0 = st.state.geometry_fingerprint
    r = st.commit(_cmd(st, "points.delete", {"handle": "sel:1"}))
    assert r.ok and r.inverse is None
    assert r.affected_selections == [Handle("sel", 1), Handle("sel", 2)]
    a = st.state.active
    assert not a[3000:4500].any() and a[:3000].all() and a[4500:].all()
    assert st.state.n_points == 7500  # never renumbered
    assert st.state.active_ids("sel:2").tolist() == list(range(4500, 4600))
    r = st.commit(_cmd(st, "undo", {}))
    assert r.ok and r.affected_selections == [Handle("sel", 1), Handle("sel", 2)]
    assert st.state.active.all() and st.state.geometry_fingerprint == fp0


def test_transform_reports_overlapping_selections_and_moves_only_active():
    st = _store()
    _create(st, range(3000, 3010))
    _create(st, range(3005, 3020))
    _create(st, range(3000, 3003))
    st.commit(_cmd(st, "points.delete", {"handle": "sel:3"}))
    before = st.state.xyz.copy()
    r = st.commit(_cmd(st, "points.transform", {"handle": "sel:1", "translate": [0, 0, 1]}))
    assert r.affected_selections == [Handle("sel", 1), Handle("sel", 2)]  # sel:3 is all inactive
    assert np.array_equal(st.state.xyz[3000:3003], before[3000:3003])
    assert np.allclose(st.state.xyz[3003:3010], before[3003:3010] + [0, 0, 1])


def test_undo_bound_is_32():
    st = _store()
    for i in range(40):
        assert _create(st, [i]).ok
    for _ in range(32):
        assert st.commit(_cmd(st, "undo", {})).ok
    r = st.commit(_cmd(st, "undo", {}))
    assert not r.ok and r.error.code == ErrorCode.PRECONDITION_FAILED
    assert sorted(h.n for h in st.state.selections) == list(range(1, 9))


# ------------------------------------------------------------------ errors


@pytest.mark.parametrize("kind, payload, code", [
    ("selection.delete", {"handle": "sel:9"}, ErrorCode.UNKNOWN_HANDLE),
    ("selection.delete", {"handle": "sel:x"}, ErrorCode.UNKNOWN_HANDLE),
    ("points.delete", {"handle": "prev:1"}, ErrorCode.PRECONDITION_FAILED),
    ("points.delete", {"handle": "sel:1", "extra": 1}, ErrorCode.INVALID_ARGS),
    ("points.transform", {"handle": "sel:1", "translate": [1, 2]}, ErrorCode.INVALID_ARGS),
    ("points.transform", {"handle": "sel:1", "frame": "camera:r:1"}, ErrorCode.INVALID_ARGS),
    ("points.transform", {"handle": "sel:1", "rotate_z_deg": "90"}, ErrorCode.INVALID_ARGS),
    ("selection.create", {"kind": "sel", "ids": [], "name": "e", "provenance": PROV}, ErrorCode.INVALID_ARGS),
    ("selection.create", {"kind": "sel", "ids": [7500], "name": "e", "provenance": PROV}, ErrorCode.INVALID_ARGS),
    ("selection.create", {"kind": "sel", "ids": [-1], "name": "e", "provenance": PROV}, ErrorCode.INVALID_ARGS),
    ("selection.create", {"kind": "sel", "ids": [1.5], "name": "e", "provenance": PROV}, ErrorCode.INVALID_ARGS),
    ("selection.create", {"kind": "prev", "ids": [1], "name": "e", "provenance": PROV}, ErrorCode.INVALID_ARGS),
    ("selection.create", {"kind": "sel", "ids": [1], "name": "", "provenance": PROV}, ErrorCode.INVALID_ARGS),
    ("selection.create", {"kind": "sel", "ids": [1], "name": "n"}, ErrorCode.INVALID_ARGS),
    ("selection.create", {"kind": "obj", "ids": [1], "name": "n", "provenance": PROV, "label": "x"},
     ErrorCode.INVALID_ARGS),
    ("object.label", {"handle": "sel:1", "label": "x", "confidence": 1.5}, ErrorCode.INVALID_ARGS),
    ("object.label", {"handle": "sel:1", "label": "x", "confidence": 1, "evidence": ["sel:1"]},
     ErrorCode.INVALID_ARGS),
    ("undo", {"x": 1}, ErrorCode.INVALID_ARGS),
])
def test_bad_commands_fail_cleanly(kind, payload, code):
    st = _store()
    _create(st, range(3000, 3010))
    before = _snapshot_state(st)
    r = st.commit(_cmd(st, kind, payload))
    assert not r.ok and r.error.code == code, r.error
    _same(before, _snapshot_state(st))


def test_preconditions():
    st = _store()
    r = st.commit(_cmd(st, "undo", {}))
    assert not r.ok and r.error.code == ErrorCode.PRECONDITION_FAILED
    _create(st, range(3000, 3010))
    st.commit(_cmd(st, "points.delete", {"handle": "sel:1"}))
    for kind, payload in (("points.delete", {"handle": "sel:1"}), ("points.transform", {"handle": "sel:1"})):
        r = st.commit(_cmd(st, kind, payload))
        assert not r.ok and r.error.code == ErrorCode.PRECONDITION_FAILED


def test_payload_mutated_after_hash_rejected():
    st = _store()
    _create(st, range(3000, 3010))
    cmd = _cmd(st, "points.transform", {"handle": "sel:1", "translate": [0.1, 0, 0]})
    cmd.payload["translate"] = [5.0, 0, 0]  # approval binds the hash; a changed payload must not commit
    before = _snapshot_state(st)
    r = st.commit(cmd)
    assert not r.ok and r.error.code == ErrorCode.INVALID_ARGS
    _same(before, _snapshot_state(st))


# ------------------------------------------------------------------ read side


def test_state_arrays_cannot_be_mutated():
    st = _store()
    _create(st, [1, 2, 3])
    s = st.state
    assert isinstance(s, SceneState)
    for arr in (s.xyz, s.rgb, s.normals, s.active, s.source_index, s.selections[Handle("sel", 1)].ids):
        assert not arr.flags.writeable
        with pytest.raises(ValueError):
            arr[0] = 0
        with pytest.raises(ValueError):
            arr.flags.writeable = True
    with pytest.raises(TypeError):
        s.selections[Handle("sel", 2)] = s.selections[Handle("sel", 1)]  # type: ignore[index]
    with pytest.raises(Exception):
        s.rev = 5  # type: ignore[misc]
    lidar = SceneStore(fixtures.make("sparse_lidar")).state
    assert lidar.rgb is None and lidar.normals is None
    with pytest.raises(ValueError):
        lidar.intensity[0] = 0


def test_old_views_are_stable_snapshots():
    st = _store()
    _create(st, range(3000, 3010))
    v0 = st.state
    xyz0 = v0.xyz.copy()
    st.commit(_cmd(st, "points.transform", {"handle": "sel:1", "translate": [1, 0, 0]}))
    st.commit(_cmd(st, "points.delete", {"handle": "sel:1"}))
    _create(st, [1])
    assert np.array_equal(v0.xyz, xyz0) and v0.active.all() and v0.rev == 0 and len(v0.selections) == 1
    assert st.state is st.state  # cached until the next commit


def test_fingerprint_definition_and_selection_independence():
    st = _store()
    s = st.state
    assert s.geometry_fingerprint == compute_fingerprint(s.xyz, s.active)
    import hashlib
    h = hashlib.sha256(np.ascontiguousarray(s.xyz[s.active]).tobytes() + s.active.tobytes()).hexdigest()
    assert s.geometry_fingerprint == h  # same definition as FakeScene
    _create(st, [1, 2])
    assert st.state.geometry_fingerprint == s.geometry_fingerprint


def test_history_records_successful_commits_only():
    st = _store()
    _create(st, [1])
    st.commit(_cmd(st, "undo", {}, rev=9))  # stale: not recorded
    st.commit(_cmd(st, "undo", {}))
    h = st.history
    assert [r.seq for r in h] == [1, 2] and [r.command.kind for r in h] == ["selection.create", "undo"]
    assert h[0].membership_rev == 1 and h[1].membership_rev == 2
    from point_cloud_skill.scene import CommitRecord
    assert CommitRecord.from_dict(h[0].to_dict()) == h[0]


def test_non_command_rejected():
    st = _store()
    r = st.commit({"kind": "undo"})  # type: ignore[arg-type]
    assert not r.ok and r.error.code == ErrorCode.INVALID_ARGS


def test_fingerprint_with_no_active_points_and_undo_top_kind():
    """Deleting every point must not crash the fingerprint; undo_top_kind peeks."""
    import numpy as np

    from point_cloud_skill.contracts import Command
    from point_cloud_skill.scene import SceneStore, fixtures

    st = SceneStore(fixtures.make("boxes3"), seed=0)
    assert st.undo_top_kind is None
    n = len(st.state.xyz)
    r = st.commit(Command.create("c1", "selection.create", {"kind": "sel", "ids": list(range(n)), "name": "all",
                                                            "provenance": {"tool": "t"}}, 0))
    assert st.undo_top_kind == "selection.create"
    d = st.commit(Command.create("c2", "points.delete", {"handle": str(r.created[0])}, 0))
    assert d.ok and not np.asarray(st.state.active).any() and len(st.state.geometry_fingerprint) == 64
    assert st.undo_top_kind == "points.delete"
