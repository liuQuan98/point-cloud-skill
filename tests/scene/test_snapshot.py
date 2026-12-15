"""Snapshots: atomic .npz, exact restore, undo across restore, state reconstruction by replay."""

from __future__ import annotations

import numpy as np
import pytest

from point_cloud_skill.contracts import Command, Handle
from point_cloud_skill.scene import SceneStore, fixtures

PROV = {"tool": "test", "args": {"k": 1}, "action_id": "a:3", "render_ids": ["r:2"]}


def _c(st, kind, payload, cid="c"):
    return Command.create(cid, kind, payload, st.state.rev)


def _busy_store(name="table_chairs"):
    st = SceneStore(fixtures.make(name), seed=7)
    st.commit(_c(st, "selection.create", {"kind": "sel", "ids": list(range(21450, 22450)), "name": "chair",
                                          "provenance": PROV}))
    st.commit(_c(st, "selection.create", {"kind": "obj", "ids": list(range(18950, 21450)), "name": "table",
                                          "provenance": PROV, "label": "table", "confidence": 0.8,
                                          "evidence": ["r:2"]}))
    st.commit(_c(st, "points.transform", {"handle": "sel:1", "translate": [0.2, -0.4, 0], "rotate_z_deg": 15}))
    st.commit(_c(st, "selection.create", {"kind": "sel", "ids": list(range(6000, 6100)), "name": "w",
                                          "provenance": PROV}))
    st.commit(_c(st, "points.delete", {"handle": "sel:2"}))
    st.commit(_c(st, "selection.rename", {"handle": "sel:2", "name": "wall bit"}))
    st.commit(_c(st, "selection.delete", {"handle": "obj:1"}))
    return st


def _assert_same_state(a, b):
    sa, sb = a.state, b.state
    assert (sa.scene_id, sa.rev, sa.membership_rev, sa.geometry_fingerprint) == \
           (sb.scene_id, sb.rev, sb.membership_rev, sb.geometry_fingerprint)
    assert np.array_equal(sa.xyz, sb.xyz) and np.array_equal(sa.active, sb.active)
    assert np.array_equal(sa.normals, sb.normals) and np.array_equal(sa.rgb, sb.rgb)
    assert dict(sa.selections) == dict(sb.selections) and dict(sa.objects) == dict(sb.objects)
    assert sa.coord == sb.coord and np.array_equal(sa.source_index, sb.source_index)
    assert a.handle_counters == b.handle_counters and a.undo_depth == b.undo_depth


def test_snapshot_restore_roundtrip(run_dir):
    st = _busy_store()
    path = run_dir / "snapshots" / "rev_0002.npz"
    digest = st.snapshot(path)
    assert path.exists() and len(digest) == 64
    assert [p.name for p in path.parent.iterdir()] == ["rev_0002.npz"]  # no temp files left behind
    back = SceneStore.restore(path)
    _assert_same_state(st, back)
    assert back.seed == 7 and back.history == []
    assert back.scene.gt_sidecar_path == st.scene.gt_sidecar_path
    # snapshots are deterministic
    assert st.snapshot(run_dir / "again.npz") == digest


def test_undo_works_across_restore(run_dir):
    st = _busy_store()
    st.snapshot(run_dir / "s.npz")
    back = SceneStore.restore(run_dir / "s.npz")
    for _ in range(st.undo_depth):
        ra = st.commit(_c(st, "undo", {}))
        rb = back.commit(_c(back, "undo", {}))
        assert ra.ok and rb.ok and ra.affected_selections == rb.affected_selections
        _assert_same_state(st, back)
    assert st.state.geometry_fingerprint == SceneStore(fixtures.make("table_chairs")).state.geometry_fingerprint
    # handles are not reissued after a restore either
    r = back.commit(_c(back, "selection.create", {"kind": "sel", "ids": [1], "name": "n", "provenance": PROV}))
    assert r.created == [Handle("sel", 3)]


def test_reconstruction_snapshot_plus_replay(run_dir):
    st = SceneStore(fixtures.make("boxes3"))
    st.commit(_c(st, "selection.create", {"kind": "sel", "ids": list(range(3000, 4500)), "name": "red",
                                          "provenance": PROV}))
    st.snapshot(run_dir / "base.npz")
    n0 = len(st.history)
    st.commit(_c(st, "points.transform", {"handle": "sel:1", "translate": [0.5, 0, 0]}))
    st.commit(_c(st, "selection.create", {"kind": "sel", "ids": [1, 2], "name": "b", "provenance": PROV}))
    st.commit(_c(st, "points.delete", {"handle": "sel:2"}))
    st.commit(_c(st, "undo", {}))
    st.commit(_c(st, "object.label", {"handle": "sel:1", "label": "box", "confidence": 0.9}))
    back = SceneStore.restore(run_dir / "base.npz")
    results = back.replay([r.command for r in st.history[n0:]])
    assert [r.to_dict() for r in results] == [r.result.to_dict() for r in st.history[n0:]]
    _assert_same_state(st, back)


def test_restore_rejects_tampered_fingerprint(run_dir):
    st = _busy_store("boxes3")
    path = run_dir / "s.npz"
    st.snapshot(path)
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["xyz"] = arrays["xyz"].copy()
    arrays["xyz"][0, 0] += 1e-9
    np.savez(run_dir / "bad.npz", **arrays)
    with pytest.raises(ValueError, match="fingerprint"):
        SceneStore.restore(run_dir / "bad.npz")


def test_lidar_snapshot_keeps_intensity_and_no_rgb(run_dir):
    st = SceneStore(fixtures.make("sparse_lidar"))
    st.snapshot(run_dir / "l.npz")
    back = SceneStore.restore(run_dir / "l.npz")
    assert back.state.rgb is None and back.state.normals is None
    assert np.array_equal(back.state.intensity, st.state.intensity)
    assert back.state.geometry_fingerprint == st.state.geometry_fingerprint
