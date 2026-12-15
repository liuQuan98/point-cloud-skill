"""``candidate.propose scale:"mask3d"`` on fake ``pch-mask3d/1`` files (boxes3: one mask per box, a merged
red+green mask and a floor mask under the threshold). Candidates, marks, inspect, select, region, threshold, rigid
reuse, id_map, staleness, missing masks, the labels rule, and the one reader
(``point_cloud_skill.segment.mask3d``) and the per-scene checkpoint policy as seen through ``load_source``."""

from __future__ import annotations

import dataclasses
import functools
import io
import json

import numpy as np
import pytest
from tl_helpers import BLUE, FLOOR, GREEN, RED, World, scene

from point_cloud_skill.contracts import Handle
from point_cloud_skill.scene import fixtures
from point_cloud_skill.scene.transform import fingerprint_of
from point_cloud_skill.segment.mask3d import FORMAT, Mask3DError, from_arrays, load_masks, lookup
from point_cloud_skill.segment.mask3d_proposals import Mask3DSource, mask3d_candidates
from point_cloud_skill.segment.mask3d_proposals import load_source as _load_source
from point_cloud_skill.testing.mask3d import fake_mask_arrays, write_fake_masks
from point_cloud_skill.tools import ToolRegistry

#: The fixture files live under this checkpoint id (every scene uses scannet200_val by default; these tests force
#: their own id, and a call may still pass its own ``checkpoint_id``).
CK = "fake_ckpt"
load_source = functools.partial(_load_source, checkpoint_id=CK)

NAMES = ["m3dcls_crate", "m3dcls_bin", "m3dcls_tote", "m3dcls_pile", "m3dcls_ground"]
MERGED = np.union1d(RED, GREEN)
ROWS = [RED, GREEN, BLUE, MERGED, FLOOR]
SCORES = [0.95, 0.90, 0.85, 0.60, 0.30]
LABELS = [0, 1, 2, 3, 4]
N = 7500


@pytest.fixture(scope="module")
def plain():
    return fixtures.make("boxes3")


@pytest.fixture()
def cache(run_dir, plain):
    root = run_dir / "_m3d_cache"
    write_fake_masks(root, ROWS, SCORES, LABELS, fingerprint=fingerprint_of(plain), label_names=NAMES,
                     n_points=plain.n_points, score_min=0.5)
    return root


def _world(run_dir, src, loaded=None, edit=True):
    reg = ToolRegistry("T1", edit, mask3d=src)
    return World(run_dir, registry=reg, loaded=loaded, edit=edit)


def _members(w, ps="ps:1"):
    e = w.eng.proposal_sets[Handle.parse(ps)]
    return {k: np.asarray(v) for k, v in e.candidates.items()}


def _payload(o) -> str:
    return json.dumps({"result": o.result, "created": [str(h) for h in o.created],
                       "images": [im.to_dict() if hasattr(im, "to_dict") else str(im) for im in o.images]},
                      default=str)


def test_candidates_marks_inspect_select(run_dir, plain, cache):
    src = load_source(plain, "masks", cache_root=cache)
    assert src.available and src.prompt_options == ("mask3d",)
    w = _world(run_dir, src)
    o = w.ok("candidate.propose", {"scale": "mask3d"})
    r = o.result
    assert r["scale"] == "mask3d" and r["n_candidates"] == 4 and r["score_min"] == 0.5
    assert [c["handle"] for c in r["candidates"]] == ["ps:1/c:1", "ps:1/c:2", "ps:1/c:3", "ps:1/c:4"]
    assert [c["score"] for c in r["candidates"]] == [0.95, 0.9, 0.85, 0.6]
    assert all("predicted_class" not in c for c in r["candidates"])
    assert "model prediction" in r["text"] and "merge objects" in r["text"]
    m = _members(w)
    assert np.array_equal(m[1], RED) and np.array_equal(m[2], GREEN) and np.array_equal(m[3], BLUE)
    assert np.array_equal(m[4], MERGED)
    # marks: the smaller (nested) masks own their pixels, so the merged mask is not marked in the overview
    marks = {int(k): str(v) for k, v in o.images[0].marks.items()}
    assert set(marks.values()) == {"ps:1/c:1", "ps:1/c:2", "ps:1/c:3"}
    rid = str(o.images[0].render_id)
    # inspect by marks and by handle: score shown, no class name in the masks condition
    alias = next(a for a, h in marks.items() if h == "ps:1/c:1")
    o = w.ok("candidate.inspect", {"render_id": rid, "marks": [alias]})
    st = o.result["stats"]["ps:1/c:1"]
    assert st["n"] == RED.size and st["score"] == 0.95 and "predicted_class" not in st
    o = w.ok("candidate.inspect", {"handles": ["ps:1/c:4"]})
    assert o.result["stats"]["ps:1/c:4"]["score"] == 0.6
    # flat set: no children
    assert w.ok("candidate.children", {"handle": "ps:1/c:4"}, status="empty").result["n_children"] == 0
    # select and save
    o = w.ok("select.from_candidates", {"render_id": rid, "marks": [alias]})
    prev = str(o.created[0])
    o = w.ok("select.save", {"source": "ps:1/c:2", "name": "g"})
    sel = str(o.created[0])
    st = w.store.state
    assert np.array_equal(np.asarray(st.selections[Handle.parse(sel)].ids), GREEN)
    assert w.ok("measure.box", {"handle": prev}).result["n_active"] == RED.size


def test_region_restriction(run_dir, plain, cache):
    w = _world(run_dir, load_source(plain, "masks", cache_root=cache))
    box = {"min": [0.7, 0.7, -0.1], "max": [1.3, 1.3, 0.6]}   # around the red box only
    o = w.ok("candidate.propose", {"scale": "mask3d", "region": box})
    assert o.result["n_candidates"] == 2 and o.result["region"]["box"] == box
    m = _members(w)
    assert np.array_equal(m[1], RED) and np.array_equal(m[2], RED)   # c:2 is the merged mask cut to the region
    assert [c["score"] for c in o.result["candidates"]] == [0.95, 0.6]
    h = w.sel(BLUE, "blue")
    o = w.ok("candidate.propose", {"scale": "mask3d", "region": h})
    assert o.result["n_candidates"] == 1 and np.array_equal(_members(w, "ps:2")[1], BLUE)
    far = {"min": [10, 10, 10], "max": [11, 11, 11]}
    o = w.ok("candidate.propose", {"scale": "mask3d", "region": far}, status="empty")
    assert o.result["n_candidates"] == 0 and "inside the region" in o.result["note"]


def test_score_threshold(plain, cache):
    masks = load_masks(lookup(fingerprint_of(plain), CK, cache), n_points=plain.n_points,
                       geometry_fingerprint=fingerprint_of(plain))
    st = _State(plain)
    mc = mask3d_candidates(masks, st)
    assert len(mc.candidates) == 4 and mc.n_below == 1 and mc.score_min == 0.5
    mc = mask3d_candidates(masks, st, score_min=0.88)
    assert [mc.rows[k] for k in mc.candidates] == [0, 1] and mc.n_below == 3
    mc = mask3d_candidates(masks, st, score_min=0.2)
    assert len(mc.candidates) == 5 and np.array_equal(mc.candidates[5], FLOOR)
    assert mc.score_min == 0.2 and mask3d_candidates(masks, st, score_min=0.2).cache_key == mc.cache_key
    assert mask3d_candidates(masks, st).cache_key != mc.cache_key


def test_score_threshold_override_through_the_tool(run_dir, plain, cache):
    src = load_source(plain, "masks", cache_root=cache, score_min=0.88)
    w = _world(run_dir, src)
    o = w.ok("candidate.propose", {"scale": "mask3d"})
    assert o.result["n_candidates"] == 2 and o.result["score_min"] == 0.88


def test_rigid_variant_reuses_plain_masks(run_dir, plain, cache):
    rot = scene("boxes3", rot_deg=30.0, shift=(1.0, -2.0, 0.0))
    assert fingerprint_of(rot) != fingerprint_of(plain)
    # the cache is keyed by the plain scene: the rotated geometry itself has no masks ...
    assert not load_source(rot, "masks", cache_root=cache).available
    # ... the run looks them up through the dataset scene and applies them unchanged (same point IDs)
    src = load_source(plain, "masks", cache_root=cache)
    w = _world(run_dir / "rigid", src, loaded=rot)
    o = w.ok("candidate.propose", {"scale": "mask3d"})
    assert o.result["n_candidates"] == 4
    m = _members(w)
    assert np.array_equal(m[1], RED) and np.array_equal(m[4], MERGED)
    c_rot = w.ok("candidate.inspect", {"handles": ["ps:1/c:1"]}).result["stats"]["ps:1/c:1"]["centroid"]
    th = np.radians(30.0)
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    want = plain.xyz[RED].mean(axis=0) @ R.T + np.array([1.0, -2.0, 0.0])
    assert np.allclose(c_rot, want, atol=2e-3)


def _delete_and_append(scene, drop: np.ndarray, extra_xyz: np.ndarray):
    """``(edited scene, id_map)``: ``drop`` removed, ``extra_xyz`` appended after the kept points; ``id_map[old]`` is
    the new id or -1 (the id-changing edit that ``load_source(..., id_map=...)`` supports)."""
    n, m = scene.n_points, len(extra_xyz)
    keep = np.ones(n, bool)
    keep[drop] = False
    kept = np.flatnonzero(keep)
    id_map = np.full(n, -1, np.int64)
    id_map[kept] = np.arange(kept.size)

    def cat(a, fill):
        if a is None:
            return None
        a = np.asarray(a)
        return np.concatenate([a[kept], np.repeat(np.asarray(fill, a.dtype)[None], m, axis=0)])
    si = np.asarray(scene.source_index)
    sub = scene.coord.display_subsample
    if sub is not None:
        mapped = id_map[np.asarray(sub, np.int64)]
        sub = np.concatenate([mapped[mapped >= 0], kept.size + np.arange(m, dtype=np.int64)])
    out = dataclasses.replace(
        scene, xyz=np.concatenate([np.asarray(scene.xyz)[kept], extra_xyz]), rgb=cat(scene.rgb, [128, 128, 128]),
        normals=cat(scene.normals, [0.0, 0.0, 1.0]), intensity=cat(scene.intensity, 0.5),
        source_index=np.concatenate([si[kept], si.max() + 1 + np.arange(m, dtype=np.int64)]),
        coord=dataclasses.replace(scene.coord, display_subsample=sub))
    return out, id_map


def test_id_map_for_id_changing_edits(run_dir, plain, cache):
    drop = np.concatenate([RED[:500], BLUE])
    extra = np.random.default_rng(0).uniform([2.6, 2.6, 0.0], [3.0, 3.0, 0.4], (200, 3))
    var, id_map = _delete_and_append(plain, drop, extra)
    assert var.n_points == plain.n_points - drop.size + 200
    src = load_source(plain, "masks", cache_root=cache, id_map=id_map)
    w = _world(run_dir, src, loaded=var)
    o = w.ok("candidate.propose", {"scale": "mask3d"})
    assert o.result["n_candidates"] == 3   # the blue mask lost every point
    m = _members(w)
    assert np.array_equal(m[1], np.sort(id_map[RED[500:]]))
    added = np.arange(plain.n_points - drop.size, var.n_points)
    assert not any(np.isin(v, added).any() for v in m.values())


def test_staleness_and_deleted_points(run_dir, plain, cache):
    w = _world(run_dir, load_source(plain, "masks", cache_root=cache))
    w.ok("candidate.propose", {"scale": "mask3d"})
    w.kill(RED)   # deletes the red points (scene_rev + 1)
    w.err("candidate.inspect", {"handles": ["ps:1/c:1"]}, "STALE_PROPOSAL")
    o = w.ok("candidate.propose", {"scale": "mask3d"})
    m = _members(w, "ps:2")
    assert o.result["n_candidates"] == 3 and np.array_equal(m[1], GREEN) and np.array_equal(m[3], GREEN)


def test_missing_masks_precondition_failed_and_no_prompt_offer(run_dir, plain):
    src = load_source(plain, "masks", cache_root=run_dir / "_empty")
    assert not src.available and "no Mask3D masks cached" in src.reason and src.prompt_options == ()
    reg = ToolRegistry("T1", False, mask3d=src)
    assert reg.prompt_options == ()
    w = _world(run_dir / "missing", src)
    o = w.err("candidate.propose", {"scale": "mask3d"}, "PRECONDITION_FAILED")
    assert "unavailable" in o.error.message and "no Mask3D masks cached" in o.error.message
    assert "pcs check" in o.error.message
    w2 = World(run_dir / "off")   # no source at all (a host that attached none)
    o = w2.err("candidate.propose", {"scale": "mask3d"}, "PRECONDITION_FAILED")
    assert "not set up" in o.error.message and "pcs check" in o.error.message


def test_labels_condition_shows_predicted_classes(run_dir, plain, cache):
    src = load_source(plain, "labels", cache_root=cache)
    assert src.prompt_options == ("mask3d", "mask3d_labels")
    w = _world(run_dir, src)
    o = w.ok("candidate.propose", {"scale": "mask3d"})
    got = {c["handle"]: c["predicted_class"] for c in o.result["candidates"]}
    assert got == {"ps:1/c:1": "m3dcls_crate", "ps:1/c:2": "m3dcls_bin", "ps:1/c:3": "m3dcls_tote",
                   "ps:1/c:4": "m3dcls_pile"}
    assert "predicted_class are a model prediction, not ground truth" in o.result["text"]
    st = w.ok("candidate.inspect", {"handles": ["ps:1/c:3"]}).result["stats"]["ps:1/c:3"]
    assert st["predicted_class"] == "m3dcls_tote" and st["score"] == 0.85


def test_masks_condition_never_shows_class_names(run_dir, plain, cache):
    w = _world(run_dir, load_source(plain, "masks", cache_root=cache))
    seen = [_payload(w.ok("candidate.propose", {"scale": "mask3d"}))]
    rid = str(w.obs.images[0].render_id)
    seen.append(_payload(w.ok("candidate.inspect", {"render_id": rid, "marks": [1, 2]})))
    seen.append(_payload(w.ok("candidate.inspect", {"handles": ["ps:1/c:4"], "mode": "isolated"})))
    seen.append(_payload(w.ok("select.from_candidates", {"handles": ["ps:1/c:1", "ps:1/c:4"]})))
    seen.append(_payload(w.ok("view.preset", {"preset": "oblique"})))
    meta = json.dumps(w.eng.proposal_sets[Handle.parse("ps:1")].meta)
    events = (run_dir / "events.jsonl").read_text()
    for text in [*seen, meta, events]:
        assert not any(n in text for n in NAMES)


def test_many_masks_listed_up_to_the_cap(run_dir, plain):
    rows = [RED[i::30] for i in range(30)]
    write_fake_masks(run_dir / "_c", rows, [0.9 - 0.01 * i for i in range(30)], [0] * 30,
                     fingerprint=fingerprint_of(plain), label_names=NAMES, n_points=N)
    w = _world(run_dir, load_source(plain, "masks", cache_root=run_dir / "_c"))
    o = w.ok("candidate.propose", {"scale": "mask3d"})
    assert o.result["n_candidates"] == 30 and len(o.result["candidates"]) == 24
    assert "first 24 of 30" in o.result["candidates_note"]


# ------------------------------------------------------------------------------------------------ reader

class _State:
    def __init__(self, sc):
        self.xyz = sc.xyz
        self.active = np.ones(sc.n_points, bool)
        self.geometry_fingerprint = fingerprint_of(sc)


def _arrays(**kw):
    base = dict(label_names=NAMES, fingerprint="f" * 64, n_points=N)
    base.update(kw)
    return fake_mask_arrays(ROWS, SCORES, LABELS, **base)


def test_reader_round_trip_and_sorting(plain, run_dir):
    p = write_fake_masks(run_dir, ROWS[::-1], SCORES[::-1], LABELS[::-1], fingerprint=fingerprint_of(plain),
                         label_names=NAMES, n_points=N)
    m = load_masks(p, n_points=N, geometry_fingerprint=fingerprint_of(plain))
    assert m.n_masks == 5 and m.meta["format"] == FORMAT and m.checkpoint_id == "fake_ckpt" and m.path == p
    assert list(m.scores) == pytest.approx(SCORES) and np.array_equal(m.mask(0), RED)
    assert m.label_name(0) == "m3dcls_crate" and m.score_min == 0.5
    assert not m.indices.flags.writeable


@pytest.mark.parametrize("mutate, msg", [
    (lambda a: a.update(indptr=a["indptr"][::-1].copy()), "indptr"),
    (lambda a: a.update(scores=a["scores"][:-1]), "shape mismatch"),
    (lambda a: a.update(indices=a["indices"] + N), "out of range"),
    (lambda a: a.update(__meta__=np.array(json.dumps({"format": "other"}))), "format"),
    (lambda a: a.update(__meta__=np.array("not json")), "not JSON"),
    (lambda a: a.update(indices=a["indices"].astype(np.float64)), "integer"),
    (lambda a: a.update(**fake_mask_arrays(ROWS, SCORES[::-1], LABELS, label_names=NAMES, fingerprint="f" * 64,
                                           n_points=N, sort=False)), "descending"),
])
def test_validation_failures(mutate, msg):
    a = _arrays()
    mutate(a)
    with pytest.raises(Mask3DError, match=msg) as e:
        from_arrays(a)
    assert e.value.code == "INVALID_OUTPUT"


def test_fingerprint_and_point_count_checks(run_dir):
    with pytest.raises(Mask3DError, match="does not match"):
        from_arrays(_arrays(), geometry_fingerprint="0" * 64)
    with pytest.raises(Mask3DError, match="n_points"):
        from_arrays(_arrays(), n_points=N + 1)
    with pytest.raises(Mask3DError, match="checkpoint_id"):
        from_arrays(_arrays(), checkpoint_id="other")


def test_reader_rejects_missing_arrays_and_pickles(run_dir):
    a = _arrays()
    del a["labels"]
    p = run_dir / "x.npz"
    buf = io.BytesIO()
    np.savez(buf, **a)
    p.write_bytes(buf.getvalue())
    with pytest.raises(Mask3DError, match="missing arrays"):
        load_masks(p)
    a = _arrays()
    a["labels"] = np.array([object()] * 5, dtype=object)
    buf = io.BytesIO()
    np.savez(buf, **a)
    p.write_bytes(buf.getvalue())
    with pytest.raises(Mask3DError, match="cannot read"):
        load_masks(p)
    p.write_bytes(b"not a zip")
    with pytest.raises(Mask3DError, match="cannot read"):
        load_masks(p)
    with pytest.raises(Mask3DError, match="no mask file"):
        load_masks(run_dir / "nope.npz")


def test_checkpoint_through_load_source(run_dir, plain):
    """Every scene uses scannet200_val; an explicit id forces another one."""
    fp = fingerprint_of(plain)
    for ck in ("scannet200_val", "s3dis_area5", "a"):
        write_fake_masks(run_dir, ROWS, SCORES, LABELS, fingerprint=fp, checkpoint_id=ck, label_names=NAMES,
                         n_points=N)
    for sid in ("s3dis:Area_3/office_1", "structured3d:val/scene_03000/room_171", "synthetic:boxes3", "file:/a.ply"):
        src = _load_source(dataclasses.replace(plain, scene_id=sid), "masks", cache_root=run_dir)
        assert src.available and src.checkpoint_id == "scannet200_val" and src.policy == "scannet200_val", sid
    d = _load_source(plain, "masks", cache_root=run_dir).describe()
    assert d["checkpoint_policy"] == "scannet200_val" and d["checkpoint_id"] == "scannet200_val"
    assert d["file"] == f"{fp}.npz"
    forced = _load_source(plain, "masks", cache_root=run_dir, checkpoint_id="s3dis_area5")
    assert forced.checkpoint_id == "s3dis_area5" and forced.describe()["checkpoint_policy"] == "s3dis_area5"
    other = dataclasses.replace(plain, xyz=plain.xyz + 1.0)   # different geometry: nothing cached
    gone = _load_source(other, "labels", cache_root=run_dir)
    assert not gone.available and gone.checkpoint_id == "scannet200_val" and "no Mask3D masks cached" in gone.reason
    assert gone.describe() == {"mode": "labels", "available": False, "checkpoint_policy": "scannet200_val",
                               "checkpoint_id": "scannet200_val", "reason": gone.reason}
    assert _load_source(plain, "labels", cache_root=run_dir, checkpoint_id="a").available
    # a file whose meta names another checkpoint than its directory is refused
    (run_dir / "b").mkdir()
    (run_dir / "b" / f"{fp}.npz").write_bytes((run_dir / "a" / f"{fp}.npz").read_bytes())
    bad = _load_source(plain, "masks", cache_root=run_dir, checkpoint_id="b")
    assert not bad.available and "unusable" in bad.reason and "checkpoint_id" in bad.reason


def test_auto_source_is_lazy_labels_on_and_uses_the_cache(run_dir, plain):
    """auto_source reads nothing until the first mask3d proposal; then it uses the cached masks, with labels."""
    from point_cloud_skill.segment.mask3d_proposals import auto_source

    root = run_dir / "cache"
    src = auto_source(plain, cache_root=root)
    assert src.pending and src.mode == "labels" and src.masks is None and src.checkpoint_id == "scannet200_val"
    write_fake_masks(root, ROWS, SCORES, LABELS, fingerprint=fingerprint_of(plain), checkpoint_id="scannet200_val",
                     label_names=NAMES, n_points=N, score_min=0.5)  # written after the source was made
    w = _world(run_dir / "w", src)
    o = w.ok("candidate.propose", {"scale": "mask3d"})
    assert not src.pending and src.available and o.result["n_candidates"] == 4
    assert [c["predicted_class"] for c in o.result["candidates"]] == NAMES[:4]


def test_auto_source_without_setup_names_pcs_check(run_dir, plain, monkeypatch):
    """A cache miss without the Mask3D setup: PRECONDITION_FAILED naming the reason and `pcs check`; other scales
    still work."""
    from point_cloud_skill.segment.mask3d_proposals import auto_source

    for v in ("PCS_MASK3D_HOME", "PCS_MASK3D_ROOT", "PCS_MASK3D_CKPT_DIR", "PCS_MASK3D_CACHE"):
        monkeypatch.delenv(v, raising=False)
    src = auto_source(plain, runs_dir=run_dir / "runs")
    w = _world(run_dir / "w", src)
    o = w.err("candidate.propose", {"scale": "mask3d"}, "PRECONDITION_FAILED")
    assert "PCS_MASK3D_HOME is not set" in o.error.message and "`pcs check`" in o.error.message
    assert o.error.message.count("pcs check") == 1
    w.err("candidate.propose", {"scale": "mask3d"}, "PRECONDITION_FAILED")  # the same answer again, no retry
    w.ok("candidate.propose", {"scale": "fine"})
    assert not (run_dir / "runs").exists()  # nothing written without the setup


def test_auto_source_store_and_off(run_dir, plain):
    from point_cloud_skill.scene import SceneStore
    from point_cloud_skill.segment.mask3d_proposals import auto_source

    assert auto_source(plain, mode="off").mode == "off" and not auto_source(plain, mode="off").pending
    src = auto_source(SceneStore(plain, seed=0), cache_root=run_dir)  # the store's loaded scene is used
    assert src.pending
    with pytest.raises(ValueError):
        auto_source(plain, mode="both")


def test_load_source_refuses_a_store(plain, cache):
    from point_cloud_skill.scene import SceneStore

    with pytest.raises(TypeError, match="plain dataset scene"):
        load_source(SceneStore(plain, seed=0), "masks", cache_root=cache)


def test_source_modes_and_describe(plain, cache):
    with pytest.raises(ValueError):
        Mask3DSource("both")
    assert load_source(plain, "off", cache_root=cache).describe() == {"mode": "off", "available": False}
    d = load_source(plain, "masks", cache_root=cache).describe()
    assert d["available"] and d["n_masks"] == 5 and d["score_min"] == 0.5 and d["checkpoint_id"] == "fake_ckpt"
    assert not any(n in json.dumps(d) for n in NAMES)
