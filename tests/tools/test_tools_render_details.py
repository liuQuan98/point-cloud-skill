"""Tool-layer details (the isolated flag, the persisted cutaway hidden set, the seeded mark permutation), on a
real engine (SceneStore + Renderer + ToolRegistry) over the synthetic fixtures."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
from PIL import Image
from tl_helpers import World, _Clock, scene

from point_cloud_skill.contracts import Handle, RenderRecord
from point_cloud_skill.render import Renderer
from point_cloud_skill.runtime import AutoApprove, Engine, ImagePolicy
from point_cloud_skill.scene import SceneStore
from point_cloud_skill.tools import ToolRegistry
from point_cloud_skill.tools.rendering import MAX_MARKS, permute_marks


def _world(run_dir, name="boxes3", **engine_kw) -> World:
    """``World`` with extra engine options (``mark_permutation_seed``)."""
    w = World.__new__(World)
    w.store = SceneStore(scene(name), seed=0)
    w.reg = ToolRegistry.default("T1", True)
    w.eng = Engine(w.store, Renderer(), w.reg, run_dir, track="T1", edit=True, approval_policy=AutoApprove(),
                   image_policy=ImagePolicy(max_per_obs=2), run_id="tools-test", clock=_Clock(), **engine_kw)
    w.obs = w.eng.initial_observation("tools test")
    w.n = 0
    return w


def _episode(w: World) -> str:
    w.ok("view.preset", {"preset": "oblique"})
    rid, _ = w.propose("fine")
    return rid


def _hashes(w: World) -> dict[str, str]:
    out = {}
    for h, e in sorted(w.eng.renders.items(), key=lambda t: t[0].n):
        for v, rel in sorted(e.paths.items()):
            p = w.eng.run_dir / rel
            if rel.endswith(".png"):
                a = np.array(Image.open(p).convert("RGB"))
            else:
                with np.load(p) as z:
                    a = z[v]
            out[f"{h}:{v}"] = hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]
        out[f"{h}:marks"] = json.dumps({str(k): str(x) for k, x in sorted(e.record.marks.items())})
    return out


# ------------------------------------------------------------------------------------------------ seeded marks

#: Pixel/buffer hashes of boxes3 renders that do not depend on proposals, produced by main @ 1786acc (before the seeded
#: mark permutation). The full episode (marked, isolated and cutaway renders) was also checked pixel-identical against
#: 1786acc when the batch was implemented; here the marked renders are compared against the default engine.
GOLDEN_1786ACC = {"r:1:clean": "b384f3cab477867a", "r:1:depth": "362195004e1376d7", "r:1:ids": "26b1673e6b6227a6",
                  "r:2:clean": "6d93696164bd295a", "r:2:depth": "49c0f3abdc516de5", "r:2:ids": "3d68f836cec0a221"}


def test_mark_permutation_none_is_byte_identical(tmp_path):
    w0 = _world(tmp_path / "default")
    _episode(w0)
    w1 = _world(tmp_path / "none", mark_permutation_seed=None)
    _episode(w1)
    h0, h1 = _hashes(w0), _hashes(w1)
    assert h0 == h1 and "r:3:marked" in h0
    assert {k: h0[k] for k in GOLDEN_1786ACC} == GOLDEN_1786ACC
    for w in (w0, w1):  # the marked render numbers candidates in visibility order (1 = most visible)
        rec = w.eng.renders[Handle.parse("r:3")].record
        assert sorted(rec.marks) == list(range(1, len(rec.marks) + 1))
        assert json.loads((w.eng.run_dir / "run.json").read_text())["config"]["mark_permutation_seed"] is None
    # PNG bytes too (same encoder, same pixels)
    for k, rel in w0.eng.renders[Handle.parse("r:3")].paths.items():
        assert (w0.eng.run_dir / rel).read_bytes() == (w1.eng.run_dir / rel).read_bytes(), k


def test_permute_marks_rule():
    chosen = {a: 100 + a for a in range(1, 6)}
    p = permute_marks(chosen, 7, Handle("ps", 1))
    assert sorted(p) == [1, 2, 3, 4, 5] and sorted(p.values()) == sorted(chosen.values())
    assert p == permute_marks(chosen, 7, Handle("ps", 1))                       # deterministic
    assert permute_marks({}, 7, Handle("ps", 1)) == {}
    # fixed per proposal set: the relative order of two visibility positions does not depend on m
    full = permute_marks({a: a for a in range(1, MAX_MARKS + 1)}, 7, Handle("ps", 3))
    inv_full = {k: s for s, k in full.items()}
    for m in (2, 5, 9):
        part = permute_marks({a: a for a in range(1, m + 1)}, 7, Handle("ps", 3))
        inv = {k: s for s, k in part.items()}
        for i in range(1, m + 1):
            for j in range(i + 1, m + 1):
                assert (inv[i] < inv[j]) == (inv_full[i] < inv_full[j])
    # different sets / seeds give different numberings (for some)
    perms = {tuple(sorted(permute_marks(chosen, s, Handle("ps", n)).items())) for s in range(4) for n in (1, 2)}
    assert len(perms) > 1
    with pytest.raises(ValueError):
        permute_marks({a: a for a in range(1, MAX_MARKS + 2)}, 0, Handle("ps", 1))


def test_mark_permutation_seeded_round_trip(tmp_path):
    base = _world(tmp_path / "base")
    rid0 = _episode(base)
    order = base.eng.renders[Handle.parse(rid0)].record.marks           # visibility order: alias -> handle
    seed = next(s for s in range(50) if permute_marks({a: a for a in order}, s, Handle("ps", 1))
                != {a: a for a in order})
    runs = []
    for tag in ("a", "b"):
        w = _world(tmp_path / tag, mark_permutation_seed=seed)
        rid = _episode(w)
        runs.append((w, rid))
    (w, rid), (w2, rid2) = runs
    assert _hashes(w) == _hashes(w2)                                      # deterministic
    assert json.loads((w.eng.run_dir / "run.json").read_text())["config"]["mark_permutation_seed"] == seed
    rec = w.eng.renders[Handle.parse(rid)].record
    expect = {s: order[a] for s, a in permute_marks({a: a for a in order}, seed, Handle("ps", 1)).items()}
    assert rec.marks == expect and rec.marks != order and set(rec.marks.values()) == set(order.values())
    assert _hashes(w)["r:3:marked"] != _hashes(base)["r:3:marked"]       # the labels show other numbers
    assert {k: v for k, v in _hashes(w).items() if not k.startswith("r:3:marked") and k != "r:3:marks"} == \
        {k: v for k, v in _hashes(base).items() if not k.startswith("r:3:marked") and k != "r:3:marks"}
    obs_marks = {int(k): str(v) for k, v in w.obs.images[0].marks.items()}
    assert obs_marks == {k: str(v) for k, v in rec.marks.items()}        # what the agent is told == what is drawn
    ps = w.eng.proposal_sets[Handle.parse("ps:1")]
    for shown, h in sorted(rec.marks.items())[:4]:
        members = ps.candidates[h.sub_n]
        # select.from_candidates resolves the shown number
        o = w.ok("select.from_candidates", {"render_id": rid, "marks": [shown]})
        assert o.result["candidates"] == [str(h)]
        assert np.array_equal(w.eng.previews[o.created[0]].ids, members)
        # candidate.inspect resolves the shown number
        o = w.ok("candidate.inspect", {"render_id": rid, "marks": [shown]})
        assert list(o.result["stats"]) == [str(h)]
        # a pick on that mark's pixels lands in the candidate the shown number names
        ids = w.render_buffers(rid)["ids"]
        ys, xs = np.nonzero(np.isin(ids, members))
        o = w.ok("select.pick", {"render_id": rid, "pixel": [int(xs[len(xs) // 2]), int(ys[len(ys) // 2])]})
        assert int(o.result["point_id"]) in set(members.tolist())
    # an unshown number is still UNKNOWN_HANDLE
    w.err("select.from_candidates", {"render_id": rid, "marks": [len(rec.marks) + 1]}, "UNKNOWN_HANDLE")


def test_engine_rejects_bad_permutation_seed(tmp_path):
    for bad in (-1, 1.5, True, "3"):
        with pytest.raises(ValueError):
            _world(tmp_path / f"bad{bad}", mark_permutation_seed=bad)


# ------------------------------------------------------------------------------------------------ isolated flag


def test_isolated_flag_on_isolated_renders(run_dir):
    w = World(run_dir)
    rid = _episode(w)
    o = w.ok("candidate.inspect", {"render_id": rid, "marks": [1], "mode": "isolated"})
    rec = w.eng.renders[Handle.parse(o.result["render_id"])].record
    assert rec.isolated is True and rec.to_dict()["isolated"] is True
    o = w.ok("candidate.inspect", {"render_id": rid, "marks": [1]})
    rec = w.eng.renders[Handle.parse(o.result["render_id"])].record
    assert rec.isolated is False and rec.to_dict()["isolated"] is False
    assert w.eng.renders[Handle.parse(rid)].record.isolated is False
    ev = [json.loads(x) for x in (run_dir / "events.jsonl").read_text().splitlines()]
    flags = [e["payload"]["record"]["isolated"] for e in ev if e["type"] == "render"]
    assert flags.count(True) == 1
    d = rec.to_dict()
    d.pop("isolated")
    assert RenderRecord.from_dict(d).isolated is False                   # old run dirs still load


# ------------------------------------------------------------------------------------------------ cutaway hidden set


def test_cutaway_hidden_persisted(run_dir):
    """The cutaway render's ids .npz stores the hidden set (sorted int64, none of them visible in the image)."""
    w = World(run_dir, name="table_chairs")
    o = w.ok("view.crop", {"box": {"min": [-1, -1, -1], "max": [6, 5, 3]}, "cutaway": "auto"})
    o = w.ok("view.preset", {"preset": "front"})
    rid = o.images[0].render_id
    rec = w.eng.renders[rid].record
    with np.load(run_dir / rec.variants["ids"]) as z:
        assert set(z.files) == {"ids", "cutaway_hidden"}
        hidden = z["cutaway_hidden"]
        ids = z["ids"]
    assert hidden.dtype == np.int64 and hidden.size > 0 and np.all(np.diff(hidden) > 0)
    assert not np.isin(ids[ids >= 0], hidden).any()                      # hidden points are not in the image
    # a render without cutaway stores only ids
    w.ok("view.crop", {"clear": True})
    o = w.ok("view.preset", {"preset": "front"})
    rec2 = w.eng.renders[o.images[0].render_id].record
    with np.load(run_dir / rec2.variants["ids"]) as z:
        assert z.files == ["ids"]
