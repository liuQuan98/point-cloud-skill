"""storage.delete / storage.regenerate through the real engine with a fake host hook; png_sha256 in render records;
answer.final's cleanup echo."""

from __future__ import annotations

import hashlib
import json

from tl_helpers import World

from point_cloud_skill.contracts import EventType, Handle
from point_cloud_skill.tools import ToolRegistry
from point_cloud_skill.tools.storage import NO_HOOK_MESSAGE, StorageRefused


class FakeHook:
    """Records every call; returns a small result dict (or raises/returns what the test sets)."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.refuse: str | None = None
        self.bad_return = False

    def delete(self, renders, scene_copy, force):
        self.calls.append(("delete", list(renders), scene_copy, force))
        if self.refuse:
            raise StorageRefused(self.refuse)
        if self.bad_return:
            return ["not", "a", "dict"]
        return {"deleted": list(renders), "scene_copy_deleted": bool(scene_copy)}

    def regenerate(self, renders):
        self.calls.append(("regenerate", list(renders)))
        return {"renders": [{"render_id": r, "path": f"/x/{r}.png", "identical": True} for r in renders]}


def _world(run_dir, hook=None, **kw):
    reg = ToolRegistry(storage=hook)  # the default registry: every tool
    return World(run_dir, registry=reg, track="T2", edit=True, **kw)


def test_without_hook_storage_fails_cleanly(run_dir):
    w = World(run_dir)
    o = w.err("storage.delete", {"renders": "all"}, "PRECONDITION_FAILED")
    assert o.error.message == NO_HOOK_MESSAGE and not o.state_changed
    w.err("storage.regenerate", {"renders": ["r:1"]}, "PRECONDITION_FAILED")


def test_delete_passes_render_ids_and_flags(run_dir):
    hook = FakeHook()
    w = _world(run_dir, hook)
    r2 = w.top()
    rev = w.store.state.rev
    o = w.ok("storage.delete", {"renders": [r2, "r:1", r2], "scene_copy": True, "force": True})
    assert hook.calls == [("delete", [r2, "r:1"], True, True)]  # order kept, duplicates removed
    assert o.result == {"deleted": [r2, "r:1"], "scene_copy_deleted": True}
    assert not o.state_changed and o.scene_rev == rev == w.store.state.rev and not o.created
    w.ok("storage.delete", {"scene_copy": True})
    assert hook.calls[-1] == ("delete", [], True, False)  # defaults: no renders, force false


def test_all_expands_to_every_render_made_so_far(run_dir):
    hook = FakeHook()
    w = _world(run_dir, hook)
    w.top()
    w.top()
    w.ok("storage.delete", {"renders": "all"})
    assert hook.calls[-1] == ("delete", [str(h) for h in sorted(w.eng.renders)], False, False)
    assert hook.calls[-1][1][0] == "r:1" and len(hook.calls[-1][1]) == len(w.eng.renders) == 3


def test_stale_renders_are_accepted_and_unknown_ones_rejected(run_dir):
    hook = FakeHook()
    w = _world(run_dir, hook)
    rid = w.top()
    w.bump()  # rid is now stale for picking ...
    w.err("select.pick", {"render_id": rid, "pixel": [10, 10]}, "STALE_RENDER")
    w.ok("storage.regenerate", {"renders": [rid]})  # ... but its file can still be regenerated or deleted
    w.ok("storage.delete", {"renders": [rid]})
    assert [c[0] for c in hook.calls] == ["regenerate", "delete"]
    o = w.err("storage.delete", {"renders": ["r:77"]}, "UNKNOWN_HANDLE")
    assert "r:77" in o.error.message and len(hook.calls) == 2  # the hook is not called


def test_refusal_and_bad_hook_results(run_dir):
    hook = FakeHook()
    w = _world(run_dir, hook)
    hook.refuse = "the source /data/a.ply differs from the copy /s/scan/a.ply; pass force: true to delete anyway"
    o = w.err("storage.delete", {"scene_copy": True}, "PRECONDITION_FAILED")
    assert o.error.message == hook.refuse and o.error.retryable
    hook.refuse, hook.bad_return = None, True
    w.err("storage.delete", {"scene_copy": True}, "INTERNAL")


def test_regenerate_result_is_the_hooks(run_dir):
    hook = FakeHook()
    w = _world(run_dir, hook)
    o = w.ok("storage.regenerate", {"renders": ["r:1"]})
    assert o.result == {"renders": [{"render_id": "r:1", "path": "/x/r:1.png", "identical": True}]}
    assert not o.images  # a regenerate shows no image itself; the host prints the path


def test_hook_can_be_attached_after_construction(run_dir):
    w = _world(run_dir, None)
    w.err("storage.delete", {"renders": "all"}, "PRECONDITION_FAILED")
    hook = FakeHook()
    w.reg.env.storage = hook
    w.ok("storage.delete", {"renders": "all"})
    assert hook.calls


def test_storage_actions_count_for_preview_expiry(run_dir):
    """A storage action is an observation like any other: a preview made before it expires 3 observations later."""
    hook = FakeHook()
    w = _world(run_dir, hook)
    p = w.preview()
    w.ok("storage.delete", {"renders": ["r:1"]})
    w.ok("storage.regenerate", {"renders": ["r:1"]})
    w.ok("measure.box", {"handle": p})  # the 3rd observation after the one that announced it
    o = w.err("measure.box", {"handle": p}, "UNKNOWN_HANDLE")
    assert "expired" in o.error.message


def test_storage_in_a_batch(run_dir):
    hook = FakeHook()
    w = _world(run_dir, hook)
    o = w.eng.execute([{"tool": "view.preset", "args": {"preset": "front"}},
                       {"tool": "storage.delete", "args": {"renders": "all"}}])
    assert [e["status"] for e in o.batch] == ["ok", "ok"]
    assert hook.calls == [("delete", ["r:1", "r:2"], False, False)]  # the render made earlier in the batch too


def test_storage_after_the_answer_is_refused(run_dir):
    hook = FakeHook()
    w = _world(run_dir, hook)
    w.ok("answer.final", {"answer": "x", "grounding": [], "confidence": 0.1, "limitations": "none"})
    w.err("storage.delete", {"renders": "all"}, "PRECONDITION_FAILED")
    assert not hook.calls


def test_png_sha256_recorded_per_variant(run_dir):
    w = _world(run_dir)
    log = []
    w.eng.bus.subscribe(log.append, lossless=True)
    rid, _ = w.propose("fine")
    rec = w.eng.renders[Handle.parse(rid)].record
    assert set(rec.png_sha256) == {v for v in rec.variants if rec.variants[v].endswith(".png")} and rec.png_sha256
    for v, sha in rec.png_sha256.items():
        assert hashlib.sha256((w.eng.run_dir / rec.variants[v]).read_bytes()).hexdigest() == sha
    ev = [e for e in log if e.type == EventType.RENDER and e.payload["record"]["render_id"] == rid][0]
    assert ev.payload["record"]["png_sha256"] == rec.png_sha256
    for h, e in w.eng.renders.items():  # every render, o:0 included
        assert e.record.png_sha256, h


def test_answer_final_cleanup_is_echoed(run_dir):
    w = _world(run_dir)
    o = w.ok("answer.final", {"answer": "x", "grounding": [], "confidence": 0.1, "limitations": "none",
                              "cleanup": True})
    assert o.result["cleanup"] is True
    answer = json.loads((w.eng.run_dir / o.result["answer_path"]).read_text())
    assert answer["cleanup"] is True
    w2 = _world(run_dir / "b")
    o2 = w2.ok("answer.final", {"answer": "x", "grounding": [], "confidence": 0.1, "limitations": "none"})
    assert o2.result["cleanup"] is False


def test_render_record_round_trip_keeps_png_sha256():
    from point_cloud_skill.contracts import RenderRecord

    w_rec = {"render_id": "r:3", "scene_rev": 0, "camera": {
        "projection": "ortho", "eye": [0, 0, 5], "target": [0, 0, 0], "up": [0, 1, 0], "fov_v_deg": None,
        "ortho_height_m": 4.0, "width": 64, "height": 48, "near": 0.01, "far": 100.0},
        "point_size_px": 2.0, "background": [0.5, 0.5, 0.5], "color_mode": "rgb",
        "variants": {"clean": "renders/r0003_clean.png"}, "png_sha256": {"clean": "ab" * 32}}
    rec = RenderRecord.from_dict(w_rec)
    assert rec.png_sha256 == {"clean": "ab" * 32} and RenderRecord.from_dict(rec.to_dict()) == rec
    old = {k: v for k, v in w_rec.items() if k != "png_sha256"}
    assert RenderRecord.from_dict(old).png_sha256 == {} and "png_sha256" not in RenderRecord.from_dict(old).to_dict()
