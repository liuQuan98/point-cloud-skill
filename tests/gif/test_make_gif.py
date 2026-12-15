"""GIF parts of a recorded session: the split rule and its boundaries, storage actions skipped but counted, every
image taken from the caller's provider (also after the session's renders were deleted), the first-view fallback,
width/size limits, no metadata, open and ended sessions, tolerance of extra log fields, the command line.

The session is recorded once with the real engine on the synthetic room (CPU renderer, no model); storage actions
are injected into its log (the engine records them like any other action)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from point_cloud_skill.gif import make_gif as mg
from point_cloud_skill.gif.make_gif import collect_steps, make_gifs, part_ranges, part_steps, recorded_images

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "outputs" / "pytest" / "gif"

ACTIONS = [
    ("view.preset", {"preset": "top"}, "look from above first"),
    ("candidate.propose", {"scale": "coarse"}, None),
    ("view.orbit", {"d_yaw_deg": 30}, None),
    ("candidate.inspect", {"handles": ["ps:1/c:1"]}, "the big one in the middle"),
    ("select.save", {"source": "ps:1/c:1", "name": "table", "label": "table"}, None),
    ("measure.box", {"handle": "obj:1"}, None),
    ("view.orbit", {"d_yaw_deg": -60, "variants": ["clean"]}, None),
    ("answer.final", {"answer": "the table", "confidence": 0.8, "limitations": "none",
                      "grounding": [{"handle": "obj:1", "role": "target"}]}, "done"),
]


def _scene():
    from point_cloud_skill.scene import fixtures

    return fixtures.make("table_chairs")


def _needs_ids() -> bool:
    """Whether this engine still wants ``action_id``/``observation_id`` on each action."""
    try:
        from point_cloud_skill.contracts.wire import ActionEnvelope

        ActionEnvelope.from_dict({"tool": "view.preset", "args": {}})
        return False
    except Exception:  # noqa: BLE001
        return True


def _record(run_dir: Path, actions) -> None:
    from point_cloud_skill.session.factory import engine_for

    eng = engine_for("synthetic:table_chairs", run_dir)
    eng.initial_observation("Find the table.")
    ids = _needs_ids()
    for n, (tool, args, memo) in enumerate(actions, start=1):
        a = {"tool": tool, "args": args}
        if memo:
            a["memo"] = memo
        if ids:
            a.update({"protocol": "pch/1", "action_id": f"a:{n}", "observation_id": str(eng.latest_observation)})
        obs = eng.execute(a)
        assert obs.status in ("ok", "empty"), (tool, obs.error)
    eng.close()


def _events(run: Path) -> list[dict]:
    return [json.loads(x) for x in (run / "events.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


def _write_events(run: Path, events: list[dict]) -> None:
    for i, e in enumerate(events):
        e["seq"] = i
    (run / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")


def _obs_n(e: dict) -> int | None:
    if e.get("type") != "observation":
        return None
    return int(str(e["payload"]["observation_id"]).split(":")[1])


def inject_storage(run: Path, after: int, tool: str, args: dict, key: str) -> None:
    """Insert a storage action answered by observation ``o:after+1`` right after ``o:after``; later observations
    move up by one (as the engine numbers them)."""
    events = _events(run)
    rid = events[0]["run_id"]
    for e in events:
        n = _obs_n(e)
        if n is not None and n > after:
            e["payload"]["observation_id"] = f"o:{n + 1}"
    at = next(i for i, e in enumerate(events) if _obs_n(e) == after) + 1
    mk = lambda t, p: {"seq": 0, "run_id": rid, "t": 0.0, "type": t, "action_id": key, "payload": p}  # noqa: E731
    new = [mk("action_proposed", {"actor": "agent", "raw": {"tool": tool, "args": args, "memo": "tidy up"},
                                  "tool": tool}),
           mk("action_started", {"tool": tool, "args": args, "actor": "agent"}),
           mk("action_completed", {"tool": tool, "status": "ok", "error_code": None, "state_changed": False,
                                   "scene_rev": 0, "created": [], "renders": [], "commits": [], "actor": "agent"}),
           mk("observation", {"observation_id": f"o:{after + 1}", "action_id": key, "run_status": "RUNNING",
                              "status": "ok", "scene_rev": 0, "state_changed": False,
                              "result": {"deleted": ["renders/r0005_clean.png"]}, "images": [], "warnings": []})]
    _write_events(run, events[:at] + new + events[at:])


@pytest.fixture(scope="module")
def session() -> Path:
    """The recorded session (o:0 .. o:8, answer at o:8)."""
    if ROOT.exists():
        shutil.rmtree(ROOT)
    run = ROOT / "session"
    run.parent.mkdir(parents=True)
    _record(run, ACTIONS)
    return run


@pytest.fixture(scope="module")
def with_storage(session) -> Path:
    """The session with two storage actions: ``storage.delete`` as o:4 and ``storage.regenerate`` as o:8
    (o:0 .. o:10, answer at o:10)."""
    run = ROOT / "with_storage"
    shutil.copytree(session, run)
    inject_storage(run, 3, "storage.delete", {"renders": ["r:5"]}, "a:s1")
    inject_storage(run, 7, "storage.regenerate", {"renders": ["r:5"]}, "a:s2")
    return run


class Provider:
    """A ``render_path`` that serves PNGs from another folder and records each request."""

    def __init__(self, source: Path, composite: bool = True) -> None:
        self.inner = recorded_images(source)
        self.composite = composite
        self.calls: list[tuple[str, str]] = []

    def __call__(self, rid: str, variant: str) -> Path:
        self.calls.append((rid, variant))
        if variant == "composite" and not self.composite:
            raise KeyError(rid)
        return self.inner(rid, variant)


def _gif_frames(path: Path) -> int:
    with Image.open(path) as im:
        return im.n_frames


def gif_blocks(data: bytes) -> list[tuple[int, bytes]]:
    """``(label, first sub-block)`` of every extension block of a GIF file (0xFE = comment, 0xFF = application)."""
    assert data[:6] in (b"GIF87a", b"GIF89a")
    flags = data[10]
    i = 13 + (3 * 2 ** ((flags & 7) + 1) if flags & 0x80 else 0)
    out = []

    def skip_sub(i: int) -> tuple[int, bytes]:
        first = b""
        while data[i]:
            if not first:
                first = data[i + 1:i + 1 + data[i]]
            i += data[i] + 1
        return i + 1, first

    while data[i] != 0x3B:
        if data[i] == 0x21:
            label = data[i + 1]
            i, first = skip_sub(i + 2)
            out.append((label, first))
        elif data[i] == 0x2C:
            f = data[i + 9]
            i += 10 + (3 * 2 ** ((f & 7) + 1) if f & 0x80 else 0)
            i, _ = skip_sub(i + 1)
        else:
            raise AssertionError(f"bad GIF block 0x{data[i]:02x} at {i}")
    return out


# ------------------------------------------------------------------------------------------------ split rule
@pytest.mark.parametrize("last, n, expected", [
    (0, 20, [(0, 0)]), (1, 20, [(0, 1)]), (20, 20, [(0, 20)]), (21, 20, [(0, 20), (20, 21)]),
    (45, 20, [(0, 20), (20, 40), (40, 45)]), (7, 3, [(0, 3), (3, 6), (6, 7)]), (6, 3, [(0, 3), (3, 6)]),
    (3, 1, [(0, 1), (1, 2), (2, 3)]),
])
def test_part_ranges(last, n, expected):
    assert part_ranges(last, n) == expected


@pytest.mark.parametrize("bad", [0, -1])
def test_part_ranges_rejects_bad_steps_per_file(bad):
    with pytest.raises(ValueError):
        part_ranges(10, bad)


def test_steps_of_the_recorded_session(session):
    rec = collect_steps(session)
    assert rec.last_obs == len(ACTIONS) and rec.finished
    assert [s.obs for s in rec.steps] == list(range(len(ACTIONS) + 1))
    assert rec.steps[0].image == ("o:0", "composite") and rec.steps[0].camera is not None
    assert rec.steps[1].image == ("r:5", "clean") and rec.steps[1].note == "look from above first"
    assert rec.steps[2].image[1] == "marked"
    assert rec.steps[3].caption.startswith("Step 3: Rotated the view 30 deg")
    assert rec.steps[5].image is None and "'table'" in rec.steps[5].caption
    assert rec.steps[-1].final and rec.steps[-1].note == "done"
    assert rec.answer["answer"] == "the table" and rec.task == "Find the table."
    assert all("{" not in s.caption for s in rec.steps)


def test_storage_actions_skipped_but_counted(with_storage):
    rec = collect_steps(with_storage)
    assert rec.last_obs == len(ACTIONS) + 2
    obs = [s.obs for s in rec.steps]
    assert 4 not in obs and 8 not in obs
    assert obs == [0, 1, 2, 3, 5, 6, 7, 9, 10]
    assert not any("tidy up" == s.note or "deleted" in s.caption.lower() for s in rec.steps)
    assert rec.steps[4].caption.startswith("Step 5: Inspected")         # numbers follow the log, not the shown steps
    assert rec.steps[-1].final and rec.steps[-1].obs == 10
    assert [o.obs for o in rec.ops if o.family == "storage"] == [4, 8]       # but they keep a progress slot
    ranges = part_ranges(rec.last_obs, 4)
    assert ranges == [(0, 4), (4, 8), (8, 10)]
    assert [s.obs for s in part_steps(rec.steps, 4, 8)] == [5, 6, 7]      # o:4 and o:8 are storage: not shown
    assert [s.obs for s in part_steps(rec.steps, 8, 10)] == [9, 10]


# ------------------------------------------------------------------------------------------------ GIF parts
def test_parts_boundaries_and_provider(with_storage):
    out = ROOT / "out_parts"
    prov = Provider(with_storage)
    calls = []

    def loader():
        calls.append(1)
        return _scene()

    paths = make_gifs(with_storage, out, 3, render_path=prov, scene=loader, backend="cpu", tween=0)
    rec = collect_steps(with_storage)
    ranges = part_ranges(rec.last_obs, 3)
    assert ranges == [(0, 3), (3, 6), (6, 9), (9, 10)]
    assert [p.name for p in paths] == ["part_01.gif", "part_02.gif", "part_03.gif", "part_04.gif"]
    assert sorted(p.name for p in out.iterdir()) == [p.name for p in paths]
    assert calls == [1]
    for p, (a, b) in zip(paths, ranges):
        steps = part_steps(rec.steps, a, b)
        assert _gif_frames(p) == max(1, len(steps)), (p.name, [s.obs for s in steps])
    # the boundary step o:3 ends part 1 and starts part 2; o:6 ends part 2 and starts part 3
    assert [s.obs for s in part_steps(rec.steps, *ranges[0])][-1] == 3
    assert [s.obs for s in part_steps(rec.steps, *ranges[1])] == [3, 5, 6]
    assert [s.obs for s in part_steps(rec.steps, *ranges[2])][0] == 6
    shown = {s.image for s in rec.steps if s.image is not None}
    assert set(prov.calls) == shown and len(prov.calls) == len(shown)  # every image once, from the provider only


def test_default_split_is_one_part(session):
    paths = make_gifs(session, ROOT / "out_default", scene=_scene(), backend="cpu", tween=2)
    assert [p.name for p in paths] == ["part_01.gif"]
    with Image.open(paths[0]) as im:
        assert im.width == mg.MAX_WIDTH


def test_closed_session_with_deleted_renders(session):
    """After ``answer.final`` with cleanup: the PNGs are gone, the provider re-supplies them."""
    run = ROOT / "cleaned"
    shutil.copytree(session, run)
    for p in list((run / "renders").glob("*.png")) + [run / "artifacts" / "first_view_o0.png"]:
        p.unlink()
    with pytest.raises(FileNotFoundError):
        make_gifs(run, ROOT / "out_cleaned_fail", scene=_scene(), backend="cpu", tween=0)
    prov = Provider(session)
    paths = make_gifs(run, ROOT / "out_cleaned", render_path=prov, scene=_scene(), backend="cpu", tween=0)
    assert len(paths) == 1 and paths[0].is_file()
    assert ("o:0", "composite") in prov.calls


def test_first_view_falls_back_to_tiles(session):
    prov = Provider(session, composite=False)
    make_gifs(session, ROOT / "out_tiles", render_path=prov, scene=_scene(), backend="cpu", tween=0)
    tiles = [t["render_id"] for t in collect_steps(session).tiles]
    assert len(tiles) == 4
    assert all((r, "clean") in prov.calls for r in tiles)


def test_provider_must_give_a_file(session):
    with pytest.raises(FileNotFoundError, match="render_path"):
        make_gifs(session, ROOT / "out_missing", render_path=lambda r, v: ROOT / "nope.png", scene=_scene(),
                  backend="cpu", tween=0)


def test_width_size_and_no_metadata(session):
    wide = make_gifs(session, ROOT / "out_wide", 4, scene=_scene(), backend="cpu", width=2000, tween=1)
    small = make_gifs(session, ROOT / "out_small", 4, scene=_scene(), backend="cpu", width=480, tween=1)
    tight = make_gifs(session, ROOT / "out_tight", 4, scene=_scene(), backend="cpu", tween=1, max_bytes=1)
    for p in wide:
        with Image.open(p) as im:
            assert im.size == (1280, 800)
    for p in small:
        with Image.open(p) as im:
            assert im.size == (480, 300)
    for a, b in zip(wide, tight):   # a size target shrinks the palette
        assert b.stat().st_size < a.stat().st_size
    for p in wide + small + tight:
        blocks = gif_blocks(p.read_bytes())
        assert not [b for b in blocks if b[0] == 0xFE], "comment extension"
        assert all(first == b"NETSCAPE2.0" for label, first in blocks if label == 0xFF), blocks
        with Image.open(p) as im:
            assert not ({"comment", "icc_profile", "exif", "xmp"} & set(im.info))
        assert p.stat().st_size <= mg.MAX_BYTES


# ------------------------------------------------------------------------------------------------ session states
def _truncate_after(src: Path, dst: Path, obs: int, finished: dict | None = None) -> Path:
    shutil.copytree(src, dst)
    events = _events(dst)
    cut = next(i for i, e in enumerate(events) if _obs_n(e) == obs) + 1
    events = events[:cut]
    if finished is not None:
        events.append({"seq": 0, "run_id": events[0]["run_id"], "t": 0.0, "type": "run_finished",
                       "action_id": None, "payload": finished})
    _write_events(dst, events)
    return dst


def test_open_session(session):
    run = _truncate_after(session, ROOT / "open", 3)
    rec = collect_steps(run)
    assert not rec.finished and rec.last_obs == 3 and not any(s.final for s in rec.steps)
    paths = make_gifs(run, ROOT / "out_open", 2, scene=_scene(), backend="cpu", tween=0)
    assert [p.name for p in paths] == ["part_01.gif", "part_02.gif"]


def test_ended_without_answer(session):
    run = _truncate_after(session, ROOT / "ended", 3, {"outcome": "no_answer", "reason": "ended by the agent",
                                                      "state": "FINISHED"})
    rec = collect_steps(run)
    assert rec.finished and rec.answer is None
    assert rec.steps[-1].final and rec.steps[-1].obs == 3
    assert rec.steps[-1].caption == "Session ended without an answer (ended by the agent)."
    make_gifs(run, ROOT / "out_ended", scene=_scene(), backend="cpu", tween=0)


def test_extra_fields_and_event_types_are_ignored(session):
    run = ROOT / "future"
    shutil.copytree(session, run)
    events = _events(run)
    for e in events:
        e["extra"] = 1
        e["payload"]["future_field"] = {"x": 1}
        if e["type"] == "render":
            e["payload"]["record"]["png_sha256"] = "0" * 64
            e["payload"]["record"]["camera"]["lens"] = "new"
    events.insert(3, {"seq": 0, "run_id": "x", "t": 0.0, "type": "future_event", "action_id": None, "payload": {}})
    _write_events(run, events)
    with (run / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"partial": ')   # a crash mid-write
    a, b = collect_steps(session), collect_steps(run)
    assert [(s.obs, s.image, s.caption) for s in a.steps] == [(s.obs, s.image, s.caption) for s in b.steps]
    assert all(s.camera is not None for s in b.steps if s.image is not None)


def test_answer_without_answer_json(session):
    run = ROOT / "no_answer_json"
    shutil.copytree(session, run)
    (run / "artifacts" / "answer.json").unlink()
    rec = collect_steps(run)
    assert rec.answer["answer"] == "the table"


def test_scene_forms(session):
    from point_cloud_skill.scene import SceneStore

    loaded = _scene()
    store = SceneStore(loaded, seed=0)
    for form in (loaded, store, store.state, lambda: loaded):
        st = mg.scene_state(form, {})
        assert np.asarray(st.xyz).shape == loaded.xyz.shape
    with pytest.raises(TypeError):
        mg.scene_state(42, {})


def test_geometry_check_uses_the_geometry_at_the_start(session, capsys):
    """Each pcs call rewrites ``run.json``, which then holds the geometry after the session's edits; the check must
    use the one of the ``run_started`` event."""
    from dataclasses import replace

    run = ROOT / "edited"
    shutil.copytree(session, run)
    man = json.loads((run / "run.json").read_text(encoding="utf-8"))
    man["scene"]["geometry_fingerprint"] = "geometry after an edit"
    (run / "run.json").write_text(json.dumps(man), encoding="utf-8")
    rec = mg.collect_steps(run)
    mg.scene_state(_scene(), rec.manifest, rec.fingerprint)
    assert "warning" not in capsys.readouterr().err
    other = _scene()
    mg.scene_state(replace(other, xyz=other.xyz + 1.0), rec.manifest, rec.fingerprint)
    assert "geometry differs" in capsys.readouterr().err


def test_only_targets_are_highlighted_as_the_answer():
    def g(role, n):
        return {"handle": f"sel:{n}", "role": role, "point_ids": f"artifacts/{n}.npy"}

    desk, bed, chair = g("target", 1), g("reference", 2), g("other", 3)
    assert mg.answer_sets({"grounding": [desk, bed, chair]}) == [desk]
    assert mg.answer_sets({"grounding": [bed, chair]}) == [bed, chair]       # no target: show what there is
    assert mg.answer_sets({"grounding": [{"handle": "sel:1", "role": "target"}, bed]}) == [bed]   # no point file
    assert mg.answer_sets(None) == mg.answer_sets({"grounding": None}) == []


def test_command_line(session, capsys):
    out = ROOT / "out_cli"
    assert mg.main([str(session), "--out-dir", str(out), "--backend", "cpu", "--tween", "0"]) == 0
    assert capsys.readouterr().out.split() == [str(out / "part_01.gif")]
    assert mg.main([str(ROOT / "nowhere")]) == 1
