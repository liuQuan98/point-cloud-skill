"""Composite first view at the engine/tool level (synthetic room, CPU renderer, no LLM): tile renders are
registered and usable with tile-local pixels, the composite has no render ID, arrows sit at exact angles, labels,
the agent camera, the option record, and the fallback when a registry cannot make it."""

from __future__ import annotations

import json
import math
import re

import numpy as np
import pytest
from PIL import Image

from point_cloud_skill.session.factory import engine_for
from point_cloud_skill.contracts import Handle
from point_cloud_skill.render import composite as comp
from point_cloud_skill.runtime.engine import Engine

ROOM = "synthetic:table_chairs"


def _engine(run_dir, layout, track="T1"):
    return engine_for(ROOM, run_dir / layout, track=track, first_view=layout)


def _act(eng, n, tool, args):
    return eng.execute({"protocol": "pch/1", "tool": tool, "args": args})


@pytest.fixture(scope="module")
def runs():
    """Both layouts' o:0 (built once; the run dirs live under outputs/pytest)."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "outputs" / "pytest" / "composite_first_view"
    import shutil

    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    out = {}
    for layout in comp.LAYOUTS:
        eng = _engine(root, layout)
        out[layout] = (eng, eng.initial_observation("find the table"))
    yield out
    for eng, _ in out.values():
        eng.close()


def _fv(obs):
    return obs.result["first_view"]


@pytest.mark.parametrize("layout, n_tiles, bearings", [("composite_a", 4, [45, 135, 225, 315]),
                                                        ("composite_b", 4, [45, 165, 285])])
def test_tiles_registered_and_described(runs, layout, n_tiles, bearings):
    eng, obs = runs[layout]
    fv = _fv(obs)
    assert fv["layout"] == layout and obs.images == []
    tiles = fv["tiles"]
    assert [t["tile"] for t in tiles] == [1, 2, 3, 4]
    for t in tiles:
        h = Handle.parse(t["render_id"])
        assert h in eng.renders, t
        rec = eng.renders[h].record
        assert set(rec.variants) >= {"clean", "ids", "depth"}
        assert list(t["origin"]) == list(comp.SLOT_ORIGINS[t["tile"] - 1])
        assert rec.camera.width == comp.TILE_W and rec.camera.height == comp.TILE_H
        assert rec.cutaway is not None and rec.cutaway.mode == "auto"     # the initial cutaway stays active
    views = sorted((t for t in tiles if not t["plan"]), key=lambda t: t["view"])
    assert [t["bearing_deg"] for t in views] == bearings
    assert sum(t["plan"] for t in tiles) == (layout == "composite_b")
    assert "no render_id" in fv["image"] and "tile-local" in fv["image"]
    assert eng.composites == {"o:0": "artifacts/first_view_o0.png"}
    img = Image.open(eng.run_dir / eng.composites["o:0"])
    assert img.size == (comp.COMPOSITE_W, comp.COMPOSITE_H)
    man = json.loads((eng.run_dir / "run.json").read_text())
    assert man["config"]["first_view"] == layout and man["config"]["initial_cutaway"] is True
    assert man["config"]["first_view_render_s"] > 0


def test_layout_a_tiles_sit_where_cameras_stand(runs):
    eng, obs = runs["composite_a"]
    where = {t["camera_at"]: t["tile"] for t in _fv(obs)["tiles"]}
    assert where == {"NW": 1, "NE": 2, "SW": 3, "SE": 4}
    v1 = next(t for t in _fv(obs)["tiles"] if t.get("view") == 1)
    assert v1["camera_at"] == "SW" and v1["looking"] == "NE" and v1["tile"] == 3


def test_agent_camera_is_view_1(runs):
    for layout in comp.LAYOUTS:
        eng, obs = runs[layout]
        v1 = next(t for t in _fv(obs)["tiles"] if t.get("view") == 1)
        assert eng.view.camera == eng.renders[Handle.parse(v1["render_id"])].record.camera
        assert obs.view_state.camera == eng.view.camera
        assert eng.view.cutaway is not None


def test_tile_pixels_are_the_tile_render_pixels(runs):
    """The composite pastes tiles unscaled: away from labels, composite pixels equal the tile's clean PNG."""
    eng, obs = runs["composite_b"]
    big = np.asarray(Image.open(eng.run_dir / eng.composites["o:0"]).convert("RGB"))
    for t in _fv(obs)["tiles"]:
        rec = eng.renders[Handle.parse(t["render_id"])].record
        tile = np.asarray(Image.open(eng.run_dir / rec.variants["clean"]).convert("RGB"))
        x0, y0 = t["origin"]
        # a block in the middle of the right half (no label, no arrow, no locator, no border)
        ys, xs = slice(60, 110), slice(500, 600) if t["plan"] else slice(250, 400)
        if t["plan"]:
            ys = slice(320, 400)
        assert np.array_equal(big[y0 + ys.start:y0 + ys.stop, x0 + xs.start:x0 + xs.stop], tile[ys, xs]), t


def test_pick_inspect_region_on_a_tile_with_tile_local_pixels(run_dir):
    eng = _engine(run_dir, "composite_a")
    try:
        obs = eng.initial_observation("find the table")
        tile = next(t for t in _fv(obs)["tiles"] if t.get("view") == 2)
        rid = Handle.parse(tile["render_id"])
        ids = eng.renders[rid].images["ids"]
        ys, xs = np.nonzero(ids >= 0)
        y, x = int(np.median(ys)), int(np.median(xs))
        if ids[y, x] < 0:
            y, x = int(ys[len(ys) // 2]), int(xs[len(xs) // 2])
        o = _act(eng, 1, "select.pick", {"render_id": str(rid), "pixel": [x, y]})
        assert o.status == "ok", o.error
        assert o.result["point_id"] == int(ids[y, x])
        box = [x - 20, y - 20, x + 20, y + 20]
        o = _act(eng, 2, "select.region", {"render_id": str(rid), "box": box})
        assert o.status == "ok", o.error
        sub = ids[box[1]:box[3] + 1, box[0]:box[2] + 1]
        assert o.result["n_active"] == len(np.unique(sub[sub >= 0]))
        prev = o.created[0]
        o = _act(eng, 3, "candidate.inspect", {"handles": [str(prev)]})
        assert o.status == "ok", o.error
        # marks on a tile: propose, then the marked render of the agent view (View 1) takes its mark numbers
        o = _act(eng, 4, "candidate.propose", {"scale": "coarse"})
        assert o.status == "ok", o.error
        mr = o.images[0]
        assert mr.marks
        o = _act(eng, 5, "candidate.inspect", {"render_id": str(mr.render_id), "marks": [min(mr.marks)]})
        assert o.status == "ok", o.error
        # view.orbit continues from View 1
        v1 = eng.renders[Handle.parse(next(t for t in _fv(obs)["tiles"] if t.get("view") == 1)["render_id"])]
        assert mr.camera == v1.record.camera
    finally:
        eng.close()


@pytest.mark.parametrize("bad", ["r:99", "composite", "r:0"])
def test_made_up_composite_id_is_unknown_handle(run_dir, bad):
    eng = _engine(run_dir, "composite_b")
    try:
        eng.initial_observation("t")
        o = _act(eng, 1, "select.pick", {"render_id": bad, "pixel": [700, 300]})
        assert o.status == "error" and o.error.code.value in ("UNKNOWN_HANDLE",), o.error
    finally:
        eng.close()


def test_composite_pixel_beyond_a_tile_is_invalid(run_dir):
    """Composite coordinates on a tile render are out of the tile's 640x478 range."""
    eng = _engine(run_dir, "composite_b")
    try:
        obs = eng.initial_observation("t")
        rid = _fv(obs)["tiles"][3]["render_id"]
        o = _act(eng, 1, "select.pick", {"render_id": rid, "pixel": [900, 700]})
        assert o.status == "error" and o.error.code.value == "INVALID_ARGS"
    finally:
        eng.close()


@pytest.mark.parametrize("layout", comp.LAYOUTS)
def test_arrows_at_exact_angles(runs, layout):
    eng, obs = runs[layout]
    views = sorted((t for t in _fv(obs)["tiles"] if not t["plan"]), key=lambda t: t["view"])
    cams = [eng.renders[Handle.parse(t["render_id"])].record.camera for t in views]
    bearings = [comp.view_bearing(c.eye, c.target) for c in cams]
    box = comp.locator_box() if layout == "composite_a" else (0, 0, comp.TILE_W, comp.TILE_H)
    size = 11 if layout == "composite_a" else 16
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    r = min(w, h) / 2 - size - 4
    big = np.asarray(Image.open(eng.run_dir / eng.composites["o:0"]).convert("RGB")).astype(int)
    for b, (tail, head) in zip(bearings, comp.arrow_geometry(box, bearings, size)):
        ang = math.degrees(math.atan2(-(head[1] - tail[1]), head[0] - tail[0])) % 360
        assert abs((ang - b + 180) % 360 - 180) < 1e-9          # image angle == bearing (N = +Y = image up)
        assert math.hypot(tail[0] - cx, tail[1] - cy) == pytest.approx(r)
        assert x <= tail[0] - size and tail[0] + size <= x + w and y <= tail[1] - size and tail[1] + size <= y + h
        # the drawn circle: red ring around the tail
        ring = big[int(tail[1]) - size - 2:int(tail[1]) + size + 3, int(tail[0]) - size - 2:int(tail[0]) + size + 3]
        red = (np.abs(ring - np.array(comp.ARROW_RGB)).sum(axis=2) < 60).sum()
        assert red > 2 * size, (layout, b)


def test_labels_and_compass():
    assert comp.compass(0) == "E" and comp.compass(90) == "N" and comp.compass(45) == "NE"
    assert comp.compass(165) == "WNW" and comp.compass(285) == "SSE" and comp.compass(-45) == "SE"
    assert [comp.compass(b) for b in (11.24, 11.26, 348.76, 359.9)] == ["E", "ENE", "E", "E"]
    lab = comp.tile_label(2, "r:7", (5.0, 1.0, 3.0), (1.0, 2.0, 0.0))
    assert re.fullmatch(r"View 2 · r:7: camera [A-Z]{1,3}, looking [A-Z]{1,3} \(\d{1,3} deg\)", lab), lab
    w = comp.view_words((5.0, 1.0, 3.0), (1.0, 2.0, 0.0))
    assert w["bearing_deg"] == round(math.degrees(math.atan2(1, -4)) % 360) == 166
    assert w["looking"] == "WNW" and w["camera_at"] == "ESE"
    assert comp.plan_label("r:1") == "Floor plan · r:1 (top view, N = +Y)"


def test_compass_names_of_b_views():
    assert [comp.compass(b) for b in (45, 165, 285)] == ["NE", "WNW", "SSE"]
    assert [comp.compass(b + 180) for b in (45, 165, 285)] == ["SW", "ESE", "NNW"]


def test_composite_is_deterministic(run_dir):
    pngs = []
    for k in range(2):
        eng = _engine(run_dir / str(k), "composite_b")
        eng.initial_observation("t")
        pngs.append((eng.run_dir / eng.composites["o:0"]).read_bytes())
        eng.close()
    assert pngs[0] == pngs[1]


def test_fallback_without_first_view_support(run_dir):
    """A registry without first_view (the fakes): INITIAL_VIEW_FAILED and the default initial view."""
    from point_cloud_skill.runtime.fakes import make_fake_engine

    eng = make_fake_engine(run_dir, first_view="composite_a")
    obs = eng.initial_observation("t")
    assert eng.composites == {} and "first_view" not in obs.result and len(obs.images) == 1
    evs = [json.loads(x) for x in (run_dir / "events.jsonl").read_text().splitlines()]
    warns = [e["payload"] for e in evs if e["type"] == "warning"]
    assert any(w["code"] == "INITIAL_VIEW_FAILED" and "composite_a" in w["message"] for w in warns)
    eng.close()


def test_bad_option_rejected(run_dir):
    from point_cloud_skill.runtime.fakes import FakeRegistry
    from point_cloud_skill.testing.fakes import FakeRenderer, FakeScene, FakeStore

    with pytest.raises(ValueError, match="first_view"):
        Engine(FakeStore(FakeScene()), FakeRenderer(), FakeRegistry(), run_dir, first_view="composite_c")


def test_default_unchanged(run_dir):
    eng = engine_for(ROOM, run_dir / "d", first_view="default")
    obs = eng.initial_observation("t")
    assert eng.first_view == "default" and eng.composites == {} and obs.result == {} and len(obs.images) == 1
    assert json.loads((eng.run_dir / "run.json").read_text())["config"]["first_view"] == "default"
    eng.close()


def test_front_ends_default_to_layout_a(run_dir):
    """pcs sessions use layout A: the session factory's engines start with composite_a."""
    from point_cloud_skill.runtime.first_view import FRONT_END_FIRST_VIEW
    from point_cloud_skill.session.factory import FIRST_VIEW

    assert FRONT_END_FIRST_VIEW == FIRST_VIEW == "composite_a"
    assert engine_for(ROOM, run_dir / "fa").first_view == "composite_a"
