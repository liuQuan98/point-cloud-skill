"""The GIF dashboard without a scene: text helpers, the session clock, the progress slots for any number of calls, every
panel for every kind of action, neutral answer colours, and the GIF writer (complete frames back, smaller palettes)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from point_cloud_skill.gif import dashboard as db
from point_cloud_skill.gif.make_gif import _clocks

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs" / "pytest" / "gif_dashboard"


def _card(tool, status="ok", result=None, args=None, created=(), error_code=None):
    return SimpleNamespace(tool=tool, status=status, result=result, args=args, created=list(created),
                           error_code=error_code)


def _op(n: int, tool: str, status: str = "ok", **kw) -> db.Op:
    return db.Op(f"a:{n}", n, tool, db.family(tool), status, [("x", str(n)), ("name", '"table"')], "ok", f"Step {n}.",
                 wall_s=11.0 * n, pcs_s=1.0 * n, **kw)


def _board(*ops: db.Op, task: str = "Where is the chair?") -> db.Board:
    first = db.Op("o:0", 0, "start", "start", "ok", [], "ok", "Started.")
    return db.Board("TASK", task, "synthetic:room", [first, *ops], views=list(range(1, len(ops) + 2)))


# ------------------------------------------------------------------------------------------------ text
def test_family_and_brief_values():
    assert db.family("view.preset") == "view" and db.family("relation.query") == "measure"
    assert db.family("answer.final") == "answer" and db.family("storage.delete") == "storage"
    assert db.family(None) == db.family("initial view") == db.family("nonsense.tool") == "start"
    assert db.brief_value({"min": [0.951, -2, 0], "max": [2.2, 3.5, 2.5]}) == "[0.95,-2,0]->[2.2,3.5,2.5]"
    assert db.brief_value(["ps:1/c:19", "ps:1/c:22"]) == "[c:19 c:22]"
    assert db.brief_value("obj:1") == "obj:1" and db.brief_value("top") == '"top"'
    assert db.brief_value([{"handle": "obj:1", "role": "target"}]) == "[obj:1:target]"
    args = db.call_args({"answer": "café, \"yes\"", "confidence": 0.5, "grounding": [], "limitations": "x"})
    assert args == [("answer", '"cafe, "yes""')]


def test_outcomes():
    assert db.outcome_text(_card("measure.box", "error", error_code="UNKNOWN_HANDLE")) == "failed: unknown handle"
    assert db.outcome_text(_card("answer.final", "not_run")) == "not run"
    assert db.outcome_text(_card("measure.distance", result={"distance_m": 1.234})) == "1.23 m"
    assert db.outcome_text(_card("measure.box", result={"size_m": [1.6, 0.9, 0.729]})) == "1.6 x 0.9 x 0.73 m"
    assert db.outcome_text(_card("relation.query", result={"relation": "left_of", "holds": False})) == "left_of: no"
    assert db.outcome_text(_card("select.save", created=["obj:1"])) == "obj:1"
    assert db.outcome_text(_card("view.orbit")) == "ok"


def test_task_is_never_cut():
    width = db.W - 2 * db.M - db.G - db.RIGHT_W - 30
    task = " ".join(f"word{i}" for i in range(220))      # far longer than any benchmark question
    _, lh, lines = db.task_lines(task, width)
    assert " ".join(t for t, _ in lines) == task
    L = db.make_layout(task)
    assert L.scene_img[1] >= db.M + 32 + lh * len(lines)
    assert len(db.task_lines("Where is the chair?", width)[2]) == 1
    huge = db.make_layout("word " * 5000)                # a pathological task still leaves room for the scene
    assert huge.scene_img[3] - huge.scene_img[1] > 200


def test_situation_is_drawn_above_the_question():
    """A situated question reads as "situation, question", neither of them cut, and the header grows to hold both."""
    width = db.W - 2 * db.M - db.G - db.RIGHT_W - 30
    b = _board(task="How many chairs are behind me?")
    plain = _draw(b, 0)
    b.situation = "I am sitting on the piano bench facing the piano."
    _, _, lines = db.task_lines(b.task, width, b.situation)
    assert lines == [(b.situation, db.DIM), (b.task, db.TEXT)]
    x0, y0, x1, _ = db.make_layout(b.task, b.situation).scene
    title_row = (x0, y0 + 30, x1, y0 + 74)
    assert _draw(b, 0).crop(title_row).tobytes() != plain.crop(title_row).tobytes()
    long = " ".join(f"word{i}" for i in range(150))      # longer than any MSQA situation
    _, lh, lines = db.task_lines(b.task, width, long)
    assert " ".join(t for t, _ in lines) == f"{long} {b.task}"
    assert db.make_layout(b.task, long).scene_img[1] >= db.M + 32 + lh * len(lines)


def test_fmt_time():
    assert [db.fmt_time(s) for s in (-1, 0, 59.9, 61, 3600, 90061)] == ["0:00", "0:00", "0:59", "1:01", "1:00:00",
                                                                      "25:01:01"]


# ------------------------------------------------------------------------------------------------ clock
def _ev(t, typ, obs=None):
    return {"t": t, "type": typ, "payload": {"observation_id": f"o:{obs}"} if obs is not None else {}}


def test_clock_splits_calls_from_the_time_between_them():
    at, total = _clocks([_ev(100.0, "run_started"), _ev(102.0, "observation", 0),          # start: 2 s
                         _ev(132.0, "action_proposed"), _ev(133.0, "observation", 1),      # 30 s later, 1 s
                         _ev(140.0, "run_finished")])
    assert at == {0: (2.0, 2.0), 1: (33.0, 3.0)} and total == 40.0


def test_clock_survives_bad_times():
    at, total = _clocks([_ev(None, "run_started"), _ev(50.0, "observation", 0), _ev(0.0, "action_proposed"),
                         _ev("x", "observation", 1), _ev(55.0, "observation", 2)])
    walls = [at[n][0] for n in (0, 1, 2)]
    assert walls == sorted(walls) and total == 5.0 and all(inside <= wall for wall, inside in at.values())
    assert _clocks([]) == ({}, 0.0)


# ------------------------------------------------------------------------------------------------ panels
@pytest.mark.parametrize("n", [1, 7, 20, 21, 60, 100, 120])
def test_slots_fit_their_area(n):
    per, size, gap = db.slot_grid(n, 500, 62)
    rows = -(-n // per)
    assert size >= 5 and per * size + (per - 1) * gap <= 500 and rows * size + (rows - 1) * gap <= 62


def _draw(b: db.Board, k: int, first: int = 0, last: int | None = None, done: int | None = None) -> Image.Image:
    L = db.make_layout(b.task, b.situation)
    fr = db.chrome(L)
    d = ImageDraw.Draw(fr)
    db.draw_scene_panel(d, L, b, True)
    db.draw_agent_panel(fr, L, b, k, Image.new("RGB", (100, 80), (200, 200, 200)), "r:2, 1/3", 0.5, 0.5)
    db.draw_progress(fr, L, b, k, first, last if last is not None else b.ops[-1].obs, k if done is None else done)
    db.draw_call(d, L, b, k)
    assert fr.size == (db.W, db.H)
    return fr


def test_panels_draw_every_kind_of_action():
    b = _board(_op(1, "view.preset", note="a note " * 30), _op(2, "candidate.inspect", "error"),
               _op(3, "select.save", batch_id="b:1", batch="1/3"), _op(3, "measure.box", batch_id="b:1", batch="2/3"),
               _op(3, "answer.final", "not_run", batch_id="b:1", batch="3/3"), _op(4, "storage.delete"),
               _op(5, "edit.delete", "empty"), _op(6, "relation.query"), _op(7, "answer.final"),
               db.Op("end", 7, "session end", "start", "ok", [], "ended", "Session ended."))
    for k in range(len(b.ops)):
        _draw(b, k)


@pytest.mark.parametrize("n", [1, 20, 45, 300])
def test_progress_fills_as_calls_are_made(n):
    b = _board(*(_op(i, "answer.final" if i == n else "view.orbit") for i in range(1, n + 1)))
    x0, y0, x1, _ = db.make_layout(b.task).prog

    def white(k: int) -> int:
        slots = np.asarray(_draw(b, k).crop((x0, y0 + 40, x1 - 190, y0 + 110)))
        return int((slots == db.ANSWER_RGB).all(axis=2).sum())

    assert white(n) > white(n - 1) + 4                   # the answer's slot is filled once reached


def test_answer_card_is_neutral():
    """No green or red on the answer: pcs does not know whether it is right."""
    L = db.make_layout()
    fr = db.chrome(L)
    db.draw_card(fr, L, "ANSWER", "the table " * 60, "Limitations: the legs may be missing")
    a = np.asarray(fr)
    assert not (a == db.GREEN).all(axis=2).any() and not (a == db.RED).all(axis=2).any()
    assert db.FAMILIES["answer"][1] == db.ANSWER_RGB and max(db.ANSWER_RGB) - min(db.ANSWER_RGB) <= 10


# ------------------------------------------------------------------------------------------------ writer
def test_gif_frames_come_back_complete():
    """Frames hold only changed pixels; read back, every frame is complete."""
    b = _board(_op(1, "view.preset"), _op(2, "measure.box", "error"), _op(3, "answer.final"))
    frames = [_draw(b, k) for k in range(4)]
    out = OUT / "x.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    size = db.save_gif([lambda f=f: f for f in frames], [100, 200, 300, 400], out, 10**9)
    assert size == out.stat().st_size
    with Image.open(out) as im:
        assert im.n_frames == 4
        for i, f in enumerate(frames):
            im.seek(i)
            assert im.info["duration"] == (i + 1) * 100
            diff = np.abs(np.asarray(im.convert("RGB")).astype(int) - np.asarray(f).astype(int))
            assert np.percentile(diff, 99) <= 12, i     # only the palette's rounding, nothing left of older frames


def test_palette_shrinks_to_the_size_target():
    rng = np.random.default_rng(0)
    noise = [Image.fromarray(rng.integers(0, 255, (80, 128, 3), np.uint8)) for _ in range(3)]
    OUT.mkdir(parents=True, exist_ok=True)
    frames, durs = [lambda f=f: f for f in noise], [100] * 3
    big = db.save_gif(frames, durs, OUT / "big.gif", 10**9)
    assert db.save_gif(frames, durs, OUT / "small.gif", 1) < big
