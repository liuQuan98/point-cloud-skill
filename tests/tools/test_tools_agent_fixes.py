"""Agent-facing fixes on a real engine: lenient answer.final grounding, the PARTIAL_VISIBILITY reference, not-shown batch
renders, the o:0 default view after a composite fallback and the given note. Synthetic fixtures; no LLM."""

from __future__ import annotations

import json

import numpy as np
import pytest
from tl_helpers import BLUE, GREEN, RED, World

from point_cloud_skill.contracts import Budget
from point_cloud_skill.runtime.grounding import DROPPED_LIMITATIONS


def _final(grounding, limitations="partial", **kw):
    return {"answer": "a box", "grounding": grounding, "confidence": 0.5, "limitations": limitations, **kw}


def _answer_json(w) -> dict:
    return json.loads((w.eng.run_dir / "artifacts" / "answer.json").read_text())


def _expired_preview(w) -> str:
    prev = w.preview()
    for _ in range(3):  # the model has now seen 3 observations created after the pick
        w.top()
    return prev


# ------------------------------------------------------------------------------------------------ lenient grounding

def test_strict_rule_by_default(run_dir):
    w = World(run_dir)
    assert not w.eng.grounding_lenient
    w.err("answer.final", _final([{"handle": "sel:9", "role": "target"}]), "UNKNOWN_HANDLE")
    assert w.eng.outcome is None


def test_lenient_drops_invalid_handles_and_accepts(run_dir):
    w = World(run_dir)
    w.eng.grounding_lenient = True
    good = w.sel(RED, "red")
    dead = w.kill(GREEN)
    prev = _expired_preview(w)
    o = w.ok("answer.final", _final([{"handle": good, "role": "target"}, {"handle": "sel:9", "role": "target"},
                                     {"handle": prev, "role": "reference"}, {"handle": dead, "role": "other"},
                                     {"handle": "r:1", "role": "other"}]))
    dropped = o.result["grounding_dropped"]
    assert [d["handle"] for d in dropped] == ["sel:9", prev, dead, "r:1"]
    assert "expired" in dropped[1]["reason"] and "no active points" in dropped[2]["reason"]
    ans = _answer_json(w)
    assert [g["handle"] for g in ans["grounding"]] == [good] and ans["grounding_dropped"] == dropped
    assert w.eng.outcome["outcome"] == "answer"


def test_lenient_all_invalid_is_an_answer_with_empty_grounding(run_dir):
    w = World(run_dir)
    w.eng.grounding_lenient = True
    o = w.ok("answer.final", _final([{"handle": "obj:7", "role": "target"}], limitations=" "))
    assert o.result["n_grounding"] == 0 and len(o.result["grounding_dropped"]) == 1
    ans = _answer_json(w)
    assert ans["grounding"] == [] and ans["limitations"] == DROPPED_LIMITATIONS


def test_scored_refuses_all_invalid_until_the_last_request(run_dir):
    w = World(run_dir)
    w.eng.grounding_lenient = w.eng.grounding_scored = True
    left = {"n": 3}
    w.eng.budget_hook = lambda e: Budget(requests_left=left["n"], images_left=12, must_finalize=left["n"] == 1)
    o = w.err("answer.final", _final([{"handle": "sel:9", "role": "target"}]), "UNKNOWN_HANDLE")
    assert "scored on the grounding" in o.error.message and o.error.retryable and w.eng.outcome is None
    good = w.sel(BLUE, "blue")   # a partly invalid grounding is fine: the valid handle is kept
    o = w.ok("answer.final", _final([{"handle": good, "role": "target"}, {"handle": "sel:9", "role": "target"}]))
    assert [g["handle"] for g in _answer_json(w)["grounding"]] == [good]


def test_scored_accepts_all_invalid_on_the_last_request(run_dir):
    w = World(run_dir)
    w.eng.grounding_lenient = w.eng.grounding_scored = True
    w.eng.budget_hook = lambda e: Budget(requests_left=0, images_left=12, must_finalize=False)
    o = w.ok("answer.final", _final([{"handle": "sel:9", "role": "target"}]))
    assert _answer_json(w)["grounding"] == [] and o.result["grounding_dropped"][0]["handle"] == "sel:9"


def test_scored_keeps_an_intended_empty_grounding(run_dir):
    w = World(run_dir)
    w.eng.grounding_lenient = w.eng.grounding_scored = True
    o = w.ok("answer.final", _final([], limitations="no object matches"))
    assert "grounding_dropped" not in o.result


def test_engine_records_grounding_flags(run_dir):
    from point_cloud_skill.render import Renderer
    from point_cloud_skill.runtime import Engine
    from point_cloud_skill.scene import SceneStore
    from point_cloud_skill.tools import ToolRegistry
    from tl_helpers import scene

    eng = Engine(SceneStore(scene(), seed=0), Renderer(), ToolRegistry.default("T1", False), run_dir,
                 grounding_lenient=True, grounding_scored=True)
    assert json.loads((run_dir / "run.json").read_text())["config"]["grounding"] == {"lenient": True, "scored": True}
    assert eng.grounding_scored


# ------------------------------------------------------------------------------------------------ visibility

def test_partial_visibility_never_uses_a_highlight_close_up(run_dir):
    """An isolated close-up of one box is not the full-visibility reference of another membership: the reference is
    the last non-highlight view."""
    w = World(run_dir)
    view = w.top()                                  # the whole scene: every box visible from above
    red, blue = w.sel(RED, "red"), w.sel(BLUE, "blue")
    w.ok("candidate.inspect", {"handles": [red], "mode": "isolated"})      # last render: red alone
    w.ok("select.show", {"handles": [red]})                                # a highlight render (red tinted)
    o = w.ok("select.combine", {"op": "union", "a": blue, "b": blue})
    assert o.result["visibility_render"] == view and o.result["n_visible_in_last_render"] > 0
    o = w.ok("candidate.inspect", {"handles": [blue]})
    assert o.result["visible_in"] == view and o.result["stats"][blue]["visible_fraction"] > 0


# ------------------------------------------------------------------------------------------------ fallback

def test_default_view_result_after_composite_fallback(run_dir):
    from point_cloud_skill.render import Renderer
    from point_cloud_skill.runtime import Engine
    from point_cloud_skill.scene import SceneStore
    from point_cloud_skill.tools import ToolRegistry
    from tl_helpers import scene

    reg = ToolRegistry.default("T1", False)

    def broken(layout, ctx):
        raise RuntimeError("no composite today")
    reg.first_view = broken
    eng = Engine(SceneStore(scene(), seed=0), Renderer(), reg, run_dir, first_view="composite_a")
    o0 = eng.initial_observation("t")
    assert o0.images and o0.result["render_id"] == str(o0.images[0].render_id)
    assert "camera" in o0.result and "composite" in o0.result["first_view_fallback"]


# ------------------------------------------------------------------------------------------------ given note

@pytest.mark.parametrize("track", ["T0", "T1"])
def test_given_note_names_only_the_tools_that_accept_given_mark(run_dir, track):
    from point_cloud_skill.runtime.task_inputs import GivenSelection

    w = World(run_dir, track=track, edit=False, given=GivenSelection(np.asarray(RED), label="the box"))
    note = w.obs.result["given"]["note"]
    for tool in ("view.preset", "view.set", "view.orbit"):
        assert tool in note
    assert "view.crop" not in note and "candidate.propose" not in note
    assert ("candidate.inspect" in note) == (track == "T1")
    assert "select.show" in note
