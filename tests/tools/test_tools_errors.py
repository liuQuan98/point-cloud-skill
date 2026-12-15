"""Every error code each tool declares (``ToolSpec.errors``) is produced through the real engine, and every error
leaves the state unchanged. Cases set up state the legitimate way (human commits, real tools)."""

from __future__ import annotations

import pytest
from tl_helpers import BLUE, GREEN, RED, World

from point_cloud_skill.runtime import AskHuman, AutoDeny
from point_cloud_skill.tools import TOOL_SPECS


class _CancelOnApproval:
    """Approval policy that requests cancellation while the destructive command waits."""

    timeout_s = 1.0

    def __init__(self) -> None:
        self.eng = None

    def decide(self, request):
        self.eng.request_cancel()
        return None


def stale_prev(w):
    p = w.preview()
    w.bump()
    return p


def stale_cand(w):
    _, marks = w.propose("fine")
    w.bump()
    return marks[1]


def stale_render(w):
    rid = w.top()
    w.bump()
    return rid


def cand(w):
    return w.propose("fine")[1][1]


# (tool, code, world kwargs, setup(w) -> args)
EGO = {"position": [0.5, 0.5, 0.0], "yaw_deg": 30.0}

CASES = [
    # view.preset
    ("view.preset", "INVALID_ARGS", {}, lambda w: {"preset": "diagonal"}),
    ("view.preset", "UNKNOWN_HANDLE", {}, lambda w: {"preset": "top", "focus": "sel:9"}),
    ("view.preset", "STALE_STATE", {}, lambda w: {"preset": "top", "focus": stale_prev(w)}),
    ("view.preset", "STALE_PROPOSAL", {}, lambda w: {"preset": "top", "focus": stale_cand(w)}),
    ("view.preset", "PRECONDITION_FAILED", {}, lambda w: {"preset": "top", "focus": w.kill(RED)}),
    ("view.preset", "BUDGET_EXHAUSTED", {"max_images": 1}, lambda w: {"preset": "top", "radius_m": w.propose() and 2,
                                                                      "variants": ["clean", "marked"]}),
    # view.set / orbit / crop
    ("view.set", "INVALID_ARGS", {}, lambda w: {"eye": [1, 1, 1], "target": [1, 1, 1], "fov_v_deg": 50}),
    ("view.set", "BUDGET_EXHAUSTED", {"max_images": 1},
     lambda w: (w.propose(), {"eye": [0, 0, 5], "target": [1, 1, 0], "fov_v_deg": 50,
                              "variants": ["clean", "marked"]})[1]),
    ("view.orbit", "INVALID_ARGS", {}, lambda w: {"zoom": 9}),
    ("view.orbit", "BUDGET_EXHAUSTED", {"max_images": 1}, lambda w: (w.propose(), {"variants": ["clean", "marked"]})[1]),
    ("view.ego", "PRECONDITION_FAILED", {}, lambda w: {}),                                    # no pose in the run
    ("view.ego", "INVALID_ARGS", {"ego_pose": EGO}, lambda w: {"d_pitch_deg": 75}),
    ("view.ego", "BUDGET_EXHAUSTED", {"max_images": 1, "ego_pose": EGO},
     lambda w: (w.propose(), {"variants": ["clean", "marked"]})[1]),
    ("view.crop", "INVALID_ARGS", {}, lambda w: {"box": {"min": [50, 50, 50], "max": [60, 60, 60]}}),
    ("view.crop", "BUDGET_EXHAUSTED", {"max_images": 0}, lambda w: {"clear": True}),
    # select.pick
    ("select.pick", "INVALID_ARGS", {}, lambda w: {"render_id": w.top(), "pixel": [5000, 10]}),
    ("select.pick", "UNKNOWN_HANDLE", {}, lambda w: {"render_id": "r:99", "pixel": [1, 1]}),
    ("select.pick", "STALE_RENDER", {}, lambda w: {"render_id": stale_render(w), "pixel": [320, 239]}),
    # select.save
    ("select.save", "INVALID_ARGS", {}, lambda w: {"source": w.sel(RED), "name": "again"}),
    ("select.save", "UNKNOWN_HANDLE", {}, lambda w: {"source": "prev:7", "name": "x"}),
    ("select.save", "STALE_PROPOSAL", {}, lambda w: {"source": stale_cand(w), "name": "x"}),
    ("select.save", "STALE_STATE", {}, lambda w: {"source": stale_prev(w), "name": "x"}),
    # select.show
    ("select.show", "INVALID_ARGS", {}, lambda w: {"handles": []}),
    ("select.show", "UNKNOWN_HANDLE", {}, lambda w: {"handles": ["obj:3"]}),
    ("select.show", "STALE_PROPOSAL", {}, lambda w: {"handles": [stale_cand(w)]}),
    ("select.show", "STALE_STATE", {}, lambda w: {"handles": [stale_prev(w)]}),
    ("select.show", "PRECONDITION_FAILED", {}, lambda w: {"handles": [w.kill(RED)]}),
    ("select.show", "BUDGET_EXHAUSTED", {"max_images": 0}, lambda w: {"handles": [w.sel(RED)]}),
    # candidate.propose
    ("candidate.propose", "INVALID_ARGS", {}, lambda w: {"scale": "fine", "region": {"min": [1, 0, 0],
                                                                                   "max": [0, 1, 1]}}),
    ("candidate.propose", "UNKNOWN_HANDLE", {}, lambda w: {"scale": "fine", "region": "sel:9"}),
    ("candidate.propose", "STALE_PROPOSAL", {}, lambda w: {"scale": "fine", "region": stale_cand(w)}),
    ("candidate.propose", "STALE_STATE", {}, lambda w: {"scale": "fine", "region": stale_prev(w)}),
    ("candidate.propose", "PRECONDITION_FAILED", {}, lambda w: {"scale": "fine", "region": w.kill(RED)}),
    ("candidate.propose", "BUDGET_EXHAUSTED", {"max_images": 0}, lambda w: {"scale": "fine"}),
    ("candidate.propose", "CANCELLED", {}, lambda w: (w.eng.request_cancel(), {"scale": "fine"})[1]),
    # candidate.inspect
    ("candidate.inspect", "INVALID_ARGS", {}, lambda w: {"handles": ["sel:1"], "mode": "exploded"}),
    ("candidate.inspect", "UNKNOWN_HANDLE", {}, lambda w: {"render_id": w.propose()[0], "marks": [99]}),
    ("candidate.inspect", "STALE_RENDER", {}, lambda w: {"render_id": stale_render(w), "marks": [1]}),
    ("candidate.inspect", "STALE_PROPOSAL", {}, lambda w: {"handles": [stale_cand(w)]}),
    ("candidate.inspect", "STALE_STATE", {}, lambda w: {"handles": [stale_prev(w)]}),
    ("candidate.inspect", "PRECONDITION_FAILED", {}, lambda w: {"handles": [w.kill(RED)]}),
    ("candidate.inspect", "BUDGET_EXHAUSTED", {"max_images": 0}, lambda w: {"handles": [w.sel(RED)]}),
    # candidate.children
    ("candidate.children", "INVALID_ARGS", {}, lambda w: {"handle": w.sel(RED)}),
    ("candidate.children", "UNKNOWN_HANDLE", {}, lambda w: {"handle": "ps:4/c:1"}),
    ("candidate.children", "STALE_PROPOSAL", {}, lambda w: {"handle": stale_cand(w)}),
    # select.from_candidates
    ("select.from_candidates", "INVALID_ARGS", {}, lambda w: {"handles": [w.sel(RED)]}),
    ("select.from_candidates", "UNKNOWN_HANDLE", {}, lambda w: {"render_id": w.propose()[0], "marks": [42]}),
    ("select.from_candidates", "STALE_RENDER", {}, lambda w: {"render_id": stale_render(w), "marks": [1]}),
    ("select.from_candidates", "STALE_PROPOSAL", {}, lambda w: {"handles": [stale_cand(w)]}),
    # select.grow
    ("select.grow", "INVALID_ARGS", {}, lambda w: {"seeds": [w.top()]}),
    ("select.grow", "PRECONDITION_FAILED", {}, lambda w: {"seeds": [w.kill(RED)]}),
    ("select.grow", "UNKNOWN_HANDLE", {}, lambda w: {"seeds": ["sel:5"]}),
    ("select.grow", "STALE_PROPOSAL", {}, lambda w: {"seeds": [stale_cand(w)]}),
    ("select.grow", "STALE_STATE", {}, lambda w: {"seeds": [stale_prev(w)]}),
    # select.combine
    ("select.combine", "UNKNOWN_HANDLE", {}, lambda w: {"op": "union", "a": w.sel(RED), "b": "sel:8"}),
    ("select.combine", "STALE_PROPOSAL", {}, lambda w: {"op": "union", "a": stale_cand(w), "b": w.sel(RED)}),
    ("select.combine", "STALE_STATE", {}, lambda w: {"op": "union", "a": stale_prev(w), "b": w.sel(RED)}),
    # select.region
    ("select.region", "INVALID_ARGS", {}, lambda w: {"render_id": w.top(), "box": [40, 10, 10, 40]}),
    ("select.region", "UNKNOWN_HANDLE", {}, lambda w: {"render_id": "r:99", "box": [10, 10, 40, 40]}),
    ("select.region", "STALE_RENDER", {}, lambda w: {"render_id": stale_render(w), "box": [10, 10, 600, 400]}),
    ("select.region", "CANCELLED", {}, lambda w: (rid := w.top(), w.eng.request_cancel(),
                                                  {"render_id": rid, "box": [0, 0, 639, 477], "snap": "candidates"})[2]),
    # measure.*
    ("measure.distance", "PRECONDITION_FAILED", {},
     lambda w: {"a": w.kill(RED), "b": w.sel(GREEN), "definition": "centroid"}),
    ("measure.distance", "UNKNOWN_HANDLE", {}, lambda w: {"a": "sel:3", "b": "sel:4", "definition": "nearest"}),
    ("measure.distance", "STALE_PROPOSAL", {},
     lambda w: {"a": stale_cand(w), "b": w.sel(GREEN), "definition": "nearest"}),
    ("measure.distance", "STALE_STATE", {},
     lambda w: {"a": stale_prev(w), "b": w.sel(GREEN), "definition": "nearest"}),
    ("measure.distance", "NO_POSE", {}, lambda w: {"a": "ego", "b": w.sel(GREEN), "definition": "centroid"}),
    ("measure.box", "PRECONDITION_FAILED", {}, lambda w: {"handle": w.kill(RED)}),
    ("measure.box", "UNKNOWN_HANDLE", {}, lambda w: {"handle": "obj:2"}),
    ("measure.box", "STALE_PROPOSAL", {}, lambda w: {"handle": stale_cand(w)}),
    ("measure.box", "STALE_STATE", {}, lambda w: {"handle": stale_prev(w)}),
    ("measure.height", "PRECONDITION_FAILED", {}, lambda w: {"handle": w.kill(RED)}),
    ("measure.height", "UNKNOWN_HANDLE", {}, lambda w: {"handle": "obj:2"}),
    ("measure.height", "STALE_PROPOSAL", {}, lambda w: {"handle": stale_cand(w)}),
    ("measure.height", "STALE_STATE", {}, lambda w: {"handle": stale_prev(w)}),
    # relation.query
    ("relation.query", "INVALID_ARGS", {},
     lambda w: {"a": w.sel(RED), "b": w.sel(GREEN), "predicate": "behind", "frame": "world"}),
    ("relation.query", "UNKNOWN_HANDLE", {},
     lambda w: {"a": w.sel(RED), "b": w.sel(GREEN), "predicate": "left_of", "frame": "camera:r:77"}),
    ("relation.query", "STALE_RENDER", {},
     lambda w: {"a": w.sel(RED), "b": w.sel(GREEN), "predicate": "left_of", "frame": f"camera:{stale_render(w)}"}),
    ("relation.query", "STALE_PROPOSAL", {},
     lambda w: {"a": stale_cand(w), "b": w.sel(GREEN), "predicate": "above", "frame": "world"}),
    ("relation.query", "STALE_STATE", {},
     lambda w: {"a": stale_prev(w), "b": w.sel(GREEN), "predicate": "above", "frame": "world"}),
    ("relation.query", "PRECONDITION_FAILED", {},
     lambda w: {"a": w.kill(RED), "b": w.sel(GREEN), "predicate": "above", "frame": "world"}),
    ("relation.query", "NO_POSE", {},
     lambda w: {"a": [1.0, 1.0, 0.0], "b": "ego", "predicate": "near", "frame": "world", "threshold_m": 1}),
    # edit.*
    ("edit.transform", "INVALID_ARGS", {}, lambda w: {"handle": w.sel(RED), "translate": [0, 0, 0]}),
    ("edit.transform", "UNKNOWN_HANDLE", {}, lambda w: {"handle": "sel:9", "translate": [1, 0, 0]}),
    ("edit.transform", "STALE_RENDER", {},
     lambda w: {"handle": w.sel(RED), "translate": [1, 0, 0], "frame": f"camera:{stale_render(w)}"}),
    ("edit.transform", "PRECONDITION_FAILED", {}, lambda w: {"handle": w.preview(), "translate": [1, 0, 0]}),
    ("edit.transform", "BUDGET_EXHAUSTED", {"max_images": 1},
     lambda w: {"handle": w.sel(RED), "translate": [1, 0, 0], "variants": ["before", "after"]}),
    ("edit.transform", "APPROVAL_DENIED", {"approval": AutoDeny()},
     lambda w: {"handle": w.sel(RED), "translate": [1, 0, 0]}),
    ("edit.transform", "APPROVAL_REQUIRED", {"approval": AskHuman(0.05)},
     lambda w: {"handle": w.sel(RED), "translate": [1, 0, 0]}),
    ("edit.transform", "STALE_STATE", {}, lambda w: {"handle": stale_prev(w), "translate": [1, 0, 0]}),
    ("edit.transform", "CANCELLED", {"approval": "cancel"}, lambda w: {"handle": w.sel(RED), "rotate_z_deg": 90}),
    ("edit.delete", "UNKNOWN_HANDLE", {}, lambda w: {"handle": "obj:1"}),
    ("edit.delete", "PRECONDITION_FAILED", {}, lambda w: {"handle": w.kill(RED)}),
    ("edit.delete", "APPROVAL_DENIED", {"approval": AutoDeny()}, lambda w: {"handle": w.sel(BLUE)}),
    ("edit.delete", "APPROVAL_REQUIRED", {"approval": AskHuman(0.05)}, lambda w: {"handle": w.sel(BLUE)}),
    ("edit.delete", "STALE_STATE", {}, lambda w: {"handle": stale_prev(w)}),
    ("edit.delete", "CANCELLED", {"approval": "cancel"}, lambda w: {"handle": w.sel(BLUE)}),
    ("edit.undo", "PRECONDITION_FAILED", {}, lambda w: {}),
    ("edit.undo", "STALE_STATE", {"approval": "stale_undo"}, lambda w: {}),
    ("edit.undo", "CANCELLED", {}, lambda w: (w.bump(), w.eng.request_cancel(), {})[2]),
    # answer.final
    ("answer.final", "INVALID_ARGS", {}, lambda w: {"answer": "x", "grounding": [], "confidence": 0.1,
                                                    "limitations": " "}),
    ("answer.final", "UNKNOWN_HANDLE", {}, lambda w: {"answer": "x", "grounding": [{"handle": "obj:4",
                                                                                    "role": "target"}],
                                                      "confidence": 0.1, "limitations": ""}),
    ("answer.final", "PRECONDITION_FAILED", {}, lambda w: {"answer": "x", "grounding": [{"handle": (w.top(), "r:1")[1],
                                                                                         "role": "target"}],
                                                           "confidence": 0.1, "limitations": ""}),
    # storage.* (no storage hook attached in these worlds: PRECONDITION_FAILED)
    ("storage.delete", "INVALID_ARGS", {}, lambda w: {"scene_copy": False}),
    ("storage.delete", "UNKNOWN_HANDLE", {}, lambda w: {"renders": ["r:1", "r:99"]}),
    ("storage.delete", "PRECONDITION_FAILED", {}, lambda w: {"renders": "all"}),
    ("storage.regenerate", "INVALID_ARGS", {}, lambda w: {"renders": []}),
    ("storage.regenerate", "UNKNOWN_HANDLE", {}, lambda w: {"renders": ["r:42"]}),
    ("storage.regenerate", "PRECONDITION_FAILED", {}, lambda w: {"renders": ["r:1"]}),
]


def _world(run_dir, kw):
    kw = dict(kw)
    mode = kw.pop("approval", None)
    if mode == "cancel":
        pol = _CancelOnApproval()
        w = World(run_dir, approval=pol, **kw)
        pol.eng = w.eng
        return w
    if mode == "stale_undo":
        return World(run_dir, **kw)
    return World(run_dir, approval=mode, **kw)


@pytest.mark.parametrize("tool, code, kw, setup", CASES, ids=[f"{c[0]}-{c[1]}" for c in CASES])
def test_declared_error(run_dir, tool, code, kw, setup):
    w = _world(run_dir, kw)
    args = setup(w)
    if kw.get("approval") == "stale_undo":
        # a human commit lands between dispatch and the undo's commit: the engine's revision check rejects it
        from point_cloud_skill.contracts import Command

        race = w.sel([1], "race")
        w.bump()
        orig = w.store.commit

        def racing(cmd):  # the engine holds its commit lock here, so commit to the store directly
            if cmd.kind == "undo":
                w.store.commit = orig
                assert orig(Command.create("race", "points.transform", {"handle": race, "translate": [0, 0, 0.001]},
                                           w.store.state.rev)).ok
            return orig(cmd)
        w.store.commit = racing
    rev, mrev = w.store.state.rev, w.store.state.membership_rev
    o = w.act(tool, args)
    if kw.get("approval") == "stale_undo":
        rev, mrev = w.store.state.rev, w.store.state.membership_rev  # only the racing human commit changed them
    assert o.status == "error" and o.error is not None, (o.status, o.result)
    assert o.error.code.value == code, (o.error.code.value, o.error.message)
    assert (w.store.state.rev, w.store.state.membership_rev) == (rev, mrev), "an error must not change state"


def test_propose_without_active_points_is_precondition_failed():
    """Called directly: the real store cannot hold a state with no active point (deleting every point fails in
    the geometry fingerprint), so a stub context stands in."""
    import numpy as np

    from point_cloud_skill.runtime.errors import ActionAborted
    from point_cloud_skill.tools.candidate import candidate_propose

    class Ctx:
        images_allowed = 1

        class state:  # noqa: N801
            active = np.zeros(10, dtype=bool)

    with pytest.raises(ActionAborted) as ei:
        candidate_propose({"scale": "fine"}, Ctx(), None)
    assert ei.value.error.code.value == "PRECONDITION_FAILED"


#: Declared errors covered by a dedicated test instead of the engine matrix (none now: candidate.propose's
#: PRECONDITION_FAILED is in the matrix via a dead region; the no-active-points path keeps its own test).
DEDICATED: set[tuple[str, str]] = set()


def test_every_declared_error_is_covered():
    covered = {(t, c) for t, c, _, _ in CASES} | DEDICATED
    declared = {(n, c) for n, s in TOOL_SPECS.items() for c in s.errors}
    assert declared <= covered, sorted(declared - covered)
    assert covered <= declared, sorted(covered - declared)
