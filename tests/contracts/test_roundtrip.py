"""Every contract type round-trips through JSON text; validators reject inconsistent instances."""

import json
import math

import numpy as np
import pytest

from point_cloud_skill.contracts import (
    ActionEnvelope,
    ArtifactRef,
    Box,
    Budget,
    Camera,
    Command,
    CommitResult,
    CoordinateContract,
    CutawaySpec,
    ErrorCode,
    ErrorInfo,
    Event,
    EventType,
    Handle,
    HandleCounters,
    ImageRef,
    Ledger,
    LedgerEntry,
    Memo,
    ObjectHypothesis,
    Observation,
    PickResult,
    Provenance,
    RenderRecord,
    RunState,
    SceneState,
    Selection,
    ToolResult,
    ToolSpec,
    ToolWarning,
    ViewState,
    Warning,
    WarningCode,
)

H = Handle.parse
CAM_P = Camera("perspective", (0.1, -2.0, 1.5), (1.0, 1.0, 0.3), (0, 0, 1), 60.0, None)
CAM_O = Camera("ortho", (2, 1.5, 9), (2, 1.5, 0.4), (0, 1, 0), None, 4.2, width=320, height=240, near=0.1, far=50)
BOX = Box((0, 0, 0), (1.25, 2.5, 0.1 + 0.2))  # 0.30000000000000004 must survive
REC = RenderRecord(H("r:5"), 3, CAM_O, 2.0, (0.55, 0.55, 0.55), "rgb", crop=BOX, cutaway=CutawaySpec("auto"),
                   hidden_note="ceiling hidden", marks={1: H("ps:2/c:7"), 12: H("ps:2/c:3")}, proposal_set=H("ps:2"),
                   highlight=[H("sel:1"), H("ps:2/c:7")],
                   variants={"clean": "renders/r0005_clean.png", "marked": "renders/r0005_marked.png"})
PROV = Provenance("select.pick", {"render_id": "r:3", "pixel": [318, 241]}, "a:4", (H("r:3"),))
SPEC = ToolSpec("select.pick", "One visible-point seed -> prev:n.", "line 1\nline 2",
                {"type": "object", "properties": {"render_id": {"type": "string"}}, "required": ["render_id"]},
                "selection", "never", "cheap", frozenset({"T0", "T1"}), ("INVALID_ARGS", "STALE_RENDER"))
ERR = ErrorInfo(ErrorCode.STALE_RENDER, "r:6 shows scene_rev 1; current is 2", True, ["view.preset", "view.set"])
CMD = Command.create("c:1", "points.transform", {"handle": "sel:1", "translate": [0.5, 0.0, 0.0], "rotate_z_deg": 90.0},
                     4)
OBS = Observation(
    observation_id=H("o:4"), action_id="a:4", run_status=RunState.RUNNING, status="ok", scene_rev=3,
    state_changed=True, result={"n_total": 1840}, created=[H("sel:2")],
    warnings=[ToolWarning(WarningCode.PARTIAL_VISIBILITY, "38% occluded")], error=None,
    images=[ImageRef(1, H("r:5"), "marked", 320, 240, 3, "ortho", CAM_O, {1: H("ps:2/c:7")})],
    view_state=ViewState(CAM_O, BOX, CutawaySpec(), H("ps:2")),
    ledger=Ledger({H("sel:2"): LedgerEntry("chair A", 1840, 1840, BOX, True),
                   H("obj:1"): LedgerEntry("stool", 0, 10, None, False)},
                  [Memo("c:5 looks like a lamp base", H("o:3"))]),
    budget=Budget(6, 8, False, None),
)

SCENE_CARD = {"scene_id": "fake:boxes3", "adapter": "fake", "units": "m", "up": "+Z",
              "extent": {"min": [0, 0, 0], "max": [4, 3, 0.8]}, "n_points": 1000, "frames": ["world"],
              "track": "T1", "edit": False, "tools_enabled": ["view.preset"],
              "image_policy": {"max_per_obs": 2, "size": [640, 478]}, "budget": {"requests": 10}}

INSTANCES = [
    CAM_P, CAM_O, BOX, CutawaySpec("none"),
    PickResult("exact", 17, (1.0, 2.0, 3.0), 2.5, [3, 4], 0.0),
    PickResult("approximate", 17, (1.0, 2.0, 3.0), 2.5, [], 0.12),
    PickResult("miss", None, None, None, [], 0.9),
    CoordinateContract(),
    CoordinateContract(source_to_world=((1, 0, 0, 1.5), (0, 1, 0, -2), (0, 0, 1, 0), (0, 0, 0, 1)),
                       display_subsample=np.array([0, 5, 9])),
    REC, ERR, ToolWarning(WarningCode.AMBIGUOUS_PICK), ArtifactRef("artifacts/sel_2.npy", "selection", "a" * 64), SPEC,
    ToolResult("ok", {"preview": "prev:1"}, [H("prev:1")], [ToolWarning("LOW_BUDGET", "3 left")], [REC],
               [ArtifactRef("renders/r0005_ids.npz", "ids", "b" * 64)], True, None),
    ToolResult("error", error=ERR), ToolResult("empty"),
    PROV,
    Selection(np.array([1, 5, 9]), "chair A", PROV, 2),
    Selection(np.zeros(0, dtype=np.int64), "empty", Provenance("human"), 0),
    ObjectHypothesis(np.array([2, 3]), "stool", PROV, 4, label="stool", confidence=0.7, evidence=(H("r:4"), H("r:5"))),
    CMD, Command.create("c:2", "undo", {}, 5),
    CommitResult(True, 5, inverse=Command.create("c:1:inv", "points.transform", {"handle": "sel:1"}, 5),
                 affected_selections=[H("sel:1"), H("obj:2")]),
    CommitResult(False, 4, error=ErrorInfo("STALE_STATE", "expected 3, current 4", True)),
    Event(0, "20261111-153000-ab12", 1731339000.25, EventType.RUN_STARTED, None, {"track": "T1"}),
    Event(7, "20261111-153000-ab12", 12.5, "view_changed", "a:4",
          {"camera": CAM_O.to_dict(), "crop": None, "cutaway": None, "proposal_set": "ps:2", "scene_rev": 3}),
    ActionEnvelope("select.pick", {"render_id": "r:3", "pixel": [318, 241], "radius_px": 3},
                   "seed on blue chair near right door"),
    ActionEnvelope("edit.undo", {}),
    OBS.images[0], OBS.view_state, ViewState(CAM_P), OBS.ledger.handles[H("sel:2")], OBS.ledger.memos[0], OBS.ledger,
    OBS.budget, Budget(1, 0, True, "FINALIZATION_RESERVE"), OBS,
    Observation(H("o:0"), None, "RUNNING", "error", 0, False, {}, [], [], ErrorInfo("INTERNAL", "x"), [],
                ViewState(CAM_P), Ledger(), Budget(10, 12, False), scene_card=SCENE_CARD,
                human_input=[{"text": "the chair by the door", "t": 12.5},
                             {"text": "this one", "t": 13.0,
                              "hint": {"view_record": {"camera": CAM_P.to_dict()},
                                       "point_ids_artifact": "artifacts/human_hint_1.npy", "n_points": 42,
                                       "xyz_centroid": [1.0, 1.0, 0.25]}}]),
]


@pytest.mark.parametrize("obj", INSTANCES, ids=lambda o: type(o).__name__)
def test_json_round_trip(obj):
    text = json.dumps(obj.to_dict(), allow_nan=False)
    back = type(obj).from_dict(json.loads(text))
    assert back == obj
    assert json.dumps(back.to_dict(), allow_nan=False) == text


def test_handle_and_counters_round_trip():
    h = H("ps:4/c:12")
    assert Handle.from_json(json.loads(json.dumps(h.to_json()))) == h
    c = HandleCounters({"sel": 3, "o": 0})
    assert HandleCounters.from_dict(json.loads(json.dumps(c.to_dict()))) == c


def test_wire_json_text_round_trip():
    assert Observation.from_json(OBS.to_json()) == OBS
    env = INSTANCES[[type(i) for i in INSTANCES].index(ActionEnvelope)]
    assert ActionEnvelope.from_json(env.to_json()) == env
    assert ActionEnvelope("edit.undo", {}).to_dict() == {"tool": "edit.undo", "args": {}}


def test_float_repr_is_exact():
    b = Box.from_dict(json.loads(json.dumps(BOX.to_dict())))
    assert b.max[2] == 0.1 + 0.2 and b.max[2] != 0.3


def test_warning_alias():
    assert Warning is ToolWarning


@pytest.mark.parametrize("make", [
    lambda: Camera("perspective", (0, 0, 0), (1, 0, 0), (0, 0, 1), None, 3.0),
    lambda: Camera("ortho", (0, 0, 0), (1, 0, 0), (0, 0, 1), 60.0, None),
    lambda: Camera("fisheye", (0, 0, 0), (1, 0, 0), (0, 0, 1), 60.0, None),
    lambda: Camera("perspective", (0, 0), (1, 0, 0), (0, 0, 1), 60.0, None),
    lambda: Camera("perspective", (0, 0, 0), (1, 0, 0), (0, 0, 1), 60.0, None, width=0),
    lambda: Camera("perspective", (0, 0, 0), (1, 0, 0), (0, 0, 1), 60.0, None, near=5, far=1),
    lambda: Camera("perspective", (0, 0, 0), (1, 0, 0), (0, 0, 1), math.nan, None),
    lambda: Box((0, 0), (1, 1, 1)),
    lambda: CutawaySpec("sometimes"),
    lambda: PickResult("miss", 3, None, None),
    lambda: PickResult("exact", None, None, None),
    lambda: PickResult("exact", 3, (0, 0, 0), math.inf),
    lambda: CoordinateContract(units="mm"),
    lambda: CoordinateContract(up=(0, 1, 0)),
    lambda: CoordinateContract(display_subsample=np.array([3, 1])),
    lambda: RenderRecord(H("sel:1"), 0, CAM_P, 2, (0.5, 0.5, 0.5), "rgb"),
    lambda: RenderRecord(H("r:1"), 0, CAM_P, 2, (0.5, 0.5, 0.5), "label"),
    lambda: RenderRecord(H("r:1"), 0, CAM_P, 2, (0.5, 0.5, 0.5), "rgb", marks={1: H("sel:1")}),
    lambda: ErrorInfo("NOT_A_CODE", "x"),
    lambda: ToolWarning("NOT_A_CODE"),
    lambda: ToolSpec("t", "s", "1\n2\n3\n4\n5", {}, "view", "never", "cheap", frozenset({"T0"}), ()),
    lambda: ToolSpec("t", "s", "", {}, "view", "never", "cheap", frozenset({"T9"}), ()),
    lambda: ToolSpec("t", "s", "", {}, "view", "never", "cheap", frozenset({"T0"}), ("OOPS",)),
    lambda: ToolResult("error"),
    lambda: ToolResult("ok", error=ERR),
    lambda: Selection(np.array([3, 1]), "x", PROV, 0),
    lambda: Selection(np.array([1, 1]), "x", PROV, 0),
    lambda: Selection(np.array([-1, 2]), "x", PROV, 0),
    lambda: Selection(np.array([0.5]), "x", PROV, 0),
    lambda: ObjectHypothesis(np.array([1]), "x", PROV, 0, label="l", confidence=1.5, evidence=()),
    lambda: Provenance("t", render_ids=(H("sel:1"),)),
    lambda: Command("c:1", "points.transform", {"a": 1}, 0, "0" * 64),
    lambda: Command.create("c:1", "points.explode", {}, 0),
    lambda: CommitResult(True, 1, error=ERR),
    lambda: CommitResult(False, 1),
    lambda: Event(-1, "run", 0.0, "run_started"),
    lambda: Event(0, "run", 0.0, "not_an_event"),
])
def test_validation_rejects(make):
    with pytest.raises((ValueError, TypeError)):
        make()


@pytest.mark.parametrize("cls, d", [
    (Camera, {**CAM_P.to_dict(), "fov_h_deg": 50}),
    (Box, {"min": [0, 0, 0], "max": [1, 1, 1], "frame": "world"}),
    (RenderRecord, {**REC.to_dict(), "resolution_scale": 2.0}),
    (ToolResult, {"status": "ok", "extra": 1}),
    (Selection, {**INSTANCES[INSTANCES.index(PROV) + 1].to_dict(), "label": "x"}),
    (Event, {"seq": 0, "run_id": "r", "t": 0, "type": "run_started", "action_id": None, "payload": {}, "x": 1}),
])
def test_from_dict_rejects_unknown_keys(cls, d):
    with pytest.raises((ValueError, TypeError)):
        cls.from_dict(d)


def test_render_record_isolated_flag():
    """``isolated`` round-trips, a missing key reads as False (old run dirs), non-bools fail."""
    rec = RenderRecord(H("r:1"), 0, CAM_P, 2, (0.5, 0.5, 0.5), "rgb", isolated=True)
    d = rec.to_dict()
    assert d["isolated"] is True and RenderRecord.from_dict(d) == rec
    assert REC.isolated is False and REC.to_dict()["isolated"] is False
    old = REC.to_dict()
    del old["isolated"]
    assert RenderRecord.from_dict(old) == REC
    with pytest.raises(ValueError):
        RenderRecord(H("r:1"), 0, CAM_P, 2, (0.5, 0.5, 0.5), "rgb", isolated="yes")


def test_selection_ids_read_only_and_int64():
    s = Selection([1, 2, 3], "x", PROV, 0)
    assert s.ids.dtype == np.int64
    with pytest.raises(ValueError):
        s.ids[0] = 7


def test_scene_state_is_protocol():
    class NotAScene:
        pass

    assert not isinstance(NotAScene(), SceneState)
