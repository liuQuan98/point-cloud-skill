"""Observer and coordinate operands of ``measure.distance`` / ``relation.query``, coordinate markers on the view tools
and the observer arrow in the first view. Real engine on the boxes3 fixture; no LLM."""

from __future__ import annotations

import math

import numpy as np
import pytest
from tl_helpers import BLUE, GREEN, RED, World, scene

from point_cloud_skill.contracts import Camera, Handle
from point_cloud_skill.render import cameras
from point_cloud_skill.render.overlays import MARKER_COLOR, OBSERVER_COLOR, OVERLAY_HALO, draw_markers, project_markers
from point_cloud_skill.runtime.task_inputs import EGO_EYE_HEIGHT_M
from point_cloud_skill.tools.schemas import MAX_MARKERS

POSE = {"position": [0.3, 1.0, 0.0], "yaw_deg": 0.0}   # on the floor, facing +X (the red box ahead)


def _xyz(w: World, ids) -> np.ndarray:
    return np.asarray(w.store.state.xyz, dtype=np.float64)[np.asarray(ids)]


# ------------------------------------------------------------------------------------------------ operands


def test_point_operands_every_distance_definition(run_dir):
    w = World(run_dir)
    red = w.sel(RED, "red")
    R = _xyz(w, RED)
    p = [1.0, 2.0, 0.25]
    o = w.ok("measure.distance", {"a": p, "b": red, "definition": "centroid"})
    assert o.result["a"] == {"point": p} and o.result["b"] == red and "n_active_a" not in o.result
    assert o.result["n_active_b"] == RED.size
    assert math.isclose(o.result["distance_m"], float(np.linalg.norm(R.mean(axis=0) - p)), abs_tol=1e-3)
    o = w.ok("measure.distance", {"a": p, "b": red, "definition": "nearest"})
    assert math.isclose(o.result["distance_m"], float(np.linalg.norm(R - p, axis=1).min()), abs_tol=1e-3)
    assert o.result["point_a"] == p
    o = w.ok("measure.distance", {"a": red, "b": p, "definition": "box_gap"})
    gap = np.maximum(0.0, np.maximum(R.min(axis=0) - p, np.asarray(p) - R.max(axis=0)))
    assert math.isclose(o.result["distance_m"], float(np.linalg.norm(gap)), abs_tol=1e-3)
    assert "box_a" in o.result and "box_b" not in o.result and o.result["b"] == {"point": p}
    o = w.ok("measure.distance", {"a": [0, 0, 0], "b": [3, 4, 0], "definition": "nearest"})
    assert o.result["distance_m"] == 5.0
    o = w.ok("measure.distance", {"a": red, "b": w.sel(GREEN, "green"), "definition": "centroid"})
    assert o.result["a"] == red and o.result["n_active_a"] == RED.size     # handle echo unchanged


def test_ego_operand_is_the_view_ego_eye(run_dir):
    w = World(run_dir, ego_pose=POSE)
    eye = w.ok("view.ego", {}).result["ego"]["eye"]
    assert math.isclose(eye[2] - w.act("view.ego", {}).result["ego"]["floor_z"], EGO_EYE_HEIGHT_M, abs_tol=1e-3)
    o = w.ok("measure.distance", {"a": "ego", "b": [eye[0] + 3.0, eye[1], eye[2]], "definition": "centroid"})
    assert o.result["a"] == {"ego": eye} and o.result["distance_m"] == 3.0
    red = w.sel(RED, "red")
    # the red box (1, 1) is straight ahead of an observer at (0.3, 1) facing +X; blue (2, 2.2) is to the left
    o = w.ok("relation.query", {"a": red, "b": "ego", "predicate": "in_front_of", "frame": "ego"})
    assert o.result["holds"] and o.result["b"] == {"ego": eye}
    assert math.isclose(o.result["margin_m"], float(_xyz(w, RED).mean(axis=0)[0] - eye[0]), abs_tol=1e-3)
    o = w.ok("relation.query", {"a": w.sel(BLUE, "blue"), "b": "ego", "predicate": "left_of", "frame": "ego"})
    assert o.result["holds"]
    o = w.ok("relation.query", {"a": "ego", "b": red, "predicate": "above", "frame": "world"})
    assert o.result["holds"]                                       # the eye is 1.6 m up, the box top 0.5 m


def test_ego_operand_without_pose_is_no_pose(run_dir):
    w = World(run_dir)
    red = w.sel(RED, "red")
    o = w.err("measure.distance", {"a": "ego", "b": red, "definition": "centroid"}, "NO_POSE")
    assert "observer pose" in o.error.message
    w.err("relation.query", {"a": red, "b": "ego", "predicate": "near", "frame": "world", "threshold_m": 1},
          "NO_POSE")


@pytest.mark.parametrize("definition", ["centroid", "box"])
def test_relation_point_operands(run_dir, definition):
    w = World(run_dir)
    red = w.sel(RED, "red")                                       # box x 0.75..1.25
    o = w.ok("relation.query", {"a": [2.0, 1.0, 0.2], "b": red, "predicate": "along", "frame": "world",
                                "axis": "+x", "definition": definition})
    R = _xyz(w, RED)
    want = 2.0 - float(R[:, 0].mean() if definition == "centroid" else R[:, 0].max())
    assert o.result["holds"] and math.isclose(o.result["margin_m"], want, abs_tol=1e-3)
    assert o.result["a"] == {"point": [2.0, 1.0, 0.2]}
    c = [round(float(v), 3) for v in R.mean(axis=0)]
    o = w.ok("relation.query", {"a": c, "b": red, "predicate": "near", "frame": "world",
                                "threshold_m": 0.01, "definition": definition})
    assert o.result["holds"]                                      # the box centre is inside / at the centroid
    o = w.ok("relation.query", {"a": [0, 0, 0], "b": [0, 0, 1], "predicate": "below", "frame": "world"})
    assert o.result["holds"] and o.result["margin_m"] == 1.0


def test_operand_schema(run_dir):
    w = World(run_dir)
    red = w.sel(RED, "red")
    w.err("measure.distance", {"a": [1, 2], "b": red, "definition": "centroid"}, "INVALID_ARGS")
    w.err("measure.distance", {"a": "observer", "b": red, "definition": "centroid"}, "UNKNOWN_HANDLE")
    w.err("measure.distance", {"a": "sel:99", "b": red, "definition": "centroid"}, "UNKNOWN_HANDLE")


# ------------------------------------------------------------------------------------------------ markers


def _magenta(img: np.ndarray) -> np.ndarray:
    return np.all(img == np.asarray(MARKER_COLOR), axis=-1)


def test_markers_on_screen_label_and_result(run_dir):
    w = World(run_dir)
    top_red = [1.0, 1.0, 0.5]
    o = w.ok("view.preset", {"preset": "top", "projection": "ortho", "markers": [top_red, [2.0, 2.2, 0.6]]})
    mk = o.result["markers"]
    assert [m["id"] for m in mk] == ["m1", "m2"] and mk[0]["xyz"] == top_red
    rid = str(o.images[0].render_id)
    cam = o.images[0].camera
    uv, _, _ = cameras.project(cam, np.array([top_red]))
    assert mk[0]["pixel"] == [int(math.floor(uv[0, 0])), int(math.floor(uv[0, 1]))]
    assert mk[0]["occluded"] is False and mk[1]["occluded"] is False
    img = w.png(rid, "clean")
    u, v = mk[0]["pixel"]
    patch = _magenta(img[v - 12:v + 13, u - 12:u + 13])
    assert patch.sum() > 30                                        # the crosshair arms
    assert not _magenta(img[v - 2:v + 3, u - 2:u + 3]).any()       # the centre stays clear
    near = img[max(0, v - 40):v + 40, max(0, u - 40):u + 40]
    assert (_magenta(near).sum() > patch.sum())                    # plus the m1 label plate border


def test_markers_off_screen_occluded_and_both_variants(run_dir):
    w = World(run_dir)
    w.propose("fine")                                              # an active proposal set: clean + marked
    # back view (looking along -Y) of the red box: its centre is inside the box, behind its +Y face
    o = w.ok("view.set", {"eye": [1.0, 4.0, 0.25], "target": [1.0, 1.0, 0.25], "fov_v_deg": 50,
                          "variants": ["clean", "marked"], "markers": [[1.0, 1.0, 0.25], [1.3, 2.0, 0.25],
                                                                     [50.0, 0.0, 0.0], [1.0, 6.0, 0.0]]})
    mk = o.result["markers"]
    assert mk[0]["pixel"] is not None and mk[0]["occluded"] is True
    assert mk[1]["pixel"] is not None and mk[1]["occluded"] is False     # in front of the box
    assert mk[2]["pixel"] is None and mk[2]["occluded"] is False          # far outside the frustum
    assert mk[3]["pixel"] is None                                          # behind the camera
    rid = str(o.images[0].render_id)
    for variant in ("clean", "marked"):
        img = w.png(rid, variant)
        u, v = mk[1]["pixel"]
        assert _magenta(img[v - 12:v + 13, u - 12:u + 13]).sum() > 20, variant


@pytest.mark.parametrize("tool, args", [("view.orbit", {"d_yaw_deg": 30}), ("view.ego", {})])
def test_markers_on_orbit_and_ego(run_dir, tool, args):
    w = World(run_dir, ego_pose=POSE)
    o = w.ok(tool, {**args, "markers": [[1.0, 1.0, 0.5]]})
    assert o.result["markers"][0]["id"] == "m1"


def test_markers_schema_cap(run_dir):
    w = World(run_dir)
    pts = [[0.5 * i, 1.0, 0.0] for i in range(MAX_MARKERS)]
    assert len(w.ok("view.preset", {"preset": "top", "markers": pts}).result["markers"]) == MAX_MARKERS
    w.err("view.preset", {"preset": "top", "markers": pts + [[0, 0, 0]]}, "INVALID_ARGS")
    w.err("view.preset", {"preset": "top", "markers": []}, "INVALID_ARGS")
    w.err("view.set", {"eye": [0, 0, 5], "target": [0, 0, 0], "fov_v_deg": 50, "markers": [[0, 0]]},
          "INVALID_ARGS")
    o = w.ok("view.preset", {"preset": "top"})
    assert "markers" not in o.result                               # no markers asked: no key


def test_project_and_draw_markers_unit():
    cam = Camera("ortho", (0.0, 0.0, 10.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), None, 4.78, 640, 478, 0.05, 200.0)
    depth = np.full((478, 640), np.inf, dtype=np.float32)
    depth[200:280, 280:360] = 9.0                                  # a surface 1 m above the origin
    mk = project_markers(cam, depth, [[0, 0, 0], [0, 0, 1.0], [100, 0, 0]])
    assert mk[0]["pixel"] == [320, 239] and mk[0]["occluded"] is True
    assert mk[1]["occluded"] is False and mk[2]["pixel"] is None
    img = np.full((478, 640, 3), 128, dtype=np.uint8)
    draw_markers(img, mk)
    assert _magenta(img).sum() > 40 and np.all(img == np.asarray(OVERLAY_HALO), axis=-1).any()
    # occluded markers have hollow arms (a white core) where visible ones are solid
    a = np.full((478, 640, 3), 128, dtype=np.uint8)
    b = a.copy()
    draw_markers(a, [{"id": "m1", "pixel": [100, 100], "occluded": False}])
    draw_markers(b, [{"id": "m1", "pixel": [100, 100], "occluded": True}])
    assert _magenta(a).sum() > _magenta(b).sum() > 20
    assert tuple(b[100, 108]) == (255, 255, 255) and tuple(a[100, 108]) == MARKER_COLOR


# ------------------------------------------------------------------------------------------------ observer


def _cyan(img: np.ndarray) -> np.ndarray:
    return np.all(img == np.asarray(OBSERVER_COLOR), axis=-1)


def test_default_first_view_draws_the_observer(run_dir):
    w = World(run_dir / "pose", ego_pose=POSE)
    o0 = w.eng.latest_observation
    res = w.obs.result
    assert res["observer"]["drawn"] is True and res["observer"]["position"] == POSE["position"]
    assert res["observer"]["yaw_deg"] == 0.0 and "cyan arrow" in res["observer"]["note"]
    rid = str(w.obs.images[0].render_id)
    img = w.png(rid, "clean")
    cam = w.obs.images[0].camera
    (u, v), = cameras.project(cam, np.array([[0.3, 1.0, 0.0]]))[0]
    assert _cyan(img[int(v) - 10:int(v) + 11, int(u) - 10:int(u) + 30]).sum() > 30
    # the same top view later (an agent call) has no arrow: only o:0 draws it
    o = w.ok("view.preset", {"preset": "top", "projection": "ortho"})
    assert "observer" not in o.result
    assert not _cyan(w.png(str(o.images[0].render_id), "clean")).any()
    assert str(o0) == "o:0"


def test_without_pose_the_first_view_is_unchanged(run_dir):
    w = World(run_dir)
    assert "observer" not in w.obs.result
    a = w.png(str(w.obs.images[0].render_id), "clean")
    o = w.ok("view.preset", {"preset": "top", "projection": "ortho"})
    assert np.array_equal(a, w.png(str(o.images[0].render_id), "clean"))  # o:0 == a plain top view


def test_observer_not_drawn_without_a_top_first_view(run_dir):
    w = World(run_dir, ego_pose=POSE, initial_view=False)
    assert w.obs.result["observer"]["drawn"] is False and w.obs.result["observer"]["yaw_deg"] == 0.0


@pytest.mark.parametrize("layout", ["composite_a", "composite_b"])
def test_composite_draws_the_observer(run_dir, layout):
    from PIL import Image

    from point_cloud_skill.render import Renderer
    from point_cloud_skill.runtime import AutoDeny, Engine
    from point_cloud_skill.scene import SceneStore
    from point_cloud_skill.tools import ToolRegistry

    def build(rd, pose):
        eng = Engine(SceneStore(scene("boxes3"), seed=0), Renderer(), ToolRegistry("T1", False), rd, track="T1",
                     approval_policy=AutoDeny(), run_id="g", first_view=layout, ego_pose=pose)
        return eng, eng.initial_observation("Where am I?")

    eng, o0 = build(run_dir / "p", POSE)
    ob = o0.result["observer"]
    assert ob["drawn"] is True and "cyan arrow" in ob["note"]
    want = "small floor plan in the centre" if layout == "composite_a" else "floor plan (tile 1, r:1)"
    assert want in ob["note"], ob["note"]
    comp = np.asarray(Image.open(eng.run_dir / eng.composites["o:0"]).convert("RGB"))
    near_cyan = np.all(np.abs(comp.astype(int) - np.asarray(OBSERVER_COLOR)) < 40, axis=-1)  # A: resized locator
    assert near_cyan.sum() > 100
    # only the plan views show it: the oblique tiles (registered renders) have no arrow
    for t in o0.result["first_view"]["tiles"]:
        ent = eng._get_render(Handle.parse(t["render_id"]), check_fresh=True)
        img = np.asarray(Image.open(eng.run_dir / ent.paths["clean"]).convert("RGB"))
        assert bool(_cyan(img).any()) == bool(t["plan"]), t
    eng2, o0b = build(run_dir / "n", None)
    assert "observer" not in o0b.result
    comp2 = np.asarray(Image.open(eng2.run_dir / eng2.composites["o:0"]).convert("RGB"))
    assert not _cyan(comp2).any()
    eng.close()
    eng2.close()
