"""Generic task inputs: the observer pose (``view.ego``, bare frame ``"ego"``) and the given selection (read-only
``obj:n`` before ``o:0``, highlighted in the composite first view, never ground truth). Real engine on synthetic
fixtures; no LLM."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from tl_helpers import BLUE, GREEN, RED, World

from point_cloud_skill.render import cameras
from point_cloud_skill.render.overlays import GIVEN_COLOR
from point_cloud_skill.runtime.task_inputs import EGO_EYE_HEIGHT_M, EgoPose, GivenSelection, quat_rotate
from point_cloud_skill.tools.view import ego_camera

# ------------------------------------------------------------------------------------------------ pose maths


def test_yaw_normalised_and_wire_forms():
    p = EgoPose((1, 2, 3), 270)
    assert p.yaw_deg == -90.0 and p.to_frame() == {"ego": {"position": [1.0, 2.0, 3.0], "yaw_deg": -90.0}}
    assert EgoPose.coerce({"ego": {"position": [0, 0, 0], "yaw_deg": 10}}).yaw_deg == 10.0
    assert EgoPose.coerce(None) is None
    with pytest.raises(ValueError):
        EgoPose.coerce({"position": [0, 0]})


@pytest.mark.parametrize("yaw", [0.0, 37.0, 90.0, 180.0, -120.0])
def test_quaternion_pose_faces_body_plus_x(yaw):
    """Quaternion pose convention (the benchmark builder's pose-to-aligned conversion): the observer faces the
    quaternion's body +x. A z-rotation by yaw (plus some pitch/roll noise-free) gives exactly that heading."""
    h = math.radians(yaw) / 2
    q = [0.0, 0.0, math.sin(h), math.cos(h)]                       # [x, y, z, w], rotation about +Z
    assert np.allclose(quat_rotate(q, [1, 0, 0]), [math.cos(2 * h), math.sin(2 * h), 0], atol=1e-12)
    p = EgoPose.from_quaternion([1, 2, 0], q)
    assert math.isclose(((p.yaw_deg - yaw + 180) % 360) - 180, 0.0, abs_tol=1e-9)


def test_quaternion_from_bundle_row():
    """A real SQA3D row of the bundle (scene0050_00): rotation [0, 0, -0.7031, 0.7111] is about -89.1 deg."""
    p = EgoPose.from_quaternion([-0.076, -0.533, 1.283], [0.0, 0.0, -0.7030625443960856, 0.7111280184800078])
    assert math.isclose(p.yaw_deg, -89.35, abs_tol=0.1)


def test_ego_camera_geometry():
    pose = EgoPose((1.0, 2.0, 99.0), 90.0)                         # pose z is ignored
    cam = ego_camera(pose, 0.1, 640, 478)
    assert np.allclose(cam.eye, [1.0, 2.0, 0.1 + EGO_EYE_HEIGHT_M])
    right, up, fwd = cameras.view_basis(cam)
    assert np.allclose(fwd, [0, 1, 0], atol=1e-9)                   # faces +Y
    assert np.allclose(right, [1, 0, 0], atol=1e-9)                 # image right = observer's right (-left)
    assert np.allclose(up, [0, 0, 1], atol=1e-9)
    left_turn = cameras.view_basis(ego_camera(pose, 0.0, 640, 478, d_yaw_deg=90))[2]
    assert np.allclose(left_turn, [-1, 0, 0], atol=1e-9)            # +d_yaw turns left (counter-clockwise)
    look_up = cameras.view_basis(ego_camera(pose, 0.0, 640, 478, d_pitch_deg=30))[2]
    assert look_up[2] > 0.49


# ------------------------------------------------------------------------------------------------ view.ego


def test_view_ego_renders_from_the_pose(run_dir):
    w = World(run_dir, track="T0", edit=False, ego_pose={"position": [-1.0, 1.0, 0.0], "yaw_deg": 0.0})
    assert "view.ego" in w.eng.tools_enabled
    o = w.ok("view.ego", {})
    ego = o.result["ego"]
    assert ego["heading_deg"] == 0.0 and ego["floor"] in ("floor_fit", "z_percentile")
    assert abs(ego["floor_z"]) < 0.05                               # boxes3 floor is z = 0
    assert math.isclose(ego["eye"][2], ego["floor_z"] + EGO_EYE_HEIGHT_M, abs_tol=1e-3)
    assert len(o.images) == 1 and o.images[0].camera.projection == "perspective"
    assert w.eng.view.camera.eye == tuple(o.images[0].camera.eye)  # the agent camera moved there
    o2 = w.ok("view.ego", {"d_yaw_deg": 45, "d_pitch_deg": -20, "fov_v_deg": 50})
    assert o2.result["ego"]["heading_deg"] == 45.0 and o2.result["camera"]["fov_v_deg"] == 50.0
    run = json.loads((run_dir / "run.json").read_text())
    assert run["config"]["ego_pose"] == {"position": [-1.0, 1.0, 0.0], "yaw_deg": 0.0}


def test_no_pose_hides_view_ego_and_frame_ego(run_dir):
    w = World(run_dir)
    assert "view.ego" not in w.eng.tools_enabled
    assert "ego_pose" not in json.loads((run_dir / "run.json").read_text())["config"]
    w.err("view.ego", {}, "PRECONDITION_FAILED")
    a, b = w.sel(RED, "red"), w.sel(BLUE, "blue")
    w.err("relation.query", {"a": a, "b": b, "predicate": "left_of", "frame": "ego"}, "PRECONDITION_FAILED")


def test_bare_ego_frame_is_the_task_pose(run_dir):
    """Observer at (2, -1) facing +Y (yaw 90): left = -X. RED (x=1) is left of GREEN (x=3); same as the explicit
    frame with the pose numbers."""
    pose = {"position": [2.0, -1.0, 0.0], "yaw_deg": 90.0}
    w = World(run_dir, ego_pose=pose)
    a, b = w.sel(RED, "red"), w.sel(GREEN, "green")
    bare = w.ok("relation.query", {"a": a, "b": b, "predicate": "left_of", "frame": "ego"}).result
    full = w.ok("relation.query", {"a": a, "b": b, "predicate": "left_of", "frame": {"ego": pose}}).result
    assert bare["holds"] is True and bare["margin_m"] == full["margin_m"]
    assert bare["frame"] == {"ego": pose}
    assert w.ok("relation.query", {"a": a, "b": b, "predicate": "right_of", "frame": "ego"}).result["holds"] is False


# ------------------------------------------------------------------------------------------------ given selection


def test_given_selection_is_preloaded_read_only_and_not_gt(run_dir):
    w = World(run_dir, given=GivenSelection(RED, source="test proposal 3"))
    h = w.eng.given_handle
    assert str(h) == "obj:1"
    led = w.obs.ledger.handles[h]
    assert led.name == "given: the object to describe" and led.n_total == RED.size
    g = w.obs.result["given"]
    assert g["handle"] == "obj:1" and g["label"] == "the object to describe" and "not ground truth" in g["note"]
    obj = w.store.state.objects[h]
    assert obj.provenance.tool == "task.given" and obj.provenance.args["ground_truth"] is False
    run = json.loads((run_dir / "run.json").read_text())
    assert run["config"]["given"] == {"label": "the object to describe", "name": "given: the object to describe",
                                      "n_points": int(RED.size), "source": "test proposal 3",
                                      "ground_truth": False, "handle": "obj:1"}
    assert "ids" not in json.dumps(run["config"]["given"])
    w.err("edit.transform", {"handle": "obj:1", "translate": [0.1, 0, 0]}, "PRECONDITION_FAILED")
    w.err("edit.delete", {"handle": "obj:1"}, "PRECONDITION_FAILED")
    o = w.ok("select.show", {"handles": ["obj:1"]})                 # usable like any selection
    assert o.result["handles"]["obj:1"]["n_active"] == RED.size


def test_given_out_of_range_is_refused(run_dir):
    with pytest.raises(ValueError):
        World(run_dir, given=GivenSelection([10 ** 7]))


@pytest.mark.parametrize("layout", ["composite_a", "composite_b"])
def test_composite_highlights_the_given_object(run_dir, layout):
    from point_cloud_skill.render import Renderer
    from point_cloud_skill.runtime import AutoDeny, Engine
    from point_cloud_skill.scene import SceneStore
    from point_cloud_skill.tools import ToolRegistry
    from tl_helpers import scene

    def build(rd, given):
        eng = Engine(SceneStore(scene("boxes3"), seed=0), Renderer(), ToolRegistry("T1", False), rd, track="T1",
                     approval_policy=AutoDeny(), run_id="g", first_view=layout, given=given)
        return eng, eng.initial_observation("Describe the given object.")

    eng, o0 = build(run_dir / "g", GivenSelection(RED))
    fv = o0.result["first_view"]
    views = [t for t in fv["tiles"] if not t["plan"]]
    assert all(t["given_visible_px"] > 0 for t in views), fv["tiles"]
    assert "obj:1" in fv["given"] and "cyan" in fv["given"] and "cyan" in o0.result["given"]["note"]
    # the given object keeps its true colours and gets a cyan outline; without one, no cyan
    eng2, o0b = build(run_dir / "plain", None)
    rid = views[0]["render_id"]
    from point_cloud_skill.contracts import Handle

    def look(e):
        from PIL import Image

        ent = e._get_render(Handle.parse(rid), check_fresh=True)
        img = np.asarray(Image.open(e.run_dir / ent.paths["clean"]).convert("RGB"), dtype=float)
        m = np.isin(ent.images["ids"], RED)
        cyan = np.all(img == np.asarray(GIVEN_COLOR, float), axis=-1)
        return img, m, int(np.count_nonzero(cyan & ~m))
    img_g, m_g, cyan_g = look(eng)
    img_p, m_p, cyan_p = look(eng2)
    assert m_g.sum() > 0 and np.array_equal(m_g, m_p)
    assert np.abs(img_g[m_g] - img_p[m_g]).mean() < 1.0      # true colours inside the outline
    assert cyan_g > 50 and cyan_p == 0                         # the outline is drawn only with a given object
    assert "given" not in o0b.result and "given" not in o0b.result["first_view"]
    eng.close()
    eng2.close()


def test_every_view_outlines_the_given_object_unless_given_mark_false(run_dir):
    w = World(run_dir, given=GivenSelection(RED, source="test proposal"))
    o = w.ok("view.preset", {"preset": "front"})
    assert o.result["given_visible_px"] > 0 and "given_mark" not in o.result
    rid = str(o.images[0].render_id)
    on = w.png(rid, "clean")
    o = w.ok("view.preset", {"preset": "front", "given_mark": False})
    assert o.result["given_visible_px"] > 0 and o.result["given_mark"] is False
    off = w.png(str(o.images[0].render_id), "clean")
    cyan = np.asarray(GIVEN_COLOR)
    assert np.all(on == cyan, axis=-1).sum() > 50 and np.all(off == cyan, axis=-1).sum() == 0
    o = w.ok("view.orbit", {"d_yaw_deg": 180})                  # the next call is marked again
    assert np.all(w.png(str(o.images[0].render_id), "clean") == cyan, axis=-1).sum() > 0
    plain = World(run_dir / "plain")
    assert "given_visible_px" not in plain.ok("view.preset", {"preset": "front"}).result
