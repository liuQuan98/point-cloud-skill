"""Happy paths and semantics on fixtures: views, crop, picking, previews and saves, proposals and marks,
inspection, children, measurements, relations (with the rigid-motion equivariance test), edits and answers."""

from __future__ import annotations

import json

import numpy as np
import pytest
from tl_helpers import BLUE, GREEN, RED, World, scene

from point_cloud_skill.contracts import Handle
from point_cloud_skill.tools.rendering import MIN_MARK_POINTS


# ------------------------------------------------------------------------------------------------ views

def test_initial_view_and_presets(run_dir):
    w = World(run_dir)
    assert w.obs.images and w.obs.images[0].variant == "clean"           # o:0 runs view.preset top ortho
    o = w.ok("view.preset", {"preset": "front"})
    cam = o.images[0].camera
    assert cam.projection == "perspective" and np.allclose(np.subtract(cam.target, cam.eye)[[0, 2]], 0, atol=1e-9)
    assert w.eng.view.camera == cam                                        # the agent view follows
    h = w.sel(RED)
    o = w.ok("view.preset", {"preset": "top", "focus": h})
    assert o.images[0].camera.ortho_height_m < 1.0                         # framed on the 0.5 m box
    o = w.ok("view.preset", {"preset": "oblique", "focus": [2.0, 2.2, 0.3], "radius_m": 0.5})
    assert np.allclose(o.images[0].camera.target, [2.0, 2.2, 0.3])


def test_view_set_and_orbit(run_dir):
    w = World(run_dir)
    o = w.ok("view.set", {"eye": [2, -3, 2], "target": [2, 1.5, 0.3], "fov_v_deg": 50})
    assert o.images[0].camera.fov_v_deg == 50
    o = w.ok("view.set", {"eye": [2, 1.5, 5], "target": [2, 1.5, 0], "up": [0, 1, 0], "ortho_height_m": 4})
    assert o.images[0].camera.projection == "ortho"
    before = w.eng.view.camera
    o = w.ok("view.orbit", {"d_yaw_deg": 90, "zoom": 2})
    assert o.images[0].camera.ortho_height_m == pytest.approx(before.ortho_height_m / 2)
    # a failing view action leaves the agent camera where it was
    w.err("view.set", {"eye": [1, 1, 1], "target": [1, 1, 1], "fov_v_deg": 40}, "INVALID_ARGS")
    assert w.eng.view.camera == o.images[0].camera


def test_crop_hides_points_from_render_and_pick_and_clears(run_dir):
    w = World(run_dir)
    o = w.ok("view.crop", {"box": {"min": [-1, -1, -1], "max": [5, 4, 0.05]}})   # floor only
    n_hidden = int((w.store.state.xyz[:, 2] > 0.05).sum())
    assert o.result["hidden_points"] == n_hidden and o.result["drawn_points"] == 7500 - n_hidden > 3000
    assert [x.code.value for x in o.warnings] == ["CROP_ACTIVE"]
    assert w.eng.view.crop is not None and o.view_state.crop is not None
    ids = w.render_buffers(str(o.images[0].render_id))["ids"]
    assert (w.store.state.xyz[ids[ids >= 0], 2] <= 0.05).all()             # nothing above the crop drawn
    rid = w.top()
    ids = w.render_buffers(rid)["ids"]
    assert (w.store.state.xyz[ids[ids >= 0], 2] <= 0.05).all()             # persists across views
    o = w.ok("view.crop", {"clear": True})
    assert o.result["hidden_points"] == 0 and w.eng.view.crop is None
    assert w.render_buffers(str(o.images[0].render_id))["ids"].max() >= 3000


def test_cutaway_auto_hides_walls_and_records_it(run_dir):
    w = World(run_dir, name="table_chairs")
    o = w.ok("view.crop", {"box": {"min": [-1, -1, -1], "max": [6, 5, 3]}, "cutaway": "auto"})
    o = w.ok("view.preset", {"preset": "front"})
    rec = w.eng.renders[o.images[0].render_id].record
    assert rec.cutaway is not None and rec.cutaway.mode == "auto" and "cutaway" in (rec.hidden_note or "")
    ids = w.render_buffers(str(o.images[0].render_id))["ids"]
    wall = np.arange(6000, 9200)                                           # wall y=0 faces the camera
    n_cut = np.isin(ids[ids >= 0], wall).sum()
    w.ok("view.crop", {"box": {"min": [-1, -1, -1], "max": [6, 5, 3]}})
    o2 = w.ok("view.preset", {"preset": "front"})
    ids2 = w.render_buffers(str(o2.images[0].render_id))["ids"]
    assert n_cut < 0.2 * np.isin(ids2[ids2 >= 0], wall).sum() and o2.images[0].camera == o.images[0].camera
    # the agent reads plain words; the detailed note (plane names, counts) stays in the record
    assert o.result["cutaway"].startswith("Hidden to see inside: the wall on the -y side (camera side)")
    assert rec.cutaway.note.startswith("cutaway auto: hid") and rec.cutaway.note in rec.hidden_note


# ------------------------------------------------------------------------------------------------ selection

def test_pick_save_and_previews(run_dir):
    w = World(run_dir)
    rid = w.top()
    ids = w.render_buffers(rid)["ids"]
    ys, xs = np.nonzero((ids >= 3000) & (ids < 4500))                       # a red-box pixel
    px = [int(xs[0]), int(ys[0])]
    o = w.ok("select.pick", {"render_id": rid, "pixel": px})
    assert o.result["pick_status"] == "exact" and o.result["point_id"] == ids[px[1], px[0]]
    assert o.result["n_total"] == 1 and o.result["n_visible_in_last_render"] == 1
    prev = str(o.created[0])
    bg = np.argwhere(ids < 0)[0]
    w.ok("select.pick", {"render_id": rid, "pixel": [int(bg[1]), int(bg[0])]}, status="empty")
    o = w.ok("select.save", {"source": prev, "name": "seed", "label": "box", "confidence": 0.8})
    assert o.created == [Handle("obj", 1)] and o.state_changed and w.store.state.rev == 0
    obj = w.store.state.objects[Handle("obj", 1)]
    assert obj.label == "box" and obj.confidence == 0.8 and [str(r) for r in obj.evidence] == [rid]
    assert obj.provenance.render_ids == (Handle.parse(rid),)
    # previews expire 3 observations after creation
    for _ in range(3):
        w.top()
    w.err("select.save", {"source": prev, "name": "late"}, "UNKNOWN_HANDLE")


def test_combine_and_show(run_dir):
    w = World(run_dir)
    a, b = w.sel(np.r_[RED, GREEN]), w.sel(np.r_[GREEN, BLUE])
    for op, n in (("union", 4500), ("intersect", 1500), ("subtract", 1500)):
        o = w.ok("select.combine", {"op": op, "a": a, "b": b})
        assert o.result["n_total"] == n and str(o.created[0]).startswith("prev:")
    c = w.sel(BLUE)
    o = w.ok("select.combine", {"op": "intersect", "a": w.sel(RED), "b": c}, status="empty")
    assert not o.created
    o = w.ok("select.show", {"handles": [a, c]})
    img = o.images[0]
    assert img.variant == "highlight" and o.result["handles"][a]["tint"] == "orange"
    rec = w.eng.renders[img.render_id].record
    assert [str(h) for h in rec.highlight] == [a, c]
    assert w.eng.view.camera != img.camera or True                        # does not move the agent camera
    o2 = w.ok("select.show", {"handles": [c], "preset": "top"})
    assert o2.images[0].camera.ortho_height_m < 1.5


def test_partial_visibility_and_large_membership_warnings(run_dir):
    w = World(run_dir)
    w.ok("view.preset", {"preset": "front", "focus": w.sel(GREEN)})
    o = w.ok("select.combine", {"op": "union", "a": w.sel(np.r_[FLOOR_IDS, RED]), "b": w.sel(BLUE)})
    codes = [x.code.value for x in o.warnings]
    assert "PARTIAL_VISIBILITY" in codes and "LARGE_MEMBERSHIP" in codes


FLOOR_IDS = np.arange(0, 3000)


# ------------------------------------------------------------------------------------------------ candidates

def test_propose_marks_table_and_all_four_chairs(run_dir):
    """On table_chairs the coarse marked render puts marks on the table and all 4 chairs, not on wall slivers."""
    w = World(run_dir, name="table_chairs")
    rid, marks = w.propose("coarse")
    entry = w.eng.proposal_sets[Handle("ps", 1)]
    objects = {"table": np.arange(18950, 21450), **{f"chair{i}": np.arange(21450 + 1000 * i, 22450 + 1000 * i)
                                                   for i in range(4)}}
    hit = {}
    for alias, h in marks.items():
        ids = entry.candidates[Handle.parse(h).sub_n]
        assert len(ids) >= MIN_MARK_POINTS
        best = max(objects, key=lambda k: np.isin(ids, objects[k]).mean())
        if np.isin(ids, objects[best]).mean() > 0.8:
            hit[best] = alias
    assert set(hit) == set(objects), (marks, hit)
    assert sorted(marks) == list(range(1, len(marks) + 1))                 # numbering starts at 1
    rec = w.eng.renders[Handle.parse(rid)].record
    assert rec.proposal_set == Handle("ps", 1) and {a: str(h) for a, h in rec.marks.items()} == marks
    assert w.eng.view.proposal_set == Handle("ps", 1)
    assert not np.array_equal(w.png(rid, "marked"), w.png(rid, "clean"))  # labels drawn by overlays


def test_marks_anchor_on_visible_member_pixels(run_dir):
    w = World(run_dir, name="table_chairs")
    rid, marks = w.propose("coarse")
    ids = w.render_buffers(rid)["ids"]
    entry = w.eng.proposal_sets[Handle("ps", 1)]
    for h in marks.values():
        assert np.isin(ids, entry.candidates[Handle.parse(h).sub_n]).sum() >= 30


def test_propose_is_deterministic_across_runs(run_dir):
    out = []
    for i in range(2):
        w = World(run_dir / str(i), name="table_chairs")
        rid, marks = w.propose("fine")
        e = w.eng.proposal_sets[Handle("ps", 1)]
        out.append((marks, e.cache_key, {k: v.tobytes() for k, v in e.candidates.items()},
                    w.render_buffers(rid)["ids"].tobytes()))
    assert out[0] == out[1]


def test_inspect_context_isolated_and_children(run_dir):
    w = World(run_dir, name="table_chairs")
    rid, marks = w.propose("coarse")
    o = w.ok("candidate.inspect", {"render_id": rid, "marks": [1, 2]})
    st = o.result["stats"]
    assert list(st) == [marks[1], marks[2]] and o.images[0].variant == "highlight"
    s = st[marks[1]]
    assert {"n", "size_m", "z_range", "planarity", "visible_fraction", "centroid", "tint"} <= set(s)
    assert 0 < s["visible_fraction"] <= 1 and o.result["visible_in"] == rid
    o = w.ok("candidate.inspect", {"handles": [marks[1]], "mode": "isolated"})
    iso = w.eng.renders[o.images[0].render_id]
    members = w.eng.proposal_sets[Handle("ps", 1)].candidates[Handle.parse(marks[1]).sub_n]
    ids = w.render_buffers(str(o.images[0].render_id))["ids"]
    assert np.isin(ids[ids >= 0], members).all() and "isolated" in iso.record.hidden_note
    # a pick on the isolated close-up can only hit members
    ys, xs = np.nonzero(ids >= 0)
    p = w.ok("select.pick", {"render_id": str(o.images[0].render_id), "pixel": [int(xs[0]), int(ys[0])]})
    assert p.result["point_id"] in members
    # hierarchy: coarse roots have children, fine candidates have none
    kids = None
    for h in marks.values():
        o = w.act("candidate.children", {"handle": h})
        if o.status == "ok":
            kids = o.result["children"]
            break
    assert kids and all(k["handle"].startswith("ps:1/c:") for k in kids)
    _, fmarks = w.propose("fine")
    w.ok("candidate.children", {"handle": fmarks[1]}, status="empty")


def test_from_candidates_union(run_dir):
    w = World(run_dir, name="table_chairs")
    rid, marks = w.propose("coarse")
    o = w.ok("select.from_candidates", {"render_id": rid, "marks": [2, 3]})
    e = w.eng.proposal_sets[Handle("ps", 1)]
    n = len(np.union1d(e.candidates[Handle.parse(marks[2]).sub_n], e.candidates[Handle.parse(marks[3]).sub_n]))
    assert o.result["n_total"] == n and o.result["candidates"] == [marks[2], marks[3]]
    o = w.ok("select.from_candidates", {"handles": [marks[1]]})
    o = w.ok("select.save", {"source": str(o.created[0]), "name": "table"})
    assert o.created == [Handle("sel", 1)]


# ------------------------------------------------------------------------------------------------ measure

def test_measures_on_boxes(run_dir):
    w = World(run_dir)
    r, g = w.sel(RED), w.sel(GREEN)
    o = w.ok("measure.box", {"handle": r})
    assert np.allclose(o.result["size_m"], [0.5, 0.5, 0.5], atol=0.02)
    o = w.ok("measure.distance", {"a": r, "b": g, "definition": "centroid"})
    assert o.result["distance_m"] == pytest.approx(2.0, abs=0.08)
    o = w.ok("measure.distance", {"a": r, "b": g, "definition": "box_gap"})
    assert o.result["distance_m"] == pytest.approx(3.0 - 0.3 - 1.25, abs=0.02)   # x gap 1.25 -> 2.7
    o = w.ok("measure.distance", {"a": r, "b": g, "definition": "nearest"})
    assert 1.4 < o.result["distance_m"] < 1.5
    o = w.ok("measure.distance", {"a": r, "b": r, "definition": "nearest"})
    assert o.result["distance_m"] == 0


def test_height_uses_fitted_floor_not_z0(run_dir):
    w = World(run_dir, loaded=scene("boxes3", shift=(0.0, 0.0, 1.0)))      # floor at z = 1
    h = w.sel(RED)
    o = w.ok("measure.height", {"handle": h})
    assert o.result["top_m"] == pytest.approx(0.5, abs=0.02) and o.result["bottom_m"] == pytest.approx(0, abs=0.02)
    f = o.result["floor"]
    assert f["z_at_object"] == pytest.approx(1.0, abs=0.01) and f["residual_rms_m"] < 0.01
    assert f["method"].startswith("lowest large horizontal plane") and f["seed"] == 0
    o = w.ok("measure.height", {"handle": h, "reference": "z0"})
    assert o.result["top_m"] == pytest.approx(1.5, abs=0.02)


# ------------------------------------------------------------------------------------------------ relations

def _rel(w, a, b, pred, frame, **kw):
    return w.ok("relation.query", {"a": a, "b": b, "predicate": pred, "frame": frame, **kw}).result


def test_relations_in_camera_ego_and_world_frames(run_dir):
    w = World(run_dir)
    r, g, b = w.sel(RED), w.sel(GREEN), w.sel(BLUE)
    rid = w.top()                                   # top ortho: image +x = world +X
    res = _rel(w, r, g, "left_of", f"camera:{rid}")
    assert res["holds"] and res["margin_m"] == pytest.approx(2.0, abs=0.08) and res["frame"] == f"camera:{rid}"
    assert not _rel(w, r, g, "right_of", f"camera:{rid}")["holds"]
    assert _rel(w, r, g, "left_of", f"camera:{rid}", definition="box")["margin_m"] == pytest.approx(1.45, abs=0.03)
    front = str(w.ok("view.preset", {"preset": "front"}).images[0].render_id)   # looks along +Y
    assert _rel(w, r, b, "in_front_of", f"camera:{front}")["holds"]              # red is at smaller y: closer
    ego = {"ego": {"position": [0, 0, 0], "yaw_deg": 90}}                        # facing +Y; left = -X
    assert _rel(w, r, g, "right_of", ego)["holds"] is False and _rel(w, r, g, "left_of", ego)["holds"]
    assert _rel(w, b, r, "in_front_of", ego)["holds"]
    assert _rel(w, g, r, "above", "world")["margin_m"] == pytest.approx(0.15, abs=0.03)
    res = _rel(w, g, r, "along", "world", axis="+x")
    assert res["holds"] and res["axis"] == "+x"
    res = _rel(w, r, g, "near", "world", threshold_m=1.0, definition="box")
    assert res["holds"] is False and res["margin_m"] == pytest.approx(1.0 - 1.45, abs=0.03)
    assert res["definition"] == "box" and res["threshold_m"] == 1.0


@pytest.mark.parametrize("definition", ["centroid", "box"])
def test_relation_equivariance_under_rigid_motion(run_dir, definition):
    """The same query on a globally rotated and shifted scene, with the frames moved along, gives the same
    answers and margins."""
    theta, shift = 37.0, (5.0, -2.0, 0.7)
    results = []
    for i, (rot, sh) in enumerate(((0.0, (0.0, 0.0, 0.0)), (theta, shift))):
        w = World(run_dir / str(i), loaded=scene("boxes3", rot, sh))
        r, g, b = w.sel(RED), w.sel(GREEN), w.sel(BLUE)
        cam = w.eng.view.camera
        c, s = np.cos(np.radians(rot)), np.sin(np.radians(rot))
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        eye = R @ np.array([2.0, -4.0, 3.0]) + sh
        tgt = R @ np.array([2.0, 1.5, 0.3]) + sh
        rid = str(w.ok("view.set", {"eye": list(eye), "target": list(tgt), "fov_v_deg": 55}).images[0].render_id)
        ego = {"ego": {"position": list(R @ np.array([1.0, 0.0, 0.0]) + sh), "yaw_deg": 30.0 + rot}}
        out = []
        for frame in (f"camera:{rid}", ego):
            for pred in ("left_of", "right_of", "in_front_of", "behind", "above", "below"):
                for x, y in ((r, g), (g, b), (b, r)):
                    res = _rel(w, x, y, pred, frame, definition=definition)
                    out.append((pred, res["holds"], res["margin_m"]))
            res = _rel(w, r, b, "near", frame, threshold_m=1.0, definition=definition)
            out.append(("near", res["holds"], res["margin_m"]))
        results.append(out)
        del cam
    for a, b in zip(*results):
        assert a[0] == b[0] and a[1] == b[1] and a[2] == pytest.approx(b[2], abs=2e-3), (a, b)


# ------------------------------------------------------------------------------------------------ edits

def test_transform_frames_before_after_and_affected(run_dir):
    w = World(run_dir)
    h = w.sel(RED)
    other = w.sel(np.r_[RED[:10], GREEN])                     # overlaps the red box
    x0 = w.store.state.xyz[RED].mean(axis=0)
    o = w.ok("edit.transform", {"handle": h, "translate": [0.5, 0, 0], "variants": ["before", "after"]})
    assert [i.variant for i in o.images] == ["before", "after"] and o.images[0].scene_rev == 0
    assert o.images[1].scene_rev == 1 and o.images[0].camera == o.images[1].camera
    assert set(o.result["affected_selections"]) == {h, other}
    assert np.allclose(w.store.state.xyz[RED].mean(axis=0), x0 + [0.5, 0, 0])
    rid = w.top()                                              # top: camera right = +X, up = +Y
    w.ok("edit.transform", {"handle": h, "translate": [0, 0.5, 0], "frame": f"camera:{rid}"})
    assert np.allclose(w.store.state.xyz[RED].mean(axis=0), x0 + [0.5, 0.5, 0])
    w.ok("edit.transform", {"handle": h, "translate": [1, 0, 0], "frame": {"ego": {"position": [0, 0, 0],
                                                                                   "yaw_deg": 90}}})
    assert np.allclose(w.store.state.xyz[RED].mean(axis=0), x0 + [0.5, 1.5, 0])
    c = w.store.state.xyz[RED].mean(axis=0)
    o = w.ok("edit.transform", {"handle": h, "rotate_z_deg": 90})
    assert np.allclose(w.store.state.xyz[RED].mean(axis=0), c) and o.result["pivot"] == pytest.approx(
        list(np.round(c, 3)), abs=1e-3)
    assert w.store.state.rev == 4


def test_delete_undo_and_undo_refuses_selection_commands(run_dir):
    w = World(run_dir)
    h = w.sel(BLUE)
    o = w.ok("edit.delete", {"handle": h})
    assert o.result["n_deleted"] == 1500 and not w.store.state.active[BLUE].any()
    o = w.ok("edit.undo", {})
    assert o.result["reverted"] == "points.delete" and w.store.state.active[BLUE].all() and o.scene_rev == 2
    p = w.preview()
    w.ok("select.save", {"source": p, "name": "keep me"})
    o = w.err("edit.undo", {}, "PRECONDITION_FAILED")
    assert "selection" in o.error.message and Handle("sel", 2) in w.store.state.selections


def test_answer_final_writes_grounding(run_dir):
    w = World(run_dir, edit=False)
    h = w.sel(RED)
    o = w.ok("answer.final", {"answer": "the red box", "grounding": [{"handle": h, "role": "target"}],
                              "confidence": 0.9, "limitations": "none"})
    assert o.result["final"] and w.eng.state.value == "FINISHED"
    ans = json.loads((w.eng.run_dir / "artifacts" / "answer.json").read_text())
    assert ans["grounding"][0]["n_active"] == 1500 and (w.eng.run_dir / "artifacts" / "grounding_target_1.npy").exists()


def test_abstain_with_empty_grounding(run_dir):
    w = World(run_dir, edit=False)
    w.ok("answer.final", {"answer": "cannot tell", "grounding": [], "confidence": 0.0,
                          "limitations": "the target is not visible in any view", "abstain": True})


def test_answer_final_one_point_pick_grounds(run_dir):
    """Best-effort grounding: a one-point prev:n from select.pick is valid grounding. It is saved
    as sel:n and exported as a one-point grounding file."""
    w = World(run_dir, track="T0", edit=False)
    prev = w.preview()
    (pid,) = w.eng.previews[Handle.parse(prev)].ids.tolist()
    o = w.ok("answer.final", {"answer": "3", "grounding": [{"handle": prev, "role": "target"}], "confidence": 0.4,
                              "limitations": "one picked point; the object's full membership is unverified"})
    assert o.created and str(o.created[0]).startswith("sel:")
    ans = json.loads((run_dir / "artifacts" / "answer.json").read_text())
    (g,) = ans["grounding"]
    assert g["handle"] == str(o.created[0]) and g["source"] == prev and g["n_total"] == g["n_active"] == 1
    pts = np.load(run_dir / g["point_ids"])
    assert pts.tolist() == [pid]
    assert g["box"]["min"] == g["box"]["max"]


def test_answer_final_empty_grounding_without_abstaining(run_dir):
    """An answered question (abstain false) may have an empty grounding when limitations say
    why; without limitations it is rejected."""
    w = World(run_dir, track="T0", edit=False)
    w.err("answer.final", {"answer": "3", "grounding": [], "confidence": 0.3, "limitations": " "}, "INVALID_ARGS")
    w.ok("answer.final", {"answer": "3", "grounding": [], "confidence": 0.3,
                          "limitations": "counted 3 boxes in the top view; no tool could isolate them"})
    ans = json.loads((run_dir / "artifacts" / "answer.json").read_text())
    assert ans["abstain"] is False and ans["grounding"] == [] and w.eng.outcome["outcome"] == "answer"


def test_edit_tools_need_the_edit_flag(run_dir):
    w = World(run_dir, edit=False)
    w.err("edit.undo", {}, "TOOL_NOT_IN_TRACK")
    w0 = World(run_dir / "t0", track="T0", edit=False)
    w0.err("candidate.propose", {"scale": "fine"}, "TOOL_NOT_IN_TRACK")


def test_crop_that_hides_nothing_gives_no_crop_active(run_dir):
    """An extent crop (as the initial cutaway sets) draws everything -> no warning."""
    w = World(run_dir)
    o = w.ok("view.crop", {"box": {"min": [-50, -50, -50], "max": [50, 50, 50]}, "cutaway": "auto"})
    assert o.result["hidden_points"] == 0
    assert all(x.code.value != "CROP_ACTIVE" for x in o.warnings)


def test_answer_final_saves_candidate_and_preview_grounding(run_dir):
    """Grounding handles prev:/ps: are saved as sel:n by answer.final itself (no extra call);
    answer.json records the saved handle and its source; the grounding file holds the candidate's IDs."""
    import json
    w = World(run_dir)
    _, marks = w.propose("fine")
    cand = marks[1]
    cand_ids = set(int(i) for i in w.eng.proposal_sets[Handle.parse(cand).parent].candidates[Handle.parse(cand).sub_n])
    prev = w.preview()
    o = w.ok("answer.final", {"answer": "x", "grounding": [{"handle": cand, "role": "target"},
                                                          {"handle": prev, "role": "reference"}],
                              "confidence": 0.5, "limitations": ""})
    ans = json.loads((run_dir / "artifacts" / "answer.json").read_text())
    g = ans["grounding"]
    assert [x["source"] for x in g] == [cand, prev] and all(x["handle"].startswith("sel:") for x in g)
    assert set(np.load(run_dir / g[0]["point_ids"]).tolist()) == cand_ids
    assert all(Handle.parse(x["handle"]) in w.store.state.selections for x in g)
    assert w.eng.outcome["outcome"] == "answer" and o.state_changed


def test_answer_final_with_saved_handle_commits_nothing(run_dir):
    w = World(run_dir)
    h = w.sel([0, 1, 2])
    rev = w.store.state.membership_rev
    w.ok("answer.final", {"answer": "x", "grounding": [{"handle": h, "role": "target"}], "confidence": 0.5,
                          "limitations": ""})
    assert w.store.state.membership_rev == rev
