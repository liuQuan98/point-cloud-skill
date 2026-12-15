"""Benchmark question readers on tiny downloads written in each benchmark's own file format: per-scene order and
idx, item ids, task texts, observer poses (independent math), the Scan2Cap given object, the RelSpatialQA fix,
3D-POPE zip/folder forms, the listing, and the errors."""

from __future__ import annotations

import io
import json
import pickle
import re
import zipfile
from pathlib import Path

import numpy as np
import pytest

from point_cloud_skill.questions import BENCHES, Question, list_questions, question_scenes, read_question
from point_cloud_skill.questions.readers import RELSPATIALQA_FIX
from point_cloud_skill.questions.tasks import EGO_LINE, ICL_EXAMPLES, TEMPLATES

A, B = "scene0001_00", "scene0002_00"
#: axisAlignment of scene A: a 90 degree turn about +Z, then a translation.
AXIS = np.array([[0, -1, 0, 1.0], [1, 0, 0, 2.0], [0, 0, 1, -0.5], [0, 0, 0, 1]])


def _write_json(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def write_pt(path: Path, obj) -> Path:
    """A file in torch.save's zip layout (``<stem>/data.pkl``) holding plain Python objects."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(f"{path.stem}/data.pkl", pickle.dumps(obj, protocol=2))
        zf.writestr(f"{path.stem}/version", "3\n")
    path.write_bytes(buf.getvalue())
    return path


def write_scan(root: Path, scene: str, lo, hi, axis: np.ndarray | None) -> None:
    """A ScanNet scan folder whose raw vertices span the box [lo, hi] (bounding-box centre (lo+hi)/2)."""
    d = root / scene
    d.mkdir(parents=True)
    xyz = np.array([lo, hi, [(a + b) / 2 for a, b in zip(lo, hi)]], dtype=np.float32)
    head = ("ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\n"
            "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    rec = np.zeros(3, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"),
                             ("blue", "u1")])
    rec["x"], rec["y"], rec["z"] = xyz.T
    (d / f"{scene}_vh_clean_2.ply").write_bytes(head.encode() + rec.tobytes())
    line = ("axisAlignment = " + " ".join(f"{v:g}" for v in axis.ravel()) + "\n") if axis is not None else ""
    (d / f"{scene}.txt").write_text(line + "sceneType = Test\n")


@pytest.fixture
def dl(run_dir) -> dict[str, Path]:
    """Download folders for every benchmark plus a ScanNet root, in the benchmarks' own formats."""
    root = run_dir
    scans = root / "scans"
    write_scan(scans, A, [0, 0, 0], [4, 2, 3], AXIS)          # raw bbox centre (2, 1, 1.5)
    write_scan(scans, B, [-1, -1, 0], [1, 1, 2], np.eye(4))
    out = {"scans": scans}

    out["scanqa"] = root / "ScanQA"
    _write_json(out["scanqa"] / "ScanQA_v1.0_val.json", [
        {"answers": ["ANSWER_a0"], "object_ids": [1], "object_names": ["chair"], "question": "What color is the chair?",
         "question_id": "val-scene0001-0", "scene_id": A},
        {"answers": ["ANSWER_b0"], "object_ids": [], "object_names": [], "question": "Where is the sink?",
         "question_id": "val-scene0002-0", "scene_id": B},
        {"answers": ["ANSWER_a1"], "object_ids": [2], "object_names": ["table"],
         "question": "How many tables\nare there?",
         "question_id": "val-scene0001-1", "scene_id": A}])

    out["scan2cap"] = root / "densecap_scanrefer"
    _write_json(out["scan2cap"] / "scan2cap_mask3d_val.json", [
        {"scene_id": A, "obj_id": 7, "pred_id": 1, "prompt": "Describe <OBJ001>.", "ref_captions": ["ANSWER_cap"],
         "iou": 0.8},
        {"scene_id": A, "obj_id": 9, "pred_id": 2, "prompt": "x", "ref_captions": ["ANSWER_cap2"], "iou": 0.6},
        {"scene_id": B, "obj_id": 1, "pred_id": 0, "prompt": "x", "ref_captions": ["ANSWER_cap3"], "iou": 0.7}])
    write_pt(out["scan2cap"] / "mask3d_inst_seg" / f"{A}.pt",
             [{"label": "wall", "segments": [0, 1]}, {"label": "chair", "segments": [5, 3, 3, 4]},
              {"label": "empty", "segments": []}])

    out["sqa3d"] = root / "SQA3D"
    _write_json(out["sqa3d"] / "v1_balanced_questions_test_scannetv2.json", {"info": {}, "questions": [
        {"scene_id": A, "situation": "I am facing the window.", "alternative_situation": [],
         "question": "What is on my left?", "question_id": 101},
        {"scene_id": A, "situation": "I sit on the sofa.", "alternative_situation": [],
         "question": "Is the lamp on?", "question_id": 102}]})
    _write_json(out["sqa3d"] / "v1_balanced_sqa_annotations_test_scannetv2.json", {"info": {}, "annotations": [
        {"scene_id": A, "question_id": 102, "answer_type": "y/n", "answers": [{"answer": "ANSWER_s2"}],
         "position": {"x": 0.0, "y": 0.0, "z": 0.0}, "rotation": {"_x": 0, "_y": 0, "_z": 1.0, "_w": 0.0}},
        {"scene_id": A, "question_id": 101, "answer_type": "other", "answers": [{"answer": "ANSWER_s1"}],
         "position": {"x": 0.5, "y": -0.5, "z": 0.0}, "rotation": {"_x": 0, "_y": 0, "_z": 0.0, "_w": 1.0}}]})

    out["real3dqa"] = root / "Real-3DQA"
    (out["real3dqa"] / "data" / "test").mkdir(parents=True)
    (out["real3dqa"] / "data" / "test" / "debiased_test.jsonl").write_text("\n".join(json.dumps(r) for r in [
        {"question_id": "201", "scene_id": B, "question_type": "navigation", "situation": "I face the door.",
         "alternative_situation": [], "question": "Can I walk forward?", "answer": "ANSWER_r1",
         "position": {"x": 0.25, "y": 0.0, "z": 0}, "rotation": {"_x": 0, "_y": 0, "_z": 0.0, "_w": 1.0}}]) + "\n")

    out["msqa"] = root / "MSQA"
    s = np.sin(np.radians(45))
    _write_json(out["msqa"] / "situated_qa_test_pure_txt.json", [
        {"question": "What is at my 3 o'clock?", "answers": ["ANSWER_m1"], "type": "spatial",
         "situation": "A bed is in front of me.", "position": [1.0, 2.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0],
         "scene_id": B, "index": 42},
        {"question": "How many chairs?", "answers": ["ANSWER_m2"], "type": "counting",
         "situation": "I stand by the desk.", "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, s, s],
         "scene_id": B, "index": 7}])

    fix = json.loads(RELSPATIALQA_FIX.read_text(encoding="utf-8"))
    out["scanreqa"] = root / "ScanReQA"
    rel = [{"question_id": "val-scene0001-1-0", "scene_id": A, "question": "What is left of the bed?",
            "answers": ["ANSWER_q0"], "object_ids": [1, 2], "object_names": ["bed", "lamp"]}]
    for qid in ("val-scene0050-11-1", "val-scene0050-11-3", "val-scene0406-49-3"):  # corrected by the fix
        scene = f"scene{qid.split('-')[1][5:]}_00"
        rel.append({"question_id": qid, "scene_id": scene, **fix["replace"][qid]["original"]})
    for qid in fix["drop"]:                                                           # dropped by the fix
        rel.append({"question_id": qid, "scene_id": "scene0427_00", **fix["drop"][qid]["original"]})
    rel.append({"question_id": "val-scene0077-60-1", "scene_id": "scene0077_00",       # listed, but differs: kept
                "question": "What is under the copier?", "answers": ["the wood floor"]})
    _write_json(out["scanreqa"] / "Rel_SpatialQA.json", rel)
    _write_json(out["scanreqa"] / "Abs_SpatialQA.json", [
        {"answers": ["B"], "object_ids": [1], "object_names": ["bed"], "question_id": "val-scene0001-3",
         "scene_id": A, "question": "Where is the bed? Pick one.\nA. (1, 2, 3)\nB. (0, 0, 1)\nC. (2, 2, 2)\n"
                                    "D. (3, 1, 0)\n"}])

    out["pope"] = root / "3D-POPE"
    out["pope"].mkdir()
    pope = {k: [{"id": f"{A}${k}_template_1${i}", "scene_id": A, "template": "template_1", "question_type": k,
                 "conversations": [{"from": "human", "value": f"Are there any {k} things in the room?\n<image>"}],
                 "ground_truth_answer": "ANSWER_no"} for i in range(2)]
            for k in ("random", "popular", "adversarial")}
    with zipfile.ZipFile(out["pope"] / "scannet_scannet200.zip", "w") as zf:
        zf.writestr("/", "")
        for k in ("adversarial", "popular", "random"):
            zf.writestr(f"{k}_template_1.json", json.dumps(pope[k]))
            zf.writestr(f"{k}_template_2.json", json.dumps([]))
    out["pope_dir"] = root / "pope_extracted"
    for k, rows in pope.items():
        _write_json(out["pope_dir"] / f"{k}_template_1.json", rows)

    out["scanrefer"] = root / "ScanRefer"
    _write_json(out["scanrefer"] / "ScanRefer_filtered_val.json", [
        {"scene_id": A, "object_id": "5", "object_name": "chair", "ann_id": "3", "description": "a brown chair.",
         "token": []},
        {"scene_id": A, "object_id": "5", "object_name": "chair", "ann_id": "4",
         "description": "the chair by the desk.",
         "token": []}])
    out["multi3drefer"] = root / "Multi3DRefer"
    _write_json(out["multi3drefer"] / "multi3drefer_val.json", [
        {"scene_id": B, "object_name": "picture", "ann_id": 0, "description": "pictures above the bed.",
         "object_ids": [8, 9], "eval_type": "mt"},
        {"scene_id": B, "object_name": "piano", "ann_id": 3, "description": "a piano.", "object_ids": [],
         "eval_type": "zt_w_d"}])
    out["relspatialqa"] = out["absspatialqa"] = out["scanreqa"]
    return out


def q(dl, bench, scene, idx, **kw) -> Question:
    return read_question(bench, dl[bench], scene, idx, scannet_root=dl["scans"], **kw)


def test_every_benchmark_has_a_reader(dl):
    assert len(BENCHES) == 10
    for b in BENCHES:
        scenes = question_scenes(b, dl[b])
        rec = q(dl, b, scenes[0], 0)
        assert rec.bench == b and rec.idx == 0 and rec.task and rec.item_id
        text = json.dumps(rec.to_dict())
        assert "ANSWER" not in text  # answers are not part of a task record


def test_per_scene_order_and_ids(dl):
    assert question_scenes("scanqa", dl["scanqa"]) == [A, B]
    assert list_questions("scanqa", dl["scanqa"], A) == [
        {"idx": 0, "item_id": "val-scene0001-0", "question": "What color is the chair?"},
        {"idx": 1, "item_id": "val-scene0001-1", "question": "How many tables are there?"}]
    r = q(dl, "scanqa", A, 1)
    assert r.item_id == "val-scene0001-1" and r.question == "How many tables\nare there?"
    assert r.template_id == "open_qa" and r.answer_kind == "open_qa" and r.observer is None
    assert r.task.endswith("Question: How many tables\nare there?")
    assert r.source_files == (str((dl["scanqa"] / "ScanQA_v1.0_val.json").resolve()),)
    assert [e["item_id"] for e in list_questions("scanrefer", dl["scanrefer"], A)] == [f"{A}|5|3", f"{A}|5|4"]
    assert [e["item_id"] for e in list_questions("multi3drefer", dl["multi3drefer"], B)] == [f"{B}|0", f"{B}|3"]
    assert [e["item_id"] for e in list_questions("msqa", dl["msqa"], B)] == ["msqa_42", "msqa_7"]  # file order
    assert list_questions("scanqa", dl["scanqa"], "scene0099_00") == []


def test_sqa3d_pose_into_the_aligned_frame(dl):
    # item 101: raw position (0.5, -0.5, 0) relative to the bbox centre (2, 1, 1.5); identity quaternion faces -x
    r = q(dl, "sqa3d", A, 0)
    p = AXIS[:3, :3] @ (np.array([0.5, -0.5, 0.0]) + [2, 1, 1.5]) + AXIS[:3, 3]
    assert r.item_id == "101" and r.situation == "I am facing the window."
    assert r.observer == {"position": [round(float(v), 4) for v in p], "yaw_deg": -90.0}  # Rz(90) applied to -x
    # item 102 (annotations listed in another order): 180 degree quaternion about z faces +x, then Rz(90): +y
    assert q(dl, "sqa3d", A, 1).observer["yaw_deg"] == 90.0
    assert r.template_id == "situated_qa" and EGO_LINE in r.task
    assert "Situation: I am facing the window.\n" in r.task and r.task.endswith("Question: What is on my left?")
    scan_files = {str((dl["scans"] / A / f).resolve()) for f in (f"{A}_vh_clean_2.ply", f"{A}.txt")}
    assert scan_files <= set(r.source_files)
    with pytest.raises(ValueError, match="ScanNet root"):
        read_question("sqa3d", dl["sqa3d"], A, 0)


def test_real3dqa_and_msqa_poses(dl):
    r = q(dl, "real3dqa", B, 0)          # identity alignment, bbox centre (0, 0, 1)
    assert r.observer == {"position": [0.25, 0.0, 1.0], "yaw_deg": 180.0}
    m = read_question("msqa", dl["msqa"], B, 0)  # no ScanNet root needed: positions are already aligned
    assert m.item_id == "msqa_42" and m.observer == {"position": [1.0, 2.0, 0.0], "yaw_deg": 180.0}
    assert read_question("msqa", dl["msqa"], B, 1).observer["yaw_deg"] == -90.0  # Rz(90) * Rz(180)
    lst = list_questions("msqa", dl["msqa"], B)
    assert lst[0]["question"] == "A bed is in front of me. | What is at my 3 o'clock?"


def test_scan2cap_given_object(dl):
    r = q(dl, "scan2cap", A, 0)
    assert r.item_id == f"{A}|7" and r.question == "Describe this object." and r.answer_kind == "caption"
    g = r.given_object
    assert g.proposal_id == 1 and g.point_ids.tolist() == [3, 4, 5] and g.point_ids.dtype == np.int64
    assert not g.point_ids.flags.writeable and g.source == f"mask3d_inst_seg/{A}.pt row 1"
    assert r.to_dict()["given_object"] == {"point_ids": [3, 4, 5], "proposal_id": 1, "source": g.source}
    assert str((dl["scan2cap"] / "mask3d_inst_seg" / f"{A}.pt").resolve()) in r.source_files
    assert all(e in r.task for e in ICL_EXAMPLES) and "outlined in cyan" in r.task
    with pytest.raises(ValueError, match="empty"):
        q(dl, "scan2cap", A, 1)                          # proposal 2 has no points
    with pytest.raises(FileNotFoundError, match=f"mask3d_inst_seg/{B}.pt"):
        q(dl, "scan2cap", B, 0)


def test_relspatialqa_fix_applied(dl):
    lst = list_questions("relspatialqa", dl["scanreqa"], "scene0050_00")
    assert [e["question"] for e in lst] == [
        "What is to the right of the shelf?",
        "Where is the dark grey breaker box, up against the wall to the left of the shelf or to the right of the "
        "shelf?"]
    assert list_questions("relspatialqa", dl["scanreqa"], "scene0427_00") == []   # the dropped group
    assert [e["question"] for e in list_questions("relspatialqa", dl["scanreqa"], "scene0406_00")] == [
        "Where is the toilet, over the back of the white towel or under the white towel?"]  # answers-only fix
    kept = list_questions("relspatialqa", dl["scanreqa"], "scene0077_00")          # not the recorded original
    assert [e["question"] for e in kept] == ["What is under the copier?"]


def test_absspatialqa_yesno_refer_texts(dl):
    a = q(dl, "absspatialqa", A, 0)
    assert a.template_id == "mc_coord" and a.answer_kind == "mc" and "D. (3, 1, 0)\nAnswer with exactly one letter" \
        in a.task
    assert list_questions("absspatialqa", dl["scanreqa"], A)[0]["question"].startswith("Where is the bed? Pick one. A.")
    p = q(dl, "pope", A, 0)
    assert p.question == "Are there any random things in the room?" and p.answer_kind == "yesno"
    assert p.task.endswith("Question: Are there any random things in the room?") and "Yes or No" in p.task
    r = q(dl, "scanrefer", A, 0)
    assert r.answer_kind == "refer" and r.task.endswith("Description: a brown chair.") and '"target"' in r.task


def test_pope_zip_folder_and_order(dl):
    order = [f"{A}${k}_template_1${i}" for k in ("random", "popular", "adversarial") for i in range(2)]
    for src in (dl["pope"], dl["pope"] / "scannet_scannet200.zip", dl["pope_dir"]):
        assert [e["item_id"] for e in list_questions("pope", src, A)] == order
    assert read_question("pope", dl["pope_dir"], A, 5).item_id == order[5]


def test_templates_have_no_scoring_language():
    for tid, t in TEMPLATES.items():
        low = t.lower()
        assert not re.search(r"scor|metric|evaluat|ground truth|benchmark|graded", low), tid
    assert "Answer with exactly one letter" in TEMPLATES["mc_coord"] and "Arabic numeral" in TEMPLATES["open_qa"]


def test_errors(dl, run_dir):
    with pytest.raises(ValueError, match="unknown benchmark"):
        list_questions("scannetqa", dl["scanqa"], A)
    with pytest.raises(ValueError, match="scene id"):
        list_questions("scanqa", dl["scanqa"], "0011_00")
    with pytest.raises(IndexError, match="has 2 question"):
        q(dl, "scanqa", A, 2)
    with pytest.raises(IndexError, match="has 0 question"):
        q(dl, "scanqa", "scene0099_00", 0)
    with pytest.raises(IndexError):
        q(dl, "scanqa", A, -1)
    with pytest.raises(ValueError, match="integer"):
        q(dl, "scanqa", A, True)
    with pytest.raises(FileNotFoundError, match="not found"):
        list_questions("scanqa", run_dir / "nowhere", A)
    with pytest.raises(FileNotFoundError, match="ScanQA_v1.0_val.json"):
        list_questions("scanqa", dl["scanrefer"], A)
    with pytest.raises(FileNotFoundError, match="scannet_scannet200.zip"):
        list_questions("pope", dl["scanqa"], A)
    # a file inside the download folder stands for the folder
    assert len(list_questions("scanqa", dl["scanqa"] / "ScanQA_v1.0_val.json", A)) == 2
