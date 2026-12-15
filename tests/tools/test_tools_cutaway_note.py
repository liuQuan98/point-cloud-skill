"""The plain-language cutaway note in the observation, and that nothing in rendering, proposals or the
cutaway needs input normals (rendering is a CPU z-buffer of points; planes come from geometry via PCA normals)."""

from __future__ import annotations

import hashlib
from dataclasses import replace

import numpy as np
import pytest
from tl_helpers import World

from point_cloud_skill.contracts import Handle
from point_cloud_skill.scene import fixtures
from point_cloud_skill.segment import pipeline

BOX = {"min": [-1, -1, -1], "max": [6, 5, 3]}


def _episode(run_dir, loaded):
    """Cutaway on, oblique view, planes proposal; returns everything the agent could see or pick."""
    pipeline._MEMO.clear()   # no reuse of an earlier variant's proposals (the memo key ignores normals)
    w = World(run_dir, loaded=loaded)
    w.ok("view.crop", {"box": BOX, "cutaway": "auto"})
    o1 = w.ok("view.preset", {"preset": "oblique"})
    o2 = w.ok("candidate.propose", {"scale": "planes"})
    out = {"results": [o1.result, o2.result], "marks": {k: str(v) for k, v in o2.images[0].marks.items()}}
    for o in (o1, o2):
        rid = o.images[0].render_id
        e = w.eng.renders[rid]
        for name, rel in sorted(e.paths.items()):
            out[f"{rid}:{name}"] = hashlib.sha256((w.eng.run_dir / rel).read_bytes()).hexdigest()
        with np.load(w.eng.run_dir / e.paths["ids"]) as z:
            out[f"{rid}:hidden"] = z["cutaway_hidden"].tobytes()
    entry = w.eng.proposal_sets[Handle("ps", 1)]
    out["members"] = hashlib.sha256(b"".join(entry.candidates[k].tobytes() for k in sorted(entry.candidates)))\
        .hexdigest()
    w.eng.close()
    return out


def test_nothing_requires_input_normals(run_dir):
    """Renders (PNG, ids, depth), the cutaway hidden set, the plain note, proposals and marks are identical with the
    fixture's face normals, with scrambled normals and with ``normals=None``."""
    base = fixtures.make("table_chairs")
    assert base.normals is not None
    rng = np.random.default_rng(0)
    junk = rng.normal(size=base.normals.shape).astype(np.float32)
    junk /= np.linalg.norm(junk, axis=1, keepdims=True)
    runs = [_episode(run_dir / name, replace(base, normals=nrm, scene_id=f"{base.scene_id}:{name}"))
            for name, nrm in (("normals", base.normals), ("junk", junk), ("none", None))]
    assert runs[0]["results"][0]["cutaway"].startswith("Hidden to see inside: the walls on the")
    assert runs[0]["marks"] and any(len(v) > 0 for k, v in runs[0].items() if k.endswith(":hidden"))
    for k in runs[0]:
        assert runs[1][k] == runs[0][k] == runs[2][k], k


def test_office19_oblique_cutaway_note_in_words(run_dir):
    """office_19 with the default initial views (top ortho + cutaway, then oblique): the observation names the
    hidden walls by room side in words; the detailed record keeps the plane names."""
    from pcs_testdata import data_path

    from point_cloud_skill.data import load_scene
    from point_cloud_skill.render import Renderer
    from point_cloud_skill.runtime import Engine
    from point_cloud_skill.scene import SceneStore
    from point_cloud_skill.tools import ToolRegistry

    try:
        scene = load_scene("s3dis", "Area_5/office_19", root=data_path("s3dis"))
    except (FileNotFoundError, KeyError, ValueError) as e:
        pytest.skip(f"S3DIS Area_5/office_19 not loadable: {e}")
    eng = Engine(SceneStore(scene, seed=0), Renderer(), ToolRegistry.default("T1", False), run_dir / "run",
                 track="T1", edit=False, run_id="cutaway-office19", clock=lambda: 0.0, initial_cutaway=True,
                 initial_view={"tool": "view.preset", "args": {"preset": "top", "projection": "ortho"}})
    eng.initial_observation("note check")
    o = eng.execute({"protocol": "pch/1", "tool": "view.preset", "args": {"preset": "oblique"}}, actor="script")
    assert o.status == "ok"
    assert o.result["cutaway"] == (
        "Hidden to see inside: the walls on the -x and -y sides (camera side) and the ceiling. Anything mounted on "
        "a hidden wall is hidden with it; to see that wall, view it from the other side (e.g. view.orbit "
        "d_yaw_deg 180).")
    rec = eng.renders[o.images[0].render_id].record
    assert rec.cutaway.note.startswith("cutaway auto: hid") and "c:5" in rec.hidden_note
    o = eng.execute({"protocol": "pch/1", "tool": "view.orbit", "args": {"d_yaw_deg": 180}}, actor="script")
    assert o.result["cutaway"].startswith("Hidden to see inside: the walls on the +x and +y sides (camera side)")
    eng.close()
